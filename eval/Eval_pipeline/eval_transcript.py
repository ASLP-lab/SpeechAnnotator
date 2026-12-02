"""
Unified audio-label evaluation.

Field routing:
- age / gender: exact string match, score 0 or 1 (embedding disabled for now)
- all other scored fields incl. caption / contextual_inference: Qwen3.6-27B last-hidden-state mean pooling

The evaluator matches long-audio segments by timestamp, scores every matched
segment field, writes per-segment mean scores, and reports the dataset mean.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm


DEFAULT_DATASET = "test_new"
FIELDS = [
    "caption",
    "contextual_inference",
    "environment",
    "accent",
    "tone",
    "emotion",
    "pitch",
    "speed",
    "rhythm",
    "texture",
    "pronunciation",
    "gender",
    "age",
    "background_sound",
    "paralinguistic",
]
MATCH_FIELDS = {"age", "gender"}
QWEN_HIDDEN_FIELDS = set(FIELDS) - MATCH_FIELDS

PREDICTION_FILE_CANDIDATES = ["final_postprocessed.json", "final.json"]
UNLABELED_MARKERS = {"未标注", "", None}
EXCLUDED_FIELDS = {"speaker_name", "speaker_id", "language", "emotion_level", "key", "segment_id"}

TIME_TOLERANCE_MS = 10
MIN_OVERLAP_RATIO = 0.3

SCORER_BY_FIELD = {
    "rule": "exact_match",
    "qwen_hidden": "qwen36_27b_lasthidden_mean_pooling",
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate long-audio labels with routed embedding scorers.")
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--model-output-dir", required=True)
    parser.add_argument("--gt-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--field", default="", help="Score one field only. Defaults to all fields.")
    parser.add_argument("--limit-samples", type=int, default=0)
    parser.add_argument("--limit-items", type=int, default=0)
    parser.add_argument("--time-tolerance-ms", type=int, default=TIME_TOLERANCE_MS)
    parser.add_argument("--min-overlap-ratio", type=float, default=MIN_OVERLAP_RATIO)
    parser.add_argument("--index-fallback", action="store_true")

    parser.add_argument("--qwen-hidden-model-path", required=True)
    parser.add_argument("--qwen-device", required=True)
    parser.add_argument("--qwen-device-map", required=True)
    parser.add_argument("--torch-dtype", required=True, choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument("--qwen-batch-size", type=int, required=True)
    parser.add_argument("--max-length", type=int, required=True)

    args = parser.parse_args()
    args.qwen_batch_size = max(1, args.qwen_batch_size)
    args.max_length = max(8, args.max_length)
    args.min_overlap_ratio = max(0.0, min(1.0, args.min_overlap_ratio))
    return args


def load_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def dump_json(data, path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def time_to_ms(t) -> int:
    if isinstance(t, (int, float)):
        return int(t)
    text = str(t).strip()
    match = re.match(r"(\d{2}):(\d{2}):(\d{2})[,.](\d+)", text)
    if match:
        h, m, s, ms = int(match.group(1)), int(match.group(2)), int(match.group(3)), match.group(4)
        return h * 3600000 + m * 60000 + s * 1000 + int(ms.ljust(3, "0")[:3])
    try:
        val = float(text)
        # Heuristic: values < 1000 are likely seconds (e.g. "6.163") -> convert to ms
        if val < 1000:
            return int(val * 1000)
        return int(val)
    except ValueError:
        return 0


def path_stem(path: str) -> str:
    return os.path.splitext(os.path.basename(os.path.normpath(str(path))))[0]


def sample_number(sample_id: str) -> Optional[str]:
    match = re.search(r"(\d+)$", str(sample_id))
    return match.group(1) if match else None


def sample_id_from_json_path(path: str) -> str:
    stem = path_stem(path)
    return f"audio_{stem.split('_', 1)[1]}" if stem.startswith("json_") else stem


def sample_id_from_prediction_file(path: str) -> str:
    parent = os.path.basename(os.path.dirname(os.path.normpath(str(path))))
    return parent or path_stem(path)


def resolve_prediction_file(path: str) -> Optional[str]:
    if os.path.isfile(path):
        return path
    if not os.path.isdir(path):
        return None
    for filename in PREDICTION_FILE_CANDIDATES:
        candidate = os.path.join(path, filename)
        if os.path.exists(candidate):
            return candidate
    return None


def discover_prediction_entries(model_output_path: str) -> List[Tuple[str, str]]:
    if os.path.isfile(model_output_path):
        return [(sample_id_from_prediction_file(model_output_path), model_output_path)]
    if not os.path.isdir(model_output_path):
        logger.error("Model output path does not exist: %s", model_output_path)
        return []

    direct_file = resolve_prediction_file(model_output_path)
    if direct_file:
        return [(os.path.basename(os.path.normpath(model_output_path)), direct_file)]

    entries = []
    for name in sorted(os.listdir(model_output_path)):
        child = os.path.join(model_output_path, name)
        if not os.path.isdir(child):
            continue
        pred_path = resolve_prediction_file(child)
        if pred_path:
            entries.append((name, pred_path))
    return entries


def load_manifest_gt_map(path: str) -> Dict[str, str]:
    data = load_json(path)
    if not isinstance(data, list):
        return {}

    gt_map = {}
    for item in data:
        if not isinstance(item, dict) or "new_json_path" not in item:
            continue
        json_path = str(item.get("new_json_path", "")).strip()
        audio_path = str(item.get("new_audio_path", "")).strip()
        if not json_path:
            continue
        if not os.path.isabs(json_path):
            json_path = os.path.join(os.path.dirname(os.path.abspath(path)), json_path)
        sample_id = path_stem(audio_path) if audio_path else sample_id_from_json_path(json_path)
        gt_map[sample_id] = json_path
        number = sample_number(sample_id)
        if number:
            gt_map[number] = json_path
            gt_map[number.zfill(4)] = json_path
    return gt_map


def prepare_gt_source(gt_path: str) -> dict:
    source = {"root": gt_path, "manifest_map": {}, "single_gt_path": None}
    if os.path.isfile(gt_path):
        manifest = load_manifest_gt_map(gt_path)
        source["manifest_map"] = manifest
        source["single_gt_path"] = None if manifest else gt_path
        return source
    if os.path.isdir(gt_path):
        manifest_path = os.path.join(gt_path, "test.json")
        if os.path.exists(manifest_path):
            source["manifest_map"] = load_manifest_gt_map(manifest_path)
        return source
    logger.error("GT path does not exist: %s", gt_path)
    return source


def resolve_gt_file(gt_source: dict, sample_id: str) -> Optional[str]:
    if gt_source["single_gt_path"]:
        return gt_source["single_gt_path"]

    number = sample_number(sample_id)
    for key in (sample_id, number, number.zfill(4) if number else None):
        if key and key in gt_source["manifest_map"]:
            return gt_source["manifest_map"][key]

    root = gt_source["root"]
    if not os.path.isdir(root):
        return None

    candidates = []
    if number:
        candidates.extend([
            os.path.join(root, f"json_{number}.json"),
            os.path.join(root, f"json_{number.zfill(4)}.json"),
            os.path.join(root, "json", f"json_{number}.json"),
            os.path.join(root, "json", f"json_{number.zfill(4)}.json"),
        ])
    candidates.extend([os.path.join(root, f"{sample_id}.json"), os.path.join(root, "json", f"{sample_id}.json")])
    return next((candidate for candidate in candidates if os.path.exists(candidate)), None)


def interval_overlap_ms(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    return max(0, min(a_end, b_end) - max(a_start, b_start))


def best_overlap_gt(p_start: int, p_end: int, gt_time_map: Dict[Tuple[int, int], int], min_ratio: float) -> Optional[int]:
    p_duration = max(1, p_end - p_start)
    best = None
    for (gt_start, gt_end), gt_idx in gt_time_map.items():
        gt_duration = max(1, gt_end - gt_start)
        overlap = interval_overlap_ms(p_start, p_end, gt_start, gt_end)
        if overlap <= 0:
            continue
        overlap_ratio = overlap / max(1, min(p_duration, gt_duration))
        union = max(p_end, gt_end) - min(p_start, gt_start)
        candidate = (overlap_ratio, overlap, overlap / max(1, union), gt_idx)
        if best is None or candidate > best:
            best = candidate
    return None if best is None or best[0] < min_ratio else best[-1]


def match_segments(pred_segs: List[dict], gt_segs: List[dict], args: argparse.Namespace) -> List[Tuple[int, int]]:
    gt_time_map = {
        (time_to_ms(seg.get("start_time", 0)), time_to_ms(seg.get("end_time", 0))): i
        for i, seg in enumerate(gt_segs)
    }
    matched = []
    for p_idx, seg in enumerate(pred_segs):
        p_start = int(seg.get("start_time", 0))
        p_end = int(seg.get("end_time", 0))
        if (p_start, p_end) in gt_time_map:
            matched.append((p_idx, gt_time_map[(p_start, p_end)]))
            continue

        best_gt = None
        best_dist = float("inf")
        for (gt_start, gt_end), gt_idx in gt_time_map.items():
            dist = abs(gt_start - p_start) + abs(gt_end - p_end)
            if dist < best_dist and dist <= args.time_tolerance_ms * 2:
                best_dist = dist
                best_gt = gt_idx
        if best_gt is not None:
            matched.append((p_idx, best_gt))
            continue

        overlap_gt = best_overlap_gt(p_start, p_end, gt_time_map, args.min_overlap_ratio)
        if overlap_gt is not None:
            matched.append((p_idx, overlap_gt))

    if not matched and args.index_fallback and pred_segs and gt_segs:
        matched = [(i, i) for i in range(min(len(pred_segs), len(gt_segs)))]
    return matched


def load_data(args: argparse.Namespace) -> List[Tuple[str, List[dict], List[dict], List[Tuple[int, int]]]]:
    entries = discover_prediction_entries(args.model_output_dir)
    if args.limit_samples:
        entries = entries[: args.limit_samples]
    gt_source = prepare_gt_source(args.gt_dir)

    samples = []
    total_pred = total_gt = total_matched = 0
    for sample_id, pred_path in entries:
        gt_path = resolve_gt_file(gt_source, sample_id)
        if not gt_path or not os.path.exists(gt_path):
            logger.warning("Missing GT for %s: %s", sample_id, gt_path)
            continue
        pred_segs = load_json(pred_path)
        gt_data = load_json(gt_path)
        gt_segs = gt_data.get("audio_segments", gt_data if isinstance(gt_data, list) else [])
        matched = match_segments(pred_segs, gt_segs, args)
        if pred_segs and gt_segs and not matched:
            logger.warning("No matched segments for %s | pred=%d gt=%d", sample_id, len(pred_segs), len(gt_segs))
        samples.append((sample_id, pred_segs, gt_segs, matched))
        total_pred += len(pred_segs)
        total_gt += len(gt_segs)
        total_matched += len(matched)

    logger.info(
        "Loaded %d samples | pred segs: %d, gt segs: %d, matched: %d (%.1f%%)",
        len(samples), total_pred, total_gt, total_matched, 100.0 * total_matched / max(total_pred, 1),
    )
    return samples


def active_fields(args: argparse.Namespace) -> List[str]:
    if args.field:
        if args.field not in FIELDS:
            raise ValueError(f"Unknown field: {args.field}")
        return [args.field]
    return list(FIELDS)


def is_unlabeled(value, field: str) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() in UNLABELED_MARKERS
    return False


def skip_reason(field: str, pred_val, gt_val) -> Optional[str]:
    if field in EXCLUDED_FIELDS:
        return "excluded"
    if field not in FIELDS:
        return "unknown_field"
    if is_unlabeled(pred_val, field) or is_unlabeled(gt_val, field):
        return "unlabeled"
    if not str(pred_val).strip() or not str(gt_val).strip():
        return "empty"
    return None


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", "", str(text or "").strip().lower().rstrip("。.!！?？；;，,、"))


def match_score(field: str, prediction: str, ground_truth: str) -> dict:
    matched = normalize_text(prediction) == normalize_text(ground_truth)
    return {
        "prediction": prediction,
        "ground_truth": ground_truth,
        "score": 1.0 if matched else 0.0,
        "cosine_similarity": None,
        "semantic_distance": None,
        "score_method": "exact_match" if matched else "exact_mismatch",
        "scorer": SCORER_BY_FIELD["rule"],
        "backend": "rule",
    }


def exact_score(field: str, prediction: str, ground_truth: str) -> Optional[dict]:
    if normalize_text(prediction) != normalize_text(ground_truth):
        return None
    return {
        "prediction": prediction,
        "ground_truth": ground_truth,
        "score": 1.0,
        "score_method": "exact_match",
        "scorer": SCORER_BY_FIELD["rule"],
        "backend": "rule",
    }


def collect_items(samples: List, fields: List[str]) -> Tuple[List[dict], Dict[Tuple[int, int, str], dict]]:
    items = []
    raw_lookup = {}
    for sample_idx, (_sample_id, pred_segs, gt_segs, matched_pairs) in enumerate(samples):
        for match_idx, (p_idx, g_idx) in enumerate(matched_pairs):
            pred_seg = pred_segs[p_idx]
            gt_seg = gt_segs[g_idx]
            for field in fields:
                pred_val = pred_seg.get(field, "")
                gt_val = gt_seg.get(field, "")
                reason = skip_reason(field, pred_val, gt_val)
                key = (sample_idx, match_idx, field)
                raw_lookup[key] = {
                    "prediction": "" if pred_val is None else str(pred_val),
                    "ground_truth": "" if gt_val is None else str(gt_val),
                    "skip_reason": reason,
                }
                if reason:
                    continue
                items.append({
                    "sample_idx": sample_idx,
                    "match_idx": match_idx,
                    "field": field,
                    "prediction": str(pred_val).strip(),
                    "ground_truth": str(gt_val).strip(),
                })
    return items, raw_lookup


def resolve_torch_dtype(name: str):
    import torch

    return {
        "auto": "auto",
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[name]


class QwenHiddenScorer:
    def __init__(self, args: argparse.Namespace):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device_map = None if str(args.qwen_device_map).lower() in {"", "none", "null"} else args.qwen_device_map
        max_memory = None
        if isinstance(device_map, str) and device_map.strip().startswith("{"):
            try:
                parsed = json.loads(device_map)
                if parsed and all(str(k).isdigit() for k in parsed):
                    max_memory = {int(k): v for k, v in parsed.items()}
                    device_map = "auto"
                else:
                    device_map = parsed
            except ValueError:
                pass
        logger.info("Loading Qwen hidden model: %s", args.qwen_hidden_model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(args.qwen_hidden_model_path, trust_remote_code=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        model_kwargs = {"trust_remote_code": True, "torch_dtype": resolve_torch_dtype(args.torch_dtype)}
        if device_map is not None:
            model_kwargs["device_map"] = device_map
        if max_memory is not None:
            model_kwargs["max_memory"] = max_memory
        self.model = AutoModelForCausalLM.from_pretrained(args.qwen_hidden_model_path, **model_kwargs)
        if device_map is None:
            self.model.to(torch.device(args.qwen_device))
        self.model.eval()
        self.input_device = next(self.model.parameters()).device
        self.max_length = args.max_length

    def encode(self, texts: List[str], batch_size: int) -> Dict[str, object]:
        import torch
        import torch.nn.functional as F

        embeddings = {}
        with torch.inference_mode():
            for start in tqdm(range(0, len(texts), batch_size), desc="Qwen hidden"):
                batch = texts[start: start + batch_size]
                encoded = self.tokenizer(batch, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt")
                encoded = {k: v.to(self.input_device) for k, v in encoded.items()}
                # Run the backbone directly: no lm_head/logits (a ~40GB transient
                # that OOMs the last GPU) and no per-layer hidden-state collection.
                out = self.model.model(**encoded, use_cache=False)
                hidden = out.last_hidden_state
                if hidden.device != self.input_device:
                    hidden = hidden.to(self.input_device)
                mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
                pooled = F.normalize(pooled.float(), p=2, dim=-1).cpu()
                embeddings.update(dict(zip(batch, pooled)))
        return embeddings


def cosine_score(pred_emb, gt_emb) -> Tuple[float, float]:
    if pred_emb.__class__.__module__.startswith("torch"):
        import torch

        cosine = float(torch.dot(pred_emb, gt_emb).item())
    else:
        cosine = float(np.dot(pred_emb, gt_emb))
    score = float(np.clip(cosine, 0.0, 1.0))
    return score, cosine


def score_with_backend(pair_keys: List[Tuple[str, str, str]], scorer, batch_size: int, backend: str, model_path: str) -> Dict:
    if not pair_keys:
        return {}
    unique_texts = sorted({p for _f, p, _g in pair_keys} | {g for _f, _p, g in pair_keys})
    logger.info("%s scoring | pairs=%d | unique texts=%d", backend, len(pair_keys), len(unique_texts))
    embeddings = scorer.encode(unique_texts, batch_size)

    scores = {}
    for field, prediction, ground_truth in pair_keys:
        score, cosine = cosine_score(embeddings[prediction], embeddings[ground_truth])
        scores[(field, prediction, ground_truth)] = {
            "prediction": prediction,
            "ground_truth": ground_truth,
            "score": round(score, 6),
            "cosine_similarity": round(cosine, 6),
            "semantic_distance": round(1.0 - cosine, 6),
            "score_method": f"{backend}_cosine_similarity",
            "scorer": SCORER_BY_FIELD[backend],
            "backend": backend,
            "model_path": model_path,
        }
    return scores


def release_model_memory(model_obj):
    del model_obj
    try:
        import gc
        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def score_items(items: List[dict], args: argparse.Namespace) -> Dict[Tuple[int, int, str], dict]:
    if args.limit_items:
        items = items[: args.limit_items]

    pair_counts = Counter((item["field"], item["prediction"], item["ground_truth"]) for item in items)
    pair_scores = {}
    qwen_hidden_pairs = []

    for pair_key, count in pair_counts.items():
        field, prediction, ground_truth = pair_key
        if field in MATCH_FIELDS:
            pair_scores[pair_key] = match_score(field, prediction, ground_truth)
        else:
            exact = exact_score(field, prediction, ground_truth)
            if exact is not None:
                pair_scores[pair_key] = exact
            else:
                qwen_hidden_pairs.append(pair_key)
        if pair_key in pair_scores and count > 1:
            pair_scores[pair_key]["deduped_count"] = count

    if qwen_hidden_pairs:
        logger.info("Run Qwen hidden model for %d pair types", len(qwen_hidden_pairs))
        qwen_scorer = QwenHiddenScorer(args)
        pair_scores.update(score_with_backend(
            qwen_hidden_pairs, qwen_scorer, args.qwen_batch_size,
            "qwen_hidden", args.qwen_hidden_model_path,
        ))
        release_model_memory(qwen_scorer)

    for pair_key, count in pair_counts.items():
        if count > 1:
            pair_scores[pair_key]["deduped_count"] = count

    score_lookup = {}
    for item in items:
        key = (item["sample_idx"], item["match_idx"], item["field"])
        pair_key = (item["field"], item["prediction"], item["ground_truth"])
        score_lookup[key] = dict(pair_scores[pair_key])
    return score_lookup


def aggregate_field_stats(score_lookup: Dict[Tuple[int, int, str], dict], fields: List[str]) -> Dict[str, dict]:
    field_values = defaultdict(list)
    for (_sample_idx, _match_idx, field), item in score_lookup.items():
        if field not in fields:
            continue
        score = item.get("score")
        if isinstance(score, (int, float)):
            field_values[field].append(float(score))

    field_scores = {}
    for field in fields:
        values = field_values.get(field, [])
        field_scores[field] = {
            "mean": round(float(np.mean(values)), 6) if values else None,
            "std": round(float(np.std(values)), 6) if values else None,
            "min": round(float(np.min(values)), 6) if values else None,
            "max": round(float(np.max(values)), 6) if values else None,
            "count": len(values),
            "backend": "rule" if field in MATCH_FIELDS else "qwen_hidden",
        }
    return field_scores


def aggregate(samples: List, score_lookup: Dict[Tuple[int, int, str], dict], fields: List[str]) -> Dict:
    field_values = defaultdict(list)
    segment_values = []
    sample_values = defaultdict(list)

    for (sample_idx, _match_idx, field), item in score_lookup.items():
        score = item.get("score")
        if isinstance(score, (int, float)):
            field_values[field].append(float(score))
            sample_values[sample_idx].append(float(score))

    for sample_idx, (_sample_id, _pred, _gt, matched_pairs) in enumerate(samples):
        for match_idx, _pair in enumerate(matched_pairs):
            scores = [
                float(score_lookup[(sample_idx, match_idx, field)]["score"])
                for field in fields
                if (sample_idx, match_idx, field) in score_lookup
                and isinstance(score_lookup[(sample_idx, match_idx, field)].get("score"), (int, float))
            ]
            if scores:
                segment_values.append(float(np.mean(scores)))

    field_scores = aggregate_field_stats(score_lookup, fields)

    sample_scores = {}
    for sample_idx, (sample_id, _pred, _gt, _matched) in enumerate(samples):
        values = sample_values.get(sample_idx, [])
        sample_scores[sample_id] = {
            "mean": round(float(np.mean(values)), 6) if values else None,
            "count": len(values),
        }

    dataset_mean = round(float(np.mean(segment_values)), 6) if segment_values else None
    return {
        "overall_score": dataset_mean,
        "dataset_mean_score": dataset_mean,
        "field_scores": field_scores,
        "sample_scores": sample_scores,
        "segment_score_summary": {
            "mean": dataset_mean,
            "std": round(float(np.std(segment_values)), 6) if segment_values else None,
            "min": round(float(np.min(segment_values)), 6) if segment_values else None,
            "max": round(float(np.max(segment_values)), 6) if segment_values else None,
            "count": len(segment_values),
        },
        "num_samples": len(samples),
        "num_matched_segments": sum(len(s[3]) for s in samples),
        "num_comparisons_total": len(score_lookup),
        "scorer_routing": {
            "match_fields": sorted(MATCH_FIELDS & set(fields)),
            "qwen_hidden_fields": sorted(QWEN_HIDDEN_FIELDS & set(fields)),
        },
        "score_definition": "age/gender use exact match (0 or 1). Other fields use cosine_similarity clipped to [0, 1].",
    }


def print_report(results: Dict):
    print("\n" + "=" * 90)
    print("  Unified Long-Audio Evaluation")
    print("=" * 90)
    print(f"  Samples:           {results['num_samples']}")
    print(f"  Matched segments:  {results['num_matched_segments']}")
    print(f"  Comparisons:       {results['num_comparisons_total']}")
    if results["dataset_mean_score"] is not None:
        print(f"  Dataset mean:      {results['dataset_mean_score']:.6f}")
    print("-" * 90)
    print(f"  {'field':<26s} {'backend':<12s} {'mean':>10s} {'std':>10s} {'count':>8s}")
    print("-" * 90)
    for field, info in results["field_scores"].items():
        mean = "N/A" if info["mean"] is None else f"{info['mean']:.6f}"
        std = "N/A" if info["std"] is None else f"{info['std']:.6f}"
        print(f"  {field:<26s} {info['backend']:<12s} {mean:>10s} {std:>10s} {info['count']:>8d}")
    print("=" * 90 + "\n")


def field_detail(raw_lookup: dict, score_lookup: dict, key: Tuple[int, int, str]) -> dict:
    if key in score_lookup:
        return score_lookup[key]
    raw = raw_lookup.get(key, {"prediction": "", "ground_truth": "", "skip_reason": "missing"})
    return {
        "prediction": raw["prediction"],
        "ground_truth": raw["ground_truth"],
        "score": None,
        "cosine_similarity": None,
        "semantic_distance": None,
        "score_method": None,
        "scorer": None,
        "backend": None,
        "skip_reason": raw["skip_reason"],
    }


def save_match_outputs(
    samples: List,
    raw_lookup: dict,
    score_lookup: dict,
    fields: List[str],
    output_dir: str,
):
    match_fields = [field for field in fields if field in MATCH_FIELDS]
    if not match_fields:
        return

    os.makedirs(output_dir, exist_ok=True)
    pair_records = {}
    detail_rows = []
    segment_rows = []

    for sample_idx, (sample_id, pred_segs, gt_segs, matched_pairs) in enumerate(samples):
        for match_idx, (p_idx, g_idx) in enumerate(matched_pairs):
            pred_seg = pred_segs[p_idx]
            gt_seg = gt_segs[g_idx]
            fields_detail = {}
            scored_values = []
            for field in match_fields:
                key = (sample_idx, match_idx, field)
                item = field_detail(raw_lookup, score_lookup, key)
                fields_detail[field] = item
                if isinstance(item.get("score"), (int, float)):
                    scored_values.append(float(item["score"]))
                    pair_key = (field, item.get("prediction", ""), item.get("ground_truth", ""))
                    if pair_key not in pair_records:
                        pair_records[pair_key] = {
                            "field": field,
                            "prediction": item.get("prediction"),
                            "ground_truth": item.get("ground_truth"),
                            "score": item.get("score"),
                            "cosine_similarity": item.get("cosine_similarity"),
                            "semantic_distance": item.get("semantic_distance"),
                            "score_method": item.get("score_method"),
                            "scorer": item.get("scorer"),
                            "backend": item.get("backend"),
                            "model_path": item.get("model_path"),
                            "deduped_count": item.get("deduped_count", 1),
                            "occurrences": 0,
                        }
                    pair_records[pair_key]["occurrences"] += 1

                    detail_rows.append({
                        "sample_id": sample_id,
                        "sample_idx": sample_idx,
                        "match_idx": match_idx,
                        "field": field,
                        "prediction": item.get("prediction"),
                        "ground_truth": item.get("ground_truth"),
                        "score": item.get("score"),
                        "cosine_similarity": item.get("cosine_similarity"),
                        "semantic_distance": item.get("semantic_distance"),
                        "score_method": item.get("score_method"),
                        "scorer": item.get("scorer"),
                        "backend": item.get("backend"),
                        "model_path": item.get("model_path"),
                        "start_time": pred_seg.get("start_time", ""),
                        "end_time": pred_seg.get("end_time", ""),
                        "speaker_id": pred_seg.get("speaker_id", ""),
                        "speaker_name": pred_seg.get("speaker_name", ""),
                    })

            if fields_detail:
                segment_rows.append({
                    "sample_id": sample_id,
                    "sample_idx": sample_idx,
                    "match_idx": match_idx,
                    "seg_idx": p_idx,
                    "start_time": pred_seg.get("start_time", ""),
                    "end_time": pred_seg.get("end_time", ""),
                    "gt_start_time": gt_seg.get("start_time", ""),
                    "gt_end_time": gt_seg.get("end_time", ""),
                    "speaker_id": pred_seg.get("speaker_id", ""),
                    "speaker_name": pred_seg.get("speaker_name", ""),
                    "mean_score": round(float(np.mean(scored_values)), 6) if scored_values else None,
                    "num_scored": len(scored_values),
                    "fields": fields_detail,
                })

    match_report = {
        "fields": match_fields,
        "field_scores": aggregate_field_stats(score_lookup, match_fields),
        "num_segments_with_scores": len(segment_rows),
        "num_detail_rows": len(detail_rows),
        "num_unique_pairs": len(pair_records),
        "scorer": SCORER_BY_FIELD["rule"],
        "score_definition": "exact match -> 1.0, otherwise 0.0",
    }

    dump_json(match_report, os.path.join(output_dir, "match_evaluation_report.json"))
    dump_json(sorted(pair_records.values(), key=lambda x: (x["field"], x["prediction"], x["ground_truth"])),
              os.path.join(output_dir, "match_evaluation_pairs.json"))
    dump_json(segment_rows, os.path.join(output_dir, "match_evaluation_segments.json"))

    detail_path = os.path.join(output_dir, "match_evaluation_detail.jsonl")
    with open(detail_path, "w", encoding="utf-8") as f:
        for row in detail_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    logger.info(
        "Saved match-only files: match_evaluation_report.json, match_evaluation_pairs.json, "
        "match_evaluation_segments.json, match_evaluation_detail.jsonl"
    )


def save_outputs(args: argparse.Namespace, samples: List, raw_lookup: dict, score_lookup: dict, results: Dict, fields: List[str]):
    os.makedirs(args.output_dir, exist_ok=True)
    dump_json(results, os.path.join(args.output_dir, "evaluation_report.json"))

    detail_path = os.path.join(args.output_dir, "evaluation_detail.jsonl")
    segments = []
    with open(detail_path, "w", encoding="utf-8") as f:
        for sample_idx, (sample_id, pred_segs, gt_segs, matched_pairs) in enumerate(samples):
            for match_idx, (p_idx, g_idx) in enumerate(matched_pairs):
                pred_seg = pred_segs[p_idx]
                gt_seg = gt_segs[g_idx]
                fields_detail = {
                    field: field_detail(raw_lookup, score_lookup, (sample_idx, match_idx, field))
                    for field in fields
                }
                scores = [
                    float(item["score"])
                    for item in fields_detail.values()
                    if isinstance(item.get("score"), (int, float))
                ]
                record = {
                    "sample_id": sample_id,
                    "sample_idx": sample_idx,
                    "match_idx": match_idx,
                    "seg_idx": p_idx,
                    "start_time": pred_seg.get("start_time", ""),
                    "end_time": pred_seg.get("end_time", ""),
                    "gt_start_time": gt_seg.get("start_time", ""),
                    "gt_end_time": gt_seg.get("end_time", ""),
                    "speaker_id": pred_seg.get("speaker_id", ""),
                    "speaker_name": pred_seg.get("speaker_name", ""),
                    "text": pred_seg.get("text", ""),
                    "gt_text": gt_seg.get("text", ""),
                    "mean_score": round(float(np.mean(scores)), 6) if scores else None,
                    "num_scored": len(scores),
                    "num_skipped": len(fields_detail) - len(scores),
                    "fields": fields_detail,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                segments.append(record)

    segments_path = os.path.join(args.output_dir, "evaluation_segments.json")
    dump_json(segments, segments_path)

    details = []
    for seg in segments:
        for field, item in seg["fields"].items():
            details.append({
                "sample_id": seg["sample_id"],
                "sample_idx": seg["sample_idx"],
                "match_idx": seg["match_idx"],
                "field": field,
                "prediction": item.get("prediction"),
                "ground_truth": item.get("ground_truth"),
                "score": item.get("score"),
                "cosine_similarity": item.get("cosine_similarity"),
                "semantic_distance": item.get("semantic_distance"),
                "score_method": item.get("score_method"),
                "scorer": item.get("scorer"),
                "backend": item.get("backend"),
                "skip_reason": item.get("skip_reason"),
                "segment_mean_score": seg["mean_score"],
                "start_time": seg["start_time"],
                "end_time": seg["end_time"],
                "speaker_id": seg["speaker_id"],
                "speaker_name": seg["speaker_name"],
            })

    dump_json({
        "report": results,
        "fields": fields,
        "segments": segments,
        "details": details,
    }, os.path.join(args.output_dir, "evaluation_web.json"))

    logger.info("Saved report/detail/segments/web files to %s", args.output_dir)
    save_match_outputs(samples, raw_lookup, score_lookup, fields, args.output_dir)


def log_no_scorable_diagnostics(raw_lookup: dict):
    reason_counts = Counter(raw.get("skip_reason") or "scorable" for raw in raw_lookup.values())
    logger.error("No scorable items. Skip reason counts: %s", dict(reason_counts))


def main():
    args = parse_args()
    fields = active_fields(args)
    logger.info("Dataset: %s", args.dataset)
    logger.info("Fields: %s", ",".join(fields))
    logger.info("Match fields: %s", ",".join(sorted(MATCH_FIELDS & set(fields))) or "none")
    logger.info("Qwen hidden fields: %s", ",".join(sorted(QWEN_HIDDEN_FIELDS & set(fields))) or "none")
    logger.info("Model output dir: %s", args.model_output_dir)
    logger.info("GT dir: %s", args.gt_dir)
    logger.info("Output dir: %s", args.output_dir)

    samples = load_data(args)
    if not samples:
        logger.error("No samples loaded.")
        raise SystemExit(1)

    items, raw_lookup = collect_items(samples, fields)
    if not items:
        log_no_scorable_diagnostics(raw_lookup)
        raise SystemExit(1)

    score_lookup = score_items(items, args)
    results = aggregate(samples, score_lookup, fields)
    results.update({
        "dataset": args.dataset,
        "fields": fields,
        "model_output_dir": args.model_output_dir,
        "gt_dir": args.gt_dir,
        "output_dir": args.output_dir,
        "qwen_hidden_model_path": args.qwen_hidden_model_path,
        "max_length": args.max_length,
    })
    print_report(results)
    save_outputs(args, samples, raw_lookup, score_lookup, results, fields)


if __name__ == "__main__":
    main()
