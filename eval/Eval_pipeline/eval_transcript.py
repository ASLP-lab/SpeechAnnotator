"""SA-Eval attributes: frozen Qwen3.6 representations and closed-set matching.
All reference segments are scored, missing predictions receive zero, and the
reported overall score is the unweighted mean of field means.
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

    parser.add_argument("--qwen-hidden-model-path", required=True)
    parser.add_argument("--qwen-device", required=True)
    parser.add_argument("--qwen-device-map", required=True)
    parser.add_argument("--torch-dtype", required=True, choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument("--qwen-batch-size", type=int, required=True)
    parser.add_argument("--max-length", type=int, required=True)

    args = parser.parse_args()
    args.qwen_batch_size = max(1, args.qwen_batch_size)
    args.max_length = max(8, args.max_length)
    return args


def load_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def dump_json(data, path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def path_stem(path: str) -> str:
    return os.path.splitext(os.path.basename(os.path.normpath(str(path))))[0]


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


def interval_overlap_ms(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    return max(0, min(a_end, b_end) - max(a_start, b_start))


def active_fields(args: argparse.Namespace) -> List[str]:
    if args.field:
        if args.field not in FIELDS:
            raise ValueError(f"Unknown field: {args.field}")
        return [args.field]
    return list(FIELDS)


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

    dataset_mean = round(float(np.mean([field_scores[field]["mean"] for field in fields])), 6) if segment_values else None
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
        "score_definition": "SA-Eval: 15 field means averaged equally; missing or failed predictions score zero. Age/gender exact match; other fields frozen hidden-state clipped cosine.",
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


def reference_entries(path):
    from pathlib import Path
    path = Path(path)
    if path.is_dir():
        manifest = path / "test.json"
        if manifest.is_file():
            data = load_json(str(manifest))
            if isinstance(data, list) and data and isinstance(data[0], dict) and "new_json_path" in data[0]:
                return reference_entries(manifest)
        return [(sample_id_from_json_path(str(item)), item) for item in sorted(path.glob("*.json"))]
    data = load_json(str(path))
    if isinstance(data, list) and data and isinstance(data[0], dict) and "new_json_path" in data[0]:
        entries = []
        for item in data:
            target = Path(item["new_json_path"])
            if not target.is_absolute():
                target = path.parent / target
            entries.append((path_stem(item["new_audio_path"]), target))
        return entries
    predictions = discover_prediction_entries(_EVALUATION_OUTPUT)
    sample = predictions[0][0] if len(predictions) == 1 else sample_id_from_json_path(str(path))
    return [(sample, path)]


def load_data(args):
    global _EVALUATION_OUTPUT
    _EVALUATION_OUTPUT = args.model_output_dir
    entries = reference_entries(args.gt_dir)
    if args.limit_samples:
        entries = entries[:args.limit_samples]
    predictions = dict(discover_prediction_entries(args.model_output_dir))
    samples, seen = [], set()
    for sample_id, gt_path in entries:
        if sample_id in seen:
            raise ValueError(f"Duplicate reference recording ID: {sample_id}")
        seen.add(sample_id)
        data = load_json(str(gt_path))
        gt = data.get("audio_segments", data.get("segments", [])) if isinstance(data, dict) else data
        if not isinstance(gt, list) or not gt or not all(isinstance(s, dict) for s in gt):
            raise ValueError(f"Invalid/empty reference segments: {gt_path}")
        prediction = []
        path = predictions.get(sample_id)
        if path:
            try:
                data = load_json(path)
                if isinstance(data, list):
                    prediction = [item for item in data if isinstance(item, dict)]
            except (OSError, ValueError):
                logger.warning("Unparsable prediction, scored as zero: %s", path)
        pairs = match_segments(prediction, gt, args)
        mapped = {g: p for p, g in pairs}
        complete = []
        for g in range(len(gt)):
            if g in mapped:
                complete.append((mapped[g], g))
            else:
                prediction.append({})
                complete.append((len(prediction)-1, g))
        samples.append((sample_id, prediction, gt, complete))
    return samples


def match_segments(pred_segs, gt_segs, args):
    # Fixed reference timeline: one prediction may match only one reference.
    unused = set(range(len(pred_segs)))
    pairs = []
    for g, gt in enumerate(gt_segs):
        start = time_to_ms(gt.get("start_time", 0))
        end = time_to_ms(gt.get("end_time", 0))
        candidates = []
        for p in unused:
            prediction = pred_segs[p]
            try:
                distance = abs(int(prediction["start_time"])-start)+abs(int(prediction["end_time"])-end)
            except (KeyError, TypeError, ValueError):
                continue
            if distance <= args.time_tolerance_ms*2:
                candidates.append((distance, p))
        if candidates:
            _, p = min(candidates)
            unused.remove(p)
            pairs.append((p, g))
    return pairs


def time_to_ms(value):
    # Exported numeric timestamps are ms; reference decimal strings are seconds.
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return round(value*1000)
    text = str(value).strip().replace(",", ".")
    if ":" in text:
        seconds = 0.0
        for part in text.split(":"):
            seconds = seconds*60 + float(part)
        return round(seconds*1000)
    return round(float(text)*1000)


def canonicalize(field, value):
    import unicodedata
    if value is None:
        return "无" if field in {"paralinguistic", "background_sound"} else ""
    text = unicodedata.normalize("NFKC", str(value)).strip().casefold()
    compact = re.sub(r"\s+", "", text)
    if compact in {"none", "null", "无", "没有", "noevent", "nosound"}:
        return "无"
    aliases = {
        "gender": {"男": "男声", "男性": "男声", "male": "男声", "m": "男声",
                   "女": "女声", "女性": "女声", "female": "女声", "f": "女声"},
        "age": {"child": "儿童", "children": "儿童", "teenager": "少年", "teen": "少年",
                "youngadult": "青年", "middleaged": "中年", "elderly": "老年", "senior": "老年"},
    }
    return aliases.get(field, {}).get(compact, text)


def collect_items(samples, fields):
    items, raw_lookup = [], {}
    for sample_idx, (sample_id, predictions, reference, pairs) in enumerate(samples):
        for match_idx, (p, g) in enumerate(pairs):
            pred, gt = predictions[p], reference[g]
            for field in fields:
                if field not in gt:
                    raise ValueError(f"Missing reference attribute: {sample_id} segment {g} field {field}")
                predicted = canonicalize(field, pred.get(field)) if field in pred else ""
                target = canonicalize(field, gt[field])
                if not target or target == "未标注":
                    raise ValueError(f"Unannotated reference attribute: {sample_id} segment {g} field {field}")
                key = (sample_idx, match_idx, field)
                raw_lookup[key] = {"prediction": predicted, "ground_truth": target,
                    "skip_reason": None}
                if not predicted or predicted == "未标注":
                    raw_lookup[key].update(score=0.0, score_method="missing_prediction",
                                           backend="rule", scorer="zero")
                else:
                    items.append({"sample_idx": sample_idx, "match_idx": match_idx,
                        "field": field, "prediction": predicted, "ground_truth": target})
    return items, raw_lookup


def main():
    args = parse_args()
    fields = active_fields(args)
    if args.limit_items:
        raise ValueError("Use --limit-samples for a reference subset; --limit-items would change the SA-Eval denominator.")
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
    score_lookup = score_items(items, args) if items else {}
    for key, raw in raw_lookup.items():
        if raw.get("score_method") == "missing_prediction":
            score_lookup[key] = dict(raw)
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
