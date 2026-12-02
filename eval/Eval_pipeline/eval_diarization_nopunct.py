#!/usr/bin/env python3
"""
WER / cpWER / tcpWER evaluation with punctuation and case ignored.
Strips Chinese + English punctuation and lowercases before CER computation.
"""
import argparse, json, os, re, sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

# scipy may not be available; reimplement linear_sum_assignment for small matrices
try:
    from scipy.optimize import linear_sum_assignment
except ImportError:
    def linear_sum_assignment(cost):
        """Simple Hungarian for small square matrices (n <= 20)."""
        n = cost.shape[0]
        # brute-force for small n, or use a simple greedy fallback
        # Greedy: assign each row to best available column
        row_ind = list(range(n))
        col_ind = []
        used = set()
        for i in range(n):
            best_j, best_val = -1, float('inf')
            for j in range(n):
                if j not in used and cost[i][j] < best_val:
                    best_val = cost[i][j]
                    best_j = j
            col_ind.append(best_j)
            used.add(best_j)
        return np.array(row_ind), np.array(col_ind)


# ---------------------------------------------------------------------------
# Punctuation stripping
# ---------------------------------------------------------------------------
PUNCT_PATTERN = re.compile(
    r'[，。！？；：、""''（）【】《》…—～·・,\.!\?;:\"\'\(\)\[\]\{\}\<\>\-\–\—\~`@#$%^&\*\+=\|\\/_\s]+'
)

def strip_punctuation(text: str) -> str:
    """Remove all Chinese + English punctuation, whitespace, and lowercase."""
    return PUNCT_PATTERN.sub('', text).lower()


# ---------------------------------------------------------------------------
# Timestamp normalization (copied from eval_diarization.py)
# ---------------------------------------------------------------------------
def _normalize_timestamp(value):
    s = str(value).strip()
    if not s:
        return 0.0
    if "-->" in s:
        s = s.split("-->")[0].strip()
    if ":" in s:
        parts = s.replace(",", ".").split(":")
        if len(parts) == 2:
            return int(parts[0]) * 60 + float(parts[1])
        elif len(parts) >= 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    v = float(s.replace(",", "."))
    if v > 100 and v == int(v):
        return v / 1000.0
    return v


def _normalize_segment_timestamps(segments: list):
    if not segments:
        return
    for s in segments:
        for k in ("start_time", "end_time", "start", "end"):
            if k in s and s[k] != "" and s[k] is not None:
                try:
                    s[k] = _normalize_timestamp(s[k])
                except (ValueError, TypeError):
                    pass
        s.setdefault("start_time", 0.0)
        s.setdefault("end_time", 0.0)
        s.setdefault("start", 0.0)
        s.setdefault("end", 0.0)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------
class Segment:
    __slots__ = ('speaker', 'text', 'start', 'end')
    def __init__(self, speaker, text, start, end):
        self.speaker = speaker
        self.text = text
        self.start = start
        self.end = end


def parse_reference(path: str) -> List[Segment]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    segments = data.get("audio_segments", [])
    _normalize_segment_timestamps(segments)
    result = []
    for seg in segments:
        result.append(Segment(
            speaker=seg["speaker_id"],
            text=seg["text"],
            start=float(seg["start_time"]),
            end=float(seg["end_time"]),
        ))
    return result


def parse_hypothesis(path: str) -> List[Segment]:
    with open(path, encoding="utf-8") as f:
        raw = f.read().strip()
    if not raw:
        return []
    if raw.startswith("{"):
        lines = raw.split("\n")
        first_obj = json.loads(lines[0].strip())
        if "gemini_res" in first_obj:
            result = []
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                segs = obj["gemini_res"].get("audio_segments", [])
                _normalize_segment_timestamps(segs)
                for seg in segs:
                    result.append(Segment(
                        speaker=seg.get("speaker_id", seg.get("speaker", "")),
                        text=seg.get("text", ""),
                        start=float(seg["start_time"]),
                        end=float(seg["end_time"]),
                    ))
            if result:
                result.sort(key=lambda s: s.start)
                return result
        try:
            result = []
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                seg = json.loads(line)
                result.append(Segment(
                    speaker=seg["speaker"],
                    text=seg.get("text", ""),
                    start=float(seg.get("start", seg.get("start_time", 0))),
                    end=float(seg.get("end", seg.get("end_time", 0))),
                ))
            if result:
                return result
        except (KeyError, json.JSONDecodeError, TypeError):
            pass
    try:
        data = json.loads(raw)
        if "audio_segments" in data:
            segs = data["audio_segments"]
            _normalize_segment_timestamps(segs)
            result = []
            for seg in segs:
                result.append(Segment(
                    speaker=seg.get("speaker_id", seg.get("speaker", "")),
                    text=seg.get("text", ""),
                    start=float(seg.get("start_time", seg.get("start", 0))),
                    end=float(seg.get("end_time", seg.get("end", 0))),
                ))
            return result
    except json.JSONDecodeError:
        pass
    raise ValueError(f"Cannot parse hypothesis: {path}")


# ---------------------------------------------------------------------------
# CER (with punctuation stripping)
# ---------------------------------------------------------------------------
def compute_cer(ref_text: str, hyp_text: str):
    """Character-level edit distance, punctuation and case ignored."""
    ref = list(strip_punctuation(ref_text))
    hyp = list(strip_punctuation(hyp_text))
    n, m = len(ref), len(hyp)
    if n == 0 and m == 0:
        return 0, 0
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[n][m], n


# ---------------------------------------------------------------------------
# WER
# ---------------------------------------------------------------------------
def compute_wer(ref_segments, hyp_segments):
    ref_all = "".join(s.text for s in sorted(ref_segments, key=lambda x: x.start))
    hyp_all = "".join(s.text for s in sorted(hyp_segments, key=lambda x: x.start))
    errors, ref_len = compute_cer(ref_all, hyp_all)
    return errors / max(ref_len, 1)


# ---------------------------------------------------------------------------
# cpWER
# ---------------------------------------------------------------------------
def _speaker_concatenated_text(segments):
    by_spk = defaultdict(list)
    for seg in segments:
        by_spk[seg.speaker].append(seg)
    return {spk: "".join(s.text for s in sorted(segs, key=lambda x: x.start))
            for spk, segs in by_spk.items()}


def compute_cpwer(ref_segments, hyp_segments):
    ref_texts = _speaker_concatenated_text(ref_segments)
    hyp_texts = _speaker_concatenated_text(hyp_segments)
    ref_spks = sorted(ref_texts.keys())
    hyp_spks = sorted(hyp_texts.keys())
    n_ref, n_hyp = len(ref_spks), len(hyp_spks)
    size = max(n_ref, n_hyp)
    cost = np.zeros((size, size))
    for i in range(size):
        r_text = ref_texts.get(ref_spks[i], "") if i < n_ref else ""
        for j in range(size):
            h_text = hyp_texts.get(hyp_spks[j], "") if j < n_hyp else ""
            if r_text or h_text:
                errors, _ = compute_cer(r_text, h_text)
                cost[i][j] = errors
    row_ind, col_ind = linear_sum_assignment(cost)
    total_errors, total_ref = 0, 0
    for i, j in zip(row_ind, col_ind):
        r_text = ref_texts.get(ref_spks[i], "") if i < n_ref else ""
        h_text = hyp_texts.get(hyp_spks[j], "") if j < n_hyp else ""
        errors, ref_len = compute_cer(r_text, h_text)
        total_errors += errors
        total_ref += ref_len
    return total_errors / max(total_ref, 1)


# ---------------------------------------------------------------------------
# tcpWER (same logic as eval_diarization.py)
# ---------------------------------------------------------------------------
def _overlap(a_start, a_end, b_start, b_end, collar=0.0):
    return (a_start - collar) < (b_end + collar) and (b_start - collar) < (a_end + collar)


def _active_intervals(ref_segments, hyp_segments, collar):
    def _cover(segs, c):
        if not segs:
            return []
        intervals = [(max(0, s.start - c), s.end + c) for s in segs]
        intervals.sort()
        merged = [intervals[0]]
        for s, e in intervals[1:]:
            if s <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))
        return merged
    ref_cov = _cover(ref_segments, collar)
    hyp_cov = _cover(hyp_segments, collar)
    result = []
    ri = hi = 0
    while ri < len(ref_cov) and hi < len(hyp_cov):
        s = max(ref_cov[ri][0], hyp_cov[hi][0])
        e = min(ref_cov[ri][1], hyp_cov[hi][1])
        if s < e:
            if result and s <= result[-1][1]:
                result[-1] = (result[-1][0], max(result[-1][1], e))
            else:
                result.append((s, e))
        if ref_cov[ri][1] < hyp_cov[hi][1]:
            ri += 1
        else:
            hi += 1
    return result


def _collect_text_in_intervals(segments, spk_segs, intervals):
    result = {}
    for spk, segs in spk_segs.items():
        parts = []
        seg_idx = 0
        for t0, t1 in intervals:
            while seg_idx < len(segs) and segs[seg_idx].end <= t0:
                seg_idx += 1
            for s in segs[seg_idx:]:
                if s.start >= t1:
                    break
                overlap_s = max(s.start, t0)
                overlap_e = min(s.end, t1)
                if overlap_e > overlap_s:
                    dur = s.end - s.start
                    if dur > 0:
                        frac = min((overlap_e - overlap_s) / dur, 1.0)
                        n = max(1, int(len(s.text) * frac))
                        parts.append(s.text[:n])
        result[spk] = "".join(parts)
    return result


def compute_tcpwer(ref_segments, hyp_segments, collar=0.0):
    intervals = _active_intervals(ref_segments, hyp_segments, collar)
    if not intervals:
        ref_all = "".join(s.text for s in sorted(ref_segments, key=lambda x: x.start))
        return 1.0 if strip_punctuation(ref_all) else 0.0
    ref_by_spk = {}
    for spk in sorted(set(s.speaker for s in ref_segments)):
        ref_by_spk[spk] = sorted([s for s in ref_segments if s.speaker == spk], key=lambda x: x.start)
    hyp_by_spk = {}
    for spk in sorted(set(s.speaker for s in hyp_segments)):
        hyp_by_spk[spk] = sorted([s for s in hyp_segments if s.speaker == spk], key=lambda x: x.start)
    ref_texts = _collect_text_in_intervals(ref_segments, ref_by_spk, intervals)
    hyp_texts = _collect_text_in_intervals(hyp_segments, hyp_by_spk, intervals)
    ref_spks = sorted(ref_texts.keys())
    hyp_spks = sorted(hyp_texts.keys())
    n_ref, n_hyp = len(ref_spks), len(hyp_spks)
    size = max(n_ref, n_hyp)
    cost = np.zeros((size, size))
    for i in range(size):
        r_t = ref_texts.get(ref_spks[i], "") if i < n_ref else ""
        for j in range(size):
            h_t = hyp_texts.get(hyp_spks[j], "") if j < n_hyp else ""
            if r_t or h_t:
                e, _ = compute_cer(r_t, h_t)
                cost[i][j] = e
    row_ind, col_ind = linear_sum_assignment(cost)
    total_errors, total_ref = 0, 0
    for i, j in zip(row_ind, col_ind):
        r_t = ref_texts.get(ref_spks[i], "") if i < n_ref else ""
        h_t = hyp_texts.get(hyp_spks[j], "") if j < n_hyp else ""
        errors, ref_len = compute_cer(r_t, h_t)
        total_errors += errors
        total_ref += ref_len
    return total_errors / max(total_ref, 1)


# ---------------------------------------------------------------------------
# Batch evaluation
# ---------------------------------------------------------------------------
def evaluate_one(ref_path, hyp_path, collar):
    ref = parse_reference(ref_path)
    hyp = parse_hypothesis(hyp_path)
    if not ref or not hyp:
        return {"wer": 0.0, "cpwer": 0.0, "tcpwer": 0.0,
                "ref_segs": len(ref), "hyp_segs": len(hyp),
                "ref_spks": len(set(s.speaker for s in ref)),
                "hyp_spks": len(set(s.speaker for s in hyp))}
    return {
        "wer": compute_wer(ref, hyp),
        "cpwer": compute_cpwer(ref, hyp),
        "tcpwer": compute_tcpwer(ref, hyp, collar),
        "ref_segs": len(ref), "hyp_segs": len(hyp),
        "ref_spks": len(set(s.speaker for s in ref)),
        "hyp_spks": len(set(s.speaker for s in hyp)),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ref-dirs", nargs="+", required=True)
    p.add_argument("--hyp-root", required=True)
    p.add_argument("--hyp-name", default="segments.jsonl")
    p.add_argument("--collar", type=float, default=0.25)
    p.add_argument("--output", "-o", required=True)
    p.add_argument("--model-name", default="")
    args = p.parse_args()

    ref_dirs = [Path(d) for d in args.ref_dirs]
    hyp_root = Path(args.hyp_root)

    ref_files = []
    for ref_dir in ref_dirs:
        ref_files.extend(sorted(ref_dir.glob("*.json")))
    if not ref_files:
        print(f"No JSON files in {ref_dirs}", file=sys.stderr)
        sys.exit(1)

    results = []
    skipped = 0
    for ref_path in ref_files:
        with open(ref_path) as f:
            ref_data = json.load(f)
        utt = ref_data.get("utt", ref_path.stem)
        try:
            wav_stem = Path(ref_data["wav_path"]).stem
        except Exception:
            wav_stem = utt

        hyp_path = hyp_root / utt / args.hyp_name
        if not hyp_path.exists():
            hyp_path = hyp_root / wav_stem / args.hyp_name
        if not hyp_path.exists():
            print(f"  SKIP {ref_path.name}")
            skipped += 1
            continue

        r = evaluate_one(str(ref_path), str(hyp_path), args.collar)
        r["audio"] = ref_path.stem
        result_str = f"  {r['audio']:<25s} WER={r['wer']*100:6.2f}%  cpWER={r['cpwer']*100:6.2f}%  tcpWER={r['tcpwer']*100:6.2f}%"
        print(result_str)
        results.append(r)

    valid = [r for r in results if r["ref_segs"] > 0]
    n = len(valid)
    avg_wer = sum(r["wer"] for r in valid) / n if n else 0
    avg_cpwer = sum(r["cpwer"] for r in valid) / n if n else 0
    avg_tcpwer = sum(r["tcpwer"] for r in valid) / n if n else 0
    print(f"\nSUMMARY ({args.model_name or args.hyp_root}): n={n}")
    print(f"  WER (no punct):    {avg_wer*100:.2f}%")
    print(f"  cpWER (no punct):  {avg_cpwer*100:.2f}%")
    print(f"  tcpWER (no punct): {avg_tcpwer*100:.2f}%")

    details = []
    for r in results:
        details.append({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    out = {
        "config": {"ref_dirs": [str(d) for d in ref_dirs], "hyp_root": str(hyp_root),
                   "hyp_name": args.hyp_name, "collar": args.collar,
                   "note": "punctuation and case ignored"},
        "summary": {
            "total_audios": n + skipped, "evaluated": n, "skipped": skipped,
            "collar": args.collar,
            "wer_avg": round(avg_wer, 6),
            "cpwer_avg": round(avg_cpwer, 6),
            "tcpwer_avg": round(avg_tcpwer, 6),
        },
        "details": details,
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
