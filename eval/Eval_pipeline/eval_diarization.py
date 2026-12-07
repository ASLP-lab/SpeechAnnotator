#!/usr/bin/env python3
"""
说话人日志评估 — WER / cpWER / tcpWER

cpWER: concatenated minimum-permutation WER
  将所有 segment 按说话人拼接成 N 段文本，用匈牙利算法找到最优 ref→hyp
  说话人映射，使总 CER 最小。

tcpWER: time-constrained cpWER
  在 cpWER 基础上增加时间约束 —— 仅考虑时间重叠的 segment 对。

用法:
  data_python eval/Eval_pipeline/eval_diarization.py \
    --ref eval/Bench/ZH/part001_0de2500c.json \
    --hyp test/new_pipeline/830218885/segments_moss.jsonl

  # 批量评估 (ref 目录 + hyp 根目录，通过 json wav_path 自动匹配)
  data_python eval/Eval_pipeline/eval_diarization.py \
    --ref-dir eval/Bench/ZH \
    --hyp-root test/new_pipeline \
    --hyp-name segments_moss.jsonl

输入格式:
  Reference:  audio_segments JSON (含 speaker_id, text, start_time, end_time)
  Hypothesis: JSONL (含 speaker, text, start, end) 或 audio_segments JSON
"""
import argparse, json, os, re, sys, unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment


# ============================================================================
# Data structures
# ============================================================================

@dataclass
class Segment:
    speaker: str
    text: str
    start: float
    end: float


@dataclass
class EvalResult:
    name: str = ""
    num_ref_segments: int = 0
    num_hyp_segments: int = 0
    num_ref_speakers: int = 0
    num_hyp_speakers: int = 0
    wer: float = 0.0
    cpwer: float = 0.0
    tcpwer: float = 0.0
    errors: dict = field(default_factory=dict)


# ============================================================================
# Parsers
# ============================================================================

def _normalize_timestamp(value) -> float:
    """Normalize timestamp to seconds.  Handles formats:

    - Seconds (float):        "5.869" → 5.869,  157 → 0.157
    - Milliseconds (int>100):  157 → 0.157,  10240 → 10.24
    - MM:SS.mmm:              "00:00.320" → 0.32
    - HH:MM:SS,mmm:           "01:38.320" → 98.32
    - SRT range:              "00:00:00,480 --> 00:00:05,120" → 0.48 (extract start)
    """
    s = str(value).strip()
    if not s:
        return 0.0

    # SRT range: "start --> end"  — extract start only
    if "-->" in s:
        s = s.split("-->")[0].strip()

    # Replace comma decimal with dot (SRT format: 00,480 → 00.480)
    if ":" in s:
        # HH:MM:SS.mmm  or  HH:MM:SS,mmm  or  MM:SS.mmm
        parts = s.replace(",", ".").split(":")
        if len(parts) == 2:
            return int(parts[0]) * 60 + float(parts[1])
        elif len(parts) >= 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])

    v = float(s.replace(",", "."))
    # Detect ms: integer values > 100 are likely milliseconds
    if v > 100 and v == int(v):
        return v / 1000.0
    return v


def _normalize_segment_timestamps(segments: list[dict],
                                   start_key: str = "start_time",
                                   end_key: str = "end_time") -> None:
    """Normalize timestamps in-place.  Uses per-segment auto-detection.

    Each value is individually normalized via _normalize_timestamp().
    """
    if not segments:
        return
    for s in segments:
        for k in (start_key, end_key, "start", "end"):
            if k in s and s[k] != "" and s[k] is not None:
                try:
                    s[k] = _normalize_timestamp(s[k])
                except (ValueError, TypeError):
                    pass
        # Ensure keys exist after normalization (fill defaults)
        s.setdefault(start_key, 0.0)
        s.setdefault(end_key, 0.0)
        s.setdefault("start", 0.0)
        s.setdefault("end", 0.0)


def parse_reference(path: str) -> List[Segment]:
    """Parse GT reference from audio_segments JSON."""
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
    """Parse hypothesis from JSONL or audio_segments JSON.  Auto-detect format.

    Supported formats:
      1. JSONL (one JSON object per line):
         {"key": "...", "speaker": "...", "text": "...", "start": 0.28, "end": 2.32}
      2. audio_segments JSON:
         {"audio_segments": [{"speaker_id": "...", "text": "...", "start_time": ..., "end_time": ...}]}
      3. Gemini/Qwen/Seed wrapper JSONL:
         {"utt": "...", "gemini_res": {"audio_segments": [...]}}
    """
    with open(path, encoding="utf-8") as f:
        raw = f.read().strip()

    if not raw:
        return []

    # --- Try JSONL first (one JSON object per line) ---
    if raw.startswith("{"):
        lines = raw.split("\n")
        first_obj = json.loads(lines[0].strip())

        # Format 3: Gemini/Qwen/Seed wrapper → flat JSONL, each line has gemini_res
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
                # Sort by time for proper concatenation
                result.sort(key=lambda s: s.start)
                return result

        # Format 1: Plain JSONL — each line is a segment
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

    # --- Format 2: Full JSON doc with audio_segments ---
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


# ============================================================================
# Reference tokenizer — CJK chars as individual tokens, non-CJK grouped,
# punctuation and spaces stripped.  Matches the standard compute-wer.py.
# ============================================================================

_PUNCTS = set('!,?、。！，；？：「」︰『』《》')
_SPACELIST = set([' ', '\t', '\r', '\n'])


def _characterize(string: str) -> List[str]:
    """Tokenize string into word-level tokens for WER computation.

    - CJK characters (Unicode 'Lo') → one token each
    - Non-CJK sequences (Latin, digits, symbols) → grouped as one token
    - Punctuation → removed
    - Spaces / control chars → removed
    - <tag> style → handled (entire tag becomes one token)
    """
    res = []
    i = 0
    while i < len(string):
        char = string[i]
        if char in _PUNCTS:
            i += 1
            continue
        cat1 = unicodedata.category(char)
        if cat1 == 'Zs' or cat1 == 'Cn' or char in _SPACELIST:
            i += 1
            continue
        if cat1 == 'Lo':  # CJK character
            res.append(char)
            i += 1
        else:
            # Group non-CJK sequence
            sep = ' '
            if char == '<':
                sep = '>'
            j = i + 1
            while j < len(string):
                c = string[j]
                if ord(c) >= 128 or (c in _SPACELIST) or (c == sep):
                    break
                j += 1
            if j < len(string) and string[j] == '>':
                j += 1
            res.append(string[i:j])
            i = j
    return res


# ============================================================================
# Word Error Rate (WER) — word-level, punctuation ignored
# ============================================================================

def compute_wer_tokens(ref: List[str], hyp: List[str]) -> Tuple[int, int]:
    """Return (errors, ref_length) for word-level edit distance."""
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


def _tokenize(text: str) -> List[str]:
    """Tokenize text for WER computation using reference tokenizer."""
    return _characterize(text)


# ============================================================================
# cpWER
# ============================================================================

def _speaker_concatenated_text(segments: List[Segment]) -> Dict[str, str]:
    """Group segments by speaker, concatenate text in time order."""
    by_spk: Dict[str, List[Segment]] = defaultdict(list)
    for seg in segments:
        by_spk[seg.speaker].append(seg)
    return {
        spk: "".join(s.text for s in sorted(segs, key=lambda x: x.start))
        for spk, segs in by_spk.items()
    }


def _build_cost_matrix(ref_texts: Dict[str, str], hyp_texts: Dict[str, str],
                       ref_spks: List[str], hyp_spks: List[str]) -> np.ndarray:
    """Build cost matrix for Hungarian algorithm.  Cost = WER errors (word-level)."""
    n_ref = len(ref_spks)
    n_hyp = len(hyp_spks)
    size = max(n_ref, n_hyp)
    cost = np.zeros((size, size))

    for i in range(size):
        r_text = ref_texts.get(ref_spks[i], "") if i < n_ref else ""
        r_tokens = _tokenize(r_text)
        for j in range(size):
            h_text = hyp_texts.get(hyp_spks[j], "") if j < n_hyp else ""
            if r_text or h_text:
                h_tokens = _tokenize(h_text)
                errors, _ = compute_wer_tokens(r_tokens, h_tokens)
                cost[i][j] = errors
    return cost


def compute_cpwer(ref_segments: List[Segment], hyp_segments: List[Segment]) -> float:
    """Concatenated minimum-permutation WER (word-level, punctuation ignored)."""
    ref_texts = _speaker_concatenated_text(ref_segments)
    hyp_texts = _speaker_concatenated_text(hyp_segments)
    ref_spks = sorted(ref_texts.keys())
    hyp_spks = sorted(hyp_texts.keys())

    n_ref = len(ref_spks)
    n_hyp = len(hyp_spks)
    size = max(n_ref, n_hyp)

    cost = _build_cost_matrix(ref_texts, hyp_texts, ref_spks, hyp_spks)

    # Hungarian algorithm: find optimal speaker mapping
    row_ind, col_ind = linear_sum_assignment(cost)

    total_errors = 0
    total_ref = 0
    for i, j in zip(row_ind, col_ind):
        r_text = ref_texts.get(ref_spks[i], "") if i < n_ref else ""
        h_text = hyp_texts.get(hyp_spks[j], "") if j < n_hyp else ""
        r_tokens = _tokenize(r_text)
        h_tokens = _tokenize(h_text)
        errors, ref_len = compute_wer_tokens(r_tokens, h_tokens)
        total_errors += errors
        total_ref += ref_len

    return total_errors / max(total_ref, 1)


# ============================================================================
# tcpWER
# ============================================================================

def _overlap(a_start: float, a_end: float, b_start: float, b_end: float,
             collar: float = 0.0) -> bool:
    """Check if two time intervals overlap (with optional collar)."""
    return (a_start - collar) < (b_end + collar) and (b_start - collar) < (a_end + collar)


def _has_speech(segments: List[Segment], t_start: float, t_end: float) -> bool:
    """Check if any segment overlaps [t_start, t_end]."""
    return any(_overlap(s.start, s.end, t_start, t_end) for s in segments)


def _get_speaker_text_in_window(segments: List[Segment], speaker: str,
                                 t_start: float, t_end: float) -> str:
    """Get concatenated text for a speaker within [t_start, t_end], proportional to overlap."""
    texts = []
    for seg in segments:
        if seg.speaker != speaker:
            continue
        s = max(seg.start, t_start)
        e = min(seg.end, t_end)
        if e > s:
            total = seg.end - seg.start
            if total > 0:
                frac = min((e - s) / total, 1.0)
                n = max(1, int(len(seg.text) * frac))
                texts.append(seg.text[:n])
    return "".join(texts)


def _active_intervals(ref_segments: List[Segment], hyp_segments: List[Segment],
                      collar: float) -> List[Tuple[float, float]]:
    """Return merged time intervals where BOTH ref and hyp have speech."""
    # Build coverage intervals for each side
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

    # Intersection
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


def _collect_text_in_intervals(segments: List[Segment], spk_segs: Dict[str, List[Segment]],
                                intervals: List[Tuple[float, float]]) -> Dict[str, str]:
    """For each speaker, collect text proportionally from segments that overlap active intervals."""
    result: Dict[str, str] = {}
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


def compute_tcpwer(ref_segments: List[Segment], hyp_segments: List[Segment],
                   collar: float = 0.0) -> float:
    """Time-constrained cpWER — only text in regions where BOTH ref and hyp have speech."""
    intervals = _active_intervals(ref_segments, hyp_segments, collar)
    if not intervals:
        ref_all = "".join(s.text for s in sorted(ref_segments, key=lambda x: x.start))
        return 1.0 if _tokenize(ref_all) else 0.0

    # Group by speaker (sorted by time for fast interval scanning)
    ref_by_spk: Dict[str, List[Segment]] = {}
    for spk in sorted(set(s.speaker for s in ref_segments)):
        ref_by_spk[spk] = sorted(
            [s for s in ref_segments if s.speaker == spk], key=lambda x: x.start)
    hyp_by_spk: Dict[str, List[Segment]] = {}
    for spk in sorted(set(s.speaker for s in hyp_segments)):
        hyp_by_spk[spk] = sorted(
            [s for s in hyp_segments if s.speaker == spk], key=lambda x: x.start)

    ref_texts = _collect_text_in_intervals(ref_segments, ref_by_spk, intervals)
    hyp_texts = _collect_text_in_intervals(hyp_segments, hyp_by_spk, intervals)

    # cpWER on filtered texts (word-level)
    ref_spks = sorted(ref_texts.keys())
    hyp_spks = sorted(hyp_texts.keys())
    n_ref, n_hyp = len(ref_spks), len(hyp_spks)
    size = max(n_ref, n_hyp)

    cost = np.zeros((size, size))
    for i in range(size):
        r_t = ref_texts.get(ref_spks[i], "") if i < n_ref else ""
        r_tokens = _tokenize(r_t)
        for j in range(size):
            h_t = hyp_texts.get(hyp_spks[j], "") if j < n_hyp else ""
            if r_t or h_t:
                h_tokens = _tokenize(h_t)
                e, _ = compute_wer_tokens(r_tokens, h_tokens)
                cost[i][j] = e

    row_ind, col_ind = linear_sum_assignment(cost)
    total_errors = 0
    total_ref = 0
    for i, j in zip(row_ind, col_ind):
        r_t = ref_texts.get(ref_spks[i], "") if i < n_ref else ""
        h_t = hyp_texts.get(hyp_spks[j], "") if j < n_hyp else ""
        r_tokens = _tokenize(r_t)
        h_tokens = _tokenize(h_t)
        errors, ref_len = compute_wer_tokens(r_tokens, h_tokens)
        total_errors += errors
        total_ref += ref_len

    return total_errors / max(total_ref, 1)


# ============================================================================
# WER (speaker-agnostic, overall)
# ============================================================================

def compute_wer(ref_segments: List[Segment], hyp_segments: List[Segment]) -> float:
    """Speaker-agnostic WER — concatenate all text in time order, tokenize, compute WER."""
    ref_all = "".join(s.text for s in sorted(ref_segments, key=lambda x: x.start))
    hyp_all = "".join(s.text for s in sorted(hyp_segments, key=lambda x: x.start))
    ref_tokens = _tokenize(ref_all)
    hyp_tokens = _tokenize(hyp_all)
    errors, ref_len = compute_wer_tokens(ref_tokens, hyp_tokens)
    return errors / max(ref_len, 1)


# ============================================================================
# Single-pair evaluation
# ============================================================================

def evaluate(ref_path: str, hyp_path: str, collar: float = 0.0) -> EvalResult:
    """Evaluate one (ref, hyp) pair."""
    ref = parse_reference(ref_path)
    hyp = parse_hypothesis(hyp_path)

    result = EvalResult(
        name=Path(ref_path).stem,
        num_ref_segments=len(ref),
        num_hyp_segments=len(hyp),
        num_ref_speakers=len(set(s.speaker for s in ref)),
        num_hyp_speakers=len(set(s.speaker for s in hyp)),
    )

    if not ref or not hyp:
        print(f"  WARNING: empty segments (ref={len(ref)}, hyp={len(hyp)})", file=sys.stderr)
        return result

    result.wer = compute_wer(ref, hyp)
    result.cpwer = compute_cpwer(ref, hyp)
    result.tcpwer = compute_tcpwer(ref, hyp, collar)
    return result


# ============================================================================
# Main
# ============================================================================

def main() -> None:
    p = argparse.ArgumentParser(description="说话人日志评估 — WER / cpWER / tcpWER")
    # Single-pair mode
    p.add_argument("--ref", help="Reference JSON (audio_segments format)")
    p.add_argument("--hyp", help="Hypothesis JSONL or audio_segments JSON")
    # Batch mode
    p.add_argument("--ref-dir", nargs="+", default=[],
                   help="Directory(s) of reference JSON files (can specify multiple)")
    p.add_argument("--hyp-root", help="Root directory of pipeline output (<hyp_root>/<utt_id>/<hyp_name>)")
    p.add_argument("--hyp-name", default="segments_moss.jsonl", help="Hypothesis filename (default: segments_moss.jsonl)")
    # Options
    p.add_argument("--collar", type=float, default=0.25,
                   help="Collar (seconds) for tcpWER time overlap (default: 0.25)")
    p.add_argument("--output", "-o", help="Save detailed results as JSON")
    args = p.parse_args()

    if args.ref and args.hyp:
        # --- Single-pair mode ---
        result = evaluate(args.ref, args.hyp, args.collar)
        _print_result(result)
        results = [result]

    elif args.ref_dir and args.hyp_root:
        # --- Batch mode ---
        # Two sub-modes:
        #   a) Directory-per-utt: hyp_root/<utt_id>/<hyp_name>  (Agentic/MOSS)
        #   b) Flat JSONL:        hyp_root/<hyp_name> is a single file (Gemini/Qwen/Seed)
        ref_dirs = [Path(d) for d in args.ref_dir]
        hyp_root = Path(args.hyp_root)
        hyp_name = args.hyp_name

        # Collect all ref files from all dirs
        ref_files = []
        for ref_dir in ref_dirs:
            ref_files.extend(sorted(ref_dir.glob("*.json")))
        if not ref_files:
            print(f"No JSON files in {ref_dirs}", file=sys.stderr)
            sys.exit(1)

        # Detect mode: if hyp_root/hyp_name is a file → flat mode
        flat_hyp_path = hyp_root / hyp_name
        flat_mode = flat_hyp_path.is_file()

        if flat_mode:
            # Pre-load all hypotheses by utt
            print(f"Flat mode: loading {flat_hyp_path}")
            hyp_by_utt: Dict[str, List[Segment]] = {}
            with open(flat_hyp_path) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    utt = obj.get("utt", "")
                    if "gemini_res" in obj:
                        segs = obj["gemini_res"].get("audio_segments", [])
                        _normalize_segment_timestamps(segs)
                        segments = []
                        for seg in segs:
                            segments.append(Segment(
                                speaker=seg.get("speaker_id", seg.get("speaker", "")),
                                text=seg.get("text", ""),
                                start=float(seg["start_time"]),
                                end=float(seg["end_time"]),
                            ))
                        segments.sort(key=lambda s: s.start)
                        hyp_by_utt[utt] = segments
                    # Else try parsing each line as direct segments
        else:
            hyp_by_utt = {}

        results: List[EvalResult] = []
        skipped = 0

        for ref_path in ref_files:
            with open(ref_path) as f:
                ref_data = json.load(f)
            utt = ref_data.get("utt", ref_path.stem)
            # Use wav_path stem for matching (more specific than utt)
            wav_stem = Path(ref_data.get("wav_path", "")).stem if "wav_path" in ref_data else utt

            if flat_mode:
                # Match by wav_stem first, then fall back to utt
                matched_utt = wav_stem if wav_stem in hyp_by_utt else utt
                if matched_utt not in hyp_by_utt:
                    print(f"  SKIP {ref_path.name}: wav_stem='{wav_stem}' / utt='{utt}' not found")
                    skipped += 1
                    continue
                hyp_segments = hyp_by_utt[matched_utt]
                # Evaluate directly
                ref = parse_reference(str(ref_path))
                result = EvalResult(
                    name=ref_path.stem,
                    num_ref_segments=len(ref),
                    num_hyp_segments=len(hyp_segments),
                    num_ref_speakers=len(set(s.speaker for s in ref)),
                    num_hyp_speakers=len(set(s.speaker for s in hyp_segments)),
                )
                if ref and hyp_segments:
                    result.wer = compute_wer(ref, hyp_segments)
                    result.cpwer = compute_cpwer(ref, hyp_segments)
                    result.tcpwer = compute_tcpwer(ref, hyp_segments, args.collar)
                _print_result(result)
                results.append(result)
            else:
                # Directory-per-utt mode
                hyp_path = hyp_root / utt / hyp_name
                if not hyp_path.exists():
                    # Try wav stem as utt_id
                    try:
                        wav_stem = Path(ref_data["wav_path"]).stem
                        hyp_path = hyp_root / wav_stem / hyp_name
                    except Exception:
                        pass
                if not hyp_path.exists():
                    print(f"  SKIP {ref_path.name}: hypothesis not found at {hyp_path}")
                    skipped += 1
                    continue
                result = evaluate(str(ref_path), str(hyp_path), args.collar)
                result.name = ref_path.stem
                _print_result(result)
                results.append(result)

        print(f"\nEvaluated {len(results)} pairs, {skipped} skipped")

    else:
        p.print_help()
        sys.exit(1)

    # --- Summary ---
    if len(results) >= 1:
        _print_summary(results)
        out_path = args.output
        if not out_path:
            # Auto-generate filename from hyp-name
            import time
            tag = Path(args.hyp_name).stem if args.hyp_name else "eval"
            out_path = f"eval_{tag}_{time.strftime('%Y%m%d_%H%M%S')}.json"
        _save_results(results, skipped if 'skipped' in dir() else 0, out_path,
                      ref_dirs=ref_dirs if 'ref_dirs' in dir() else [args.ref_dir],
                      hyp_root=args.hyp_root, collar=args.collar)


def _print_result(r: EvalResult) -> None:
    print(f"\n{'='*60}")
    print(f"  {r.name}")
    print(f"  Ref: {r.num_ref_segments} segs, {r.num_ref_speakers} speakers")
    print(f"  Hyp: {r.num_hyp_segments} segs, {r.num_hyp_speakers} speakers")
    print(f"  {'─'*40}")
    print(f"  WER:    {r.wer*100:6.2f}%")
    print(f"  cpWER:  {r.cpwer*100:6.2f}%")
    print(f"  tcpWER: {r.tcpwer*100:6.2f}%")


def _print_summary(results: List[EvalResult]) -> None:
    valid = [r for r in results if r.num_ref_segments > 0]
    if not valid:
        return
    n = len(valid)
    avg_wer = sum(r.wer for r in valid) / n
    avg_cpwer = sum(r.cpwer for r in valid) / n
    avg_tcpwer = sum(r.tcpwer for r in valid) / n
    print(f"\n{'='*60}")
    print(f"  SUMMARY ({n} audios)")
    print(f"  {'─'*40}")
    print(f"  WER:    {avg_wer*100:6.2f}%")
    print(f"  cpWER:  {avg_cpwer*100:6.2f}%")
    print(f"  tcpWER: {avg_tcpwer*100:6.2f}%")


def _save_results(results: List[EvalResult], skipped_count: int, path: str,
                  ref_dirs: list = None, hyp_root: str = None, collar: float = 0.25) -> None:
    """Save per-audio details + summary to JSON."""
    details = []
    for r in results:
        details.append({
            "audio": r.name,
            "ref_segments": r.num_ref_segments,
            "hyp_segments": r.num_hyp_segments,
            "ref_speakers": r.num_ref_speakers,
            "hyp_speakers": r.num_hyp_speakers,
            "wer": round(r.wer, 6),
            "cpwer": round(r.cpwer, 6),
            "tcpWER": round(r.tcpwer, 6),
        })

    # Compute summary
    valid = [r for r in results if r.num_ref_segments > 0]
    n = len(valid)
    summary = {
        "total_audios": n + skipped_count,
        "evaluated": n,
        "skipped": skipped_count,
        "collar": collar,
    }
    if n > 0:
        summary["wer_avg"] = round(sum(r.wer for r in valid) / n, 6)
        summary["cpwer_avg"] = round(sum(r.cpwer for r in valid) / n, 6)
        summary["tcpwer_avg"] = round(sum(r.tcpwer for r in valid) / n, 6)

    out = {
        "config": {
            "ref_dirs": [str(d) for d in ref_dirs] if ref_dirs else [],
            "hyp_root": str(hyp_root) if hyp_root else "",
            "collar": collar,
        },
        "summary": summary,
        "details": details,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\nResults saved to {path}")


if __name__ == "__main__":
    main()
