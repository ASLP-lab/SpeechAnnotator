#!/usr/bin/env python3
"""
Convert flat-format benchmark outputs to Agentic-compatible directory structure.

Supported input formats
------------------------
1. Agentic (pipeline output) — already valid, passed through as-is:
      <root>/
        <utt>/
          final_postprocessed.json   ← list of segment dicts

2. Gemini-style JSONL:
      <root>/out.jsonl   (or out2.jsonl / out3.jsonl)
      Each line: {"utt": "...", "gemini_res": {"audio_segments": [...]}}

3. Omni-style JSONL:
      <root>/result.jsonl
      Each line: {"path": "...", "gemini_result": {"audio_segments": [...]}}

4. Seed-style individual JSON:
      <root>/<utt>.wav.json
      Each file: {"utt": "...", "gemini_res": {"audio_segments": [...]}}

Output (always)
---------------
<output_dir>/
  <utt>/
    final_postprocessed.json   ← list of segment dicts (unwrapped from wrapper)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Optional


def detect_format(root: Path) -> str:
    """Return the detected format name."""
    # 1) Agentic: subdirectories with final_postprocessed.json / final.json
    for child in sorted(root.iterdir())[:3]:
        if child.is_dir() and (
            (child / "final_postprocessed.json").exists() or (child / "final.json").exists()
        ):
            return "agentic"

    # 2) Seed-style: *.wav.json files
    wav_jsons = sorted(root.glob("*.wav.json"))
    if wav_jsons:
        return "seed_json"

    # 3) Omni-style: result.jsonl
    if (root / "result.jsonl").exists():
        return "omni_jsonl"

    # 4) Gemini-style: out.jsonl
    if (root / "out.jsonl").exists():
        return "gemini_jsonl"

    return "unknown"


def convert_gemini_jsonl(jsonl_path: Path, output_dir: Path) -> int:
    """Convert Gemini-style JSONL to Agentic subdirs. Returns sample count."""
    output_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            utt = rec.get("utt", "")
            if not utt:
                continue
            gemini_res = rec.get("gemini_res", {})
            segments = _extract_segments(gemini_res, utt)
            _write_job(output_dir, utt, segments)
            count += 1
    return count


def convert_omni_jsonl(jsonl_path: Path, output_dir: Path) -> int:
    """Convert Omni-style JSONL to Agentic subdirs. Returns sample count."""
    output_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            audio_path = rec.get("path", rec.get("audio_path", ""))
            utt = Path(audio_path).stem if audio_path else ""
            if not utt:
                continue
            gemini_result = rec.get("gemini_result", {})
            segments = _extract_segments(gemini_result, utt)
            _write_job(output_dir, utt, segments)
            count += 1
    return count


def convert_seed_json(root: Path, output_dir: Path) -> int:
    """Convert Seed-style *.wav.json files to Agentic subdirs. Returns sample count."""
    output_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for json_file in sorted(root.glob("*.wav.json")):
        try:
            rec = json.loads(json_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            print(f"[convert] skip invalid JSON: {json_file}", file=sys.stderr)
            continue
        utt = rec.get("utt", json_file.stem.replace(".wav", ""))
        if not utt:
            continue
        gemini_res = rec.get("gemini_res", {})
        segments = _extract_segments(gemini_res, utt)
        _write_job(output_dir, utt, segments)
        count += 1
    return count


def convert_agentic(root: Path, output_dir: Path) -> int:
    """Pass-through: symlink or copy Agentic job dirs. Returns sample count."""
    output_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        pred = child / "final_postprocessed.json"
        if not pred.exists():
            pred = child / "final.json"
        if not pred.exists():
            continue
        utt = child.name
        job_dir = output_dir / utt
        job_dir.mkdir(parents=True, exist_ok=True)
        target = job_dir / "final_postprocessed.json"
        if not target.exists():
            # symlink the original prediction file
            try:
                os.symlink(str(pred.resolve()), str(target))
            except OSError:
                import shutil
                shutil.copy2(str(pred), str(target))
        count += 1
    return count


def _extract_segments(wrapper: dict, utt: str) -> list:
    """Unwrap audio_segments from a model response wrapper."""
    if "audio_segments" in wrapper:
        return wrapper["audio_segments"]
    if isinstance(wrapper, list):
        return wrapper
    print(f"[convert] WARNING: no audio_segments in record for {utt}", file=sys.stderr)
    return []


def _write_job(output_dir: Path, utt: str, segments: list) -> None:
    job_dir = output_dir / utt
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "final_postprocessed.json").write_text(
        json.dumps(segments, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def run(
    input_dir: Path,
    output_dir: Path,
    *,
    run_name: Optional[str] = None,
    dry_run: bool = False,
) -> tuple[str, int]:
    """
    Convert benchmark at *input_dir* to Agentic-compatible *output_dir*.

    Returns (detected_format, sample_count).
    """
    fmt = detect_format(input_dir)

    if dry_run:
        print(f"[convert] detected format: {fmt}")
        print(f"[convert] input : {input_dir}")
        print(f"[convert] output: {output_dir}")
        if run_name:
            print(f"[convert] run   : {run_name}")
        # Count samples without writing
        if fmt == "agentic":
            count = sum(
                1 for c in input_dir.iterdir()
                if c.is_dir() and ((c / "final_postprocessed.json").exists() or (c / "final.json").exists())
            )
        elif fmt == "gemini_jsonl":
            jsonl_name = run_name if run_name else "out.jsonl"
            jsonl_path = input_dir / jsonl_name
            count = sum(1 for _ in open(jsonl_path, encoding="utf-8")) if jsonl_path.exists() else 0
        elif fmt == "omni_jsonl":
            count = sum(1 for _ in open(input_dir / "result.jsonl", encoding="utf-8"))
        elif fmt == "seed_json":
            count = len(list(input_dir.glob("*.wav.json")))
        else:
            count = 0
        return fmt, count

    # --- Actual conversion ---
    if fmt == "agentic":
        count = convert_agentic(input_dir, output_dir)
    elif fmt == "gemini_jsonl":
        jsonl_name = run_name if run_name else "out.jsonl"
        jsonl_path = input_dir / jsonl_name
        if not jsonl_path.exists():
            raise FileNotFoundError(f"JSONL not found: {jsonl_path}")
        count = convert_gemini_jsonl(jsonl_path, output_dir)
    elif fmt == "omni_jsonl":
        count = convert_omni_jsonl(input_dir / "result.jsonl", output_dir)
    elif fmt == "seed_json":
        count = convert_seed_json(input_dir, output_dir)
    else:
        raise ValueError(
            f"Unknown benchmark format in {input_dir}. "
            f"Expected one of: agentic (subdirs with final_postprocessed.json), "
            f"gemini_jsonl (out.jsonl), omni_jsonl (result.jsonl), seed_json (*.wav.json)"
        )

    return fmt, count


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert flat benchmark outputs to Agentic-compatible eval format",
    )
    parser.add_argument("input_dir", type=Path, help="Benchmark output directory")
    parser.add_argument(
        "-o", "--output-dir", type=Path, default=None,
        help="Output directory (default: temp dir under /tmp)",
    )
    parser.add_argument(
        "--run", dest="run_name", default=None,
        help="For Gemini-style: which JSONL to use (e.g. out.jsonl, out2.jsonl). Default: out.jsonl",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Detect format and count samples without converting",
    )
    parser.add_argument(
        "--print-dir", action="store_true",
        help="Print the output directory path and exit (useful for shell scripts)",
    )
    args = parser.parse_args()

    if not args.input_dir.exists():
        print(f"Error: input directory not found: {args.input_dir}", file=sys.stderr)
        sys.exit(1)

    output_dir = args.output_dir
    if output_dir is None:
        output_dir = Path(tempfile.mkdtemp(prefix="benchmark_eval_"))

    fmt, count = run(
        args.input_dir, output_dir,
        run_name=args.run_name,
        dry_run=args.dry_run,
    )

    if args.print_dir:
        print(str(output_dir.resolve()))
    elif args.dry_run:
        print(f"[convert] format={fmt}  samples={count}")
    else:
        print(f"[convert] format={fmt}  samples={count}  output={output_dir}")


if __name__ == "__main__":
    main()
