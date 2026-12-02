#!/usr/bin/env python3
"""Check complete pipeline output coverage, structure, keys and audio paths."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.preflight import validate_manifest

FIELDS = set("speaker_id speaker_name text text_and_paralanguage start_time end_time language background_sound environment gender age pitch speed emotion accent tone rhythm texture pronunciation paralinguistic contextual_inference caption".split())


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--output-root", required=True, type=Path)
    args = ap.parse_args()
    items = validate_manifest(args.manifest.resolve())
    errors, keys = [], set()
    for item in items:
        job = args.output_root / Path(item["new_audio_path"]).stem
        try:
            segments = read_jsonl(job / "segments.jsonl")
            omni = read_jsonl(job / "qwen3omni.jsonl")
            expected = {s["key"] for s in segments}
            if not segments or len(expected) != len(segments) or keys & expected:
                raise ValueError("empty or duplicate segment keys")
            keys.update(expected)
            if len(omni) != len(segments) or {s["key"] for s in omni} != expected:
                raise ValueError("Omni result keys/coverage do not match segment inputs")
            for segment in segments:
                if float(segment["start"]) >= float(segment["end"]) or not Path(segment["wav"]).is_file():
                    raise ValueError(f"invalid time or missing WAV: {segment['key']}")
            for filename in ["qwen3omni_global_context.json", "qwen36_label_plan.json", "final.json", "qwen36_review_loop.json"]:
                data = json.loads((job / filename).read_text())
                if not data:
                    raise ValueError(f"empty {filename}")
            if not (job / "dataspeech.jsonl").is_file():
                raise ValueError("missing DataSpeech output")
            final = json.loads((job / "final_postprocessed.json").read_text())
            text_segments = [s for s in segments if str(s.get("text", "")).strip()]
            if len(final) != len(text_segments) or not final:
                raise ValueError(f"final segment count {len(final)} != valid-text segment count {len(text_segments)}")
            for segment in final:
                missing = FIELDS - set(segment)
                if missing or segment["start_time"] >= segment["end_time"] or any(segment[f] is None for f in FIELDS):
                    raise ValueError(f"invalid final segment, missing fields: {sorted(missing)}")
            print(f"OK {job.name}: {len(segments)} input / {len(final)} final segments")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append(f"{job.name}: {exc}")
    if errors:
        raise SystemExit("Output validation failed:\n- " + "\n- ".join(errors))
    print(f"Validated {len(items)} complete jobs. This checks structure and coverage, not annotation accuracy.")


if __name__ == "__main__":
    main()
