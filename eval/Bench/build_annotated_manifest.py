#!/usr/bin/env python3
"""Match annotations and audio by exact basename inside supplied folders."""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json-root", required=True, type=Path)
    ap.add_argument("--wav-dir", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    wavs = {p.stem: p.resolve() for p in args.wav_dir.glob("*.wav")}
    records, missing, seen = [], [], set()
    for annotation in sorted(args.json_root.rglob("*.json")):
        if annotation.resolve() == args.output.resolve():
            continue
        data = json.loads(annotation.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or "audio_segments" not in data:
            continue
        if annotation.stem in seen:
            raise SystemExit(f"Duplicate annotation basename: {annotation.stem}")
        seen.add(annotation.stem)
        if annotation.stem not in wavs:
            missing.append(str(annotation))
            continue
        records.append({"new_audio_path": str(wavs[annotation.stem]), "new_json_path": str(annotation.resolve())})
    if missing or not records:
        raise SystemExit(f"Matched {len(records)}; missing audio for {missing}. No manifest written.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Matched {len(records)} audio/annotation pairs: {args.output}")


if __name__ == "__main__":
    main()
