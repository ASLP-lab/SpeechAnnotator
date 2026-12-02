#!/usr/bin/env python3
"""Generate a tone and annotations for structural tests; this is not speech."""
import argparse
import json
import math
from pathlib import Path
import struct
import wave


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=Path("examples/generated"))
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    audio = args.output / "synthetic.wav"
    with wave.open(str(audio), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        f.writeframes(b"".join(struct.pack("<h", int(1600 * math.sin(2 * math.pi * 220 * i / 16000))) for i in range(32000)))
    annotation = args.output / "synthetic.json"
    annotation.write_text(json.dumps({"audio_segments": [{"speaker_id": "spk_00", "start_time": "0.100", "end_time": "1.900", "text": "结构测试"}]}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = args.output / "manifest.json"
    manifest.write_text(json.dumps([{"new_audio_path": audio.name, "new_json_path": annotation.name}], indent=2) + "\n")
    print(manifest.resolve())


if __name__ == "__main__":
    main()
