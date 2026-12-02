#!/usr/bin/env python
"""Clean human-annotation correction markers from eval/Bench/output_jsons.

Ground-truth jsons were written with inline correction markers, mostly
`wrong_value【错误类型】corrected_value` chains. This script rewrites the 39
files in place so that each string field holds the final corrected value.

Rules (per string field, except wav_path):
1. Marker mid-string  -> keep the last segment (the final correction).
   "中性【情感错误】平静" -> "平静"
   "A【全局摘要】B【全局摘要错误】C" -> "C"
2. Marker at end whose content ends with 错/错误 -> pure flag, keep the
   preceding text.  "青年男主播2...【全局摘要错误】" -> "青年男主播2..."
3. Marker at end whose content is the corrected value itself -> use the
   content.  "语速平缓【语速偏快】" -> "语速偏快"
   (special-cased: 【情感平静】 -> "平静")

wav_path is never touched: 【影视飓风】 etc. there are video-title brackets,
not markers. <吸气>/<确认> paralanguage tags and （...）/[棋牌] content
brackets are legitimate and are kept.

Usage:
  python clean_output_jsons_markers.py --root /path/to/annotations --dry-run

The originals were copied to output_jsons_backup_before_marker_clean_20261103/.
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "output_jsons"

MARKER_RE = re.compile(r"【([^】]*)】")

# Marker-at-end corrections where the bracket content is not itself a usable
# field value.
SPECIAL_INNER = {"情感平静": "平静"}


def clean_string(s: str) -> tuple[str, int]:
    """Return (cleaned, n_markers_removed)."""
    if "【" not in s:
        return s, 0
    matches = list(MARKER_RE.finditer(s))
    if not matches:
        return s, 0

    if s.rstrip().endswith("】"):
        last = matches[-1]
        inner = last.group(1)
        if inner.endswith("错"):  # 错误 / 背景音错 — pure flag
            return s[: last.start()].rstrip(), 1
        return SPECIAL_INNER.get(inner, inner), 1

    parts = MARKER_RE.split(s)  # odd indices are bracket contents
    return parts[-1].strip(), len(matches)


def clean_obj(obj, stats: dict) -> None:
    """Recursively clean every string except keys named wav_path."""
    if isinstance(obj, dict):
        for k, v in list(obj.items()):
            if k == "wav_path":
                continue
            if isinstance(v, str):
                new, n = clean_string(v)
                if n:
                    stats["markers_removed"] += n
                    stats["fields_changed"] += 1
                    if v != new:
                        obj[k] = new
            else:
                clean_obj(v, stats)
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, str):
                continue
            clean_obj(item, stats)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path, help="Annotation directory; rewritten in place unless --dry-run")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    files = sorted(args.root.rglob("*.json"))
    if not files:
        print(f"no json found under {args.root}", file=sys.stderr)
        return 1

    total = {"files": 0, "markers_removed": 0, "fields_changed": 0}
    per_file = {}
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        wav_paths_before = {
            seg.get("wav_path") for seg in data.get("audio_segments", [])
        }
        stats = {"markers_removed": 0, "fields_changed": 0}
        clean_obj(data, stats)
        if not args.dry_run:
            path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        per_file[path.parent.name] = stats
        total["files"] += 1
        total["markers_removed"] += stats["markers_removed"]
        total["fields_changed"] += stats["fields_changed"]
        assert wav_paths_before == {
            seg.get("wav_path") for seg in data.get("audio_segments", [])
        }, f"wav_path changed in {path}"

    print(json.dumps({"total": total, "per_file": per_file}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
