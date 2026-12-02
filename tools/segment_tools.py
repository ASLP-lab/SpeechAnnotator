import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.common import read_json, read_jsonl, write_json, write_jsonl

AGE_LABELS = {"儿童", "少年", "青年", "中年", "老年", "未知"}

GENDER_LABELS = {"男声", "女声", "未知"}


def _time_to_seconds(value, field_name: str) -> float:
    if value is None or value == "":
        raise ValueError("empty timestamp")

    if isinstance(value, str):
        text = value.strip()
        if ":" in text:
            text = text.replace(",", ".")
            parts = text.split(":")
            if len(parts) == 3:
                hours, minutes, seconds_part = parts
                return int(hours) * 3600 + int(minutes) * 60 + float(seconds_part)
            if len(parts) == 2:
                minutes, seconds_part = parts
                return int(minutes) * 60 + float(seconds_part)
        seconds = float(text)
    else:
        seconds = float(value)

    # Manifest JSON often stores millisecond integers in start_time/end_time.
    if field_name in {"start_time", "end_time"} and abs(seconds) >= 1000:
        return seconds / 1000.0
    return seconds


def _speaker_to_zero_based(value) -> int | str:
    if isinstance(value, str) and value.startswith("spk_"):
        try:
            return max(0, int(value.split("_", 1)[1]) - 1)
        except (IndexError, ValueError):
            return value
    # Handle pyannote "SPEAKER_00" format
    if isinstance(value, str) and value.upper().startswith("SPEAKER_"):
        try:
            return max(0, int(value.split("_", 1)[1]))
        except (IndexError, ValueError):
            return value
    return value if value is not None else 0


_START_TIME_KEYS = ("Start", "start", "start_time", "begin", "Begin")
_END_TIME_KEYS = ("End", "end", "end_time")


def _first_valid_timestamp(
    record: dict, keys: tuple[str, ...]
) -> tuple[str, object] | None:
    for key in keys:
        if key not in record:
            continue
        value = record[key]
        if value is None or value == "":
            continue
        return key, value
    return None


def normalize_segment_record(record: dict) -> dict:
    start_field = _first_valid_timestamp(record, _START_TIME_KEYS)
    end_field = _first_valid_timestamp(record, _END_TIME_KEYS)
    if not start_field or not end_field:
        raise ValueError("segment record missing valid start/end timestamps")
    start_key, start_value = start_field
    end_key, end_value = end_field
    start = _time_to_seconds(start_value, start_key)
    end = _time_to_seconds(end_value, end_key)

    # When both fields use ms-style keys, ensure consistent unit conversion:
    # if either value was >= 1000 (and thus divided), the other must also be
    # treated as milliseconds even if it was < 1000.
    if start_key in {"start_time", "end_time"} and end_key in {
        "start_time",
        "end_time",
    }:
        raw_start = (
            float(start_value)
            if not isinstance(start_value, str) or ":" not in start_value
            else None
        )
        raw_end = (
            float(end_value)
            if not isinstance(end_value, str) or ":" not in end_value
            else None
        )
        if raw_start is not None and raw_end is not None:
            if max(abs(raw_start), abs(raw_end)) >= 500:
                start = raw_start / 1000.0
                end = raw_end / 1000.0

    speaker = record.get("Speaker", record.get("speaker", record.get("speaker_id")))
    text = record.get(
        "Content", record.get("text", record.get("text_and_paralanguage", ""))
    )

    # Skip segments without speaker (e.g., [Silence], [Human Sounds] from VibeVoice)
    if speaker is None:
        return None

    return {
        "Start": start,
        "End": end,
        "Speaker": _speaker_to_zero_based(speaker),
        "Content": str(text or "").strip(),
    }


def _extract_segment_records(data) -> list[dict]:
    if isinstance(data, list):
        return data
    if not isinstance(data, dict):
        return []
    for key in ("audio_segments", "segments", "records", "utterances"):
        value = data.get(key)
        if isinstance(value, list):
            return value
    return []


def load_segments_from_file(path: Path, *, skip_invalid: bool = True) -> list[dict]:
    if path.suffix.lower() == ".jsonl":
        records = read_jsonl(path)
        if (
            len(records) == 1
            and isinstance(records[0], dict)
            and records[0].get("audio_segments")
        ):
            records = records[0]["audio_segments"]
    else:
        records = _extract_segment_records(read_json(path))
    normalized: list[dict] = []
    skipped = 0
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            skipped += 1
            continue
        try:
            result = normalize_segment_record(record)
            if result is None:
                # Skip segments without speaker (e.g., [Silence], [Human Sounds])
                skipped += 1
                continue
            normalized.append(result)
        except (KeyError, ValueError) as exc:
            if not skip_invalid:
                raise
            skipped += 1
            print(
                f"[segment_tools] skip invalid segment #{index} in {path}: {exc}",
                file=sys.stderr,
            )
    if skipped:
        print(
            f"[segment_tools] skipped {skipped}/{len(records)} segments in {path}",
            file=sys.stderr,
        )
    return normalized


def stage_split(
    audio_path: str,
    segments: list[dict],
    wav_dir: Path,
    quiet: bool = False,
    denoised_audio_path: str | None = None,
) -> list[dict]:
    if not quiet:
        print("\n[Stage 3] Splitting original audio into segments ...")
    wav_dir.mkdir(parents=True, exist_ok=True)

    audio_data, sr = sf.read(audio_path)
    if audio_data.ndim > 1:
        audio_data = audio_data.mean(axis=1)

    denoised_data = None
    denoised_sr = None
    if denoised_audio_path and Path(denoised_audio_path).exists():
        denoised_data, denoised_sr = sf.read(denoised_audio_path)
        if denoised_data.ndim > 1:
            denoised_data = denoised_data.mean(axis=1)

    denoised_wav_dir = wav_dir.parent / "segments_denoised"
    if denoised_data is not None:
        denoised_wav_dir.mkdir(parents=True, exist_ok=True)

    stem = Path(audio_path).stem
    records = []
    skipped = 0
    clipped = 0
    total_samples = len(audio_data)

    for i, seg in enumerate(segments):
        start_sec = float(seg["Start"])
        end_sec = float(seg["End"])
        speaker = seg.get("Speaker")
        text = seg.get("Content", "").strip()

        start_sample = max(0, int(start_sec * sr))
        raw_end_sample = int(end_sec * sr)
        end_sample = min(total_samples, raw_end_sample)
        if end_sample <= start_sample:
            skipped += 1
            continue
        if end_sample < raw_end_sample:
            clipped += 1
        chunk = audio_data[start_sample:end_sample]
        actual_start_sec = start_sample / sr
        actual_end_sec = end_sample / sr

        # Generate key: use "spkX" for segments without speaker (will be assigned after ASR)
        if speaker is None:
            key = f"{stem}_spkX_{i:04d}"
        else:
            speaker_text = str(speaker).strip()
            try:
                speaker_idx = int(speaker_text)
            except (TypeError, ValueError):
                if speaker_text.startswith("spk_"):
                    key = f"{stem}_{speaker_text}_{i:04d}"
                else:
                    key = f"{stem}_spk{speaker_text}_{i:04d}"
            else:
                key = f"{stem}_spk{speaker_idx + 1}_{i:04d}"
        wav_path = str(wav_dir / f"{key}.wav")
        sf.write(wav_path, chunk, sr)

        record = {
            "key": key,
            "wav": wav_path,
            "text": text,
            "speaker": speaker,
            "start": actual_start_sec,
            "end": actual_end_sec,
        }

        if denoised_data is not None:
            d_start = max(0, int(start_sec * denoised_sr))
            d_end = min(len(denoised_data), int(end_sec * denoised_sr))
            if d_end > d_start:
                denoised_wav_path = str(denoised_wav_dir / f"{key}.wav")
                sf.write(denoised_wav_path, denoised_data[d_start:d_end], denoised_sr)
                record["denoised_wav"] = denoised_wav_path

        records.append(record)

    if not quiet:
        print(f"  Wrote {len(records)} segment WAVs to {wav_dir}")
        if denoised_data is not None:
            print(f"  Wrote denoised segment WAVs to {denoised_wav_dir}")
    if skipped or clipped:
        print(
            f"[segment_tools] {stem}: skipped {skipped} empty/out-of-range segments, "
            f"clipped {clipped} segments to audio length",
            file=sys.stderr,
        )
    return records


def _to_ms(seconds: float) -> int:
    return int(round(float(seconds) * 1000))


def _format_speaker_id(raw_speaker) -> str:
    if isinstance(raw_speaker, str) and raw_speaker.startswith("spk_"):
        return raw_speaker
    # Handle pyannote "SPEAKER_00" format
    if isinstance(raw_speaker, str) and raw_speaker.upper().startswith("SPEAKER_"):
        try:
            num = int(raw_speaker.split("_", 1)[1])
            return f"spk_{num + 1:02d}"
        except (IndexError, ValueError):
            pass
    try:
        num = int(raw_speaker)
    except (TypeError, ValueError):
        num = 0
    return f"spk_{num + 1:02d}"


def _gender_to_cn(gender_value) -> str:
    if not gender_value:
        return "未知"
    text = str(gender_value).strip().lower()
    if text in {"male", "m", "man", "男", "男声"}:
        return "男声"
    if text in {"female", "f", "woman", "女", "女声"}:
        return "女声"
    if "男" in text:
        return "男声"
    if "女" in text:
        return "女声"
    return str(gender_value)


def _describe_pitch(pitch_mean: float, pitch_std: float) -> str:
    if pitch_mean <= 0:
        return "未标注"
    if pitch_mean >= 180:
        level = "偏高"
    elif pitch_mean >= 140:
        level = "中等偏高"
    elif pitch_mean >= 110:
        level = "中等"
    else:
        level = "偏低"
    variability = "波动明显" if pitch_std >= 35 else "起伏平缓"
    return f"整体音高{level}，{variability}"


def _describe_speed(speaking_rate: float) -> str:
    if speaking_rate <= 0:
        return "未标注"
    if speaking_rate >= 14:
        return "语速较快且音节短促"
    if speaking_rate >= 11:
        return "语速适中，表达流畅"
    return "语速偏慢，停顿相对明显"


def _default_speaker_name(speaker_id: str, gender: str, age_bucket: str) -> str:
    gender_short = "男" if gender == "男声" else "女" if gender == "女声" else "说话人"
    return f"说话人{speaker_id}_{gender_short}_{age_bucket}"


def stage_merge(
    intermediate_files: list[Path], final_output: Path, quiet: bool = False
):
    if not quiet:
        print("\n[Stage 10] Merging results ...")
    merged: dict[str, dict] = {}
    omni_gender: dict[str, str] = {}

    for path in intermediate_files:
        if not path.exists():
            print(f"  Warning: {path} not found, skipping")
            continue
        is_omni = path.name in {"qwen3omni.jsonl", "qwen.jsonl"}
        for record in read_jsonl(path):
            key = record.get("key", "")
            if key not in merged:
                merged[key] = {}
            merged[key].update(record)
            if is_omni and record.get("gender"):
                omni_gender[key] = record["gender"]

    final_records = []
    for key in sorted(merged.keys()):
        data = merged[key]
        speaker_raw = data.get("speaker", 0)
        speaker_id = _format_speaker_id(speaker_raw)
        # vox 先验已移除:gender 只接受 qwen3omni 输出的标签,
        # 不使用 vox_profile 的 Male/Female 兜底,无效时标为"未知"。
        gender = _gender_to_cn(omni_gender.get(key))
        if gender not in GENDER_LABELS:
            gender = "未知"
        # age 不采取先验:只接受 qwen3omni 输出的年龄段标签,
        # 不使用 vox_profile 数值年龄兜底,无效时标为"未知"。
        age_bucket = data.get("age")
        if age_bucket not in AGE_LABELS:
            age_bucket = "未知"
        # Skip segments with no ASR transcription (silence/noise — Omni may hallucinate)
        text = data.get("text", "").strip()
        if not text:
            continue

        pitch = data.get("pitch") or _describe_pitch(
            float(data.get("pitch_mean", 0) or 0),
            float(data.get("pitch_std", 0) or 0),
        )
        speed = data.get("speed") or _describe_speed(
            float(data.get("speaking_rate", 0) or 0)
        )

        final_records.append(
            {
                "key": key,
                "speaker_id": speaker_id,
                "speaker_name": _default_speaker_name(speaker_id, gender, age_bucket),
                "text": data.get("text", ""),
                "text_and_paralanguage": data.get(
                    "text_and_paralanguage", data.get("text", "")
                ),
                "start_time": _to_ms(data.get("start", 0)),
                "end_time": _to_ms(data.get("end", 0)),
                "language": data.get("language", "unknown"),
                "background_sound": data.get("background_sound", "无"),
                "environment": data.get("environment", "无"),
                "gender": gender,
                "age": age_bucket,
                "pitch": pitch,
                "speed": speed,
                "emotion": data.get("emotion", "未标注"),
                "accent": data.get("accent", "未标注"),
                "tone": data.get("tone", "未标注"),
                "rhythm": data.get("rhythm", "未标注"),
                "texture": data.get("texture", "未标注"),
                "pronunciation": data.get("pronunciation", "未标注"),
                "paralinguistic": data.get("paralinguistic", "无"),
                "contextual_inference": "未标注",
                "caption": "未标注",
            }
        )

    # Gender voting: for each speaker, collect gender from segments > 1s,
    # use majority vote, and overwrite inconsistent entries.
    speaker_gender_votes: dict = defaultdict(list)
    for rec in final_records:
        if rec["end_time"] - rec["start_time"] > 1000:
            g = rec.get("gender", "")
            if g and g != "未知":
                speaker_gender_votes[rec["speaker_id"]].append(g)

    speaker_voted_gender: dict[str, str] = {}
    for spk_id, votes in speaker_gender_votes.items():
        if votes:
            winner, _ = Counter(votes).most_common(1)[0]
            speaker_voted_gender[spk_id] = winner

    for rec in final_records:
        voted = speaker_voted_gender.get(rec["speaker_id"])
        if voted and rec.get("gender") != voted:
            rec["gender"] = voted
            rec["speaker_name"] = _default_speaker_name(
                rec["speaker_id"], voted, rec["age"]
            )

    write_json(final_records, final_output)
    if not quiet:
        print(f"  Merged {len(final_records)} records -> {final_output}")


def _main_split(args) -> None:
    out = Path(args.output_dir)
    segments_path = (
        Path(args.segments_file)
        if args.segments_file
        else out / "vibevoice_segments.json"
    )
    segments = load_segments_from_file(segments_path)
    records = stage_split(args.audio, segments, out / "segments")
    write_jsonl(records, out / "segments.jsonl")


def _main_merge(args) -> None:
    out = Path(args.output_dir)
    qwen3omni_jsonl = out / "qwen3omni.jsonl"
    if not qwen3omni_jsonl.exists() and (out / "qwen.jsonl").exists():
        qwen3omni_jsonl = out / "qwen.jsonl"

    stage_merge(
        [
            out / "segments.jsonl",
            out / "dataspeech.jsonl",
            out / "vox.jsonl",
            qwen3omni_jsonl,
        ],
        out / "final.json",
    )


def main():
    parser = argparse.ArgumentParser(description="Segment-level split/merge tools")
    subparsers = parser.add_subparsers(dest="command", required=True)

    split_parser = subparsers.add_parser(
        "split", help="Split original audio with VibeVoice segments"
    )
    split_parser.add_argument(
        "--audio", "-a", required=True, help="Original input audio file"
    )
    split_parser.add_argument(
        "--output-dir", "-d", required=True, help="Working output directory"
    )
    split_parser.add_argument(
        "--segments-file",
        help="Optional annotation JSON/JSONL with timestamps; defaults to output-dir/vibevoice_segments.json",
    )
    split_parser.set_defaults(func=_main_split)

    merge_parser = subparsers.add_parser(
        "merge", help="Merge stage outputs into README schema"
    )
    merge_parser.add_argument(
        "--output-dir", "-d", required=True, help="Working output directory"
    )
    merge_parser.set_defaults(func=_main_merge)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
