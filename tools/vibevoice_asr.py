import argparse
import gc
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.common import DEFAULT_VIBEVOICE_MODEL, setup_quiet, write_json


def _repair_vibevoice_json_array(text: str) -> str:
    """Close a truncated JSON array of segment objects."""
    text = text.strip()
    if not text.startswith("["):
        start = text.find("[")
        if start < 0:
            raise ValueError("VibeVoice output has no JSON array")
        text = text[start:]

    in_string = False
    escape = False
    depth = 0
    last_good = -1
    for i, ch in enumerate(text):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0:
                    last_good = i
    if last_good < 0:
        raise ValueError("VibeVoice output has no complete segment object")
    return text[: last_good + 1] + "]"


def parse_vibevoice_segments(raw: str) -> list[dict]:
    text = raw.strip()
    if text.startswith("assistant"):
        text = text[len("assistant") :].strip()
    for token in ("<|im_end|>", "<|endoftext|>"):
        if token in text:
            text = text.split(token, 1)[0].strip()
    if not text.startswith("["):
        start = text.find("[")
        if start < 0:
            raise ValueError(f"VibeVoice output is not a JSON array: {text[:200]!r}")
        text = text[start:]

    try:
        segments = json.loads(text)
    except json.JSONDecodeError:
        segments = json.loads(_repair_vibevoice_json_array(text))

    if not isinstance(segments, list):
        raise ValueError(f"Expected segment list, got {type(segments).__name__}")
    for seg in segments:
        if not isinstance(seg, dict):
            raise ValueError("VibeVoice segment is not a dict")
        for key in ("Start", "End"):
            if key in seg and seg[key] is not None:
                seg[key] = float(seg[key])
    return segments


class VibeVoiceSession:
    """Load VibeVoice once and transcribe one or more audio files."""

    def __init__(self, model_id: str = DEFAULT_VIBEVOICE_MODEL, device_map="auto"):
        from transformers import AutoProcessor, VibeVoiceAsrForConditionalGeneration

        self.model_id = model_id
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = VibeVoiceAsrForConditionalGeneration.from_pretrained(model_id, device_map=device_map)
        print(f"  Model loaded on {self.model.device} ({self.model.dtype})")

    def transcribe(self, audio_path: str | Path, max_new_tokens: int = 16384) -> list[dict] | None:
        return self.transcribe_batch([str(audio_path)], max_new_tokens=max_new_tokens)[0]

    def transcribe_batch(self, audio_paths: list[str], max_new_tokens: int = 16384) -> list[list[dict] | None]:
        """Return segment lists; None means decode failed and caller should skip that audio."""
        inputs = self.processor.apply_transcription_request(audio=audio_paths).to(
            self.model.device, self.model.dtype
        )
        output_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
        generated_ids = output_ids[:, inputs["input_ids"].shape[1] :]
        raws = self.processor.batch_decode(generated_ids, skip_special_tokens=True)
        results: list[list[dict] | None] = []
        for audio_path, raw in zip(audio_paths, raws):
            try:
                results.append(parse_vibevoice_segments(raw))
            except (json.JSONDecodeError, ValueError, TypeError) as exc:
                print(f"  [skip] VibeVoice decode failed: {audio_path}: {exc}")
                results.append(None)
        return results

    def close(self):
        del self.model
        del self.processor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def stage_vibevoice(audio_path: str, model_id: str = DEFAULT_VIBEVOICE_MODEL) -> list[dict] | None:
    print("\n[Stage 2] VibeVoice ASR + diarization ...")
    session = VibeVoiceSession(model_id)
    try:
        return session.transcribe(audio_path)
    finally:
        session.close()


def main():
    parser = argparse.ArgumentParser(description="Run VibeVoice diarized ASR on CleanMel audio")
    parser.add_argument("--output-dir", "-d", required=True, help="Working output directory")
    parser.add_argument("--vibevoice-model", default=DEFAULT_VIBEVOICE_MODEL)
    parser.add_argument("--quiet", action="store_true", help="Reduce console logging")
    args = parser.parse_args()

    setup_quiet(args.quiet)

    out = Path(args.output_dir)
    cleanmel_audio = out / "cleanmel.wav"
    if not cleanmel_audio.exists():
        raise FileNotFoundError(f"CleanMel audio not found: {cleanmel_audio}")

    session = VibeVoiceSession(args.vibevoice_model)
    try:
        segments = session.transcribe(str(cleanmel_audio))
    finally:
        session.close()
    if segments is None:
        print(f"[skip] VibeVoice decode failed: {cleanmel_audio}")
        return
    write_json(segments, out / "vibevoice_segments.json")


if __name__ == "__main__":
    main()
