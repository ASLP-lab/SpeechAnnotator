import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from qwen_asr import Qwen3ASRModel
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.common import DEFAULT_QWEN3_ASR_MODEL
DEFAULT_MODEL_PATH = DEFAULT_QWEN3_ASR_MODEL


def load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(records: list[dict], path: Path):
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_audio(path: str) -> tuple[np.ndarray, int]:
    wav, sr = sf.read(path, dtype="float32", always_2d=False)
    if np.ndim(wav) > 1:
        wav = np.asarray(wav).mean(axis=-1)
    if np.size(wav) == 0:
        raise ValueError("empty audio")
    return np.asarray(wav, dtype=np.float32), int(sr)


class Qwen3AsrSession:
    def __init__(
        self,
        model_path: str = DEFAULT_MODEL_PATH,
        batch_size: int = 16,
        max_new_tokens: int = 1024,
        gpu_memory_utilization: float = 0.3,
        language: str | None = None,
        tensor_parallel_size: int = 4,
    ):
        self.batch_size = batch_size
        self.language = language
        self.asr = Qwen3ASRModel.LLM(
            model=model_path,
            gpu_memory_utilization=gpu_memory_utilization,
            max_inference_batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            tensor_parallel_size=tensor_parallel_size,
        )

    def transcribe_records(
        self, records: list[dict], desc: str = "qwen3-asr"
    ) -> list[dict]:
        output_records = []
        skipped = 0
        for batch_start in tqdm(range(0, len(records), self.batch_size), desc=desc):
            batch = records[batch_start : batch_start + self.batch_size]
            valid_batch = []
            audio = []
            for record in batch:
                try:
                    audio.append(load_audio(record["wav"]))
                    valid_batch.append(record)
                except (OSError, RuntimeError, ValueError, sf.LibsndfileError) as exc:
                    skipped += 1
                    print(
                        f"[qwen3asr] skip invalid audio {record.get('wav')}: {exc}",
                        file=sys.stderr,
                    )
            if not valid_batch:
                continue
            output_records.extend(valid_batch)
            language = [self.language] * len(valid_batch) if self.language else None
            results = self.asr.transcribe(
                audio=audio,
                context=[""] * len(valid_batch),
                language=language,
                return_time_stamps=False,
            )
            for record, result in zip(valid_batch, results):
                # print("result", result)
                old_text = record.get("text", "")
                new_text = getattr(result, "text", "").strip()
                record["vibevoice_text"] = old_text
                if new_text:
                    record["text"] = new_text
        if skipped:
            print(
                f"[qwen3asr] skipped {skipped}/{len(records)} invalid audio records",
                file=sys.stderr,
            )
        records[:] = output_records
        return records


def main():
    parser = argparse.ArgumentParser(
        description="Retranscribe segment wavs with Qwen3-ASR"
    )
    parser.add_argument(
        "--input-jsonl", "-i", required=True, help="Input segments JSONL"
    )
    parser.add_argument(
        "--output-file", "-o", required=True, help="Output segments JSONL"
    )
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.3)
    parser.add_argument("--tensor-parallel-size", type=int, default=4)
    parser.add_argument(
        "--language", default=None, help="Optional forced language, e.g. Chinese"
    )
    args = parser.parse_args()

    records = load_jsonl(Path(args.input_jsonl))
    session = Qwen3AsrSession(
        model_path=args.model_path,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization,
        language=args.language,
        tensor_parallel_size=args.tensor_parallel_size,
    )
    records = session.transcribe_records(records)
    write_jsonl(records, Path(args.output_file))
    print(f"Done. Results written to {args.output_file}")


if __name__ == "__main__":
    main()
