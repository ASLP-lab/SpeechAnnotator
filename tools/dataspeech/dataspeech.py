import librosa
import numpy as np
import pyworld as pw
import pyloudnorm as pyln
import soundfile as sf
import re
from npu_frontend import MixFrontend
import multiprocessing as mp
import warnings
from tqdm import tqdm
import json
import argparse
import os
from pathlib import Path

warnings.filterwarnings("ignore")

SAMPLE_RATE = 16000
HOP_SIZE = 120
WIN_SIZE = 480

_dataspeech_dir = Path(os.path.realpath(__file__)).parent
_mix_fe = None


def get_mix_fe():
    global _mix_fe
    if _mix_fe is None:
        _mix_fe = MixFrontend(
            zh_normalizer='npu',
            resource_dir=os.environ.get('DATASPEECH_RESOURCE_DIR', str(_dataspeech_dir.parents[1] / 'resources' / 'dataspeech')),
        )
        if _mix_fe.zh_frontend.text_normalizer.tn is None:
            raise RuntimeError("The NPU text normalizer could not load. Use the supplied Linux x86_64 resources with Python 3.10.")
    return _mix_fe


def parse_args():
    parser = argparse.ArgumentParser(description="Extract audio features for TTS dataset")
    parser.add_argument("--input-jsonl", "-i", required=True, help="Input JSONL file")
    parser.add_argument("--output-file", "-o", required=True, help="Output JSONL file")
    parser.add_argument("--num-workers", type=int, default=1, help="Number of worker processes")
    return parser.parse_args()


def extract_pitch(wav):
    f0, _ = pw.dio(
        wav.astype(np.float64),
        SAMPLE_RATE,
        frame_period=HOP_SIZE / SAMPLE_RATE * 1000,
    )
    return f0


def process_line(line):
    try:
        parts = json.loads(line.strip())
        utt, wav_path, text = parts["key"], parts["wav"], parts["text"].strip()

        if not text:
            return ""

        signal, _ = librosa.load(wav_path, sr=SAMPLE_RATE)

        # Pitch
        pitch = extract_pitch(signal)
        nonzero_pitch = pitch[pitch != 0]
        if len(nonzero_pitch) == 0:
            return ""
        pitch_mean = float(nonzero_pitch.mean())
        pitch_std = float(nonzero_pitch.std())

        # Loudness (on original audio to preserve dynamics)
        data, rate = sf.read(wav_path)
        loudness = float(pyln.Meter(rate).integrated_loudness(data))

        # Energy (RMS)
        rms = librosa.feature.rms(y=signal, frame_length=WIN_SIZE, hop_length=HOP_SIZE)[0]
        energy_mean = float(np.mean(rms))
        energy_std = float(np.std(rms))

        # Speaking rate from phoneme count
        text_clean = re.sub(r"<[^>]+>$", "", text).replace('-', ' ')
        phone_compat = get_mix_fe().get_phonemes(text_clean, compat=True)
        phone_count = len([p[0] for p in phone_compat])
        voiced_duration = (len(nonzero_pitch) * HOP_SIZE) / SAMPLE_RATE
        speaking_rate = phone_count / voiced_duration

        return json.dumps({
            "key": utt,
            "wav": wav_path,
            "text": text,
            "speaking_rate": float(speaking_rate),
            "loudness": loudness,
            "pitch_mean": pitch_mean,
            "pitch_std": pitch_std,
            "energy_mean": energy_mean,
            "energy_std": energy_std,
        }, ensure_ascii=False) + "\n"

    except Exception as e:
        print("Error in line:", line, e)
        return None


def worker(task_queue, result_queue, failures):
    for line in iter(task_queue.get, "STOP"):
        result = process_line(line)
        if result is None:
            with failures.get_lock():
                failures.value += 1
        if result:
            result_queue.put(result)


def writer(result_queue, output_path, total_lines):
    with open(output_path, "w", encoding="utf-8") as f:
        pbar = tqdm(total=total_lines, desc="Writing")
        for item in iter(result_queue.get, "STOP"):
            f.write(item)
            pbar.update(1)
        pbar.close()


def main():
    args = parse_args()

    # Ensure NLTK tagger is in bundled nltk_data before spawning workers.
    get_mix_fe()

    mp.set_start_method('spawn', force=True)

    with open(args.input_jsonl, 'r', encoding='utf-8') as f:
        lines = [line for line in tqdm(f, desc="Reading input")]
    print(f"Total lines: {len(lines)}")

    task_queue = mp.Queue(maxsize=100)
    result_queue = mp.Queue(maxsize=100)

    writer_proc = mp.Process(target=writer, args=(result_queue, args.output_file, len(lines)))
    writer_proc.start()

    workers = []
    failures = mp.Value("i", 0)
    for _ in range(args.num_workers):
        p = mp.Process(target=worker, args=(task_queue, result_queue, failures))
        p.start()
        workers.append(p)

    for line in lines:
        task_queue.put(line)

    for _ in workers:
        task_queue.put("STOP")

    for p in workers:
        p.join()

    result_queue.put("STOP")
    writer_proc.join()

    if failures.value or writer_proc.exitcode or any(p.exitcode for p in workers):
        raise SystemExit(f"DataSpeech failed: {failures.value} segment errors; inspect the messages above")

    print(f"Done. Results written to {args.output_file}")


if __name__ == "__main__":
    main()
