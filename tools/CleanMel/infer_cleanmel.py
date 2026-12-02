#!/usr/bin/env python3
# Release adaptation: inference-only packaging and portable resource paths.
"""
Standalone CleanMel inference (local checkpoints).

Usage:
  cd /path/to/CleanMel
  python infer_cleanmel.py -i input.wav -o output.wav
  python infer_cleanmel.py -i segments_dir/ -o denoised_dir/
  python infer_cleanmel.py -i segments.jsonl -o segments_denoised.jsonl --wav-field wav

Default model: offline_CleanMel_S_mask (good balance of quality/speed).
Audio is resampled to 16 kHz mono if needed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import yaml
from tqdm import tqdm

# Run from CleanMel repo root
CLEANMEL_ROOT = Path(__file__).resolve().parent
if str(CLEANMEL_ROOT) not in sys.path:
    sys.path.insert(0, str(CLEANMEL_ROOT))

from model.arch.cleanmel import CleanMel
from model.io.stft import InputSTFT, TargetMel
from model.vocos.offline.pretrained import Vocos

SAMPLE_RATE = 16000
LOG_EPS = 1e-5
# STFT uses n_fft=512; shorter clips cannot be processed reliably.
MIN_AUDIO_SAMPLES = 512

MODEL_PRESETS = {
    "offline_S_mask": {
        "mode": "offline", "size": "S", "output": "mask",
        "n_layers": 8, "dim_hidden": 96,
        "ckpt": "pretrained/enhancement/offline_CleanMel_S_mask.ckpt",
        "vocos": "pretrained/vocos/vocos_offline.pt",
        "vocos_config": "configs/model/vocos_offline.yaml",
        "cleanmel_config": "configs/model/cleanmel_offline.yaml",
    },
    "offline_S_map": {
        "mode": "offline", "size": "S", "output": "map",
        "n_layers": 8, "dim_hidden": 96,
        "ckpt": "pretrained/enhancement/offline_CleanMel_S_map.ckpt",
        "vocos": "pretrained/vocos/vocos_offline.pt",
        "vocos_config": "configs/model/vocos_offline.yaml",
        "cleanmel_config": "configs/model/cleanmel_offline.yaml",
    },
    "offline_L_mask": {
        "mode": "offline", "size": "L", "output": "mask",
        "n_layers": 16, "dim_hidden": 144,
        "ckpt": "pretrained/enhancement/offline_CleanMel_L_mask.ckpt",
        "vocos": "pretrained/vocos/vocos_offline.pt",
        "vocos_config": "configs/model/vocos_offline.yaml",
        "cleanmel_config": "configs/model/cleanmel_offline.yaml",
    },
    "offline_L_map": {
        "mode": "offline", "size": "L", "output": "map",
        "n_layers": 16, "dim_hidden": 144,
        "ckpt": "pretrained/enhancement/offline_CleanMel_L_map.ckpt",
        "vocos": "pretrained/vocos/vocos_offline.pt",
        "vocos_config": "configs/model/vocos_offline.yaml",
        "cleanmel_config": "configs/model/cleanmel_offline.yaml",
    },
}


def parse_args():
    p = argparse.ArgumentParser(description="CleanMel speech enhancement inference")
    p.add_argument("-i", "--input", required=True,
                   help="Input .wav, directory of .wav, or .jsonl with wav paths")
    p.add_argument("-o", "--output", required=True,
                   help="Output .wav, output directory, or .jsonl")
    p.add_argument("--model", default="offline_S_mask", choices=list(MODEL_PRESETS))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--wav-field", default="wav", help="JSONL field for input wav path")
    p.add_argument("--out-wav-field", default="wav_denoised",
                   help="JSONL field for denoised wav path (written on output)")
    p.add_argument("--suffix", default="_denoised",
                   help="Suffix for denoised wav when output is a directory")
    p.add_argument("--chunk-sec", type=float, default=20.0,
                   help="Chunk length for audio longer than this (seconds)")
    p.add_argument("--overlap-sec", type=float, default=5.0,
                   help="Overlap between chunks (seconds)")
    return p.parse_args()


def load_audio(path: str | Path, device: torch.device) -> torch.Tensor:
    audio, sr = sf.read(str(path), always_2d=False)
    if np.ndim(audio) > 1:
        audio = audio.mean(axis=-1)
    audio = audio.astype(np.float32)
    if sr != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
    t = torch.from_numpy(audio).float().unsqueeze(0).to(device)
    return t


def build_modules(preset: dict, device: torch.device):
    # Release adaptation: checkpoints are downloaded separately from source.
    weights_root = Path(os.environ.get("CLEANMEL_WEIGHTS_DIR", CLEANMEL_ROOT.parents[1] / "models" / "CleanMel"))
    cfg_path = CLEANMEL_ROOT / preset["cleanmel_config"]
    arch_args = yaml.safe_load(cfg_path.read_text())["model"]["arch"]["init_args"]
    arch_args["n_layers"] = preset["n_layers"]
    arch_args["dim_hidden"] = preset["dim_hidden"]
    arch_args["online"] = preset["mode"] == "online"

    cleanmel = CleanMel(**arch_args).eval()
    ckpt = weights_root / Path(preset["ckpt"]).relative_to("pretrained")
    if not ckpt.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
    cleanmel.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=True)
    cleanmel.to(device)

    vocos = Vocos.from_hparams(config_path=str(CLEANMEL_ROOT / preset["vocos_config"]))
    vocos_pt = weights_root / Path(preset["vocos"]).relative_to("pretrained")
    if not vocos_pt.is_file():
        raise FileNotFoundError(f"Vocos checkpoint not found: {vocos_pt}")
    vocos = Vocos.from_pretrained(None, str(vocos_pt), model=vocos).eval().to(device)

    input_stft = InputSTFT(
        n_fft=512, n_win=512, n_hop=128,
        normalize=False, center=True, onesided=True, online=False,
    ).eval().to(device)

    target_mel = TargetMel(
        sample_rate=SAMPLE_RATE, n_fft=512, n_win=512, n_hop=128,
        n_mels=80, f_min=0, f_max=8000, power=2, center=True,
        normalize=False, onesided=True, mel_norm="slaney", mel_scale="slaney",
        librosa_mel=True, online=False,
    ).eval().to(device)

    return cleanmel, vocos, input_stft, target_mel


@torch.inference_mode()
def enhance_map(
    x: torch.Tensor,
    cleanmel: CleanMel,
    vocos: Vocos,
    input_stft: InputSTFT,
    *,
    mamba_inference: bool = False,
) -> torch.Tensor:
    X, X_norm = input_stft(x)
    logmel_hat = cleanmel(X, inference=mamba_inference)
    return vocos(logmel_hat, X_norm).clamp(-1, 1)


@torch.inference_mode()
def enhance_mask(
    x: torch.Tensor,
    cleanmel: CleanMel,
    vocos: Vocos,
    input_stft: InputSTFT,
    target_mel: TargetMel,
    *,
    mamba_inference: bool = False,
) -> torch.Tensor:
    X, X_norm = input_stft(x)
    mrm_hat = torch.sigmoid(cleanmel(X, inference=mamba_inference))
    x_noisy_mel = target_mel(x, X_norm)
    y_mel = torch.square(mrm_hat * (torch.sqrt(x_noisy_mel) + 1e-10))
    logmel_hat = torch.log(torch.clamp(y_mel, min=LOG_EPS))
    return vocos(logmel_hat, X_norm).clamp(-1, 1)


@torch.inference_mode()
def enhance_chunked(
    x: torch.Tensor,
    enhance_fn,
    chunk_sec: float,
    overlap_sec: float,
) -> torch.Tensor:
    chunk_len = int(chunk_sec * SAMPLE_RATE)
    overlap = int(overlap_sec * SAMPLE_RATE)
    if x.shape[-1] <= chunk_len:
        return enhance_fn(x)

    hop = chunk_len - overlap
    start_pos = None
    chunks_out = []
    for st in range(0, x.shape[-1], hop):
        ed = min(st + chunk_len, x.shape[-1])
        y_chunk = enhance_fn(x[..., st:ed])
        if start_pos is None:
            mel_hop = 128
            start_pos = int(overlap / mel_hop) + 1
            chunks_out.append(y_chunk)
        else:
            trim = int(overlap)
            chunks_out.append(y_chunk[..., trim:])
    return torch.cat(chunks_out, dim=-1)


class CleanMelEnhancer:
    def __init__(self, preset_name: str, device: str):
        self.device = torch.device(device)
        preset = MODEL_PRESETS[preset_name]
        self.is_mask = preset["output"] == "mask"
        # offline: inference=False (bidirectional Mamba, matches official predict_step)
        # online: inference=True (streaming); needs libcuda.so for triton kernels
        self.mamba_inference = preset["mode"] == "online"
        cleanmel, vocos, input_stft, target_mel = build_modules(preset, self.device)
        self.cleanmel = cleanmel
        self.vocos = vocos
        self.input_stft = input_stft
        self.target_mel = target_mel
        mi = self.mamba_inference

        if self.is_mask:
            self._enhance = lambda x: enhance_mask(
                x, cleanmel, vocos, input_stft, target_mel, mamba_inference=mi)
        else:
            self._enhance = lambda x: enhance_map(
                x, cleanmel, vocos, input_stft, mamba_inference=mi)

    def enhance(self, x: torch.Tensor, chunk_sec: float, overlap_sec: float) -> np.ndarray:
        y = enhance_chunked(x, self._enhance, chunk_sec, overlap_sec)
        return y.squeeze(0).cpu().numpy()

    def enhance_batch(
        self,
        xs: list[torch.Tensor],
        chunk_sec: float,
        overlap_sec: float,
    ) -> list[np.ndarray]:
        lengths = [int(x.shape[-1]) for x in xs]
        max_len = max(lengths)
        padded = [
            F.pad(x, (0, max_len - int(x.shape[-1]))) if int(x.shape[-1]) < max_len else x
            for x in xs
        ]
        batch = torch.cat(padded, dim=0)
        y = enhance_chunked(batch, self._enhance, chunk_sec, overlap_sec)
        return [y[i, :length].detach().cpu().numpy() for i, length in enumerate(lengths)]

    def enhance_file(self, in_path: Path, out_path: Path, chunk_sec: float, overlap_sec: float):
        x = load_audio(in_path, self.device)
        y = self.enhance(x, chunk_sec, overlap_sec)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), y, SAMPLE_RATE)

    def enhance_files(
        self,
        jobs: list[tuple[Path, Path]],
        chunk_sec: float,
        overlap_sec: float,
        batch_size: int,
        on_skip=None,
        show_progress: bool = True,
    ):
        for batch_start in tqdm(range(0, len(jobs), batch_size), desc="CleanMel", disable=not show_progress):
            batch_jobs = jobs[batch_start: batch_start + batch_size]
            valid_jobs: list[tuple[Path, Path]] = []
            valid_xs: list[torch.Tensor] = []

            for in_path, out_path in batch_jobs:
                try:
                    x = load_audio(in_path, self.device)
                except Exception as exc:
                    if on_skip is not None:
                        on_skip(in_path, f"load_failed: {exc}")
                    continue
                if int(x.shape[-1]) < MIN_AUDIO_SAMPLES:
                    if on_skip is not None:
                        on_skip(in_path, f"too_short: {int(x.shape[-1])} samples")
                    continue
                valid_jobs.append((in_path, out_path))
                valid_xs.append(x)

            if not valid_jobs:
                continue

            try:
                ys = self.enhance_batch(valid_xs, chunk_sec, overlap_sec)
                for (_, out_path), y in zip(valid_jobs, ys):
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(str(out_path), y, SAMPLE_RATE)
            except Exception:
                for (in_path, out_path), x in zip(valid_jobs, valid_xs):
                    try:
                        y = self.enhance(x, chunk_sec, overlap_sec)
                        out_path.parent.mkdir(parents=True, exist_ok=True)
                        sf.write(str(out_path), y, SAMPLE_RATE)
                    except Exception as exc:
                        if on_skip is not None:
                            on_skip(in_path, f"enhance_failed: {exc}")


def collect_wav_jobs(inp: Path, out: Path, suffix: str) -> list[tuple[Path, Path]]:
    if inp.is_file():
        if out.suffix.lower() != ".wav":
            out = out / f"{inp.stem}{suffix}.wav"
        return [(inp, out)]
    jobs = []
    for wav in sorted(inp.rglob("*.wav")):
        rel = wav.relative_to(inp)
        jobs.append((wav, out / rel.parent / f"{rel.stem}{suffix}.wav"))
    return jobs


def main():
    os.chdir(CLEANMEL_ROOT)
    args = parse_args()
    inp = Path(args.input)
    out = Path(args.output)

    enhancer = CleanMelEnhancer(args.model, args.device)
    print(f"Model: {args.model}  device: {args.device}")

    if inp.suffix == ".jsonl":
        records = []
        with open(inp, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
        for rec in tqdm(records, desc="CleanMel"):
            wav_in = Path(rec[args.wav_field])
            wav_out = wav_in.parent / f"{wav_in.stem}{args.suffix}.wav"
            enhancer.enhance_file(wav_in, wav_out, args.chunk_sec, args.overlap_sec)
            rec[args.out_wav_field] = str(wav_out.resolve())
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"Wrote {len(records)} records -> {out}")
        return

    jobs = collect_wav_jobs(inp, out, args.suffix)
    if not jobs:
        sys.exit(f"No .wav files under {inp}")
    enhancer.enhance_files(jobs, args.chunk_sec, args.overlap_sec, batch_size=1)
    print(f"Done: {len(jobs)} files")


if __name__ == "__main__":
    main()
