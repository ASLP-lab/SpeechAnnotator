"""
FullSubNet 推理共享工具：模型加载 + 分块推理。

在 infer_single.py 和 infer_batch.py 之间共享。
"""

import os
import sys

import librosa
import numpy as np
import torch

FULLSUBNET_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, FULLSUBNET_ROOT)
sys.path.insert(0, os.path.join(FULLSUBNET_ROOT, "recipes", "dns_interspeech_2020"))

from audio_zen.acoustics.feature import stft, istft      # noqa: E402
from audio_zen.acoustics.mask import decompress_cIRM     # noqa: E402
from fullsubnet.model import Model                       # noqa: E402

ACOUSTIC_CONFIG = {
    "sr": 16000,
    "n_fft": 512,
    "win_length": 512,
    "hop_length": 256,
}

MODEL_CONFIG = {
    "num_freqs": 257,
    "look_ahead": 2,
    "sequence_model": "LSTM",
    "fb_num_neighbors": 0,
    "sb_num_neighbors": 15,
    "fb_output_activate_function": "ReLU",
    "sb_output_activate_function": False,
    "fb_model_hidden_size": 512,
    "sb_model_hidden_size": 384,
    "norm_type": "offline_laplace_norm",
    "num_groups_in_drop_band": 2,
    "weight_init": False,
}

# 分块推理参数：大于此阈值（STFT 帧数）启用分块
CHUNK_MAX_FRAMES = 20000  # ~85 秒音频，远小于 cuDNN LSTM 上限


def load_model(checkpoint_path: str, device: torch.device) -> Model:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = Model(**MODEL_CONFIG)
    state_dict = {k.replace("module.", ""): v for k, v in checkpoint["model"].items()}
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def load_and_prepare_audio(input_path: str) -> tuple:
    """加载音频，转为 16kHz 单声道。返回 (audio_16k_mono, original_sr)。"""
    audio, orig_sr = librosa.load(input_path, sr=None, mono=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=0)
    if orig_sr != ACOUSTIC_CONFIG["sr"]:
        audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=ACOUSTIC_CONFIG["sr"])
    return audio.astype(np.float32), orig_sr


@torch.no_grad()
def infer_segment(model: Model, audio_chunk: np.ndarray, device: torch.device) -> np.ndarray:
    """对一段短音频进行 full_band_cRM 推理（不分块）。"""
    n_fft = ACOUSTIC_CONFIG["n_fft"]
    hop_length = ACOUSTIC_CONFIG["hop_length"]
    win_length = ACOUSTIC_CONFIG["win_length"]

    t = torch.from_numpy(audio_chunk).unsqueeze(0).to(device)  # [1, T]

    noisy_mag, _, noisy_real, noisy_imag = stft(
        t, n_fft=n_fft, hop_length=hop_length, win_length=win_length
    )
    pred_crm = model(noisy_mag.unsqueeze(1))          # [1, 2, F, T]
    pred_crm = pred_crm.permute(0, 2, 3, 1)            # [1, F, T, 2]
    pred_crm = decompress_cIRM(pred_crm)

    enhanced_real = pred_crm[..., 0] * noisy_real - pred_crm[..., 1] * noisy_imag
    enhanced_imag = pred_crm[..., 1] * noisy_real + pred_crm[..., 0] * noisy_imag

    enhanced = istft(
        (enhanced_real, enhanced_imag),
        n_fft=n_fft, hop_length=hop_length, win_length=win_length,
        length=t.size(-1), input_type="real_imag",
    )
    return enhanced.detach().squeeze(0).cpu().numpy()


@torch.no_grad()
def infer_chunked(model: Model, audio: np.ndarray, device: torch.device,
                  chunk_seconds: float = 10.0) -> np.ndarray:
    """
    分块 + overlap-add 推理，用于超长音频避免 cuDNN LSTM 序列长度限制。

    每块 10 秒，50% 重叠，Hann 窗 fading。
    """
    sr = ACOUSTIC_CONFIG["sr"]
    chunk_len = int(chunk_seconds * sr)
    hop_len = chunk_len // 2
    total_len = len(audio)

    # 计算需要多少块
    n_chunks = max(1, int(np.ceil((total_len - chunk_len) / hop_len)) + 1)

    window = np.hanning(chunk_len).astype(np.float32)
    enhanced = np.zeros(total_len, dtype=np.float32)
    weight = np.zeros(total_len, dtype=np.float32)

    for i in range(n_chunks):
        start = i * hop_len
        end = min(start + chunk_len, total_len)

        # 取 chunk，不足则右侧零填充
        chunk = np.zeros(chunk_len, dtype=np.float32)
        actual_len = end - start
        chunk[:actual_len] = audio[start:end]

        # 推理
        enhanced_chunk = infer_segment(model, chunk, device)

        # Overlap-add
        enhanced[start:end] += enhanced_chunk[:actual_len] * window[:actual_len]
        weight[start:end] += window[:actual_len]

    # 归一化
    mask = weight > 1e-10
    enhanced[mask] /= weight[mask]
    return enhanced


@torch.no_grad()
def infer_full_band_crm(model: Model, audio: np.ndarray, device: torch.device) -> np.ndarray:
    """自适应推理：短音频直接推理，长音频自动分块。"""
    sr = ACOUSTIC_CONFIG["sr"]
    hop_length = ACOUSTIC_CONFIG["hop_length"]

    # 估算 STFT 帧数
    est_frames = int(len(audio) / hop_length) + 1

    if est_frames > CHUNK_MAX_FRAMES:
        return infer_chunked(model, audio, device)
    else:
        return infer_segment(model, audio, device)
