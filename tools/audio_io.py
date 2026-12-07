"""Decode media consistently before enhancement, segmentation, or inference."""
from __future__ import annotations
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

def prepare_audio(source: Path, destination: Path) -> Path:
    """Keep WAV inputs unchanged; decode compressed inputs without resampling."""
    source = source.resolve()
    if source.suffix.lower() == ".wav":
        return source
    if not shutil.which("ffmpeg"):
        raise RuntimeError("FFmpeg is required for compressed audio (MP3/M4A/etc.).")
    fingerprint = {"source": str(source), "bytes": source.stat().st_size,
                   "mtime_ns": source.stat().st_mtime_ns}
    marker = destination.with_suffix(".source.json")
    if destination.is_file() and marker.is_file():
        if json.loads(marker.read_text()) == fingerprint and destination.stat().st_size > 44:
            return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".wav", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        result = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(source),
             "-map", "0:a:0", "-vn", "-c:a", "pcm_f32le", str(temporary)],
            text=True, capture_output=True)
        if result.returncode:
            raise RuntimeError(f"FFmpeg cannot decode {source.name}: {result.stderr.strip()}")
        if temporary.stat().st_size <= 44:
            raise RuntimeError(f"No audio decoded from {source.name}")
        temporary.replace(destination)
        marker.write_text(json.dumps(fingerprint, indent=2) + "\n")
    finally:
        temporary.unlink(missing_ok=True)
    return destination

def read_audio(source: Path, cache_dir: Path | None = None, sample_rate: int | None = None):
    import numpy as np
    import soundfile as sf
    source = Path(source)
    if source.suffix.lower() != ".wav":
        if cache_dir is None:
            with tempfile.TemporaryDirectory(prefix="speechannotator-audio-") as temporary:
                return read_audio(prepare_audio(source, Path(temporary) / "decoded.wav"),
                                  sample_rate=sample_rate)
        source = prepare_audio(source, Path(cache_dir) / "decoded.wav")
    audio, rate = sf.read(str(source), dtype="float32", always_2d=True)
    if not len(audio):
        raise ValueError(f"Empty audio: {source}")
    audio = audio.mean(axis=1)
    if sample_rate and rate != sample_rate:
        import scipy.signal
        import math
        divisor = math.gcd(rate, sample_rate)
        audio = scipy.signal.resample_poly(audio, sample_rate // divisor, rate // divisor)
        rate = sample_rate
    if not np.isfinite(audio).all():
        raise ValueError(f"Non-finite audio: {source}")
    return np.asarray(audio, dtype=np.float32), rate
