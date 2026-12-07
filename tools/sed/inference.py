# Release adaptation: original BEATs inference function only.
import librosa
import torch
from helpers.decode import batched_decode_preds

def run_inference_on_audio(model, audio_path, device, encoder, sample_rate=16_000,
                           segment_duration=10, median_filter=9, thresholds=(0.1, 0.2, 0.5)):
    """
    Run SED inference on a single audio file.
    Returns: (scores_raw, scores_postprocessed, decoded_predictions) for this audio.
    """
    segment_samples = segment_duration * sample_rate

    # load audio
    (waveform, _) = librosa.core.load(audio_path, sr=sample_rate, mono=True)
    waveform = torch.from_numpy(waveform[None, :]).to(device)
    waveform_len = waveform.shape[1]
    audio_len = waveform_len / sample_rate

    # update encoder with this audio's length
    encoder.audio_len = audio_len

    # split into 10-second chunks
    num_chunks = waveform_len // segment_samples + (waveform_len % segment_samples != 0)
    all_predictions = []

    for i in range(num_chunks):
        start_idx = i * segment_samples
        end_idx = min((i + 1) * segment_samples, waveform_len)
        waveform_chunk = waveform[:, start_idx:end_idx]

        if waveform_chunk.shape[1] < segment_samples:
            pad_size = segment_samples - waveform_chunk.shape[1]
            waveform_chunk = torch.nn.functional.pad(waveform_chunk, (0, pad_size))

        with torch.no_grad():
            mel = model.mel_forward(waveform_chunk)
            y_strong, _ = model(mel)

        all_predictions.append(y_strong)

    y_strong = torch.cat(all_predictions, dim=2)
    y_strong = torch.sigmoid(y_strong)

    scores_raw, scores_postprocessed, decoded_predictions = batched_decode_preds(
        y_strong.float(),
        [audio_path],
        encoder,
        median_filter=median_filter,
        thresholds=thresholds,
    )

    return scores_raw, scores_postprocessed, decoded_predictions, audio_len
