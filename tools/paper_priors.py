"""Run the original Emotion2vec and BEATs-SED priors on original audio segments."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys
import subprocess
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.common import MODEL_ROOT, read_jsonl, write_jsonl
from tools.manifest_runtime import load_jobs

def infer_emotions(records):
    from funasr import AutoModel
    model = AutoModel(model=os.environ.get("EMOTION2VEC_MODEL",
        str(MODEL_ROOT / "emotion2vec_plus_large")), disable_update=True)
    results = []
    for record in records:
        # The original waveform, not denoised_wav, carries affective evidence.
        prediction = model.generate(record["wav"], output_dir=None,
            granularity="utterance", extract_embedding=False)
        if not prediction or not prediction[0].get("scores"):
            raise RuntimeError(f"Emotion2vec produced no scores: {record['key']}")
        labels, scores = prediction[0]["labels"], prediction[0]["scores"]
        index = max(range(len(scores)), key=scores.__getitem__)
        results.append({"audio_id": record["key"], "key": record["key"],
                        "wav": record["wav"], "emotion": labels[index],
                        "emotion_score": float(scores[index])})
    return results

def infer_events(records):
    # These modules are the original PretrainedSED BEATs implementation.
    sys.path.insert(0, str(ROOT / "tools/sed"))
    import torch
    from data_util.audioset_classes import as_strong_train_classes
    from helpers.encode import ManyHotEncoder
    from models.beats.BEATs_wrapper import BEATsWrapper
    from models.prediction_wrapper import PredictionsWrapper
    from inference import run_inference_on_audio
    device = torch.device(os.environ.get("SED_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))
    model = PredictionsWrapper(BEATsWrapper(), checkpoint=None)
    checkpoint = Path(os.environ.get("SED_CHECKPOINT",
        MODEL_ROOT / "PretrainedSED/BEATs_strong_1.pt"))
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    model = model.to(device).eval()
    human = set(json.loads((ROOT / "configs/sed_human_labels.json").read_text()))
    threshold = float(os.environ.get("SED_THRESHOLD", "0.5"))
    results = []
    for record in records:
        encoder = ManyHotEncoder(as_strong_train_classes, audio_len=0)
        _, _, decoded, duration = run_inference_on_audio(model, record["wav"],
            device, encoder, sample_rate=16000, segment_duration=10,
            median_filter=9, thresholds=[threshold])
        events = decoded[threshold].to_dict(orient="records")
        para = [event for event in events if event["event_label"] in human]
        background = [event for event in events if event["event_label"] not in human]
        results.append({"key": record["key"], "audio_path": record["wav"],
            "text": record.get("text", ""), "speaker": record.get("speaker", ""),
            "segment_start": record.get("start"), "segment_end": record.get("end"),
            "audio_length_seconds": duration, "threshold": threshold,
            "Paralingustic": para, "Backgroundsound": background})
    return results

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--model", choices=["both", "emotion2vec", "sed"], required=True)
    args = parser.parse_args()
    if args.model == "both":
        for name, variable in [("emotion2vec", "EMOTION_PYTHON"), ("sed", "SED_PYTHON")]:
            subprocess.run([os.environ.get(variable, sys.executable), str(Path(__file__).resolve()),
                "--model", name, "--manifest", str(args.manifest),
                "--output-root", str(args.output_root)], check=True)
        return
    jobs = load_jobs(args.manifest.resolve(), args.output_root.resolve())
    filename = "emotion2vec.jsonl" if args.model == "emotion2vec" else "pretrained_sed.jsonl"
    records, ownership = [], []
    for job in jobs:
        path = job.output_dir / "segments.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"Stage 3 output missing: {path}")
        segments = read_jsonl(path)
        records.extend(segments)
        ownership.extend([job] * len(segments))
    infer = infer_emotions if args.model == "emotion2vec" else infer_events
    predictions = infer(records) if records else []
    if len(predictions) != len(records):
        raise RuntimeError(f"{args.model}: incomplete predictions")
    by_job = {job.output_dir: [] for job in jobs}
    for job, record in zip(ownership, predictions):
        by_job[job.output_dir].append(record)
    for job in jobs:
        # Only write completed job outputs; no false success marker on model failure.
        write_jsonl(by_job[job.output_dir], job.output_dir / filename)
    print(f"{args.model}: {len(predictions)} original-audio segments")

if __name__ == "__main__":
    main()
