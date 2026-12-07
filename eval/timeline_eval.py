"""Character-level Timeline-Eval: CER, cpCER, and time-constrained cpCER."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import unicodedata
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.segment_tools import load_segments_from_file

def characters(text):
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    return [char for char in text if not char.isspace() and unicodedata.category(char)[0] not in "PZ"]

def timeline(path, horizon=None):
    if not Path(path).is_file():
        return []
    records = []
    for item in load_segments_from_file(Path(path), skip_invalid=False):
        chars = characters(item["Content"])
        start, end = float(item["Start"]), float(item["End"])
        if end <= start or not chars:
            continue
        if horizon is not None:
            if start >= horizon:
                continue
            if end > horizon:
                # Uniform character timings, clipped to the common reference range.
                keep = sum(start+(i+0.5)*(end-start)/len(chars) < horizon for i in range(len(chars)))
                chars = chars[:keep]
                end = min(end,horizon)
        if chars:
            records.append({"start_time": start, "end_time": end,
                "speaker": str(item["Speaker"]), "words": " ".join(chars)})
    return records

def score_timeline(reference, hypothesis, collar=0.25):
    from meeteval.wer.wer.siso import siso_word_error_rate
    from meeteval.wer.wer.cp import cp_word_error_rate
    from meeteval.wer.wer.time_constrained import time_constrained_minimum_permutation_word_error_rate
    from meeteval.io import SegLST
    ref, hyp = SegLST(reference), SegLST(hypothesis)
    text = lambda rows: " ".join(row["words"] for row in sorted(rows,key=lambda row:row["start_time"]))
    cer = siso_word_error_rate(text(reference),text(hypothesis))
    cp = cp_word_error_rate(ref,hyp)
    tcp = time_constrained_minimum_permutation_word_error_rate(ref,hyp,collar=collar,
        reference_pseudo_word_level_timing="character_based",
        hypothesis_pseudo_word_level_timing="character_based")
    return {name:asdict(value) for name,value in [("CER",cer),("cpCER",cp),("tcpCER",tcp)]}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--ref",type=Path)
    group.add_argument("--manifest",type=Path)
    parser.add_argument("--hyp",type=Path)
    parser.add_argument("--prediction-root",type=Path)
    parser.add_argument("--collar",type=float,default=0.25)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    if args.ref:
        if not args.hyp:parser.error("--ref requires --hyp")
        pairs=[(args.ref.stem,args.ref,args.hyp)]
    else:
        if not args.prediction_root:parser.error("--manifest requires --prediction-root")
        items=json.loads(args.manifest.read_text())
        pairs=[]
        for item in items:
            reference=Path(item["new_json_path"])
            if not reference.is_absolute():reference=args.manifest.parent/reference
            name=Path(item["new_audio_path"]).stem
            pairs.append((name,reference,args.prediction_root/name/"segments.jsonl"))
    results={}
    for name,reference,prediction in pairs:
        ref=timeline(reference)
        if not ref:raise ValueError(f"No reference speech: {reference}")
        horizon=max(row["end_time"] for row in ref)
        try:
            hyp=timeline(prediction,horizon)
        except (ValueError,TypeError,KeyError):
            hyp=[]
        results[name]=score_timeline(ref,hyp,args.collar)
    overall={}
    for name in ("CER","cpCER","tcpCER"):
        errors=sum(result[name]["errors"] for result in results.values())
        length=sum(result[name]["length"] for result in results.values())
        overall[name]={"errors":errors,"length":length,"error_rate":errors/length if length else None}
    report={"protocol":"SA-Eval Timeline-Eval","unit":"character","collar_seconds":args.collar,
        "timing":"uniform character interpolation within segment boundaries",
        "aggregation":"corpus character counts","overall":overall,"recordings":results}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2,default=str)+"\n")
    print(json.dumps(overall,ensure_ascii=False,indent=2))

if __name__ == "__main__":
    main()
