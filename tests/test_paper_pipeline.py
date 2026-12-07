"""Functional CPU checks for the paper pipeline and evaluation protocol."""
import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.manifest_runtime import load_jobs
from tools.segment_tools import normalize_segment_record
from tools.run_pipeline import TextServer, paper_commands

SPEC = importlib.util.spec_from_file_location("paper_eval", ROOT / "eval/Eval_pipeline/eval_transcript.py")
evaluation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluation)

class PaperPipelineTests(unittest.TestCase):
    def test_prior_stage_is_between_features_and_planning(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            commands = paper_commands(list(range(1,13)), root/"manifest.json",
                                      root/"outputs", False, TextServer(root))
        self.assertEqual([stage for stage, _ in commands], list(range(1,13)))
        self.assertIn("--model", commands[5][1])
        self.assertIn("both", commands[5][1])
        self.assertNotIn("vibevoice", str(commands).lower())
        self.assertNotIn("qwen3_asr", str(commands).lower())

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is required for media decoding")
    def test_compressed_inputs_keep_unique_ids_and_reference_timestamps(self):
        import numpy as np
        import soundfile as sf
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            wav = root/"source.wav"
            sf.write(wav, np.sin(np.arange(16000)*0.1)*0.05,16000)
            items = []
            for extension in ("mp3","m4a"):
                path = root/f"recording_{extension}.{extension}"
                subprocess.run(["ffmpeg","-v","error","-y","-i",str(wav),str(path)],check=True)
                items.append({"new_audio_path":path.name})
            manifest = root/"manifest.json"
            manifest.write_text(json.dumps(items))
            jobs = load_jobs(manifest, root/"output")
            self.assertEqual([job.audio.stem for job in jobs],["recording_mp3","recording_m4a"])
            for job in jobs:
                info = sf.info(job.audio)
                self.assertEqual(info.samplerate,16000)
                self.assertGreater(info.frames,15000)

    def test_long_reference_times_and_distinct_speakers(self):
        normalized = []
        for speaker in ("spk_00","spk_01"):
            normalized.append(normalize_segment_record({"start_time":"1200.500",
                "end_time":"1201.500","speaker_id":speaker,"text":"test"}))
        self.assertEqual(normalized[0]["Start"],1200.5)
        self.assertNotEqual(normalized[0]["Speaker"],normalized[1]["Speaker"])

    def test_missing_recordings_and_fields_remain_in_denominator(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            gt = root/"ref.json"
            reference = {"start_time":"0.000","end_time":"1.000",
                         "gender":"男声","age":"青年","background_sound":"无"}
            gt.write_text(json.dumps({"audio_segments":[reference]}))
            manifest = root/"manifest.json"
            manifest.write_text(json.dumps([{"new_audio_path":"recording.wav",
                                             "new_json_path":"ref.json"}]))
            args = argparse.Namespace(model_output_dir=str(root/"missing"),
                gt_dir=str(manifest),limit_samples=0,time_tolerance_ms=10)
            samples = evaluation.load_data(args)
            items, raw = evaluation.collect_items(samples,["gender","age","background_sound"])
            self.assertEqual(items,[])
            self.assertEqual(len(raw),3)
            scores = {key:dict(value) for key,value in raw.items()}
            report = evaluation.aggregate(samples,scores,["gender","age","background_sound"])
            self.assertEqual(report["overall_score"],0.0)
            self.assertEqual(report["field_scores"]["gender"]["count"],1)

    def test_timeline_penalizes_time_shift_without_dropping_speech(self):
        from eval.timeline_eval import score_timeline
        reference=[{"start_time":0.0,"end_time":1.0,"speaker":"ref","words":"你 好"}]
        shifted=[{"start_time":10.0,"end_time":11.0,"speaker":"hyp","words":"你 好"}]
        scores=score_timeline(reference,shifted,0.25)
        self.assertEqual(scores["CER"]["errors"],0)
        self.assertEqual(scores["cpCER"]["errors"],0)
        self.assertGreater(scores["tcpCER"]["errors"],0)

    def test_null_labels_scored_and_one_to_one_matching(self):
        ref=[{"start_time":"1200.000","end_time":"1201.000","gender":"男声"}]
        pred=[{"start_time":1200000,"end_time":1201000,"gender":"male"},
              {"start_time":1200000,"end_time":1201000,"gender":"male"}]
        args=argparse.Namespace(time_tolerance_ms=10)
        pairs=evaluation.match_segments(pred,ref,args)
        self.assertEqual(len(pairs),1)
        self.assertEqual(evaluation.canonicalize("background_sound","none"),"无")
        self.assertEqual(evaluation.canonicalize("gender","male"),"男声")

if __name__ == "__main__":
    unittest.main()
