"""Model integrity tests use tiny local fixtures and do not download weights."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("model_downloads", ROOT / "scripts/download_models.py")
downloads = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(downloads)


class ModelDownloadTests(unittest.TestCase):
    def test_instruct_directory_name_cannot_hide_another_variant(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "Qwen3-Omni-30B-A3B-Instruct"
            root.mkdir()
            config = {"model_type": "qwen3_omni_moe", "thinker_config": {"hidden_size": 1}}
            (root / "config.json").write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "Instruct weights are required"):
                downloads.validate_omni_instruct(root)
            config.update(talker_config={"hidden_size": 1}, code2wav_config={"hidden_size": 1})
            (root / "config.json").write_text(json.dumps(config))
            downloads.validate_omni_instruct(root)

    def test_missing_shard_cannot_pass_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = {"name": "fixture", "required_files": ["config.json", "model.safetensors.index.json"]}
            (root / "config.json").write_text("{}")
            (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "part1.safetensors", "b": "part2.safetensors"}}))
            (root / "part1.safetensors").write_bytes(b"fixture")
            with self.assertRaisesRegex(ValueError, "Missing/empty model weight shard"):
                downloads.verify_download(model, root)
            (root / "part2.safetensors").write_bytes(b"fixture")
            downloads.verify_download(model, root)

    def test_individual_weight_hash_is_enforced(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "weight.pt"
            path.write_bytes(b"reference fixture")
            model = {"files": [{"local": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}]}
            downloads.verify_download(model, root)
            path.write_bytes(b"changed fixture")
            with self.assertRaisesRegex(ValueError, "mismatched"):
                downloads.verify_download(model, root)

    def test_model_list_works_without_hub_dependencies(self):
        result = subprocess.run([sys.executable, "-I", "-B", str(ROOT / "scripts/download_models.py"), "--list"], check=True, capture_output=True, text=True)
        self.assertIn("https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct", result.stdout)
        self.assertNotIn("Qwen3-Omni-30B-A3B-Thinking", result.stdout)
        self.assertIn("https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize", result.stdout)
        self.assertNotIn("VibeVoice", result.stdout)

    def test_release_selects_only_official_instruct(self):
        models = json.loads((ROOT / "configs/models.json").read_text())
        omni = [model for model in models if model["name"].startswith("Qwen3-Omni-")]
        self.assertEqual(len(omni), 1)
        self.assertEqual(omni[0]["repo_id"], "Qwen/Qwen3-Omni-30B-A3B-Instruct")
        self.assertEqual(omni[0]["checkpoint_variant"], "instruct")
        self.assertEqual(omni[0]["revision"], "26291f793822fb6be9555850f06dfe95f2d7e695")
        self.assertNotIn("reference_weight_metadata", omni[0])


if __name__ == "__main__":
    unittest.main()
