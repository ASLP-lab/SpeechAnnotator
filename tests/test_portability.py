"""Small CPU tests for release-specific behavior; model inference is separate."""
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch, MagicMock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.preflight import validate_manifest
from tools.process_utils import stop_process_group
from tools.run_pipeline import TextServer


class PortabilityTests(unittest.TestCase):
    def test_source_archive_keeps_sed_model_code_without_weights(self):
        with tempfile.TemporaryDirectory() as temp:
            subprocess.run([sys.executable, str(ROOT / "scripts/package_release.py"),
                            "--output-dir", temp], check=True, capture_output=True)
            with tarfile.open(Path(temp) / "audio-annotation-pipeline-source.tar.gz") as archive:
                members = {Path(member.name).relative_to("audio-annotation-pipeline")
                           for member in archive.getmembers()}
            for source in (ROOT / "tools/sed/models").rglob("*.py"):
                self.assertIn(source.relative_to(ROOT), members)
            self.assertIn(Path("tools/sed/models/beats/BEATs.py"), members)
            self.assertIn(Path("tools/fullsubnet/infer_utils.py"), members)
            self.assertFalse(any(path.parts[0] == "models" or
                                 path.suffix in {".pt", ".onnx", ".safetensors", ".ckpt"}
                                 for path in members))

    def test_launcher_environment_disables_user_site(self):
        env = {**os.environ, "PYTHONNOUSERSITE": "0"}
        env.pop("OMNI_PYTHON", None)
        result = subprocess.run(["bash", "-c", 'source "$1"; printf %s "$PYTHONNOUSERSITE"', "bash", str(ROOT / "scripts/runtime_env.sh")], env=env, check=True, text=True, capture_output=True)
        self.assertEqual(result.stdout, "1")

    def test_resource_archive_cannot_escape_destination(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "payload.txt"
            source.write_text("invalid archive")
            archive = root / "bad.tar.gz"
            with tarfile.open(archive, "w:gz") as tar:
                tar.add(source, arcname="../escape")
            result = subprocess.run([sys.executable, str(ROOT / "scripts/install_resources.py"), str(archive), "--destination", str(root / "resources")], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Unexpected archive member", result.stderr)
            self.assertFalse((root / "escape").exists())

    def test_relative_manifest_and_duplicate_basename(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "sample.wav").touch()
            (root / "sample.json").write_text(json.dumps({"audio_segments": [{"text": "test"}]}))
            manifest = root / "manifest.json"
            item = {"new_audio_path": "sample.wav", "new_json_path": "sample.json"}
            manifest.write_text(json.dumps([item]))
            self.assertEqual(len(validate_manifest(manifest, True)), 1)
            manifest.write_text(json.dumps([item, item]))
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                validate_manifest(manifest)

    def test_existing_service_is_untouched(self):
        # Simulate an occupied port; no permission to open a real socket is needed.
        service = MagicMock()
        service.__enter__.return_value.connect_ex.return_value = 0
        with tempfile.TemporaryDirectory() as temp, patch("tools.run_pipeline.socket.socket", return_value=service):
            server = TextServer(Path(temp))
            with self.assertRaisesRegex(RuntimeError, "occupied"):
                server.start()
            server.stop()
            self.assertIsNone(server.proc)

    def test_cleanup_only_stops_owned_group(self):
        owned = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
        unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
        try:
            stop_process_group(owned, timeout=1)
            self.assertIsNotNone(owned.poll())
            self.assertIsNone(unrelated.poll())
        finally:
            stop_process_group(unrelated, timeout=1)

    def test_dry_run_uses_release_and_no_vox(self):
        with tempfile.TemporaryDirectory() as temp:
            subprocess.run([sys.executable, str(ROOT / "scripts/make_smoke_fixture.py"), "--output", temp], check=True, capture_output=True)
            env = {**os.environ, "EVAL_MODE": "1", "MANIFEST": str(Path(temp) / "manifest.json")}
            result = subprocess.run([sys.executable, str(ROOT / "tools/run_pipeline.py"), "--dry-run"], env=env, check=True, text=True, capture_output=True, cwd="/tmp")
            self.assertIn("--stage 3", result.stdout)
            self.assertIn("--stage 12", result.stdout)
            self.assertNotIn("--stage 6 ", result.stdout)
            self.assertIn("--stage 1 ", result.stdout)
            self.assertNotIn("--stage 2 ", result.stdout)
            self.assertNotIn("--stage 4 ", result.stdout)
            self.assertIn("--model both", result.stdout)


if __name__ == "__main__":
    unittest.main()
