"""CLI 端到端：pipeline、replay 门限、发现页错误码、verify。"""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from twinweight.cli import main  # noqa: E402

SAMPLES = ROOT / "samples"
BOARDS = ROOT / "boards"


class CliTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.build = Path(self.tmp.name) / "build"

    def tearDown(self):
        self.tmp.cleanup()

    def run_cli(self, argv):
        buf = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
            code = main(argv)
        return code, buf.getvalue(), err.getvalue()

    def test_pipeline_writes_reports_and_ok(self):
        code, out, err = self.run_cli([
            "--build-dir", str(self.build),
            "--samples-dir", str(SAMPLES),
            "--boards-dir", str(BOARDS),
            "pipeline",
        ])
        self.assertEqual(code, 0, msg=err)
        report = json.loads((self.build / "pipeline-report.json").read_text())
        self.assertTrue(report["ok"])
        self.assertTrue(report["expected_split_observed"])
        self.assertTrue((self.build / "qualification.json").exists())
        self.assertTrue((self.build / "release-plan.json").exists())
        self.assertTrue((self.build / "concurrent-report.json").exists())
        self.assertTrue((self.build / "edge-report.json").exists())
        self.assertTrue((self.build / "demo-report.json").exists())

    def test_replay_supported_and_gate_exit_code(self):
        self.run_cli([
            "--build-dir", str(self.build),
            "--samples-dir", str(SAMPLES),
            "--boards-dir", str(BOARDS),
            "pipeline",
        ])
        code, out, err = self.run_cli([
            "--build-dir", str(self.build),
            "replay", "-a", "W20", "-d", "transpose",
        ])
        self.assertEqual(code, 0, msg=err)
        self.assertIn("weight identity: W20 sha256=", out)
        receipts = list((self.build / "receipts").glob("*.json"))
        self.assertTrue(receipts)
        receipt = json.loads(receipts[-1].read_text())
        self.assertTrue(receipt["caller_identity"]["verifiable"])
        self.assertEqual(len(receipt["caller_identity"]["weight_sha256"]), 64)

        # W21 反向无凭据 -> 退出码 12（量化门限类别）。
        code, out, err = self.run_cli([
            "--build-dir", str(self.build),
            "replay", "-a", "W21", "-d", "transpose",
        ])
        self.assertEqual(code, 12)
        self.assertIn("calibration_gate_failed", err)

        # 显式放行单方向能力（W21 forward 凭据存在）。
        code, out, err = self.run_cli([
            "--build-dir", str(self.build),
            "replay", "-a", "W21", "-d", "forward", "--allow-unqualified",
        ])
        self.assertEqual(code, 0, msg=err)

    def test_discovery_corruption_exit_code(self):
        good = (BOARDS / "board_diagnostic.json").read_text(encoding="utf-8")
        bad = self.build / "truncated-discovery.json"
        bad.parent.mkdir(parents=True, exist_ok=True)
        bad.write_text(good[: len(good) // 2], encoding="utf-8")
        code, out, err = self.run_cli(["discover", "--page", str(bad)])
        self.assertEqual(code, 10)
        self.assertIn("discovery_page_invalid", err)

    def test_verify_identity(self):
        self.run_cli([
            "--build-dir", str(self.build),
            "--samples-dir", str(SAMPLES),
            "--boards-dir", str(BOARDS),
            "build",
        ])
        code, out, err = self.run_cli(["--build-dir", str(self.build), "verify", "-a", "W20"])
        self.assertEqual(code, 0, msg=err)
        self.assertIn("制品身份核对通过: W20", out)
        self.assertIn("sha256 =", out)

    def test_check_samples(self):
        code, out, err = self.run_cli([
            "--samples-dir", str(SAMPLES), "check-samples",
        ])
        self.assertEqual(code, 0, msg=err)
        self.assertIn("packed_rows", out)
        self.assertIn("x_wide", out)


if __name__ == "__main__":
    unittest.main()
