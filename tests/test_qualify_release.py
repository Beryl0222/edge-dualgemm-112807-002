"""校准凭据、分裂发布决策、接单固定制品与单方向重放测试。"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from twinweight.artifact import ArtifactStore, compile_from_capture  # noqa: E402
from twinweight.errors import CalibrationGateError  # noqa: E402
from twinweight.model import FORWARD, TRANSPOSE, GroupBound, WeightArtifact  # noqa: E402
from twinweight.codec import pack_nibbles  # noqa: E402
from twinweight.pipeline import load_boards_dir, qualify_all  # noqa: E402
from twinweight.release import JobDispatcher, decide_release, write_json  # noqa: E402
from twinweight.samples import load_capture, load_tensor  # noqa: E402

SAMPLES = ROOT / "samples"
BOARDS = ROOT / "boards"


class QualifyReleaseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cap = load_capture(SAMPLES / "capture.json")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.build = Path(cls.tmp.name) / "build"
        cls.store = ArtifactStore(cls.build)
        for label in ("W20", "W21"):
            art = compile_from_capture(cls.cap, label, SAMPLES)
            cls.store.put(art)
            cls.store.write_pointer(label, art)
        cls.w20_sha = cls.store.read_pointer("W20")["sha256"]
        cls.w21_sha = cls.store.read_pointer("W21")["sha256"]
        cls.specs, cls.errors = load_boards_dir(BOARDS, cls.cap)
        cls.qual = qualify_all(
            cls.cap, SAMPLES, cls.store, cls.specs,
            credentials_dir=cls.build / "credentials",
        )
        write_json(cls.build / "qualification.json", cls.qual)
        cls.plan = decide_release(cls.qual, preferred_label="W20")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_credentials_match_synthetic_split(self):
        w20 = self.qual["artifacts"]["W20"]["directions"]
        w21 = self.qual["artifacts"]["W21"]["directions"]
        self.assertTrue(w20[FORWARD]["accepted"])
        self.assertTrue(w20[TRANSPOSE]["accepted"])
        self.assertLess(w20[FORWARD]["metric_max_abs_error"], 0.15)
        self.assertLess(w20[TRANSPOSE]["metric_max_abs_error"], 0.018)
        self.assertTrue(w21[FORWARD]["accepted"])
        self.assertAlmostEqual(w21[FORWARD]["metric_max_abs_error"], 0.046, delta=1e-9)
        self.assertFalse(w21[TRANSPOSE]["accepted"])
        self.assertEqual(w21[TRANSPOSE]["reject_reason"], "calibration_error_exceeded")
        self.assertGreater(w21[TRANSPOSE]["metric_max_abs_error"], 0.018)
        # 凭据携带可核对身份与板卡发现页摘要。
        self.assertEqual(
            w21[TRANSPOSE]["artifact_sha256"],
            self.qual["artifacts"]["W21"]["identity"]["sha256"],
        )
        self.assertTrue(w21[TRANSPOSE]["board"]["discovery_sha256"])
        # 观测分带编号原样保留（行带 1/4，列带 8/4）。
        band_ids_tr = {b["band_id"] for b in w21[TRANSPOSE]["band_evidence"]}
        self.assertEqual(band_ids_tr, {8, 4})
        band_ids_f = {b["band_id"] for b in w20[FORWARD]["band_evidence"]}
        self.assertEqual(band_ids_f, {1, 4})
        # 凭据文件落盘。
        for label in ("W20", "W21"):
            for d in (FORWARD, TRANSPOSE):
                self.assertTrue((self.build / "credentials" / f"{label}-{d}.json").exists())

    def test_release_keeps_old_paired_release_with_separate_credentials(self):
        self.assertEqual(self.plan["decision"], "keep_paired_release")
        self.assertEqual(self.plan["production"]["paired_release"], "W20")
        # 身份以资格报告/接单时为准；其它用例可能改写标签指针。
        self.assertEqual(self.plan["production"]["artifact_sha256"], self.w20_sha)
        cand = self.plan["candidate"]
        self.assertEqual(cand["label"], "W21")
        self.assertEqual(cand["sha256"], self.w21_sha)
        self.assertTrue(cand["forward_deliverable"])
        self.assertFalse(cand["transpose_deliverable"])
        self.assertIn("旧的成对发布", self.plan["fallback"])

    def test_job_pins_artifact_at_acceptance_survives_switch(self):
        x = load_tensor("x_class", SAMPLES).array
        dispatcher = JobDispatcher(self.store, qualification=self.qual)
        ticket_old = dispatcher.submit(FORWARD, x, label="W20",
                                       input_ref={"name": "x_class"})
        sha_w20 = ticket_old.artifact_sha256
        self.assertEqual(ticket_old.status, "accepted")
        # 切换生产成对发布到 W21（内容寻址库中两份制品都在）。
        self.store.set_current_pair("W21")
        ticket_new = dispatcher.submit(FORWARD, x, label="W21")
        self.assertEqual(ticket_new.artifact_sha256, self.w21_sha)
        self.assertEqual(ticket_old.artifact_sha256, self.w20_sha)
        # 已接单旧票据仍按接单时固定的 W20 摘要从内容库加载执行。
        result = dispatcher.run(ticket_old, x, self.specs[FORWARD])
        self.assertEqual(result.artifact_sha256, sha_w20)
        art_w20 = compile_from_capture(self.cap, "W20", SAMPLES)
        from twinweight.workspace import plan_direction
        plan = plan_direction(FORWARD, self.specs[FORWARD], x.shape[0], 9, 11)
        from twinweight.kernel import run_direction, Meter
        expected = run_direction(art_w20, x, FORWARD, plan, meter=Meter())
        np.testing.assert_array_equal(result.y, expected.y)
        # 切换后的新工单使用 W21，结果不同（证明固定的是各自接单身份）。
        result_new = dispatcher.run(ticket_new, x, self.specs[FORWARD])
        self.assertEqual(result_new.artifact_sha256, self.w21_sha)
        self.assertFalse(np.allclose(result.y, result_new.y))

    def test_board_group_boundary_gate(self):
        from dataclasses import replace

        from twinweight.calibrate import calibrate_direction

        art = compile_from_capture(self.cap, "W20", SAMPLES)
        x = load_tensor("x_recon", SAMPLES).array
        raw = load_tensor("raw_reference", SAMPLES).array
        bands = self.cap["calibration"]["col_groups"]
        # 板端只接受另一套 K 边界 -> 该方向凭据被能力闸门拒绝（不是损坏）。
        bad_board = replace(
            self.specs[TRANSPOSE],
            accepted_group_boundaries=((0, 5), (5, 11)),
        )
        cred = calibrate_direction(art, TRANSPOSE, x, raw, bad_board, bands)
        self.assertFalse(cred.accepted)
        self.assertEqual(cred.reject_reason, "group_boundary_unsupported")
        self.assertEqual(cred.error["code"], "group_boundary_unsupported")
        # 随仓库发布的发现页边界与 group_k 完全一致 -> 检查通过。
        ok_cred = calibrate_direction(
            art, TRANSPOSE, x, raw, self.specs[TRANSPOSE], bands
        )
        self.assertTrue(ok_cred.accepted)
        self.assertTrue(ok_cred.workspace["group_boundary_check"]["ok"])

    def test_replay_accepts_supported_single_direction_artifact(self):
        # 构造一个只在 transpose 方向有凭据的“单方向制品”。
        n, k = 2, 3
        page = pack_nibbles(np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int16))
        art = WeightArtifact(
            "SINGLE-TR", (n, k),
            [GroupBound(0, k, 0, 1.0)],
            page,
            np.ones((n, k), dtype=bool),
        )
        with tempfile.TemporaryDirectory() as td:
            store = ArtifactStore(td)
            store.put(art)
            store.write_pointer("SINGLE-TR", art)
            qual = {"artifacts": {"SINGLE-TR": {"directions": {
                TRANSPOSE: {"accepted": True, "reject_reason": None},
                FORWARD: {"accepted": False,
                           "reject_reason": "calibration_error_exceeded"},
            }}}}
            disp = JobDispatcher(store, qualification=qual)
            xt = np.ones((1, n), dtype=np.int16)
            ticket = disp.submit(TRANSPOSE, xt, label="SINGLE-TR",
                                 require_credential=True)
            self.assertEqual(ticket.artifact_sha256, art.artifact_sha256)
            self.assertTrue(ticket.artifact_sha256)  # 身份可核对
            with self.assertRaises(CalibrationGateError):
                disp.submit(FORWARD, np.ones((1, k), dtype=np.int16),
                            label="SINGLE-TR", require_credential=True)


if __name__ == "__main__":
    unittest.main()
