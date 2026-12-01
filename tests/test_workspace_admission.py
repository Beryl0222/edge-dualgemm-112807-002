"""工作区规划、计量上界、单板/共享准入与并发账本测试。"""
import sys
import threading
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from twinweight.artifact import ArtifactStore, compile_from_capture  # noqa: E402
from twinweight.boards import BoardSpec, load_discovery_page  # noqa: E402
from twinweight.errors import ResourceAdmissionError, exit_code_for  # noqa: E402
from twinweight.kernel import Meter, run_direction  # noqa: E402
from twinweight.model import FORWARD, TRANSPOSE  # noqa: E402
from twinweight.samples import load_capture, load_tensor  # noqa: E402
from twinweight.workspace import (  # noqa: E402
    Meter as WsMeter,
    WorkspaceLedger,
    phase_peak_bytes,
    plan_direction,
    plan_pair,
)

SAMPLES = ROOT / "samples"
BOARDS = ROOT / "boards"


class PlanBoundTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cap = load_capture(SAMPLES / "capture.json")
        cls.bc = load_discovery_page(BOARDS / "board_class.json")
        cls.bd = load_discovery_page(BOARDS / "board_diagnostic.json")
        cls.xc = load_tensor("x_class", SAMPLES).array
        cls.xr = load_tensor("x_recon", SAMPLES).array
        cls.art = compile_from_capture(cls.cap, "W20", SAMPLES)

    def test_sample_plans_fit_board_limits_and_meter(self):
        for direction, board, x in (
            (FORWARD, self.bc, self.xc),
            (TRANSPOSE, self.bd, self.xr),
        ):
            plan = plan_direction(direction, board, x.shape[0], 9, 11)
            self.assertLessEqual(plan.peak_bytes, board.scratch_bytes)
            meter = Meter()
            res = run_direction(self.art, x, direction, plan, meter=meter)
            self.assertLessEqual(res.workspace_peak_bytes, plan.peak_bytes)
            self.assertLessEqual(res.workspace_peak_bytes, board.scratch_bytes)
            self.assertEqual(meter.live_bytes, 0)  # 所有暂存已释放

    def test_board_capacity_rejection_is_structured(self):
        tiny = BoardSpec("TINY", "test", FORWARD, row_tile=3, col_tile=4,
                         scratch_bytes=16, max_abs_error=1.0)
        with self.assertRaises(ResourceAdmissionError) as ctx:
            plan_direction(FORWARD, tiny, 5, 9, 11)
        self.assertEqual(ctx.exception.code, "resource_unavailable")
        self.assertEqual(ctx.exception.details["scope"], "board")
        self.assertGreater(ctx.exception.details["required_bytes"], 16)

    def test_shared_pair_fits_512_and_joint_plan(self):
        pair = plan_pair(
            {FORWARD: self.bc, TRANSPOSE: self.bd},
            {FORWARD: 5, TRANSPOSE: 3},
            9, 11, self.cap["shared_scratch_bytes"],
        )
        total = pair[FORWARD].peak_bytes + pair[TRANSPOSE].peak_bytes
        self.assertLessEqual(total, self.cap["shared_scratch_bytes"])
        self.assertLessEqual(pair[FORWARD].peak_bytes, self.bc.scratch_bytes)
        self.assertLessEqual(pair[TRANSPOSE].peak_bytes, self.bd.scratch_bytes)

    def test_shared_budget_rejection(self):
        # 预算小到两个方向 bt=1 也放不下。
        with self.assertRaises(ResourceAdmissionError) as ctx:
            plan_pair(
                {FORWARD: self.bc, TRANSPOSE: self.bd},
                {FORWARD: 5, TRANSPOSE: 3},
                9, 11, shared_bytes=1,
            )
        self.assertEqual(ctx.exception.details["scope"], "shared")

    def test_ledger_reserve_and_release(self):
        ledger = WorkspaceLedger(512)
        r1 = ledger.reserve(FORWARD, 260, board_limit_bytes=384)
        self.assertEqual(ledger.used_bytes, 260)
        r2 = ledger.reserve(TRANSPOSE, 240, board_limit_bytes=320)
        self.assertEqual(ledger.peak_used_bytes, 500)
        with self.assertRaises(ResourceAdmissionError):
            ledger.reserve(FORWARD, 64)  # 500+64 > 512
        r2.release()
        self.assertEqual(ledger.used_bytes, 260)
        r1.release()
        self.assertEqual(ledger.used_bytes, 0)
        # 单板上限在账本层也拦截。
        with self.assertRaises(ResourceAdmissionError) as ctx:
            ledger.reserve(FORWARD, 400, board_limit_bytes=384)
        self.assertEqual(ctx.exception.details["scope"], "board")

    def test_error_exit_codes_are_distinct(self):
        from twinweight.errors import (
            ArtifactCorruptionError,
            CalibrationGateError,
            DiscoveryPageError,
            IdentityMismatchError,
            ProtocolViolation,
        )
        self.assertEqual(exit_code_for(ResourceAdmissionError()), 11)
        self.assertEqual(exit_code_for(ArtifactCorruptionError()), 10)
        self.assertEqual(exit_code_for(DiscoveryPageError()), 10)
        self.assertEqual(exit_code_for(IdentityMismatchError()), 13)
        self.assertEqual(exit_code_for(CalibrationGateError()), 12)
        self.assertEqual(exit_code_for(ProtocolViolation()), 3)

    def test_concurrent_threads_hold_budget(self):
        """两个方向真实线程并发，账本峰值不超过 512，计量不越板限。"""

        pair = plan_pair(
            {FORWARD: self.bc, TRANSPOSE: self.bd},
            {FORWARD: 5, TRANSPOSE: 3}, 9, 11, 512,
        )
        ledger = WorkspaceLedger(512)
        results = {}
        errors = []
        barrier = threading.Barrier(2)

        def worker(direction, x, board):
            try:
                barrier.wait(timeout=10)
                with ledger.reserve(direction, pair[direction].peak_bytes,
                                    board_limit_bytes=board.scratch_bytes):
                    meter = WsMeter()
                    results[direction] = run_direction(
                        self.art, x, direction, pair[direction], meter=meter)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        t1 = threading.Thread(target=worker, args=(FORWARD, self.xc, self.bc))
        t2 = threading.Thread(target=worker, args=(TRANSPOSE, self.xr, self.bd))
        t1.start(); t2.start(); t1.join(30); t2.join(30)
        self.assertFalse(errors)
        self.assertEqual(set(results), {FORWARD, TRANSPOSE})
        self.assertLessEqual(ledger.peak_used_bytes, 512)
        for d, res in results.items():
            board = self.bc if d == FORWARD else self.bd
            self.assertLessEqual(res.workspace_peak_bytes, board.scratch_bytes)
            self.assertTrue(res.notes["within_plan"])


if __name__ == "__main__":
    unittest.main()
