"""内核数值正确性：独立稠密预言机、双向恒等、32 位溢出、边界夹具。"""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from twinweight.artifact import compile_from_capture  # noqa: E402
from twinweight.boards import board_from_capture, load_discovery_page  # noqa: E402
from twinweight.kernel import Meter, run_direction  # noqa: E402
from twinweight.model import FORWARD, TRANSPOSE  # noqa: E402
from twinweight.pipeline import independent_wide_exact, run_edge_check  # noqa: E402
from twinweight.samples import load_capture, load_tensor  # noqa: E402
from twinweight.workspace import plan_direction  # noqa: E402

SAMPLES = ROOT / "samples"
BOARDS = ROOT / "boards"


def dense_decode_oracle(art) -> np.ndarray:
    """测试专用独立稠密解码（直白 Python 循环 + 显式 int，不经过内核）。"""

    n, k = art.shape
    w = np.zeros((n, k), dtype=np.float64)
    for r in range(n):
        for c in range(k):
            byte = int(art.page[r, c // 2])
            code = (byte & 0x0F) if c % 2 == 0 else (byte >> 4)
            if not bool(art.mask[r, c]):
                w[r, c] = 0.0
                continue
            g = art.group_at(c)
            w[r, c] = (code - g.zero) * g.scale
    for o in art.outliers:  # 同坐标高精度替代
        w[o.row, o.col] = o.value
    return w


class SampleGemmTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cap = load_capture(SAMPLES / "capture.json")
        cls.board_c = load_discovery_page(BOARDS / "board_class.json")
        cls.board_d = load_discovery_page(BOARDS / "board_diagnostic.json")
        cls.xc = load_tensor("x_class", SAMPLES).array
        cls.xr = load_tensor("x_recon", SAMPLES).array

    def _run(self, rid, direction, x, board):
        art = compile_from_capture(self.cap, rid, SAMPLES)
        plan = plan_direction(direction, board, int(x.shape[0]), art.n, art.k)
        meter = Meter()
        res = run_direction(art, x, direction, plan, meter=meter)
        return art, res

    def test_w20_matches_independent_dense_and_raw_import(self):
        art, rf = self._run("W20", FORWARD, self.xc, self.board_c)
        _, rt = self._run("W20", TRANSPOSE, self.xr, self.board_d)
        w_dense = dense_decode_oracle(art)
        # 与独立稠密解码 GEMM 一致（瓦片顺序不同，误差仅浮点舍入）。
        np.testing.assert_allclose(rf.y, self.xc.astype(np.float64) @ w_dense.T,
                                   rtol=1e-12, atol=1e-10)
        np.testing.assert_allclose(rt.y, self.xr.astype(np.float64) @ w_dense,
                                   rtol=1e-12, atol=1e-10)
        # 与未量化导入小样的校准误差落在协议合成值附近。
        raw = load_tensor("raw_reference", SAMPLES).array
        self.assertAlmostEqual(
            np.abs(rf.y - self.xc.astype(np.float64) @ raw.T).max(),
            0.0115, delta=1e-9,
        )
        self.assertAlmostEqual(
            np.abs(rt.y - self.xr.astype(np.float64) @ raw).max(),
            0.00625, delta=1e-9,
        )
        # 工作区实测不越板限、不超规划。
        self.assertLessEqual(rf.workspace_peak_bytes, self.board_c.scratch_bytes)
        self.assertLessEqual(rt.workspace_peak_bytes, self.board_d.scratch_bytes)
        self.assertTrue(rf.notes["within_plan"])
        self.assertTrue(rt.notes["within_plan"])

    def test_w21_split_gate_numbers(self):
        art21 = compile_from_capture(self.cap, "W21", SAMPLES)
        pf = plan_direction(FORWARD, self.board_c, self.xc.shape[0], 9, 11)
        pt = plan_direction(TRANSPOSE, self.board_d, self.xr.shape[0], 9, 11)
        rf = run_direction(art21, self.xc, FORWARD, pf, meter=Meter())
        rt = run_direction(art21, self.xr, TRANSPOSE, pt, meter=Meter())
        raw2 = load_tensor("raw_reference2", SAMPLES).array
        ef = float(np.abs(rf.y - self.xc.astype(np.float64) @ raw2.T).max())
        et = float(np.abs(rt.y - self.xr.astype(np.float64) @ raw2).max())
        self.assertLessEqual(ef, self.board_c.max_abs_error)   # 0.046 <= 0.15
        self.assertGreater(et, self.board_d.max_abs_error)    # 0.025 > 0.018
        self.assertAlmostEqual(ef, 0.046, delta=1e-9)
        self.assertAlmostEqual(et, 0.025, delta=1e-9)

    def test_two_directions_share_identical_weight(self):
        """用单位阵把两个方向的输出还原成 W.T / W，必须逐元素相同。"""
        art = compile_from_capture(self.cap, "W20", SAMPLES)
        n, k = art.shape
        eye_k = np.eye(k, dtype=np.int16)
        eye_n = np.eye(n, dtype=np.int16)
        pf = plan_direction(FORWARD, self.board_c, k, n, k)
        pt = plan_direction(TRANSPOSE, self.board_d, n, n, k)
        yf = run_direction(art, eye_k, FORWARD, pf, meter=Meter()).y.T  # [K,N]->W
        yt = run_direction(art, eye_n, TRANSPOSE, pt, meter=Meter()).y  # [N,K]->W
        np.testing.assert_array_equal(yf, yt)
        np.testing.assert_allclose(yf, dense_decode_oracle(art), rtol=1e-12, atol=1e-12)

    def test_heldout_requests_run(self):
        hc = load_tensor("heldout_class", SAMPLES).array
        hr = load_tensor("heldout_recon", SAMPLES).array
        art = compile_from_capture(self.cap, "W20", SAMPLES)
        rf = run_direction(art, hc, FORWARD,
                           plan_direction(FORWARD, self.board_c, hc.shape[0], 9, 11),
                           meter=Meter())
        rt = run_direction(art, hr, TRANSPOSE,
                           plan_direction(TRANSPOSE, self.board_d, hr.shape[0], 9, 11),
                           meter=Meter())
        self.assertEqual(rf.y.shape, (4, 9))   # heldout_class 为 [4,11]
        self.assertEqual(rt.y.shape, (2, 11))  # heldout_recon 为 [2,9]
        self.assertTrue(np.all(np.isfinite(rf.y)) and np.all(np.isfinite(rt.y)))


class EdgeFixtureTest(unittest.TestCase):
    def test_generated_edge_cases_match_fraction_oracle(self):
        report = run_edge_check(ROOT / "fixtures" / "edge_cases.json")
        self.assertTrue(report["ok"], msg=json_dumps(report))
        names = {c["name"]: c for c in report["cases"]}
        self.assertIn("tail_groups_sparse_zero_codes_outliers", names)
        self.assertIn("zero_length_and_occupancy_empty_groups", names)
        ov = names["int32_accumulation_overflow"]["int64_overflow_oracle"]
        self.assertTrue(ov["ok"])
        self.assertTrue(ov["int32_would_overflow"])
        # 紧凑溢出样例的精确和超过 int32。
        self.assertGreater(ov["exact"][0], 2 ** 31)


class WideSampleTest(unittest.TestCase):
    def test_wide_sample_exact_int64_and_kernel(self):
        cap = load_capture(SAMPLES / "capture.json")
        exact = independent_wide_exact(SAMPLES, cap)
        self.assertTrue(exact["ok"])
        self.assertEqual(exact["exact_rows"], [15424392645, 15430587480])
        from twinweight.pipeline import compile_wide_artifact
        art = compile_wide_artifact(cap, SAMPLES)
        xw = load_tensor("x_wide", SAMPLES).array
        board = board_from_capture(cap, FORWARD)
        from twinweight.boards import BoardSpec
        big = BoardSpec("WIDE", "wide", FORWARD, 1, 1024, 1 << 20, 1e12)
        plan = plan_direction(FORWARD, big, xw.shape[0], 1, 32769,
                               row_block=1, col_block=1024)
        res = run_direction(art, xw, FORWARD, plan, meter=Meter())
        self.assertLess(res.workspace_peak_bytes, 1 << 20)
        for i, e in enumerate(exact["exact_rows"]):
            self.assertAlmostEqual(res.y[i, 0], float(e), delta=1.0)
        # int32 路径确实会回绕成负数，证明 32 位累加是真实风险。
        w32 = np.full(32769, 15, dtype=np.int32)
        wrapped = np.dot(xw[0].astype(np.int32), w32)
        self.assertLess(wrapped, 0)


def json_dumps(obj):
    import json
    return json.dumps(obj, indent=2, default=str)


if __name__ == "__main__":
    unittest.main()
