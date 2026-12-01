"""半字节装填、掩码位打包、组绑定与“空位 vs 零码”协议测试。"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from twinweight.codec import (  # noqa: E402
    pack_mask_bits,
    pack_nibbles,
    unpack_mask_bits,
    unpack_nibbles,
)
from twinweight.model import GroupBound, WeightArtifact  # noqa: E402
from twinweight.samples import load_capture, load_tensor  # noqa: E402


class NibbleCodecTest(unittest.TestCase):
    def test_low_nibble_first_and_tail_ignored(self):
        # K=3：两字节；k=0 低半、k=1 高半、k=2 低半（第二字节）。
        codes = np.array([[1, 2, 3]], dtype=np.int16)
        page = pack_nibbles(codes, tail_high=0xF)
        self.assertEqual(page.shape, (1, 2))
        self.assertEqual(int(page[0, 0]), (2 << 4) | 1)   # 0x21
        self.assertEqual(int(page[0, 1]), (0xF << 4) | 3)  # 尾高半=0xF 可非零
        back = unpack_nibbles(page, 3)
        np.testing.assert_array_equal(back[0, :3], [1, 2, 3])

    def test_roundtrip_random_like(self):
        rng = np.random.default_rng(20261201)
        for n, k in [(1, 1), (3, 7), (9, 11), (2, 32769)]:
            codes = rng.integers(0, 16, size=(n, k), dtype=np.int16)
            page = pack_nibbles(codes)
            self.assertEqual(page.shape, (n, (k + 1) // 2))
            np.testing.assert_array_equal(unpack_nibbles(page, k), codes)

    def test_mask_bits_roundtrip(self):
        mask = np.array([[True, False, True], [False, False, True]], dtype=bool)
        buf = pack_mask_bits(mask)
        self.assertEqual(len(buf), 2 * ((3 + 7) // 8))
        np.testing.assert_array_equal(unpack_mask_bits(buf, 2, 3), mask)

    def test_sample_page_decodes_to_protocol_cells(self):
        cap = load_capture(ROOT / "samples" / "capture.json")
        page = load_tensor("packed_rows", ROOT / "samples").array
        mask = load_tensor("mask", ROOT / "samples").array.astype(bool)
        groups = [GroupBound.from_list(g) for g in cap["group_k"]]
        art = WeightArtifact("W20", tuple(cap["shape"]), groups, page, mask, ())
        # 手工核对 README 中的两个坐标。
        # (0,2): byte row0[1]=170=0xAA，k=2 偶取低半=10；组 [0,4) z=7 s=.125
        self.assertEqual(art.nibble_code(0, 2), 10)
        self.assertAlmostEqual(art.quantized_value(0, 2), (10 - 7) * 0.125)
        # (3,10): row3 byte5=37=0x25，k=10 偶低半=5；组 [9,11) z=9 s=.25
        # 关键回归：必须得到 -1.0，而不是 uint8 回绕的 63.0。
        self.assertEqual(art.nibble_code(3, 10), 5)
        self.assertAlmostEqual(art.quantized_value(3, 10), -1.0)
        # 尾半字节 row0 byte5 高半=9，对应越界 k=11，不能被读取为列。
        self.assertEqual((int(page[0, 5]) >> 4), 9)
        self.assertEqual(art.k, 11)


class SparseSemanticsTest(unittest.TestCase):
    def _artifact(self, mask, codes_page, groups=None):
        n, k = mask.shape
        groups = groups or [GroupBound(0, k, 7, 0.125)]
        return WeightArtifact("T", (n, k), groups, codes_page, mask)

    def test_empty_slot_with_nonzero_nibble_is_real_zero(self):
        k = 4
        codes = np.array([[15, 14, 13, 12]], dtype=np.int16)
        page = pack_nibbles(codes)
        mask = np.array([[False, False, False, False]])
        art = self._artifact(mask, page)
        for c in range(k):
            self.assertEqual(art.cell_delta(0, c), 0)
            self.assertEqual(art.quantized_value(0, c), 0.0)

    def test_occupied_zero_code_differs_identity_but_value_zero(self):
        k = 3
        # z=7：code=7 是占据的整数零码；code=1 是空位但页面非零。
        codes = np.array([[7, 1, 15]], dtype=np.int16)
        page = pack_nibbles(codes)
        mask = np.array([[True, False, True]])
        art = self._artifact(mask, page)
        # 占据零码：delta 精确为 0，但 nibble_code 可读且 mask 为 True。
        self.assertTrue(bool(art.mask[0, 0]))
        self.assertEqual(art.nibble_code(0, 0), 7)
        self.assertEqual(art.cell_delta(0, 0), 0)
        self.assertEqual(art.quantized_value(0, 0), 0.0)
        # 空位：即使码 1（按组会是负尺度值）也必须是实数零。
        self.assertFalse(bool(art.mask[0, 1]))
        self.assertEqual(art.cell_delta(0, 1), 0)
        self.assertEqual(art.quantized_value(0, 1), 0.0)
        # 第三个占据单元 code=15 -> (15-7)*.125 = 1.0
        self.assertAlmostEqual(art.quantized_value(0, 2), 1.0)

    def test_group_binding_is_logical_coordinate_only(self):
        cap = load_capture(ROOT / "samples" / "capture.json")
        page = load_tensor("packed_rows", ROOT / "samples").array
        mask = load_tensor("mask", ROOT / "samples").array.astype(bool)
        groups = [GroupBound.from_list(g) for g in cap["group_k"]]
        art = WeightArtifact("W20", (9, 11), groups, page, mask)
        # 每个逻辑列无论被哪个方向/分块访问，组归属唯一。
        expected = {k: next(g for g in groups if g.contains(k)) for k in range(11)}
        for k, g in expected.items():
            self.assertIs(art.group_at(k), g)
        # 空分组允许存在且不改变其它列绑定。
        art2 = WeightArtifact(
            "T2", (1, 5),
            [GroupBound(0, 2, 0, 1.0), GroupBound(2, 2, 0, 1.0), GroupBound(2, 5, 3, 0.5)],
            pack_nibbles(np.array([[1, 2, 3, 4, 5]])),
            np.ones((1, 5), dtype=bool),
        )
        self.assertEqual(art2.group_at(2).start, 2)  # 落到非空 [2,5)
        self.assertEqual(art2.group_at(4).zero, 3)

    def test_outlier_requires_occupancy(self):
        from twinweight.model import Outlier
        page = pack_nibbles(np.zeros((1, 2), dtype=np.int16))
        mask = np.array([[True, False]])
        with self.assertRaises(Exception) as ctx:
            WeightArtifact(
                "BAD", (1, 2), [GroupBound(0, 2, 0, 1.0)], page, mask,
                (Outlier(0, 1, 9.9),),
            )
        self.assertEqual(ctx.exception.code, "protocol_violation")
        self.assertIn("outlier_without_occupancy", ctx.exception.details["reason"])


if __name__ == "__main__":
    unittest.main()
