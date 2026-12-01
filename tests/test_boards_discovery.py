"""板端发现页生成、校验、截断/篡改拒收与能力一致性测试。"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from twinweight.boards import (  # noqa: E402
    board_from_capture,
    load_discovery_page,
    make_discovery_page,
    write_discovery_page,
)
from twinweight.errors import DiscoveryPageError  # noqa: E402
from twinweight.model import FORWARD, TRANSPOSE  # noqa: E402
from twinweight.pipeline import load_boards_dir  # noqa: E402
from twinweight.samples import load_capture  # noqa: E402

SAMPLES = ROOT / "samples"
BOARDS = ROOT / "boards"


class DiscoveryPageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cap = load_capture(SAMPLES / "capture.json")

    def test_shipped_pages_valid_and_match_capture(self):
        specs, errors = load_boards_dir(BOARDS, self.cap)
        self.assertEqual(errors, {})
        self.assertEqual(specs[FORWARD].row_tile, 3)
        self.assertEqual(specs[FORWARD].col_tile, 4)
        self.assertEqual(specs[FORWARD].scratch_bytes, 384)
        self.assertAlmostEqual(specs[FORWARD].max_abs_error, 0.15)
        self.assertEqual(specs[TRANSPOSE].row_tile, 2)
        self.assertEqual(specs[TRANSPOSE].col_tile, 5)
        self.assertEqual(specs[TRANSPOSE].scratch_bytes, 320)
        self.assertAlmostEqual(specs[TRANSPOSE].max_abs_error, 0.018)
        self.assertIn("second-layout-v1", specs[TRANSPOSE].layouts)
        self.assertIsNotNone(specs[FORWARD].discovery_sha256)

    def test_roundtrip_write_and_load(self):
        spec = board_from_capture(self.cap, FORWARD)
        with tempfile.TemporaryDirectory() as td:
            p = write_discovery_page(Path(td) / "board.json", spec)
            loaded = load_discovery_page(p)
            self.assertEqual(loaded.board_id, spec.board_id)
            self.assertEqual(loaded.discovery_sha256, make_discovery_page(spec)["body_sha256"])

    def test_truncated_file_rejected(self):
        good = (BOARDS / "board_diagnostic.json").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "trunc.json"
            p.write_text(good[: len(good) // 2], encoding="utf-8")
            with self.assertRaises(DiscoveryPageError) as ctx:
                load_discovery_page(p)
            self.assertEqual(ctx.exception.code, "discovery_page_invalid")
            self.assertEqual(ctx.exception.details["reason"], "discovery_truncated")

    def test_checksum_mismatch_after_same_length_tamper(self):
        page = json.loads((BOARDS / "board_class.json").read_text(encoding="utf-8"))
        page["board"]["board_id"] = "BOARD-SORT-CLASS-0X"  # 等长篡改
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "badsha.json"
            p.write_text(json.dumps(page), encoding="utf-8")
            with self.assertRaises(DiscoveryPageError) as ctx:
                load_discovery_page(p)
            self.assertEqual(ctx.exception.details["reason"],
                             "discovery_checksum_mismatch")

    def test_length_field_tamper_rejected(self):
        page = json.loads((BOARDS / "board_class.json").read_text(encoding="utf-8"))
        page["body_length"] = page["body_length"] + 1
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "len.json"
            p.write_text(json.dumps(page), encoding="utf-8")
            with self.assertRaises(DiscoveryPageError) as ctx:
                load_discovery_page(p)
            self.assertEqual(ctx.exception.details["reason"], "discovery_truncated")

    def test_missing_board_body_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "empty.json"
            p.write_text(json.dumps({"doc": "twinweight-board-discovery/v1"}),
                         encoding="utf-8")
            with self.assertRaises(DiscoveryPageError):
                load_discovery_page(p)

    def test_damaged_boards_dir_blocks_only_bad_direction(self):
        with tempfile.TemporaryDirectory() as td:
            bd = Path(td)
            (bd / "board_class.json").write_text(
                (BOARDS / "board_class.json").read_text(), encoding="utf-8")
            good_diag = (BOARDS / "board_diagnostic.json").read_text(encoding="utf-8")
            (bd / "board_diagnostic.json").write_text(
                good_diag[: len(good_diag) // 2], encoding="utf-8")
            specs, errors = load_boards_dir(bd, self.cap)
            self.assertIn(TRANSPOSE, errors)
            self.assertNotIn(FORWARD, errors)
            self.assertIn(FORWARD, specs)


if __name__ == "__main__":
    unittest.main()
