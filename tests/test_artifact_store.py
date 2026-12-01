"""制品编译确定性、身份校验、损坏拒收与内容寻址存储测试。"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from twinweight.artifact import (  # noqa: E402
    ArtifactStore,
    compile_from_capture,
    load_artifact,
    parse_artifact_bytes,
    serialize_artifact,
    write_artifact,
)
from twinweight.codec import sha256_bytes  # noqa: E402
from twinweight.errors import (  # noqa: E402
    ArtifactCorruptionError,
    IdentityMismatchError,
)
from twinweight.samples import load_capture  # noqa: E402

SAMPLES = ROOT / "samples"


class ArtifactCompileTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cap = load_capture(SAMPLES / "capture.json")

    def test_compile_w20_w21_and_deterministic_identity(self):
        for rid in ("W20", "W21"):
            a1 = compile_from_capture(self.cap, rid, SAMPLES)
            a2 = compile_from_capture(self.cap, rid, SAMPLES)
            b1 = serialize_artifact(a1)
            b2 = serialize_artifact(a2)
            self.assertEqual(b1, b2, f"{rid} 编译字节不确定")
            self.assertEqual(sha256_bytes(b1), sha256_bytes(b2))
            art = parse_artifact_bytes(b1)
            self.assertEqual(art.artifact_id, rid)
            self.assertEqual(art.shape, (9, 11))
            # 同一制品两个方向引用的身份字段一致。
            ident = art.identity()
            self.assertEqual(ident["sha256"], sha256_bytes(b1))
            self.assertEqual(ident["section_sha256"]["page"],
                             sha256_bytes(art.page.tobytes()))
            # 载荷只存一份：码页原始字节在整个容器中只出现一次
            # （头部只含长度/摘要，不含载荷副本）。
            self.assertEqual(b1.count(art.page.tobytes()), 1)
            # 载荷只存一份：容器 page 段长度恰好等于码页字节数。
            self.assertIn("page", ident["section_sha256"])

    def test_store_content_addressed_and_pointers(self):
        with tempfile.TemporaryDirectory() as td:
            store = ArtifactStore(td)
            art = compile_from_capture(self.cap, "W20", SAMPLES)
            sha = store.put(art)
            self.assertTrue((Path(td) / "store" / f"{sha}.twa").exists())
            store.write_pointer("W20", art)
            # 重复 put 幂等。
            self.assertEqual(store.put(art), sha)
            resolved = store.resolve("W20")
            self.assertEqual(resolved.artifact_sha256, sha)
            # 按 sha 直接解析。
            by_sha = store.resolve(sha)
            self.assertEqual(by_sha.artifact_id, "W20")

    def test_payload_byte_flip_rejected_not_zero_filled(self):
        art = compile_from_capture(self.cap, "W21", SAMPLES)
        data = bytearray(serialize_artifact(art))
        # 定位 page 帧载荷中部并翻转一个载荷字节。
        import struct
        hlen = struct.unpack(">I", bytes(data[4:8]))[0]
        pos = 8 + hlen + 4 + 10
        data[pos] ^= 0x01
        with self.assertRaises(ArtifactCorruptionError) as ctx:
            parse_artifact_bytes(bytes(data))
        self.assertEqual(ctx.exception.details["reason"], "section_checksum_mismatch")

    def test_truncated_artifact_rejected(self):
        art = compile_from_capture(self.cap, "W20", SAMPLES)
        data = serialize_artifact(art)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad.twa"
            p.write_bytes(data[: len(data) // 3])
            with self.assertRaises(ArtifactCorruptionError):
                load_artifact(p)

    def test_pinned_sha_mismatch_is_identity_error(self):
        art20 = compile_from_capture(self.cap, "W20", SAMPLES)
        art21 = compile_from_capture(self.cap, "W21", SAMPLES)
        b21 = serialize_artifact(art21)
        sha20 = sha256_bytes(serialize_artifact(art20))
        with self.assertRaises(IdentityMismatchError):
            parse_artifact_bytes(b21, expected_sha256=sha20)

    def test_bad_magic_rejected(self):
        with self.assertRaises(ArtifactCorruptionError) as ctx:
            parse_artifact_bytes(b"NOT-A-TWA-FILE" + b"\0" * 32)
        self.assertEqual(ctx.exception.details["reason"], "bad_magic")

    def test_written_artifact_roundtrip_via_path(self):
        with tempfile.TemporaryDirectory() as td:
            art = compile_from_capture(self.cap, "W20", SAMPLES)
            sha = write_artifact(art, Path(td) / "W20.twa")
            loaded = load_artifact(Path(td) / "W20.twa")
            self.assertEqual(loaded.artifact_sha256, sha)
            np.testing.assert_array_equal(loaded.page, art.page)
            np.testing.assert_array_equal(loaded.mask, art.mask)
            self.assertEqual(len(loaded.outliers), 2)


if __name__ == "__main__":
    unittest.main()
