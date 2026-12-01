"""权重制品的编译、加载与内容寻址存储。

``.twa`` 是确定性的单文件容器::

    magic b"TWA1"
    uint32 BE header_len ; header 为规范 JSON（含各段长度与 SHA-256）
    三个定序帧，每帧 = uint32 BE length + bytes：
        1. page     —— 半字节码页原始字节（唯一的权重载荷，只存一份）
        2. mask     —— 按行 LSB-first 打包的占据索引
        3. outliers —— 离群高精度区的规范 JSON

整个文件的 SHA-256 即调用方可核对的权重身份；相同输入必然得到相同字节。
"""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

from .codec import (
    canonical_json,
    pack_mask_bits,
    sha256_bytes,
    unpack_mask_bits,
)
from .errors import ArtifactCorruptionError, IdentityMismatchError, ProtocolViolation
from .model import (
    ARTIFACT_FORMAT,
    ARTIFACT_VERSION,
    GroupBound,
    Outlier,
    WeightArtifact,
)
from .samples import load_tensor

MAGIC = b"TWA1"
U32 = struct.Struct(">I")


def _frame(data: bytes) -> bytes:
    return U32.pack(len(data)) + data


def _read_frame(buf: bytes, offset: int, *, what: str) -> tuple[bytes, int]:
    if offset + 4 > len(buf):
        raise ArtifactCorruptionError(
            f"制品帧 {what} 长度头截断", reason="artifact_truncated", frame=what
        )
    (length,) = U32.unpack_from(buf, offset)
    offset += 4
    if offset + length > len(buf):
        raise ArtifactCorruptionError(
            f"制品帧 {what} 内容截断: 需要 {length} 字节，剩余 {len(buf) - offset}",
            reason="artifact_truncated",
            frame=what,
            declared=length,
            available=max(0, len(buf) - offset),
        )
    return buf[offset : offset + length], offset + length


def build_header(art: WeightArtifact, page_bytes: bytes, mask_bytes: bytes,
                 outlier_bytes: bytes) -> dict[str, Any]:
    n, k = art.shape
    return {
        "format": ARTIFACT_FORMAT,
        "version": ARTIFACT_VERSION,
        "artifact_id": art.artifact_id,
        "shape": [n, k],
        "nibble_order": art.nibble_order,
        "bytes_per_row": (k + 1) // 2,
        "mask_encoding": "mask-bits-lsb-row-v1",
        "groups": [g.to_list() for g in art.groups],
        "outliers": [o.to_list() for o in art.outliers],
        "sources": art.sources,
        "sections": {
            "page": {"length": len(page_bytes), "sha256": sha256_bytes(page_bytes)},
            "mask": {"length": len(mask_bytes), "sha256": sha256_bytes(mask_bytes)},
            "outliers": {"length": len(outlier_bytes), "sha256": sha256_bytes(outlier_bytes)},
        },
    }


def serialize_artifact(art: WeightArtifact) -> bytes:
    """把内存制品序列化为确定性 ``.twa`` 字节（不计算整文件身份）。"""

    page_bytes = np.ascontiguousarray(art.page, dtype=np.uint8).tobytes()
    mask_bytes = pack_mask_bits(art.mask)
    outlier_bytes = canonical_json([o.to_list() for o in art.outliers])
    header = build_header(art, page_bytes, mask_bytes, outlier_bytes)
    header_bytes = canonical_json(header)
    out = bytearray()
    out += MAGIC
    out += U32.pack(len(header_bytes))
    out += header_bytes
    out += _frame(page_bytes)
    out += _frame(mask_bytes)
    out += _frame(outlier_bytes)
    return bytes(out)


def write_artifact(art: WeightArtifact, path: Path | str) -> str:
    """序列化并原子写入，返回整文件 SHA-256（制品身份）。"""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = serialize_artifact(art)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    digest = sha256_bytes(data)
    tmp.replace(path)
    art.artifact_sha256 = digest
    art.path = str(path)
    return digest


def parse_artifact_bytes(
    data: bytes,
    *,
    expected_sha256: str | None = None,
    expected_id: str | None = None,
) -> WeightArtifact:
    """解析并完整校验 ``.twa`` 字节；任何不符都抛完整性错误（绝不零填）。"""

    if expected_sha256 is not None:
        actual = sha256_bytes(data)
        if actual != expected_sha256:
            raise IdentityMismatchError(
                f"制品整文件摘要不符: 期望 {expected_sha256}，实际 {actual}",
                expected=expected_sha256,
                actual=actual,
            )
    if len(data) < 4 or data[:4] != MAGIC:
        raise ArtifactCorruptionError(
            "不是 twinweight 制品（魔数不符或文件为空/截断）", reason="bad_magic"
        )
    offset = 4
    try:
        (header_len,) = U32.unpack_from(data, offset)
    except struct.error as exc:
        raise ArtifactCorruptionError("制品头长度截断", reason="artifact_truncated") from exc
    offset += 4
    if offset + header_len > len(data):
        raise ArtifactCorruptionError(
            "制品头声明长度超出文件（发现/制品页截断）",
            reason="artifact_truncated",
            declared=header_len,
            available=len(data) - offset,
        )
    header_raw = data[offset : offset + header_len]
    offset += header_len
    try:
        header = json.loads(header_raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ArtifactCorruptionError(
            f"制品头 JSON 损坏: {exc}", reason="header_unreadable"
        ) from exc
    if header.get("format") != ARTIFACT_FORMAT or header.get("version") != ARTIFACT_VERSION:
        raise ArtifactCorruptionError(
            f"未知制品格式/版本: {header.get('format')} v{header.get('version')}",
            reason="unknown_format",
        )
    art_id = header.get("artifact_id")
    if expected_id is not None and art_id != expected_id:
        raise IdentityMismatchError(
            f"制品 id 不符: 期望 {expected_id}，实际 {art_id}",
            expected_id=expected_id,
            actual_id=art_id,
        )

    page_bytes, offset = _read_frame(data, offset, what="page")
    mask_bytes, offset = _read_frame(data, offset, what="mask")
    outlier_bytes, offset = _read_frame(data, offset, what="outliers")
    if offset != len(data):
        raise ArtifactCorruptionError(
            f"制品尾部有 {len(data) - offset} 个多余字节", reason="trailing_bytes"
        )

    sections = header["sections"]
    for name, raw in (("page", page_bytes), ("mask", mask_bytes), ("outliers", outlier_bytes)):
        meta = sections[name]
        if len(raw) != meta["length"] or sha256_bytes(raw) != meta["sha256"]:
            raise ArtifactCorruptionError(
                f"制品段 {name} 长度/摘要不符（载荷损坏，拒绝该制品）",
                reason="section_checksum_mismatch",
                section=name,
            )

    n, k = header["shape"]
    bpr = (k + 1) // 2
    page = np.frombuffer(page_bytes, dtype=np.uint8).reshape(n, bpr).copy()
    mask = unpack_mask_bits(mask_bytes, n, k)
    try:
        groups = [GroupBound.from_list(g) for g in header["groups"]]
        outliers = tuple(Outlier.from_list(o) for o in json.loads(outlier_bytes.decode("utf-8")))
    except (KeyError, TypeError, ValueError, ProtocolViolation) as exc:
        raise ArtifactCorruptionError(
            f"制品组表/离群区语义损坏: {exc}", reason="metadata_invalid"
        ) from exc

    art = WeightArtifact(
        artifact_id=str(art_id),
        shape=(int(n), int(k)),
        groups=groups,
        page=page,
        mask=mask,
        outliers=outliers,
        nibble_order=header.get("nibble_order", "nibble-low-first-v1"),
        sources=header.get("sources", {}),
        artifact_sha256=sha256_bytes(data),
    )
    return art


def load_artifact(path: Path | str, *, expected_sha256: str | None = None,
                  expected_id: str | None = None) -> WeightArtifact:
    path = Path(path)
    try:
        data = path.read_bytes()
    except FileNotFoundError as exc:
        raise ProtocolViolation(f"制品文件不存在: {path}", reason="artifact_missing") from exc
    art = parse_artifact_bytes(
        data, expected_sha256=expected_sha256, expected_id=expected_id
    )
    art.path = str(path)
    return art


def compile_from_capture(
    capture: dict[str, Any],
    release_id: str,
    samples_dir: Path | str,
) -> WeightArtifact:
    """从采集清单的一个发布条目编译同一权重制品。

    ``capture["sources"][release_id] = [码页张量, 掩码张量, 未压缩导入数组]``；
    前两者构成载荷与索引，第三者是独立实数校准导入（不进入制品）。
    """

    if release_id not in capture.get("sources", {}):
        raise ProtocolViolation(
            f"采集清单中没有发布 {release_id} 的 sources",
            reason="unknown_release",
            releases=sorted(capture.get("sources", {})),
        )
    page_name, mask_name, raw_name = capture["sources"][release_id]
    page_t = load_tensor(page_name, samples_dir)
    mask_t = load_tensor(mask_name, samples_dir)
    cap_shape = tuple(capture["shape"])
    page = page_t.array
    mask = mask_t.array.astype(bool)
    groups = [GroupBound.from_list(g) for g in capture["group_k"]]
    outliers = tuple(Outlier.from_list(o) for o in capture.get("outliers", []))
    art = WeightArtifact(
        artifact_id=release_id,
        shape=cap_shape,
        groups=groups,
        page=page,
        mask=mask,
        outliers=outliers,
        sources={
            "page_tensor": page_name,
            "mask_tensor": mask_name,
            "raw_import_tensor": raw_name,
            "page_tensor_sha256": page_t.sha256,
            "mask_tensor_sha256": mask_t.sha256,
            "capture_shape": list(cap_shape),
        },
    )
    return art


class ArtifactStore:
    """内容寻址制品库 + 发布指针。

    * ``store/<sha256>.twa`` 按整文件身份存放，旧制品在切换后仍可解析；
    * ``releases/<label>.json`` 记录标签当前指向的身份；
    * ``current.json`` 记录生产成对发布绑定（两个方向共用同一标签/身份）。
    """

    def __init__(self, root: Path | str):
        self.root = Path(root)
        self.store_dir = self.root / "store"
        self.releases_dir = self.root / "releases"
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.releases_dir.mkdir(parents=True, exist_ok=True)

    def put(self, art: WeightArtifact) -> str:
        """序列化并按身份落库；已存在则校验复用，返回 sha。"""

        data = serialize_artifact(art)
        digest = sha256_bytes(data)
        target = self.store_dir / f"{digest}.twa"
        if target.exists():
            existing = target.read_bytes()
            if existing != data:
                raise ArtifactCorruptionError(
                    f"内容寻址路径碰撞但字节不同: {target}", reason="store_collision"
                )
        else:
            tmp = target.with_name(f"{digest}.tmp")
            tmp.write_bytes(data)
            tmp.replace(target)
        art.artifact_sha256 = digest
        art.path = str(target)
        return digest

    def write_pointer(self, label: str, art: WeightArtifact) -> Path:
        if art.artifact_sha256 is None:
            self.put(art)
        pointer = {
            "label": label,
            "artifact_id": art.artifact_id,
            "sha256": art.artifact_sha256,
            "path": str(self.store_dir / f"{art.artifact_sha256}.twa"),
            "shape": list(art.shape),
        }
        path = self.releases_dir / f"{label}.json"
        path.write_text(json.dumps(pointer, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        return path

    def read_pointer(self, label: str) -> dict[str, Any]:
        path = self.releases_dir / f"{label}.json"
        if not path.exists():
            raise ProtocolViolation(f"没有发布指针 {label}: {path}", reason="pointer_missing")
        return json.loads(path.read_text(encoding="utf-8"))

    def resolve(self, ref: str, *, expected_sha256: str | None = None) -> WeightArtifact:
        """按标签 / sha256 / 文件路径解析制品，并校验身份。"""

        p = Path(ref)
        if p.is_file() and p.suffix == ".twa":
            return load_artifact(p, expected_sha256=expected_sha256)
        pointer_path = self.releases_dir / f"{ref}.json"
        if pointer_path.exists():
            pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
            sha = expected_sha256 or pointer["sha256"]
            return load_artifact(pointer["path"], expected_sha256=sha, expected_id=pointer["label"])
        store_path = self.store_dir / f"{ref}.twa"
        if store_path.exists():
            return load_artifact(store_path, expected_sha256=expected_sha256 or ref)
        raise ProtocolViolation(
            f"无法解析制品引用: {ref}", reason="artifact_ref_unresolved", ref=ref
        )

    def set_current_pair(self, label: str) -> dict[str, Any]:
        pointer = self.read_pointer(label)
        binding = {
            "paired_release": label,
            "artifact_id": pointer["artifact_id"],
            "artifact_sha256": pointer["sha256"],
            "forward_ref": label,
            "transpose_ref": label,
            "note": "两个生产头引用同一权重制品的两个方向",
        }
        (self.root / "current.json").write_text(
            json.dumps(binding, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )
        return binding

    def current_pair(self) -> dict[str, Any] | None:
        path = self.root / "current.json"
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))
