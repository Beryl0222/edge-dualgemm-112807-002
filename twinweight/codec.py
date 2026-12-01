"""底层编解码：半字节码流、占据位打包、规范 JSON 与摘要。

半字节协议（samples/README 约定）：

* 每行独立一个 uint8 码流，长度 ``ceil(K/2)``；
* 每个字节**低半字节先读**，对应偶数列 ``k=2j``，高半字节对应 ``k=2j+1``；
* K 为奇数时最后一个字节的高半字节是无效尾半字节，**可非零**，
  解码时绝不读取，但它仍是页面载荷与校验和的一部分。
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np

from .errors import ProtocolViolation


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json(obj: Any) -> bytes:
    """确定性 JSON 编码：排序键、紧凑分隔、禁止 NaN/Infinity。"""

    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        ensure_ascii=False,
    ).encode("utf-8")


def nibble_code_of_byte(byte: int, col: int) -> int:
    """从一个装填字节中取第 ``col`` 列的四位码（col 只用于奇偶定半字节）。"""

    b = int(byte) & 0xFF
    if col % 2 == 0:
        return b & 0x0F
    return (b >> 4) & 0x0F


def pack_nibbles(codes: np.ndarray, *, tail_high: int = 0) -> np.ndarray:
    """把 ``(N, K)`` 的 0..15 码矩阵按低半字节先读打包成 ``(N, ceil(K/2))``。

    仅用于构造测试/夹具；真实页面来自采集样本。奇数 K 的无效尾半字节用
    ``tail_high`` 填充（协议允许其非零，默认填 0）。
    """

    codes = np.asarray(codes)
    if codes.dtype.kind not in "iu" or codes.ndim != 2:
        raise ProtocolViolation("pack_nibbles 需要二维整数码矩阵", reason="bad_codes")
    n, k = codes.shape
    if int(codes.min()) < 0 or int(codes.max()) > 15:
        raise ProtocolViolation("四位码必须在 0..15", reason="code_out_of_range")
    bpr = (k + 1) // 2
    page = np.zeros((n, bpr), dtype=np.uint8)
    for r in range(n):
        for j in range(bpr):
            low = int(codes[r, 2 * j]) & 0x0F if 2 * j < k else int(tail_high) & 0x0F
            if 2 * j + 1 < k:
                high = int(codes[r, 2 * j + 1]) & 0x0F
            else:
                high = int(tail_high) & 0x0F  # 无效尾半字节
            page[r, j] = (high << 4) | low
    return page


def unpack_nibbles(page: np.ndarray, k: int) -> np.ndarray:
    """把码页展开为 ``(N, K)`` int16 码矩阵（尾半字节不产出列）。"""

    page = np.asarray(page, dtype=np.uint8)
    n, bpr = page.shape
    if bpr != (k + 1) // 2:
        raise ProtocolViolation("码页字节数与 K 不符", reason="page_shape_mismatch")
    codes = np.empty((n, k), dtype=np.int16)
    for r in range(n):
        for c in range(k):
            codes[r, c] = nibble_code_of_byte(int(page[r, c // 2]), c)
    return codes


def pack_mask_bits(mask: np.ndarray) -> bytes:
    """把 ``(N, K)`` bool 占据矩阵按行打包成 LSB-first 位串。"""

    mask = np.asarray(mask, dtype=bool)
    n, k = mask.shape
    out = bytearray(n * ((k + 7) // 8))
    for r in range(n):
        base = r * ((k + 7) // 8)
        for c in range(k):
            if mask[r, c]:
                out[base + c // 8] |= 1 << (c % 8)
    return bytes(out)


def unpack_mask_bits(buf: bytes, n: int, k: int) -> np.ndarray:
    """:func:`pack_mask_bits` 的逆操作。"""

    bpr = (k + 7) // 8
    if len(buf) != n * bpr:
        raise ProtocolViolation(
            f"掩码位串长度 {len(buf)} 与 {n}×{k} 所需 {n * bpr} 不符",
            reason="mask_bits_length",
        )
    mask = np.zeros((n, k), dtype=bool)
    for r in range(n):
        base = r * bpr
        for c in range(k):
            mask[r, c] = bool(buf[base + c // 8] & (1 << (c % 8)))
    return mask


def tensor_payload_sha256(values: Any) -> str:
    """复刻采集端 materials.read 的负载摘要：json.dumps(values 原样) 的 sha256。"""

    payload = json.dumps(values, separators=(",", ":"), allow_nan=False).encode("ascii")
    return sha256_bytes(payload)
