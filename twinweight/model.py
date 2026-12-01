"""领域模型：逻辑权重坐标、量化组、离群区与权重制品。

坐标约定（全项目唯一事实源）：

* 权重逻辑矩阵 ``W`` 形状 ``(N, K)``，行坐标 ``r ∈ [0, N)``，列坐标
  ``k ∈ [0, K)``。
* :class:`GroupBound` 是沿逻辑 K 的闭开分区 ``[start, end)``，携带整数
  零点 ``zero`` 与尺度 ``scale``；解码值为 ``(code - zero) * scale``。
  组归属只由逻辑列 ``k`` 决定，与方向/分块/访存顺序无关。
* :class:`Outlier` 是同坐标的独立高精度替代值。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Iterable

import numpy as np

from .codec import canonical_json, pack_mask_bits, sha256_bytes
from .errors import ProtocolViolation

FORWARD = "forward"
TRANSPOSE = "transpose"
DIRECTIONS = (FORWARD, TRANSPOSE)

NIBBLE_ORDER_LOW_FIRST = "nibble-low-first-v1"
MASK_ENCODING_BITS_LSB_ROW = "mask-bits-lsb-row-v1"
ARTIFACT_FORMAT = "twinweight-artifact"
ARTIFACT_VERSION = 1


@dataclass(frozen=True)
class GroupBound:
    """沿逻辑 K 的一个量化组（闭开区间）。"""

    start: int
    end: int
    zero: int
    scale: float

    def __post_init__(self) -> None:
        if self.end < self.start:
            raise ProtocolViolation(
                f"量化组区间反向: [{self.start},{self.end})",
                reason="bad_group_interval",
                group=[self.start, self.end],
            )
        if not (0 <= int(self.zero) <= 15):
            raise ProtocolViolation(f"零点越界: {self.zero}", reason="bad_zero_point")
        if not (self.scale > 0 and np.isfinite(self.scale)):
            raise ProtocolViolation(f"尺度非法: {self.scale}", reason="bad_scale")

    @property
    def length(self) -> int:
        return self.end - self.start

    @property
    def is_empty(self) -> bool:
        """零长度分组（协议允许，计算时跳过）。"""

        return self.start == self.end

    def contains(self, k: int) -> bool:
        return self.start <= k < self.end

    @property
    def scale_fraction(self) -> Fraction:
        """把（二进制精确的）尺度还原为有理数以做独立精确对照。"""

        return Fraction(str(self.scale))

    def to_list(self) -> list[Any]:
        return [self.start, self.end, self.zero, self.scale]

    @classmethod
    def from_list(cls, item: Iterable[Any]) -> "GroupBound":
        start, end, zero, scale = list(item)
        return cls(int(start), int(end), int(zero), float(scale))


@dataclass(frozen=True)
class Outlier:
    """离群高精度权重：在 ``(row, col)`` 处替代码解出的单元。"""

    row: int
    col: int
    value: float

    def to_list(self) -> list[float]:
        return [self.row, self.col, self.value]

    @classmethod
    def from_list(cls, item: Iterable[Any]) -> "Outlier":
        r, c, v = list(item)
        return cls(int(r), int(c), float(v))


@dataclass
class WeightArtifact:
    """一份可被两个方向共同引用的权重制品（内存形态）。

    ``page`` 是每行独立的无符号四位码流，形状 ``(N, ceil(K/2))`` uint8，
    即唯一的权重载荷；``mask`` 是 ``(N, K)`` bool 占据索引；
    ``groups`` 绑定逻辑列坐标；``outliers`` 是独立高精度替代区。
    """

    artifact_id: str
    shape: tuple[int, int]
    groups: list[GroupBound]
    page: np.ndarray
    mask: np.ndarray
    outliers: tuple[Outlier, ...] = ()
    nibble_order: str = NIBBLE_ORDER_LOW_FIRST
    sources: dict[str, Any] = field(default_factory=dict)
    artifact_sha256: str | None = None
    path: str | None = None

    def __post_init__(self) -> None:
        n, k = self.shape
        self.page = np.asarray(self.page, dtype=np.uint8)
        self.mask = np.asarray(self.mask, dtype=bool)
        if self.page.shape != (n, (k + 1) // 2):
            raise ProtocolViolation(
                f"码页形状 {self.page.shape} 与逻辑形状 {(n, k)} 不符",
                reason="page_shape_mismatch",
            )
        if self.mask.shape != (n, k):
            raise ProtocolViolation(
                f"占据掩码形状 {self.mask.shape} 与逻辑形状 {(n, k)} 不符",
                reason="mask_shape_mismatch",
            )
        self._validate_groups()
        self._validate_outliers()
        starts = [g.start for g in self.groups if not g.is_empty]
        if starts != sorted(starts):
            raise ProtocolViolation("量化组必须按 K 单调排列", reason="groups_not_sorted")
        # 零长度组不覆盖任何坐标，二分绑定只在非空组上进行。
        self._bound_groups = [g for g in self.groups if not g.is_empty]
        self._bound_starts = [g.start for g in self._bound_groups]

    # -- 协议校验 -------------------------------------------------------
    def _validate_groups(self) -> None:
        n, k = self.shape
        if not self.groups:
            raise ProtocolViolation("缺少量化组", reason="no_groups")
        non_empty = [g for g in self.groups if not g.is_empty]
        if non_empty[0].start != 0 or non_empty[-1].end != k:
            raise ProtocolViolation(
                f"量化组必须覆盖逻辑 K=[0,{k})，实际首 {non_empty[0].start} "
                f"末 {non_empty[-1].end}",
                reason="groups_not_cover_k",
            )
        for a, b in zip(non_empty, non_empty[1:]):
            if b.start < a.end:
                raise ProtocolViolation(
                    f"量化组重叠: [{a.start},{a.end}) 与 [{b.start},{b.end})",
                    reason="groups_overlap",
                )
            if b.start > a.end:
                raise ProtocolViolation(
                    f"量化组之间存在未绑定缝隙: [{a.start},{a.end}) 后是 [{b.start},{b.end})",
                    reason="groups_gap",
                )

    def _validate_outliers(self) -> None:
        n, k = self.shape
        seen: set[tuple[int, int]] = set()
        for o in self.outliers:
            if not (0 <= o.row < n and 0 <= o.col < k):
                raise ProtocolViolation(
                    f"离群坐标越界: {(o.row, o.col)} 不在 {(n, k)}",
                    reason="outlier_out_of_range",
                )
            if (o.row, o.col) in seen:
                raise ProtocolViolation(
                    f"离群坐标重复: {(o.row, o.col)}", reason="outlier_duplicate"
                )
            seen.add((o.row, o.col))
            if not bool(self.mask[o.row, o.col]):
                # 提交前离群坐标必须有占据位（采集协议硬性要求）。
                raise ProtocolViolation(
                    f"离群坐标 {(o.row, o.col)} 没有占据位，不能提交替代值",
                    reason="outlier_without_occupancy",
                )
            if not np.isfinite(o.value):
                raise ProtocolViolation(f"离群值非有限: {o.value}", reason="bad_outlier_value")

    # -- 坐标绑定与解码原语（全部返回 Python/精确整数，杜绝 uint8 回绕） --
    @property
    def n(self) -> int:
        return self.shape[0]

    @property
    def k(self) -> int:
        return self.shape[1]

    def group_at(self, k: int) -> GroupBound:
        """返回逻辑列 ``k`` 所属量化组；方向改变也调用同一函数。"""

        import bisect

        idx = bisect.bisect_right(self._bound_starts, k) - 1
        if 0 <= idx < len(self._bound_groups):
            g = self._bound_groups[idx]
            if g.contains(k):
                return g
        # 理论上校验已保证连续覆盖；保留回扫以给出明确错误。
        for cand in self._bound_groups:
            if cand.contains(k):
                return cand
        raise ProtocolViolation(f"列坐标 {k} 不属于任何量化组", reason="k_unbound")

    def nibble_code(self, row: int, col: int) -> int:
        """读取一个四位码（低半字节先读；尾半字节越界调用方不应请求）。"""

        byte = int(self.page[row, col // 2])
        if col % 2 == 0:
            return byte & 0x0F
        return byte >> 4

    def cell_delta(self, row: int, col: int) -> int:
        """整数去零差 ``code - zero``；空位按实数零返回 0（不读码语义）。"""

        if not bool(self.mask[row, col]):
            return 0
        return self.nibble_code(row, col) - self.group_at(col).zero

    def quantized_value(self, row: int, col: int) -> float:
        """码解出的浮点单元值（不含离群替代）。"""

        g = self.group_at(col)
        if not bool(self.mask[row, col]):
            return 0.0
        return (self.nibble_code(row, col) - g.zero) * g.scale

    def outlier_at(self, row: int, col: int) -> Outlier | None:
        for o in self.outliers:
            if o.row == row and o.col == col:
                return o
        return None

    # -- 身份 -----------------------------------------------------------
    def section_hashes(self) -> dict[str, str]:
        # 与 .twa 容器内各段的摘要口径完全一致：page 原始字节、
        # mask 的 LSB-first 打包位串、outliers 规范 JSON。
        return {
            "page": sha256_bytes(self.page.tobytes()),
            "mask": sha256_bytes(pack_mask_bits(self.mask)),
            "outliers": sha256_bytes(
                canonical_json([o.to_list() for o in self.outliers])
            ),
        }

    def identity(self) -> dict[str, Any]:
        """调用方可核对的权重身份。"""

        return {
            "artifact_id": self.artifact_id,
            "sha256": self.artifact_sha256,
            "format": ARTIFACT_FORMAT,
            "version": ARTIFACT_VERSION,
            "shape": list(self.shape),
            "nibble_order": self.nibble_order,
            "section_sha256": self.section_hashes(),
            "outlier_coords": [[o.row, o.col] for o in self.outliers],
            "sources": self.sources,
            "path": self.path,
        }
