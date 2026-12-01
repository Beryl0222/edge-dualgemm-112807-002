"""实际可调用的双向算子：同一制品、两种访存顺序、瓦片流式计算。

关键不变量：

1. 计算路径只解码当前瓦片的半字节，从不展开整块稠密 W；
2. 组归属一律由逻辑列 ``k`` 经 :meth:`WeightArtifact.group_at` 取得，
   forward 沿 K 分组累加、transpose 沿 N 分块扫描 K 输出列，
   两种顺序使用完全相同的组绑定；
3. 空位（mask=0）强制整数差为 0；非空位 ``code==zero`` 自然得到 0，
   二者在身份/协议层可区分，在数值层都为零；
4. 整数部分用 int64 累加（>32 位情形正确），尺度在组和/列归并后
   一次性乘到 float64 输出；离群区以“替代值−码解值”的稀疏修正
   施加，不需要稠密离群缓冲区；
5. 所有暂存数组经 :class:`Meter` 计数，峰值不超过 :class:`TilePlan`
   预留（规划公式按这些缓冲区逐阶段估算）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .errors import IdentityMismatchError, IntegerAccumulationError, ProtocolViolation
from .model import FORWARD, TRANSPOSE, WeightArtifact
from .workspace import Meter, TilePlan, phase_peak_bytes


@dataclass
class ComputeResult:
    direction: str
    y: np.ndarray
    artifact_id: str
    artifact_sha256: str | None
    shape: tuple[int, int]
    input_shape: tuple[int, ...]
    accumulator_dtype: str
    workspace_peak_bytes: int
    plan: dict[str, Any]
    outlier_corrections: int
    chunks: int
    meter: dict[str, int] = field(default_factory=dict)
    notes: dict[str, Any] = field(default_factory=dict)

    def receipt(self) -> dict[str, Any]:
        return {
            "direction": self.direction,
            "artifact_id": self.artifact_id,
            "artifact_sha256": self.artifact_sha256,
            "weight_shape": list(self.shape),
            "input_shape": list(self.input_shape),
            "output_shape": list(self.y.shape),
            "accumulator_dtype": self.accumulator_dtype,
            "workspace_peak_bytes": self.workspace_peak_bytes,
            "plan": self.plan,
            "outlier_corrections": self.outlier_corrections,
            "chunks": self.chunks,
            "meter": self.meter,
            "notes": self.notes,
        }


def _check_integer_accumulator(acc: np.ndarray, addition: np.ndarray) -> None:
    """在 int64 加法前做溢出防护（当前样本远低于上限）。"""

    i64max = np.iinfo(np.int64).max
    i64min = np.iinfo(np.int64).min
    if np.any(addition > 0) and np.any(acc + np.maximum(addition, 0) > i64max):
        raise IntegerAccumulationError(
            "int64 累加将溢出；需要更细分块或启用任意精度路径", reason="int64_overflow"
        )
    if np.any(addition < 0) and np.any(acc + np.minimum(addition, 0) < i64min):
        raise IntegerAccumulationError(
            "int64 累加将下溢；需要更细分块或启用任意精度路径", reason="int64_underflow"
        )


def decode_block_tracked(
    art: WeightArtifact,
    r0: int,
    r1: int,
    k0: int,
    k1: int,
    meter: Meter,
) -> tuple[np.ndarray, np.ndarray]:
    """解码 W 的一个逻辑矩形块。

    返回 int16 码矩阵 ``(r1-r0, k1-k0)`` 与 bool 占据矩阵；
    字节数已计入 meter，调用方负责在使用完后 release。逐单元把码转成
    Python int 再入 int16，避免 uint8 标量 ``code-zero`` 回绕。
    """

    rn, ck = r1 - r0, k1 - k0
    codes = np.empty((rn, ck), dtype=np.int16)
    occ = np.empty((rn, ck), dtype=bool)
    meter.acquire(codes.nbytes + occ.nbytes)
    for i, r in enumerate(range(r0, r1)):
        row_page = art.page[r]
        row_mask = art.mask[r]
        for j, k in enumerate(range(k0, k1)):
            byte = int(row_page[k // 2])
            codes[i, j] = (byte & 0x0F) if (k % 2 == 0) else (byte >> 4)
            occ[i, j] = bool(row_mask[k])
    return codes, occ


def _apply_outlier_corrections(
    art: WeightArtifact,
    x: np.ndarray,
    y: np.ndarray,
    direction: str,
    meter: Meter,
) -> int:
    """稀疏离群替代修正：``Y += x_contraction * (v - q*s_g)``。"""

    count = 0
    if not art.outliers:
        return 0
    b = x.shape[0]
    with meter.array((b,), np.float64) as xcol, meter.array((b,), np.float64) as corr:
        for o in art.outliers:
            q = art.nibble_code(o.row, o.col)
            g = art.group_at(o.col)
            qval = (q - g.zero) * g.scale
            delta = o.value - qval
            if direction == FORWARD:
                # Y[b, r]，收缩坐标是逻辑 K 列 o.col，激活取 x[:, o.col]
                xcol[:] = x[:, o.col].astype(np.float64)
                y[:, o.row] += xcol * delta
            else:
                # Y[b, k]，收缩坐标是逻辑 N 行 o.row，激活取 x[:, o.row]
                xcol[:] = x[:, o.row].astype(np.float64)
                y[:, o.col] += xcol * delta
            count += 1
    return count


def run_direction(
    art: WeightArtifact,
    x: np.ndarray,
    direction: str,
    plan: TilePlan,
    *,
    meter: Meter | None = None,
    expected_sha256: str | None = None,
) -> ComputeResult:
    """对已加载制品执行一个方向的流式 GEMM。"""

    if direction not in (FORWARD, TRANSPOSE):
        raise ProtocolViolation(f"未知方向 {direction}", reason="bad_direction")
    if expected_sha256 is not None and art.artifact_sha256 != expected_sha256:
        raise IdentityMismatchError(
            f"计算固定身份 {expected_sha256} 与加载制品 {art.artifact_sha256} 不一致",
            expected=expected_sha256,
            actual=art.artifact_sha256,
        )

    x = np.asarray(x)
    if x.dtype.kind not in "iu":
        raise ProtocolViolation(
            f"校准/请求激活必须是整数数组，收到 {x.dtype}",
            reason="activation_not_integer",
        )
    n, k = art.shape
    b = int(x.shape[0])
    bt = min(int(plan.batch_tile), b)
    rb = int(plan.row_block)
    cb = int(plan.col_block)

    if direction == FORWARD and x.shape != (b, k):
        raise ProtocolViolation(
            f"forward 激活形状应为 (B={b}, K={k})，实际 {x.shape}",
            reason="activation_shape_mismatch",
        )
    if direction == TRANSPOSE and x.shape != (b, n):
        raise ProtocolViolation(
            f"transpose 激活形状应为 (B={b}, N={n})，实际 {x.shape}",
            reason="activation_shape_mismatch",
        )

    meter = meter or Meter()
    out_k = k if direction == TRANSPOSE else n
    y = np.zeros((b, out_k), dtype=np.float64)
    chunks = 0

    if direction == FORWARD:
        # Y[B,N] = X[B,K] · W[N,K]^T；组沿收缩轴 K，按组归并整数和。
        for b0 in range(0, b, bt):
            b1 = min(b0 + bt, b)
            btb = b1 - b0
            for r0 in range(0, n, rb):
                r1 = min(r0 + rb, n)
                rnb = r1 - r0
                y_tile = y[b0:b1, r0:r1]  # 结果视图，不计入暂存工作区
                for g in art.groups:
                    if g.is_empty:
                        continue  # 零长度空分组：无单元，贡献 0
                    with meter.array((btb, rnb), np.int64) as acc:
                        acc[:] = 0
                        for k0 in range(g.start, g.end, cb):
                            k1 = min(k0 + cb, g.end)
                            ckb = k1 - k0
                            codes, occ = decode_block_tracked(art, r0, r1, k0, k1, meter)
                            x64 = x[b0:b1, k0:k1].astype(np.int64)
                            meter.acquire(x64.nbytes)
                            try:
                                codes -= np.int16(g.zero)  # 整数去零，杜绝 uint8 回绕
                                codes[~occ] = 0            # 稀疏空位 = 实数零
                                with meter.array((btb, rnb), np.int64) as prod:
                                    np.matmul(x64, codes.T, out=prod)
                                    _check_integer_accumulator(acc, prod)
                                    acc += prod
                                chunks += 1
                            finally:
                                meter.release(x64.nbytes)
                                meter.release(codes.nbytes + occ.nbytes)
                        with meter.array((btb, rnb), np.float64) as scale_buf:
                            np.multiply(acc, g.scale, out=scale_buf)
                            y_tile += scale_buf
    else:
        # Y[B,K] = X[B,N] · W[N,K]；K 是输出轴，按板级列块扫描，
        # N 是收缩轴按行块累加；每个输出列仍按其逻辑 K 所属组缩放。
        for b0 in range(0, b, bt):
            b1 = min(b0 + bt, b)
            btb = b1 - b0
            for k0 in range(0, k, cb):
                k1 = min(k0 + cb, k)
                ckb = k1 - k0
                y_tile = y[b0:b1, k0:k1]
                zvec = np.empty((ckb,), dtype=np.int16)
                svec = np.empty((ckb,), dtype=np.float64)
                meter.acquire(zvec.nbytes + svec.nbytes)
                try:
                    for j, kk in enumerate(range(k0, k1)):
                        g = art.group_at(kk)
                        zvec[j] = g.zero
                        svec[j] = g.scale
                    with meter.array((btb, ckb), np.int64) as acc:
                        acc[:] = 0
                        for r0 in range(0, n, rb):
                            r1 = min(r0 + rb, n)
                            rnb = r1 - r0
                            codes, occ = decode_block_tracked(art, r0, r1, k0, k1, meter)
                            x64 = x[b0:b1, r0:r1].astype(np.int64)
                            meter.acquire(x64.nbytes)
                            try:
                                codes -= zvec[None, :]  # 按逻辑列的组零点
                                codes[~occ] = 0
                                with meter.array((btb, ckb), np.int64) as prod:
                                    np.matmul(x64, codes, out=prod)
                                    _check_integer_accumulator(acc, prod)
                                    acc += prod
                                chunks += 1
                            finally:
                                meter.release(x64.nbytes)
                                meter.release(codes.nbytes + occ.nbytes)
                        with meter.array((btb, ckb), np.float64) as scale_buf:
                            np.multiply(acc, svec[None, :], out=scale_buf)
                            y_tile += scale_buf
                finally:
                    meter.release(zvec.nbytes + svec.nbytes)

    outlier_count = _apply_outlier_corrections(art, x, y, direction, meter)

    planned = plan.peak_bytes
    actual_peak = meter.peak_bytes
    return ComputeResult(
        direction=direction,
        y=y,
        artifact_id=art.artifact_id,
        artifact_sha256=art.artifact_sha256,
        shape=(n, k),
        input_shape=tuple(x.shape),
        accumulator_dtype="int64",
        workspace_peak_bytes=actual_peak,
        plan=plan.to_dict(),
        outlier_corrections=outlier_count,
        chunks=chunks,
        meter={
            "live_bytes_end": meter.live_bytes,
            "peak_bytes": meter.peak_bytes,
            "allocations": meter.allocations,
        },
        notes={
            "planned_peak_bytes": planned,
            "within_plan": actual_peak <= planned,
            "phase_estimate": phase_peak_bytes(
                direction,
                batch_tile=bt,
                row_block=rb,
                col_block=cb,
                batch_size=b,
            ),
        },
    )


class Operator:
    """面向调用方的算子门面：绑定一份制品与（可选）板卡能力/共享账本。"""

    def __init__(
        self,
        artifact: WeightArtifact,
        board: Any | None = None,
        *,
        ledger: Any | None = None,
        expected_sha256: str | None = None,
    ):
        self.artifact = artifact
        self.board = board
        self.ledger = ledger
        self.expected_sha256 = expected_sha256

    def plan(self, direction: str, x: np.ndarray) -> TilePlan:
        if self.board is None:
            raise ProtocolViolation("未提供板卡能力，无法做工作区规划", reason="no_board")
        b = int(np.asarray(x).shape[0])
        return plan_direction(direction, self.board, b, self.artifact.n, self.artifact.k)

    def invoke(
        self,
        direction: str,
        x: np.ndarray,
        *,
        plan: TilePlan | None = None,
        meter: Meter | None = None,
        reserve: bool = True,
    ) -> ComputeResult:
        x = np.asarray(x)
        if plan is None:
            plan = self.plan(direction, x)
        reservation = None
        if self.ledger is not None and reserve:
            reservation = self.ledger.reserve(
                direction,
                plan.peak_bytes,
                board_limit_bytes=self.board.scratch_bytes if self.board else None,
            )
        try:
            return run_direction(
                self.artifact,
                x,
                direction,
                plan,
                meter=meter,
                expected_sha256=self.expected_sha256,
            )
        finally:
            if reservation is not None:
                reservation.release()
