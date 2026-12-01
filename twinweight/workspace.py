"""活跃工作区计量、资源准入与瓦片规划。

模型把板端 ``scratch_bytes`` 视为算子**活跃瓦片工作区**上限（不含调用方
持有的完整激活/结果数组），并把 ``shared_scratch_bytes`` 视为两个方向
同时发起时的共享预算。规划器只选择瓦片/批块尺寸，计算内核的全部暂存
数组都经 :class:`Meter` 计数，测试会核对实际峰值不超过规划预留。
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Lock
from typing import Iterator

import numpy as np

from .boards import BoardSpec
from .errors import ResourceAdmissionError
from .model import FORWARD, TRANSPOSE


class Meter:
    """统计被跟踪暂存数组的同时存活字节与高水位。"""

    def __init__(self) -> None:
        self.live_bytes = 0
        self.peak_bytes = 0
        self.allocations = 0

    def acquire(self, nbytes: int) -> None:
        self.live_bytes += int(nbytes)
        self.allocations += 1
        if self.live_bytes > self.peak_bytes:
            self.peak_bytes = self.live_bytes

    def release(self, nbytes: int) -> None:
        self.live_bytes -= int(nbytes)

    @contextmanager
    def array(self, shape: tuple[int, ...], dtype: np.dtype | str) -> Iterator[np.ndarray]:
        arr = np.empty(shape, dtype=dtype)
        self.acquire(arr.nbytes)
        try:
            yield arr
        finally:
            self.release(arr.nbytes)


@dataclass(frozen=True)
class TilePlan:
    direction: str
    batch_tile: int
    row_block: int   # W 行方向块：forward=输出 N 块；transpose=收缩 N 块
    col_block: int   # W 列方向块：forward=收缩 K 块；transpose=输出 K 块
    peak_bytes: int  # 保守的活跃工作区预留
    board_limit_bytes: int
    batch_size: int
    n: int
    k: int
    notes: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "direction": self.direction,
            "batch_tile": self.batch_tile,
            "row_block": self.row_block,
            "col_block": self.col_block,
            "peak_bytes": self.peak_bytes,
            "board_limit_bytes": self.board_limit_bytes,
            "batch_size": self.batch_size,
            "shape": [self.n, self.k],
            "notes": self.notes,
        }


def phase_peak_bytes(
    direction: str,
    *,
    batch_tile: int,
    row_block: int,
    col_block: int,
    batch_size: int,
    slack: int = 64,
) -> int:
    """按内核实际跟踪的暂存缓冲区估算同时存活字节（保守上界）。

    取点积阶段、缩放阶段、离群修正阶段三者最大值再加对齐余量。
    与 :mod:`twinweight.kernel` 中经 ``Meter`` 计数的数组一一对应：
    码块 int16 + 占据 bool、激活 int64 瓦片、累加/乘积 int64、
    缩放 float64、转置方向的列零点/尺度向量、离群列缓冲。
    """

    dt_code = np.dtype(np.int16).itemsize
    dt_bool = np.dtype(bool).itemsize
    dt_i64 = np.dtype(np.int64).itemsize
    dt_f64 = np.dtype(np.float64).itemsize

    code_block = row_block * col_block * dt_code
    occ_block = row_block * col_block * dt_bool

    if direction == FORWARD:
        # 点积阶段：C[rn,ck] i16 + O[rn,ck] bool + X64[bt,ck]
        #           + acc[bt,rn] i64 + prod[bt,rn] i64
        act = batch_tile * col_block * dt_i64
        acc = batch_tile * row_block * dt_i64
        dot_phase = code_block + occ_block + act + acc + acc
        # 缩放阶段：acc + scale_buf[bt,rn] f64
        scale_phase = acc + batch_tile * row_block * dt_f64
    elif direction == TRANSPOSE:
        # 点积阶段额外有 zvec[ck] i16 与 svec[ck] f64。
        act = batch_tile * row_block * dt_i64
        acc = batch_tile * col_block * dt_i64
        vec = col_block * dt_code + col_block * dt_f64
        dot_phase = code_block + occ_block + act + acc + acc + vec
        # 缩放阶段：acc + scale_buf + svec（zvec 仍存活）
        scale_phase = (
            acc
            + batch_tile * col_block * dt_f64
            + col_block * dt_f64
            + col_block * dt_code
        )
    else:
        raise ValueError(f"未知方向 {direction}")

    # 离群校正阶段：完整批的一列 int 转 f64 与校正乘积（各 B*8）。
    outlier_phase = batch_size * dt_f64 * 2
    return max(dot_phase, scale_phase, outlier_phase) + slack


def _largest_batch_tile(
    direction: str,
    board: BoardSpec,
    batch_size: int,
    *,
    row_block: int | None = None,
    col_block: int | None = None,
    effective_limit: int | None = None,
) -> TilePlan:
    rb = int(row_block or board.row_tile)
    cb = int(col_block or board.col_tile)
    limit = int(board.scratch_bytes if effective_limit is None else effective_limit)
    chosen: TilePlan | None = None
    for bt in range(min(batch_size, 64), 0, -1):
        peak = phase_peak_bytes(
            direction,
            batch_tile=bt,
            row_block=rb,
            col_block=cb,
            batch_size=batch_size,
        )
        if peak <= limit:
            chosen = TilePlan(
                direction=direction,
                batch_tile=bt,
                row_block=rb,
                col_block=cb,
                peak_bytes=peak,
                board_limit_bytes=board.scratch_bytes,
                batch_size=batch_size,
                n=0,
                k=0,
                notes={"effective_limit_bytes": limit},
            )
            break
    if chosen is None:
        # bt=1 仍超限：连最小物理块都放不下，拒绝该请求（不静默缩小语义）。
        peak1 = phase_peak_bytes(
            direction, batch_tile=1, row_block=rb, col_block=cb, batch_size=batch_size
        )
        raise ResourceAdmissionError(
            f"{direction} 方向在最小瓦片 (row={rb},col={cb},bt=1) 下需要 "
            f"{peak1} 字节，超过板卡工作区 {board.scratch_bytes} 字节",
            scope="board",
            required_bytes=peak1,
            limit_bytes=board.scratch_bytes,
            direction=direction,
            suggested={"row_block": rb, "col_block": cb, "batch_tile": 1},
        )
    return chosen


def plan_direction(
    direction: str,
    board: BoardSpec,
    batch_size: int,
    n: int,
    k: int,
    *,
    row_block: int | None = None,
    col_block: int | None = None,
) -> TilePlan:
    """单方向规划：块尺寸对齐板卡物理粒度，批块取能容纳的最大值。"""

    plan = _largest_batch_tile(
        direction, board, batch_size, row_block=row_block, col_block=col_block
    )
    object.__setattr__(plan, "n", n)
    object.__setattr__(plan, "k", k)
    return plan


def plan_pair(
    boards: dict[str, BoardSpec],
    batch_sizes: dict[str, int],
    n: int,
    k: int,
    shared_bytes: int,
) -> dict[str, TilePlan]:
    """同时发起两个方向时的联合规划。

    先按各自板卡上限取最大批块，再枚举 ``(bt_f, bt_t)`` 组合，在满足
    单板上限的前提下选择共享预算 ``shared_bytes`` 内批块吞吐最大的一对。
    """

    candidates: dict[str, list[TilePlan]] = {}
    for direction in (FORWARD, TRANSPOSE):
        board = boards[direction]
        b = int(batch_sizes[direction])
        rb, cb = board.row_tile, board.col_tile
        options = []
        for bt in range(1, min(b, 64) + 1):
            peak = phase_peak_bytes(
                direction, batch_tile=bt, row_block=rb, col_block=cb, batch_size=b
            )
            if peak <= board.scratch_bytes:
                options.append(
                    TilePlan(
                        direction=direction,
                        batch_tile=bt,
                        row_block=rb,
                        col_block=cb,
                        peak_bytes=peak,
                        board_limit_bytes=board.scratch_bytes,
                        batch_size=b,
                        n=n,
                        k=k,
                    )
                )
        if not options:
            raise ResourceAdmissionError(
                f"{direction} 方向最小瓦片也无法满足板卡 {board.scratch_bytes} 字节",
                scope="board",
                required_bytes=phase_peak_bytes(
                    direction, batch_tile=1, row_block=rb, col_block=cb, batch_size=b
                ),
                limit_bytes=board.scratch_bytes,
                direction=direction,
            )
        candidates[direction] = options

    best_plans: dict[str, TilePlan] | None = None
    best_score: tuple[int, int] | None = None
    for pf in candidates[FORWARD]:
        for pt in candidates[TRANSPOSE]:
            total = pf.peak_bytes + pt.peak_bytes
            if total <= shared_bytes:
                # 优先最大化两方向批块之和，平局时优先 forward 批块。
                score = (pf.batch_tile + pt.batch_tile, pf.batch_tile)
                if best_score is None or score > best_score:
                    best_score = score
                    best_plans = {FORWARD: pf, TRANSPOSE: pt}
    if best_plans is None:
        # 即使 bt=1 组合也超共享预算：给出最小需求并拒绝。
        pf0, pt0 = candidates[FORWARD][0], candidates[TRANSPOSE][0]
        # options 按 bt 从 1 递增 append，[0] 即 bt=1。
        raise ResourceAdmissionError(
            f"两方向最小活跃工作区合计 {pf0.peak_bytes + pt0.peak_bytes} 字节 "
            f"超过共享预算 {shared_bytes} 字节",
            scope="shared",
            required_bytes=pf0.peak_bytes + pt0.peak_bytes,
            limit_bytes=shared_bytes,
            directions=[FORWARD, TRANSPOSE],
            per_direction={FORWARD: pf0.peak_bytes, TRANSPOSE: pt0.peak_bytes},
        )
    return best_plans


@dataclass
class Reservation:
    ledger: "WorkspaceLedger"
    direction: str
    bytes: int
    token: int

    def release(self) -> None:
        self.ledger._release(self)

    def __enter__(self) -> "Reservation":
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()


class WorkspaceLedger:
    """共享工作区账本：为在途方向请求预留峰值，保证并发合计不破上限。"""

    def __init__(self, shared_bytes: int):
        self.shared_bytes = int(shared_bytes)
        self.used_bytes = 0
        self.peak_used_bytes = 0
        self._reservations: dict[int, Reservation] = {}
        self._next = 0
        self._lock = Lock()

    def reserve(
        self,
        direction: str,
        required_bytes: int,
        *,
        board_limit_bytes: int | None = None,
    ) -> Reservation:
        required = int(required_bytes)
        if board_limit_bytes is not None and required > int(board_limit_bytes):
            raise ResourceAdmissionError(
                f"{direction} 请求工作区 {required} 超过板端上限 {board_limit_bytes}",
                scope="board",
                required_bytes=required,
                limit_bytes=int(board_limit_bytes),
                direction=direction,
            )
        with self._lock:
            if self.used_bytes + required > self.shared_bytes:
                raise ResourceAdmissionError(
                    f"并发工作区接纳失败: 已预留 {self.used_bytes} + 请求 {required} "
                    f"超过共享上限 {self.shared_bytes}",
                    scope="shared",
                    required_bytes=required,
                    limit_bytes=self.shared_bytes,
                    direction=direction,
                    used_bytes=self.used_bytes,
                )
            self._next += 1
            token = self._next
            res = Reservation(self, direction, required, token)
            self._reservations[token] = res
            self.used_bytes += required
            self.peak_used_bytes = max(self.peak_used_bytes, self.used_bytes)
        return res

    def _release(self, res: Reservation) -> None:
        with self._lock:
            if res.token in self._reservations:
                del self._reservations[res.token]
                self.used_bytes -= res.bytes

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "shared_bytes": self.shared_bytes,
                "used_bytes": self.used_bytes,
                "peak_used_bytes": self.peak_used_bytes,
                "active": [
                    {"direction": r.direction, "bytes": r.bytes}
                    for r in self._reservations.values()
                ],
            }
