"""方向校准：用该方向的校准输入与独立实数导入小样比对，
并按板卡门限/工作区上限产出可核对的方向凭据。

量化误差（校准超门限）、制品损坏（加载/发现页失败）、资源无法接纳
（规划/账本拒绝）在这里各自落到不同的 ``reject_reason``，不会混为一谈。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .boards import BoardSpec
from .kernel import ComputeResult, run_direction
from .model import FORWARD, TRANSPOSE, WeightArtifact
from .samples import SampleTensor
from .workspace import Meter, plan_direction


def independent_real_output(
    raw_import: np.ndarray,
    x: np.ndarray,
    direction: str,
) -> np.ndarray:
    """独立实数路径：直接用未量化导入权重做 float64 GEMM。

    forward: ``X[B,K] @ R[N,K].T -> [B,N]``；
    transpose: ``X[B,N] @ R[N,K] -> [B,K]``。
    """

    xf = x.astype(np.float64)
    rf = np.asarray(raw_import, dtype=np.float64)
    if direction == FORWARD:
        return xf @ rf.T
    if direction == TRANSPOSE:
        return xf @ rf
    raise ValueError(f"未知方向 {direction}")


def band_evidence(
    y_quant: np.ndarray,
    y_real: np.ndarray,
    direction: str,
    bands: list[list[int]] | tuple[Any, ...],
) -> list[dict[str, Any]]:
    """按板侧校准观测分带计算带内最大绝对误差。

    forward 的输出轴是 N（W 行），对应 ``calibration.row_groups``；
    transpose 的输出轴是 K（W 列），对应 ``calibration.col_groups``。
    三元组末项是分带编号，原样保留。
    """

    err = np.abs(y_quant - y_real)
    out: list[dict[str, Any]] = []
    for band in bands:
        a, b, band_id = int(band[0]), int(band[1]), band[2]
        if direction == FORWARD:
            slab = err[:, a:b]
            axis = "row(N)"
        else:
            slab = err[:, a:b]
            axis = "col(K)"
        out.append(
            {
                "band_id": band_id,
                "axis": axis,
                "start": a,
                "end": b,
                "max_abs_error": float(slab.max()) if slab.size else 0.0,
            }
        )
    return out


@dataclass
class DirectionCredential:
    artifact_id: str
    artifact_sha256: str | None
    direction: str
    accepted: bool
    reject_reason: str | None
    metric_max_abs_error: float | None
    limit_max_abs_error: float
    board: dict[str, Any]
    calibration_input: dict[str, Any]
    raw_import: dict[str, Any]
    band_evidence: list[dict[str, Any]] = field(default_factory=list)
    workspace: dict[str, Any] = field(default_factory=dict)
    kernel: dict[str, Any] = field(default_factory=dict)
    heldout: dict[str, Any] | None = None
    error: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_id": self.artifact_id,
            "artifact_sha256": self.artifact_sha256,
            "direction": self.direction,
            "accepted": self.accepted,
            "reject_reason": self.reject_reason,
            "metric_max_abs_error": self.metric_max_abs_error,
            "limit_max_abs_error": self.limit_max_abs_error,
            "board": self.board,
            "calibration_input": self.calibration_input,
            "raw_import": self.raw_import,
            "band_evidence": self.band_evidence,
            "workspace": self.workspace,
            "kernel": self.kernel,
            "heldout": self.heldout,
            "error": self.error,
        }


def _tensor_ref(t: SampleTensor) -> dict[str, Any]:
    return {
        "name": t.name,
        "sha256": t.sha256,
        "dtype": str(t.array.dtype),
        "shape": list(t.array.shape),
    }


def group_boundary_check(board: BoardSpec, art: WeightArtifact) -> dict[str, Any]:
    """核对制品量化组边界是否在板端发现页声明的可接受边界内。

    发现页的 ``accepted_group_boundaries`` 是板端固件认可的逻辑 K 分组；
    若声明了清单，则制品的每个非空量化组必须与之一致（组绑定只认逻辑
    坐标，方向/访存顺序不改变它）。未声明清单时跳过（例如合成夹具板）。
    """

    if not board.accepted_group_boundaries:
        return {"checked": False, "reason": "board_declares_no_boundary_list"}
    accepted = {tuple(int(v) for v in b) for b in board.accepted_group_boundaries}
    actual = {(g.start, g.end) for g in art.groups if not g.is_empty}
    unsupported = sorted(actual - accepted)
    return {
        "checked": True,
        "ok": not unsupported,
        "accepted": sorted(accepted),
        "actual": sorted(actual),
        "unsupported": unsupported,
    }


def calibrate_direction(
    art: WeightArtifact,
    direction: str,
    x_tensor: SampleTensor | np.ndarray,
    raw_tensor: SampleTensor | np.ndarray,
    board: BoardSpec,
    bands: list[list[int]] | tuple[Any, ...],
    *,
    heldout_tensor: SampleTensor | np.ndarray | None = None,
) -> DirectionCredential:
    """执行单制品单方向的完整校准与门限判定。"""

    if isinstance(x_tensor, SampleTensor):
        x = x_tensor.array
        x_ref = _tensor_ref(x_tensor)
    else:
        x = np.asarray(x_tensor)
        x_ref = {"name": "<array>", "sha256": None, "dtype": str(x.dtype), "shape": list(x.shape)}
    if isinstance(raw_tensor, SampleTensor):
        raw = raw_tensor.array
        raw_ref = _tensor_ref(raw_tensor)
    else:
        raw = np.asarray(raw_tensor)
        raw_ref = {"name": "<array>", "sha256": None, "dtype": str(raw.dtype),
                   "shape": list(raw.shape)}

    base = DirectionCredential(
        artifact_id=art.artifact_id,
        artifact_sha256=art.artifact_sha256,
        direction=direction,
        accepted=False,
        reject_reason=None,
        metric_max_abs_error=None,
        limit_max_abs_error=board.max_abs_error,
        board=board.to_capability_dict() | {"discovery_sha256": board.discovery_sha256,
                                            "discovery_path": board.discovery_path},
        calibration_input=x_ref,
        raw_import=raw_ref,
    )

    # 0) 板端可接受组边界兼容性（组绑定是逻辑坐标事实）。
    boundary = group_boundary_check(board, art)
    if boundary.get("checked") and not boundary.get("ok"):
        base.reject_reason = "group_boundary_unsupported"
        base.error = {"code": "group_boundary_unsupported",
                      "message": "制品量化组边界不在板端可接受清单内",
                      "details": boundary}
        base.workspace = {"group_boundary_check": boundary}
        return base

    # 1) 工作区规划：资源无法接纳是独立失败类别。
    try:
        plan = plan_direction(direction, board, int(x.shape[0]), art.n, art.k)
    except Exception as exc:  # ResourceAdmissionError 等
        base.reject_reason = "resource_unavailable"
        base.error = getattr(exc, "to_dict", lambda: {"message": str(exc)})()
        base.workspace = {"error": str(exc)}
        return base

    # 2) 流式计算（制品在此之前已通过加载期完整性校验）。
    meter = Meter()
    try:
        result: ComputeResult = run_direction(art, x, direction, plan, meter=meter)
    except Exception as exc:
        base.reject_reason = "compute_error"
        base.error = getattr(exc, "to_dict", lambda: {"message": str(exc)})()
        return base

    # 3) 与独立实数导入小样比对。
    y_real = independent_real_output(raw, x, direction)
    metric = float(np.abs(result.y - y_real).max())
    bands_ev = band_evidence(result.y, y_real, direction, bands)

    heldout_info: dict[str, Any] | None = None
    if heldout_tensor is not None:
        hx = heldout_tensor.array if isinstance(heldout_tensor, SampleTensor) else np.asarray(heldout_tensor)
        try:
            hplan = plan_direction(direction, board, int(hx.shape[0]), art.n, art.k)
            hres = run_direction(art, hx, direction, hplan, meter=Meter())
            h_real = independent_real_output(raw, hx, direction)
            heldout_info = {
                "input": _tensor_ref(heldout_tensor) if isinstance(heldout_tensor, SampleTensor)
                else {"name": "<array>"},
                "max_abs_error": float(np.abs(hres.y - h_real).max()),
                "workspace_peak_bytes": hres.workspace_peak_bytes,
            }
        except Exception as exc:  # heldout 是额外请求，失败不影响主门限
            heldout_info = {"error": str(exc)}

    workspace_ok = (
        result.workspace_peak_bytes <= board.scratch_bytes
        and result.notes["within_plan"]
    )
    error_ok = metric <= board.max_abs_error
    accepted = bool(error_ok and workspace_ok)
    if not workspace_ok:
        base.reject_reason = "workspace_limit_exceeded"
    elif not error_ok:
        base.reject_reason = "calibration_error_exceeded"
    else:
        base.reject_reason = None

    base.accepted = accepted
    base.metric_max_abs_error = metric
    base.band_evidence = bands_ev
    base.workspace = {
        "group_boundary_check": boundary,
        "plan": plan.to_dict(),
        "actual_peak_bytes": result.workspace_peak_bytes,
        "board_scratch_bytes": board.scratch_bytes,
        "within_board_limit": result.workspace_peak_bytes <= board.scratch_bytes,
        "within_plan": result.notes["within_plan"],
    }
    base.kernel = {
        "accumulator_dtype": result.accumulator_dtype,
        "chunks": result.chunks,
        "outlier_corrections": result.outlier_corrections,
        "output_shape": list(result.y.shape),
        "meter": result.meter,
    }
    base.heldout = heldout_info
    return base
