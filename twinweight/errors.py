"""错误分类：把三类本质不同的失败分开，避免笼统失败触发错误回退。

* :class:`ArtifactIntegrityError` —— 制品/发现页损坏或身份不符
  （校验和不符、截断、格式错误、固定身份不一致）。受影响制品必须拒收，
  绝不能当作零页补进去。
* :class:`ResourceAdmissionError` —— 当前资源（板端常驻工作区或双方向
  共享工作区）无法接纳该请求；调用方可以缩小瓦片/批块后重试。
* :class:`CalibrationGateError` —— 制品本身完整、计算可运行，但某方向
  校准误差超过板卡门限；这是量化质量判定，不是损坏。
* :class:`ProtocolViolation` —— 输入协议本身不合法（形状/组边界/离群坐标
  无占据位等），与上面三类运营失败不同。
"""
from __future__ import annotations

from typing import Any


class TwinWeightError(Exception):
    """所有 twinweight 错误的基类，携带稳定机器可读 code。"""

    code = "twinweight_error"

    def __init__(
        self,
        message: str = "",
        *,
        details: dict[str, Any] | None = None,
        **extra: Any,
    ):
        super().__init__(message or self.code)
        self.message = message or self.code
        self.details: dict[str, Any] = dict(details or {})
        self.details.update(extra)

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


class ProtocolViolation(TwinWeightError):
    """采集协议或制品结构违反约定（例如离群坐标没有占据位）。"""

    code = "protocol_violation"


class ArtifactIntegrityError(TwinWeightError):
    """制品字节/身份完整性失败的基类。"""

    code = "artifact_integrity"


class ArtifactCorruptionError(ArtifactIntegrityError):
    """权重制品损坏：魔数/帧/段校验和/整文件摘要不符或文件截断。"""

    code = "artifact_corruption"

    def __init__(self, message: str = "", *, reason: str = "unknown", **details: Any):
        details.setdefault("reason", reason)
        super().__init__(message or reason, details=details)


class DiscoveryPageError(ArtifactIntegrityError):
    """板端发现页截断或校验不符；受影响板卡/制品方向不予接纳。"""

    code = "discovery_page_invalid"

    def __init__(self, message: str = "", *, reason: str = "unknown", **details: Any):
        details.setdefault("reason", reason)
        super().__init__(message or reason, details=details)


class IdentityMismatchError(ArtifactIntegrityError):
    """请求固定的权重身份与实际加载制品不一致（切换/串版防护）。"""

    code = "identity_mismatch"


class ResourceAdmissionError(TwinWeightError):
    """工作区预算无法接纳请求（单板上限或双方向共享上限）。"""

    code = "resource_unavailable"

    def __init__(
        self,
        message: str = "",
        *,
        scope: str = "board",
        required_bytes: int = 0,
        limit_bytes: int = 0,
        direction: str | None = None,
        **details: Any,
    ):
        details.update(
            scope=scope,
            required_bytes=required_bytes,
            limit_bytes=limit_bytes,
            direction=direction,
        )
        super().__init__(message or "workspace budget exceeded", details=details)


class CalibrationGateError(TwinWeightError):
    """某方向校准误差超过板卡门限（量化质量不达标，制品未必损坏）。"""

    code = "calibration_gate_failed"

    def __init__(self, message: str = "", *, credential: dict[str, Any] | None = None):
        super().__init__(message or "calibration gate exceeded", details={"credential": credential or {}})


class IntegerAccumulationError(TwinWeightError):
    """整数累加超出 int64 安全范围（当前样本不会触发，留作显式防护）。"""

    code = "integer_accumulator_overflow"


# CLI 退出码映射：三类失败在进程层面也可区分。
EXIT_CODES = {
    TwinWeightError.code: 1,
    ProtocolViolation.code: 3,
    ArtifactCorruptionError.code: 10,
    DiscoveryPageError.code: 10,
    IdentityMismatchError.code: 13,
    ResourceAdmissionError.code: 11,
    CalibrationGateError.code: 12,
    IntegerAccumulationError.code: 14,
}


def exit_code_for(exc: BaseException) -> int:
    if isinstance(exc, TwinWeightError):
        return EXIT_CODES.get(exc.code, 1)
    return 1
