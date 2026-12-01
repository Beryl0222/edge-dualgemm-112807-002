"""成对发布判定、凭据汇总与“接单即固定制品”的作业调度。

策略（对应任务中的发布故事）：

* 两个生产头引用**同一份**权重制品的两个方向，因此生产成对发布要求
  该标签在 forward 与 transpose 两个方向都拿到 accepted 凭据；
* 新制品可能只在一个方向达标（例如 W21 正向 0.046≤0.15、反向
  0.025>0.018）：分别出具方向凭据，候选不提升为成对发布，
  两个生产头继续使用旧的成对发布（W20）；
* 诊断重放可以显式指定“受支持的单方向制品”，调用方始终拿到
  可核对的权重身份；
* 作业在接单时按 SHA-256 固定制品身份；之后切换当前发布指针，
  已接单作业仍从内容寻址库按固定摘要加载原制品。
"""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .artifact import ArtifactStore, load_artifact
from .boards import BoardSpec
from .calibrate import DirectionCredential
from .errors import CalibrationGateError, ProtocolViolation
from .kernel import ComputeResult, run_direction
from .model import FORWARD, TRANSPOSE, WeightArtifact
from .workspace import Meter, plan_direction


def decide_release(
    qualification: dict[str, Any],
    *,
    preferred_label: str = "W20",
) -> dict[str, Any]:
    """根据资格报告产出成对发布决策（纯函数，便于测试）。"""

    artifacts = qualification.get("artifacts", {})
    order = list(artifacts.keys())
    paired: list[str] = []
    direction_status: dict[str, dict[str, bool]] = {}
    credentials_summary: dict[str, dict[str, Any]] = {}

    for label in order:
        art_report = artifacts[label]
        dirs = art_report.get("directions", {})
        status = {
            FORWARD: bool(dirs.get(FORWARD, {}).get("accepted")),
            TRANSPOSE: bool(dirs.get(TRANSPOSE, {}).get("accepted")),
        }
        direction_status[label] = status
        credentials_summary[label] = {
            "artifact_id": art_report.get("identity", {}).get("artifact_id", label),
            "artifact_sha256": art_report.get("identity", {}).get("sha256"),
            "directions": {
                d: {
                    "accepted": c.get("accepted"),
                    "reject_reason": c.get("reject_reason"),
                    "metric_max_abs_error": c.get("metric_max_abs_error"),
                    "limit_max_abs_error": c.get("limit_max_abs_error"),
                }
                for d, c in dirs.items()
            },
        }
        if status[FORWARD] and status[TRANSPOSE]:
            paired.append(label)

    if preferred_label in paired:
        # 既有生产成对发布仍双向达标：继续使用旧的成对发布。
        production_label = preferred_label
        decision = "keep_paired_release"
    elif paired:
        # 旧发布不再达标而存在新的双向达标制品：给出可提升的计划。
        production_label = paired[0]
        decision = "promote_candidate_pair"
    else:
        current = qualification.get("current_pair") or {}
        production_label = current.get("paired_release")
        decision = "no_deliverable_pair"

    production_identity = None
    if production_label and production_label in artifacts:
        production_identity = artifacts[production_label].get("identity")

    candidate = None
    for label in order:
        if label == production_label:
            continue
        st = direction_status[label]
        if st[FORWARD] or st[TRANSPOSE]:
            candidate = {
                "label": label,
                "sha256": credentials_summary[label]["artifact_sha256"],
                "forward_deliverable": st[FORWARD],
                "transpose_deliverable": st[TRANSPOSE],
                "note": "单方向可交付；方向凭据分别出具，不自动替换成对生产发布",
            }
            break

    plan = {
        "decision": decision,
        "policy": "两个生产头共用同一制品；仅当候选两方向均达标才提升为成对发布",
        "production": {
            "paired_release": production_label,
            "artifact_sha256": production_identity is not None
            and production_identity.get("sha256"),
            "forward_ref": production_label,
            "transpose_ref": production_label,
            "identity": production_identity,
        },
        "paired_deliverable_labels": paired,
        "direction_status": direction_status,
        "candidate": candidate,
        "credentials": credentials_summary,
        "fallback": (
            "两个生产头继续使用旧的成对发布"
            if decision == "keep_paired_release"
            else ("无任何成对达标制品，需人工处置" if decision == "no_deliverable_pair"
                  else "候选已双向达标，可执行切换")
        ),
    }
    return plan


@dataclass
class JobTicket:
    ticket_id: str
    artifact_label: str
    artifact_sha256: str
    direction: str
    input_ref: dict[str, Any]
    seq: int
    status: str = "accepted"

    def to_dict(self) -> dict[str, Any]:
        return {
            "ticket_id": self.ticket_id,
            "seq": self.seq,
            "status": self.status,
            "artifact_label": self.artifact_label,
            "artifact_sha256": self.artifact_sha256,
            "direction": self.direction,
            "input": self.input_ref,
        }


class JobDispatcher:
    """接单时固定制品身份；执行时按摘要从内容库取原制品。"""

    def __init__(self, store: ArtifactStore, *, qualification: dict[str, Any] | None = None):
        self.store = store
        self.qualification = qualification
        self._seq = 0
        self.tickets: dict[str, JobTicket] = {}

    def submit(
        self,
        direction: str,
        x: np.ndarray,
        *,
        label: str | None = None,
        ref: str | None = None,
        input_ref: dict[str, Any] | None = None,
        require_credential: bool = False,
    ) -> JobTicket:
        if direction not in (FORWARD, TRANSPOSE):
            raise ProtocolViolation(f"未知方向 {direction}", reason="bad_direction")
        artifact_ref = label or ref or "W20"
        art = self.store.resolve(artifact_ref)  # 指针/路径/sha，加载即校验
        if art.artifact_sha256 is None:
            self.store.put(art)
        if require_credential and self.qualification is not None:
            cred = (
                self.qualification.get("artifacts", {})
                .get(art.artifact_id, {})
                .get("directions", {})
                .get(direction, {})
            )
            if not cred.get("accepted"):
                raise CalibrationGateError(
                    f"制品 {art.artifact_id} 方向 {direction} 无受支持凭据: "
                    f"{cred.get('reject_reason')}",
                    credential=cred,
                )
        self._seq += 1
        ticket = JobTicket(
            ticket_id=f"JOB-{self._seq:04d}-{uuid.uuid4().hex[:8]}",
            artifact_label=art.artifact_id,
            artifact_sha256=art.artifact_sha256,
            direction=direction,
            input_ref=input_ref or {"kind": "array", "shape": list(np.asarray(x).shape),
                                    "dtype": str(np.asarray(x).dtype)},
            seq=self._seq,
        )
        self.tickets[ticket.ticket_id] = ticket
        return ticket

    def run(
        self,
        ticket: JobTicket,
        x: np.ndarray,
        board: BoardSpec,
        *,
        meter: Meter | None = None,
    ) -> ComputeResult:
        # 关键：按接单时固定的 SHA 从内容寻址库加载，不读当前发布指针。
        art = load_artifact(
            self.store.store_dir / f"{ticket.artifact_sha256}.twa",
            expected_sha256=ticket.artifact_sha256,
            expected_id=ticket.artifact_label,
        )
        plan = plan_direction(ticket.direction, board, int(np.asarray(x).shape[0]),
                              art.n, art.k)
        result = run_direction(
            art, x, ticket.direction, plan, meter=meter,
            expected_sha256=ticket.artifact_sha256,
        )
        ticket.status = "completed"
        return result

    def run_with_artifact(
        self,
        art: WeightArtifact,
        direction: str,
        x: np.ndarray,
        board: BoardSpec,
        *,
        expected_sha256: str | None = None,
    ) -> ComputeResult:
        """不经过票据的直接调用（CLI invoke 也可走 submit/run 留痕）。"""

        plan = plan_direction(direction, board, int(np.asarray(x).shape[0]), art.n, art.k)
        return run_direction(art, x, direction, plan, expected_sha256=expected_sha256)


def write_json(path: Path | str, obj: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")
    return path
