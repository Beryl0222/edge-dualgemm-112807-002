"""两端板卡能力与板端发现页（带规范摘要，截断/不符即拒收）。

发现页是板端对外暴露的能力文档，JSON 形态::

    {"doc": "twinweight-board-discovery/v1",
     "board": { ...能力字段... },
     "body_length": <canonical(board) 字节数>,
     "body_sha256": "<canonical(board) 的 SHA-256>"}

校验时重新规范化 ``board`` 并比对长度与摘要；文件截断导致 JSON 不可解析、
字段缺失、长度不符或摘要不符，都抛 :class:`DiscoveryPageError`，
调用方必须拒绝受影响制品方向，而不是按零页/默认能力补全。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .codec import canonical_json, sha256_bytes
from .errors import DiscoveryPageError
from .model import FORWARD, TRANSPOSE

DISCOVERY_DOC = "twinweight-board-discovery/v1"

# capture.json 中板卡条目 -> 本项目方向/板角色的映射。
BOARD_CAPTURE_KEYS = {
    FORWARD: "board_class",
    TRANSPOSE: "board_diagnostic",
}
BOARD_IDS = {
    FORWARD: "BOARD-SORT-CLASS-01",
    TRANSPOSE: "BOARD-DIAG-RECON-01",
}
BOARD_ROLES = {
    FORWARD: "classification",
    TRANSPOSE: "diagnostic",
}
DEFAULT_LAYOUTS = {
    FORWARD: ["row-nibble-stream-v1"],
    TRANSPOSE: ["row-nibble-stream-v1", "second-layout-v1"],
}
FIRMWARE = {
    FORWARD: "class-fw-2.3.1",
    TRANSPOSE: "diag-fw-1.9.0",
}


@dataclass(frozen=True)
class BoardSpec:
    """一块板的能力、物理块粒度、常驻工作区与校准误差上限。"""

    board_id: str
    role: str
    direction: str
    row_tile: int
    col_tile: int
    scratch_bytes: int
    max_abs_error: float
    layouts: tuple[str, ...] = ()
    firmware: str = ""
    accepted_group_boundaries: tuple[list[int], ...] = ()
    discovery_sha256: str | None = None
    discovery_path: str | None = None

    def __post_init__(self) -> None:
        if self.row_tile <= 0 or self.col_tile <= 0:
            raise DiscoveryPageError("物理块粒度必须为正", reason="bad_tile")
        if self.scratch_bytes <= 0:
            raise DiscoveryPageError("scratch_bytes 必须为正", reason="bad_scratch")
        if self.max_abs_error < 0:
            raise DiscoveryPageError("误差上限不能为负", reason="bad_error_limit")

    def to_capability_dict(self) -> dict[str, Any]:
        return {
            "board_id": self.board_id,
            "role": self.role,
            "direction": self.direction,
            "row_tile": self.row_tile,
            "col_tile": self.col_tile,
            "scratch_bytes": self.scratch_bytes,
            "max_abs_error": self.max_abs_error,
            "layouts": list(self.layouts),
            "firmware": self.firmware,
            "accepted_group_boundaries": [list(b) for b in self.accepted_group_boundaries],
        }

    def supports_direction(self, direction: str) -> bool:
        return self.direction == direction

    def has_layout(self, layout: str) -> bool:
        return layout in self.layouts


def board_from_capture(
    capture: dict[str, Any],
    direction: str,
    *,
    group_boundaries: list[list[int]] | None = None,
) -> BoardSpec:
    """从采集清单的板卡能力条目构造 :class:`BoardSpec`（尚未经过发现页校验）。"""

    key = BOARD_CAPTURE_KEYS[direction]
    raw = capture[key]
    boundaries = tuple(
        [int(g[0]), int(g[1])] for g in (group_boundaries or capture.get("group_k", []))
    )
    return BoardSpec(
        board_id=BOARD_IDS[direction],
        role=BOARD_ROLES[direction],
        direction=direction,
        row_tile=int(raw["row_tile"]),
        col_tile=int(raw["col_tile"]),
        scratch_bytes=int(raw["scratch_bytes"]),
        max_abs_error=float(raw["max_abs_error"]),
        layouts=tuple(DEFAULT_LAYOUTS[direction]),
        firmware=FIRMWARE[direction],
        accepted_group_boundaries=boundaries,
    )


def make_discovery_page(spec: BoardSpec) -> dict[str, Any]:
    """生成带规范摘要的发现页文档（dict，可直接 json 写出）。"""

    board = spec.to_capability_dict()
    body = canonical_json(board)
    return {
        "doc": DISCOVERY_DOC,
        "board": board,
        "body_length": len(body),
        "body_sha256": sha256_bytes(body),
    }


def write_discovery_page(path: Path | str, spec: BoardSpec) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    page = make_discovery_page(spec)
    path.write_text(json.dumps(page, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return path


def _parse_board(body: dict[str, Any], *, source: str) -> BoardSpec:
    required = ["board_id", "role", "direction", "row_tile", "col_tile",
                "scratch_bytes", "max_abs_error", "layouts"]
    missing = [k for k in required if k not in body]
    if missing:
        raise DiscoveryPageError(
            f"发现页 {source} 缺少能力字段: {missing}（页可能被截断）",
            reason="discovery_truncated",
            missing=missing,
            source=source,
        )
    boundaries = tuple(tuple(b) for b in body.get("accepted_group_boundaries", []))
    try:
        return BoardSpec(
            board_id=str(body["board_id"]),
            role=str(body["role"]),
            direction=str(body["direction"]),
            row_tile=int(body["row_tile"]),
            col_tile=int(body["col_tile"]),
            scratch_bytes=int(body["scratch_bytes"]),
            max_abs_error=float(body["max_abs_error"]),
            layouts=tuple(body["layouts"]),
            firmware=str(body.get("firmware", "")),
            accepted_group_boundaries=boundaries,
        )
    except (TypeError, ValueError) as exc:
        raise DiscoveryPageError(
            f"发现页 {source} 能力字段类型非法: {exc}", reason="discovery_schema", source=source
        ) from exc


def load_discovery_page(path: Path | str) -> BoardSpec:
    """加载并校验板端发现页；任何截断/摘要不符都抛 :class:`DiscoveryPageError`。"""

    path = Path(path)
    try:
        raw = path.read_bytes()
    except FileNotFoundError as exc:
        raise DiscoveryPageError(f"发现页不存在: {path}", reason="discovery_missing") from exc
    try:
        page = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DiscoveryPageError(
            f"发现页 {path} 被截断或不是合法 JSON: {exc}",
            reason="discovery_truncated",
            path=str(path),
            raw_bytes=len(raw),
        ) from exc
    if not isinstance(page, dict) or page.get("doc") != DISCOVERY_DOC:
        raise DiscoveryPageError(
            f"发现页 {path} 文档标识不符", reason="discovery_schema", path=str(path)
        )
    body = page.get("board")
    if not isinstance(body, dict):
        raise DiscoveryPageError(
            f"发现页 {path} 缺少 board 能力体（截断）",
            reason="discovery_truncated",
            path=str(path),
        )
    canonical = canonical_json(body)
    declared_len = page.get("body_length")
    declared_sha = page.get("body_sha256")
    if declared_len is None or declared_sha is None:
        raise DiscoveryPageError(
            f"发现页 {path} 缺少 body_length/body_sha256（截断）",
            reason="discovery_truncated",
            path=str(path),
        )
    if int(declared_len) != len(canonical):
        raise DiscoveryPageError(
            f"发现页 {path} 长度不符: 声明 {declared_len}，实际 {len(canonical)}",
            reason="discovery_truncated",
            path=str(path),
            declared_length=int(declared_len),
            actual_length=len(canonical),
        )
    actual_sha = sha256_bytes(canonical)
    if actual_sha != declared_sha:
        raise DiscoveryPageError(
            f"发现页 {path} 校验不符: 摘要 {actual_sha} != {declared_sha}",
            reason="discovery_checksum_mismatch",
            path=str(path),
            expected=declared_sha,
            actual=actual_sha,
        )
    spec = _parse_board(body, source=str(path))
    object.__setattr__(spec, "discovery_sha256", declared_sha)
    object.__setattr__(spec, "discovery_path", str(path))
    return spec


def discovery_path_for(direction: str, boards_dir: Path | str) -> Path:
    name = {
        FORWARD: "board_class.json",
        TRANSPOSE: "board_diagnostic.json",
    }[direction]
    return Path(boards_dir) / name
