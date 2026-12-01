"""端到端流水线编排：可重复构建、校准判定、发布决策、并发检查、
边界对照与损坏演练。CLI 与测试都调用这里的函数。
"""
from __future__ import annotations

import json
import threading
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from .artifact import (
    ArtifactStore,
    compile_from_capture,
    load_artifact,
    parse_artifact_bytes,
    serialize_artifact,
)
from .boards import (
    BoardSpec,
    DiscoveryPageError,
    discovery_path_for,
    load_discovery_page,
    write_discovery_page,
    board_from_capture,
)
from .calibrate import calibrate_direction
from .codec import sha256_bytes
from .errors import TwinWeightError
from .kernel import Meter, run_direction
from .model import FORWARD, TRANSPOSE, GroupBound, Outlier, WeightArtifact
from .release import JobDispatcher, decide_release, write_json
from .samples import load_capture, load_tensor
from .workspace import WorkspaceLedger, plan_direction, plan_pair


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 构建
# ---------------------------------------------------------------------------

def compile_wide_artifact(capture: dict[str, Any], samples_dir: Path) -> WeightArtifact:
    """从 capture.wide_case 编译独立宽行制品（K=32769 的溢出不规则用例）。"""

    wc = capture["wide_case"]
    page = load_tensor(wc["page"], samples_dir).array
    mask = load_tensor(wc["mask"], samples_dir).array.astype(bool)
    group = GroupBound.from_list(wc["group"])
    return WeightArtifact(
        artifact_id="WIDE",
        shape=tuple(wc["shape"]),
        groups=[group],
        page=page,
        mask=mask,
        outliers=(),
        sources={"wide_case": True, "activation": wc["activation"]},
    )


def build_all(
    capture: dict[str, Any],
    samples_dir: Path | str,
    build_dir: Path | str,
    *,
    labels: tuple[str, ...] = ("W20", "W21", "WIDE"),
) -> ArtifactStore:
    """编译全部制品到内容寻址库并写发布指针与身份清单。"""

    samples_dir = Path(samples_dir)
    store = ArtifactStore(Path(build_dir))
    identities: dict[str, Any] = {}
    for label in labels:
        if label == "WIDE":
            art = compile_wide_artifact(capture, samples_dir)
        else:
            art = compile_from_capture(capture, label, samples_dir)
        sha = store.put(art)
        store.write_pointer(label, art)
        identities[label] = art.identity()
    write_json(store.root / "identities.json", {"artifacts": identities})
    return store


# ---------------------------------------------------------------------------
# 发现页
# ---------------------------------------------------------------------------

def load_boards_dir(
    boards_dir: Path | str,
    capture: dict[str, Any],
) -> tuple[dict[str, BoardSpec], dict[str, dict[str, Any]]]:
    """加载两个方向的发现页；失败方向记录错误而不是抛掉整轮。"""

    boards_dir = Path(boards_dir)
    specs: dict[str, BoardSpec] = {}
    errors: dict[str, dict[str, Any]] = {}
    for direction in (FORWARD, TRANSPOSE):
        path = discovery_path_for(direction, boards_dir)
        try:
            spec = load_discovery_page(path)
        except DiscoveryPageError as exc:
            errors[direction] = exc.to_dict()
            continue
        # 发现页能力必须与采集清单中的板卡条目一致。
        raw_key = {FORWARD: "board_class", TRANSPOSE: "board_diagnostic"}[direction]
        raw = capture[raw_key]
        mismatches = []
        int_fields = ("row_tile", "col_tile", "scratch_bytes")
        for field_name in int_fields:
            if getattr(spec, field_name) != int(raw[field_name]):
                mismatches.append(field_name)
        if spec.max_abs_error != float(raw["max_abs_error"]):
            mismatches.append("max_abs_error")
        if mismatches:
            errors[direction] = {
                "code": "discovery_capability_mismatch",
                "message": f"发现页能力与采集清单不一致: {mismatches}",
                "details": {"fields": mismatches},
            }
            continue
        specs[direction] = spec
    return specs, errors


# ---------------------------------------------------------------------------
# 资格校准
# ---------------------------------------------------------------------------

def qualify_all(
    capture: dict[str, Any],
    samples_dir: Path | str,
    store: ArtifactStore,
    boards: dict[str, BoardSpec],
    *,
    discovery_errors: dict[str, dict[str, Any]] | None = None,
    credentials_dir: Path | str | None = None,
) -> dict[str, Any]:
    """对 sources 中的每个发布 × 两个方向出具凭据。"""

    samples_dir = Path(samples_dir)
    discovery_errors = discovery_errors or {}
    bands_map = {
        FORWARD: capture["calibration"]["row_groups"],
        TRANSPOSE: capture["calibration"]["col_groups"],
    }
    input_map = {FORWARD: "x_class", TRANSPOSE: "x_recon"}
    heldout_map = {FORWARD: "heldout_class", TRANSPOSE: "heldout_recon"}

    report: dict[str, Any] = {
        "format": "twinweight-qualification/v1",
        "shared_scratch_bytes": capture.get("shared_scratch_bytes"),
        "boards": {d: b.to_capability_dict() | {"discovery_sha256": b.discovery_sha256}
                   for d, b in boards.items()},
        "discovery_errors": discovery_errors,
        "artifacts": {},
    }

    for label in capture["sources"]:
        art = store.resolve(label)  # 经指针+内容库加载并校验身份
        raw_name = capture["sources"][label][2]
        raw_t = load_tensor(raw_name, samples_dir)
        art_report: dict[str, Any] = {"identity": art.identity(), "directions": {}}

        for direction in (FORWARD, TRANSPOSE):
            if direction in discovery_errors or direction not in boards:
                err = discovery_errors.get(direction, {
                    "code": "discovery_page_invalid", "message": "板卡发现页不可用"})
                cred = {
                    "artifact_id": label,
                    "artifact_sha256": art.artifact_sha256,
                    "direction": direction,
                    "accepted": False,
                    "reject_reason": "discovery_page_invalid",
                    "metric_max_abs_error": None,
                    "limit_max_abs_error": None,
                    "board": None,
                    "calibration_input": {"name": input_map[direction]},
                    "raw_import": {"name": raw_name},
                    "band_evidence": [],
                    "workspace": {},
                    "kernel": {},
                    "heldout": None,
                    "error": err,
                }
            else:
                x_t = load_tensor(input_map[direction], samples_dir)
                h_t = load_tensor(heldout_map[direction], samples_dir)
                cred_obj = calibrate_direction(
                    art,
                    direction,
                    x_t,
                    raw_t,
                    boards[direction],
                    bands_map[direction],
                    heldout_tensor=h_t,
                )
                cred = cred_obj.to_dict()
            art_report["directions"][direction] = cred
            if credentials_dir is not None:
                write_json(
                    Path(credentials_dir) / f"{label}-{direction}.json", cred
                )
        report["artifacts"][label] = art_report

    return report


# ---------------------------------------------------------------------------
# 并发检查
# ---------------------------------------------------------------------------

def concurrent_check(
    capture: dict[str, Any],
    samples_dir: Path | str,
    store: ArtifactStore,
    boards: dict[str, BoardSpec],
) -> dict[str, Any]:
    """两个方向在两个线程中同时发起，共享账本与 512B 预算一起核验。"""

    samples_dir = Path(samples_dir)
    art = store.resolve("W20")
    xc = load_tensor("x_class", samples_dir).array
    xr = load_tensor("x_recon", samples_dir).array
    shared = int(capture["shared_scratch_bytes"])
    pair = plan_pair(
        boards,
        {FORWARD: int(xc.shape[0]), TRANSPOSE: int(xr.shape[0])},
        art.n,
        art.k,
        shared,
    )
    ledger = WorkspaceLedger(shared)
    outcomes: dict[str, dict[str, Any]] = {}
    errors: dict[str, str] = {}
    barrier = threading.Barrier(2)

    def worker(direction: str, x: np.ndarray) -> None:
        try:
            barrier.wait(timeout=10)
            plan = pair[direction]
            with ledger.reserve(
                direction, plan.peak_bytes,
                board_limit_bytes=boards[direction].scratch_bytes,
            ):
                meter = Meter()
                result = run_direction(art, x, direction, plan, meter=meter)
                outcomes[direction] = {
                    "peak_bytes": result.workspace_peak_bytes,
                    "planned_peak_bytes": plan.peak_bytes,
                    "board_limit_bytes": boards[direction].scratch_bytes,
                    "within_board": result.workspace_peak_bytes <= boards[direction].scratch_bytes,
                    "within_plan": result.notes["within_plan"],
                    "output_shape": list(result.y.shape),
                    "metric_vs_raw": _metric_w20(capture, samples_dir, direction, result.y),
                }
        except Exception as exc:  # 记录线程失败，主线程汇总
            errors[direction] = f"{type(exc).__name__}: {exc}"

    threads = [
        threading.Thread(target=worker, args=(FORWARD, xc), name="tw-forward"),
        threading.Thread(target=worker, args=(TRANSPOSE, xr), name="tw-transpose"),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)

    ledger_snap = ledger.snapshot()
    ok = (
        not errors
        and all(o["within_board"] and o["within_plan"] for o in outcomes.values())
        and ledger_snap["peak_used_bytes"] <= shared
        and set(outcomes) == {FORWARD, TRANSPOSE}
    )
    return {
        "ok": ok,
        "shared_bytes": shared,
        "plans": {d: p.to_dict() for d, p in pair.items()},
        "ledger": ledger_snap,
        "directions": outcomes,
        "errors": errors,
    }


def _metric_w20(capture: dict[str, Any], samples_dir: Path, direction: str, y_quant: np.ndarray) -> float:
    raw_name = capture["sources"]["W20"][2]
    raw = load_tensor(raw_name, samples_dir).array
    x_name = FORWARD and "x_class" if direction == FORWARD else "x_recon"
    x = load_tensor(x_name, samples_dir).array
    if direction == FORWARD:
        y_ref = x.astype(np.float64) @ raw.T
    else:
        y_ref = x.astype(np.float64) @ raw
    return float(np.abs(y_quant - y_ref).max())


# ---------------------------------------------------------------------------
# 边界夹具对照
# ---------------------------------------------------------------------------

def run_edge_check(fixture_path: Path | str | None = None) -> dict[str, Any]:
    """用独立 Fraction 预言机生成的夹具核对内核（含溢出/尾组/空组/离群）。"""

    path = Path(fixture_path) if fixture_path else repo_root() / "fixtures" / "edge_cases.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    case_reports = []
    all_ok = True
    for case in doc["cases"]:
        n, k = case["shape"]
        page = np.asarray(case["packed"]["values"], dtype=case["packed"]["dtype"])
        mask = np.asarray(case["mask"]["values"], dtype=case["mask"]["dtype"]).astype(bool)
        groups = [GroupBound.from_list(g) for g in case["groups"]]
        outliers = tuple(Outlier.from_list(o) for o in case["outliers"])
        art = WeightArtifact(case["name"], (n, k), groups, page, mask, outliers)
        cfg = case["plan"]
        board = BoardSpec(
            board_id=f"EDGE-{case['name'][:24]}",
            role="edge",
            direction=FORWARD,
            row_tile=int(cfg["row_tile"]),
            col_tile=int(cfg["col_tile"]),
            scratch_bytes=int(cfg["scratch_bytes"]),
            max_abs_error=1e12,
        )
        rep: dict[str, Any] = {"name": case["name"], "directions": {}}
        for direction, act_key in ((FORWARD, "forward"), (TRANSPOSE, "transpose")):
            adoc = case["activations"][act_key]
            x = np.asarray(adoc["values"], dtype=adoc["dtype"])
            plan = plan_direction(
                direction, board, int(x.shape[0]), n, k,
                row_block=int(cfg["row_tile"]), col_block=int(cfg["col_tile"]),
            )
            meter = Meter()
            res = run_direction(art, x, direction, plan, meter=meter)
            expected = np.asarray(case["expected"][act_key], dtype=np.float64)
            max_err = float(np.abs(res.y - expected).max())
            real = np.asarray(case["real_import"]["values"], dtype=np.float64)
            if direction == FORWARD:
                y_real = x.astype(np.float64) @ real.T
            else:
                y_real = x.astype(np.float64) @ real
            max_err_real = float(np.abs(res.y - y_real).max())
            ok = (
                max_err <= 1e-8
                and max_err_real <= 1e-8
                and res.notes["within_plan"]
                and res.workspace_peak_bytes <= int(cfg["scratch_bytes"])
            )
            rep["directions"][direction] = {
                "ok": ok,
                "max_abs_error_vs_independent_fraction": max_err,
                "max_abs_error_vs_real_import_gemm": max_err_real,
                "workspace_peak_bytes": res.workspace_peak_bytes,
                "planned_peak_bytes": plan.peak_bytes,
                "outlier_corrections": res.outlier_corrections,
            }
            all_ok = all_ok and ok
        if "oracle_exact_forward" in case:
            x = np.asarray(case["activations"]["forward"]["values"],
                           dtype=case["activations"]["forward"]["dtype"])
            plan = plan_direction(FORWARD, board, int(x.shape[0]), n, k,
                                  row_block=int(cfg["row_tile"]),
                                  col_block=int(cfg["col_tile"]))
            res = run_direction(art, x, FORWARD, plan, meter=Meter())
            exact = [int(v) for v in case["oracle_exact_forward"]]
            got = [float(res.y[i, 0]) for i in range(x.shape[0])]
            match = all(abs(g - e) < 1.0 for g, e in zip(got, exact))
            rep["int64_overflow_oracle"] = {
                "ok": match,
                "exact": exact,
                "kernel": got,
                "int32_would_overflow": any(e > np.iinfo(np.int32).max for e in exact),
            }
            all_ok = all_ok and match
        case_reports.append(rep)
    return {"ok": all_ok, "fixture": str(path), "cases": case_reports}


def independent_wide_exact(samples_dir: Path | str, capture: dict[str, Any]) -> dict[str, Any]:
    """用纯 Python 直接读宽行 JSON 做独立精确点积（不经过 twinweight 解码）。"""

    samples_dir = Path(samples_dir)
    wc = capture["wide_case"]
    x_doc = json.loads((samples_dir / f"{wc['activation']}.json").read_text())
    p_doc = json.loads((samples_dir / f"{wc['page']}.json").read_text())
    m_doc = json.loads((samples_dir / f"{wc['mask']}.json").read_text())
    x = x_doc["values"]
    page = p_doc["values"][0]
    mask = m_doc["values"][0]
    k = wc["shape"][1]
    exact_rows = []
    for row in x:
        total = 0
        for c in range(k):
            byte = page[c // 2]
            code = (byte & 0x0F) if c % 2 == 0 else (byte >> 4)
            if mask[c]:
                total += int(row[c]) * code  # 组 z=0,s=1
        exact_rows.append(total)
    return {"ok": all(v > np.iinfo(np.int32).max for v in exact_rows),
            "exact_rows": exact_rows,
            "int32_limit": int(np.iinfo(np.int32).max)}


# ---------------------------------------------------------------------------
# 损坏演练（对应 release 事件里的 damage W21 page-tail）
# ---------------------------------------------------------------------------

def damage_demo(capture: dict[str, Any], samples_dir: Path | str, build_dir: Path | str,
                boards_dir: Path | str) -> dict[str, Any]:
    build_dir = Path(build_dir)
    dmg_dir = build_dir / "damage"
    dmg_dir.mkdir(parents=True, exist_ok=True)
    events: list[dict[str, Any]] = []

    # 1) 制品载荷翻转（段摘要不符）与文件截断。
    art21 = compile_from_capture(capture, "W21", Path(samples_dir))
    data = bytearray(serialize_artifact(art21))
    import struct
    hlen = struct.unpack(">I", bytes(data[4:8]))[0]
    page_len = struct.unpack(">I", bytes(data[8 + hlen:12 + hlen]))[0]
    payload_pos = 8 + hlen + 4 + min(20, page_len - 1)  # page 帧载荷内
    flipped = bytearray(data)
    flipped[payload_pos] ^= 0xFF
    flipped_path = dmg_dir / "W21-page-flip.twa"
    flipped_path.write_bytes(bytes(flipped))
    try:
        parse_artifact_bytes(bytes(flipped))
        flip_outcome = {"rejected": False}
    except TwinWeightError as exc:
        flip_outcome = {"rejected": True, "code": exc.code,
                        "reason": exc.details.get("reason"), "message": exc.message}
    events.append({"event": "damage:W21:page-payload-flip", "outcome": flip_outcome})

    truncated_path = dmg_dir / "W21-truncated.twa"
    truncated_path.write_bytes(bytes(data)[: len(data) // 2])
    try:
        load_artifact(truncated_path)
        trunc_outcome = {"rejected": False}
    except TwinWeightError as exc:
        trunc_outcome = {"rejected": True, "code": exc.code,
                         "reason": exc.details.get("reason"), "message": exc.message}
    events.append({"event": "damage:W21:page-truncated", "outcome": trunc_outcome})

    # 2) 板端发现页截断 / 同长度篡改摘要。
    good_diag = Path(boards_dir) / "board_diagnostic.json"
    txt = good_diag.read_text(encoding="utf-8")
    trunc_page = dmg_dir / "board_diagnostic-truncated.json"
    trunc_page.write_text(txt[: len(txt) // 2], encoding="utf-8")
    try:
        load_discovery_page(trunc_page)
        dp_trunc = {"rejected": False}
    except DiscoveryPageError as exc:
        dp_trunc = {"rejected": True, "code": exc.code, "reason": exc.details.get("reason")}
    events.append({"event": "damage:diagnostic-discovery-truncated", "outcome": dp_trunc})

    page = json.loads((Path(boards_dir) / "board_class.json").read_text())
    page["board"]["board_id"] = "BOARD-SORT-CLASS-0X"  # 等长替换，摘要失配
    bad_sha = dmg_dir / "board_class-bad-sha.json"
    bad_sha.write_text(json.dumps(page), encoding="utf-8")
    try:
        load_discovery_page(bad_sha)
        dp_sha = {"rejected": False}
    except DiscoveryPageError as exc:
        dp_sha = {"rejected": True, "code": exc.code, "reason": exc.details.get("reason")}
    events.append({"event": "damage:class-discovery-checksum", "outcome": dp_sha})

    # 3) 用损坏的发现页目录跑一轮资格：受影响方向必须被阻断且不零填。
    bad_boards = dmg_dir / "boards"
    bad_boards.mkdir(parents=True, exist_ok=True)
    (bad_boards / "board_class.json").write_text(
        (Path(boards_dir) / "board_class.json").read_text(), encoding="utf-8")
    (bad_boards / "board_diagnostic.json").write_text(
        trunc_page.read_text(encoding="utf-8"), encoding="utf-8")
    specs, errors = load_boards_dir(bad_boards, capture)
    store = ArtifactStore(build_dir)
    blocked_report = qualify_all(
        capture, samples_dir, store, specs,
        discovery_errors=errors, credentials_dir=dmg_dir / "credentials",
    )
    blocked = {}
    for label, rep in blocked_report["artifacts"].items():
        blocked[label] = {
            d: {"accepted": c["accepted"], "reject_reason": c["reject_reason"],
                "error_code": (c.get("error") or {}).get("code")}
            for d, c in rep["directions"].items()
        }
    events.append({
        "event": "qualify-with-damaged-discovery",
        "outcome": {"discovery_errors": errors, "credentials": blocked,
                    "note": "反向发现页损坏时，所有制品的 transpose 凭据被阻断；"
                            "不产生零页、不默认能力"},
    })

    ok = all(
        e["outcome"].get("rejected", True)
        for e in events if e["event"].startswith("damage:")
    ) and all(
        not blocked[label][TRANSPOSE]["accepted"]
        and blocked[label][TRANSPOSE]["reject_reason"] == "discovery_page_invalid"
        for label in blocked
    ) and all(blocked[label][FORWARD]["accepted"] for label in blocked)
    return {"ok": ok, "events": events}


# ---------------------------------------------------------------------------
# 总流水线
# ---------------------------------------------------------------------------

def ensure_board_pages(capture: dict[str, Any], boards_dir: Path | str) -> list[Path]:
    boards_dir = Path(boards_dir)
    paths = []
    for direction in (FORWARD, TRANSPOSE):
        spec = board_from_capture(capture, direction)
        paths.append(write_discovery_page(discovery_path_for(direction, boards_dir), spec))
    return paths


def run_all(
    *,
    root: Path | str | None = None,
    build_dir: Path | str | None = None,
    boards_dir: Path | str | None = None,
    samples_dir: Path | str | None = None,
) -> dict[str, Any]:
    root = Path(root) if root else repo_root()
    samples_dir = Path(samples_dir) if samples_dir else root / "samples"
    boards_dir = Path(boards_dir) if boards_dir else root / "boards"
    build_dir = Path(build_dir) if build_dir else root / "build"
    build_dir.mkdir(parents=True, exist_ok=True)

    capture = load_capture(samples_dir / "capture.json")
    ensure_board_pages(capture, boards_dir)

    report: dict[str, Any] = {"root": str(root), "build_dir": str(build_dir), "steps": {}}

    store = build_all(capture, samples_dir, build_dir)
    report["steps"]["build"] = {
        "labels": list(store.read_pointer(l) for l in ("W20", "W21", "WIDE")),
    }

    specs, disc_errors = load_boards_dir(boards_dir, capture)
    report["steps"]["discovery"] = {
        "boards": {d: s.discovery_sha256 for d, s in specs.items()},
        "errors": disc_errors,
    }

    qual = qualify_all(
        capture, samples_dir, store, specs,
        discovery_errors=disc_errors, credentials_dir=build_dir / "credentials",
    )
    write_json(build_dir / "qualification.json", qual)
    report["steps"]["qualification"] = {
        label: {
            d: {"accepted": c["accepted"], "reject_reason": c["reject_reason"],
                "metric": c["metric_max_abs_error"], "limit": c["limit_max_abs_error"]}
            for d, c in rep["directions"].items()
        }
        for label, rep in qual["artifacts"].items()
    }

    plan = decide_release(qual, preferred_label="W20")
    write_json(build_dir / "release-plan.json", plan)
    store.set_current_pair(plan["production"]["paired_release"] or "W20")
    report["steps"]["release"] = {
        "decision": plan["decision"],
        "production": plan["production"]["paired_release"],
        "production_sha": plan["production"]["artifact_sha256"],
        "candidate": plan["candidate"],
    }

    concurrent = concurrent_check(capture, samples_dir, store, specs)
    write_json(build_dir / "concurrent-report.json", concurrent)
    report["steps"]["concurrent"] = {
        "ok": concurrent["ok"],
        "peak_used": concurrent["ledger"]["peak_used_bytes"],
        "shared": concurrent["shared_bytes"],
    }

    edge = run_edge_check(root / "fixtures" / "edge_cases.json")
    write_json(build_dir / "edge-report.json", edge)
    report["steps"]["edge"] = {"ok": edge["ok"], "cases": [c["name"] for c in edge["cases"]]}

    wide_exact = independent_wide_exact(samples_dir, capture)
    write_json(build_dir / "wide-exact.json", wide_exact)
    report["steps"]["wide_exact"] = wide_exact

    damage = damage_demo(capture, samples_dir, build_dir, boards_dir)
    write_json(build_dir / "demo-report.json", damage)
    report["steps"]["damage"] = {"ok": damage["ok"]}

    # 总判定：所有工程不变量成立；W21 分裂门限是预期业务结果。
    w20 = qual["artifacts"]["W20"]["directions"]
    w21 = qual["artifacts"]["W21"]["directions"]
    expected_split = (
        w20[FORWARD]["accepted"] and w20[TRANSPOSE]["accepted"]
        and w21[FORWARD]["accepted"] and not w21[TRANSPOSE]["accepted"]
        and w21[TRANSPOSE]["reject_reason"] == "calibration_error_exceeded"
    )
    report["expected_split_observed"] = expected_split
    report["ok"] = bool(
        expected_split
        and concurrent["ok"]
        and edge["ok"]
        and wide_exact["ok"]
        and damage["ok"]
        and not disc_errors
    )
    write_json(build_dir / "pipeline-report.json", report)
    return report
