"""twinweight 命令行：可重复编译、校准判定、发布、调用与重放。

示例（在仓库根目录）::

    python3 -m twinweight pipeline           # 构建+校准+发布+并发+边界+损坏演练
    python3 -m twinweight build              # 只编译制品
    python3 -m twinweight qualify            # 出具两方向凭据
    python3 -m twinweight release           # 成对发布决策
    python3 -m twinweight invoke -a W20 -d forward -i x_class
    python3 -m twinweight replay -a W20 -d transpose -i x_recon
    python3 -m twinweight discover --page boards/board_diagnostic.json
    python3 -m twinweight edge               # 独立边界小样对照
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from . import __version__
from .artifact import ArtifactStore
from .boards import (
    discovery_path_for,
    load_discovery_page,
)
from .errors import TwinWeightError, exit_code_for
from .model import DIRECTIONS, FORWARD, TRANSPOSE
from .pipeline import (
    build_all,
    concurrent_check,
    ensure_board_pages,
    independent_wide_exact,
    load_boards_dir,
    run_all,
    run_edge_check,
    qualify_all,
)
from .release import JobDispatcher, decide_release, write_json
from .samples import load_capture, resolve_input


def _root(args: argparse.Namespace) -> Path:
    return Path(args.root) if args.root else Path(__file__).resolve().parent.parent


def _dirs(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    root = _root(args)
    samples = Path(args.samples_dir) if args.samples_dir else root / "samples"
    boards = Path(args.boards_dir) if args.boards_dir else root / "boards"
    build = Path(args.build_dir) if args.build_dir else root / "build"
    build.mkdir(parents=True, exist_ok=True)
    return samples, boards, build


def _print_json(obj: Any) -> None:
    print(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False))


def _load_qualification(build: Path) -> dict[str, Any] | None:
    path = build / "qualification.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 子命令实现
# ---------------------------------------------------------------------------

def cmd_pipeline(args: argparse.Namespace) -> int:
    report = run_all(
        root=_root(args),
        build_dir=args.build_dir,
        boards_dir=args.boards_dir,
        samples_dir=args.samples_dir,
    )
    print("== twinweight pipeline ==")
    for name, step in report["steps"].items():
        print(f"[{name}] {json.dumps(step, ensure_ascii=False, sort_keys=True)}")
    print("expected_split_observed:", report["expected_split_observed"])
    print("PIPELINE OK" if report["ok"] else "PIPELINE CHECK FAILED")
    if args.json:
        _print_json(report)
    return 0 if report["ok"] else 1


def cmd_build(args: argparse.Namespace) -> int:
    samples, boards, build = _dirs(args)
    capture = load_capture(samples / "capture.json")
    ensure_board_pages(capture, boards)
    labels = tuple(args.label) if args.label else ("W20", "W21", "WIDE")
    store = build_all(capture, samples, build, labels=labels)
    for label in labels:
        p = store.read_pointer(label)
        print(f"built {label}: {p['sha256'][:20]}... -> {p['path']}")
    print(f"identities: {build / 'identities.json'}")
    return 0


def cmd_boards(args: argparse.Namespace) -> int:
    samples, boards, _ = _dirs(args)
    capture = load_capture(samples / "capture.json")
    paths = ensure_board_pages(capture, boards)
    for p in paths:
        spec = load_discovery_page(p)
        print(f"discovery page OK {p}: {spec.board_id} sha={spec.discovery_sha256[:16]}")
    return 0


def cmd_discover(args: argparse.Namespace) -> int:
    spec = load_discovery_page(args.page)
    out = spec.to_capability_dict() | {"discovery_sha256": spec.discovery_sha256,
                                       "discovery_path": spec.discovery_path}
    print(f"发现页校验通过: {args.page}")
    _print_json(out)
    return 0


def cmd_qualify(args: argparse.Namespace) -> int:
    samples, boards, build = _dirs(args)
    capture = load_capture(samples / "capture.json")
    ensure_board_pages(capture, boards)
    specs, errors = load_boards_dir(boards, capture)
    if errors:
        print("发现页问题:", json.dumps(errors, ensure_ascii=False, sort_keys=True))
    store = ArtifactStore(build)
    # 若尚未构建则先构建。
    if not (build / "releases" / "W20.json").exists():
        build_all(capture, samples, build)
    qual = qualify_all(
        capture, samples, store, specs,
        discovery_errors=errors, credentials_dir=build / "credentials",
    )
    write_json(build / "qualification.json", qual)
    for label, rep in qual["artifacts"].items():
        print(f"\n{label} identity={rep['identity']['sha256'][:20]}...")
        for d, c in rep["directions"].items():
            mark = "ACCEPT" if c["accepted"] else f"REJECT({c['reject_reason']})"
            print(f"  {d:9s} {mark:32s} metric={c['metric_max_abs_error']} "
                  f"limit={c['limit_max_abs_error']} workspace_peak="
                  f"{(c.get('workspace') or {}).get('actual_peak_bytes')}")
    print(f"\nreport: {build / 'qualification.json'}")
    return 0


def cmd_release(args: argparse.Namespace) -> int:
    _, _, build = _dirs(args)
    qual = _load_qualification(build)
    if qual is None:
        print("缺少 qualification.json，请先运行 `twinweight qualify`", file=sys.stderr)
        return 2
    plan = decide_release(qual, preferred_label=args.prefer)
    write_json(build / "release-plan.json", plan)
    store = ArtifactStore(build)
    if plan["production"]["paired_release"]:
        binding = store.set_current_pair(plan["production"]["paired_release"])
        print("current pair:", binding)
    print("decision:", plan["decision"])
    print("production:", plan["production"]["paired_release"],
          plan["production"]["artifact_sha256"])
    if plan.get("candidate"):
        print("candidate (per-direction credentials):",
              json.dumps(plan["candidate"], ensure_ascii=False, sort_keys=True))
    print("fallback:", plan["fallback"])
    if args.json:
        _print_json(plan)
    return 0


def _run_request(args: argparse.Namespace, *, replay: bool) -> int:
    samples, boards, build = _dirs(args)
    capture = load_capture(samples / "capture.json")
    direction = args.direction
    if direction not in DIRECTIONS:
        raise TwinWeightError(f"方向必须是 {DIRECTIONS}", details={"direction": direction})
    board_path = discovery_path_for(direction, boards)
    board = load_discovery_page(board_path)  # 发现页损坏会以退出码 10 失败

    store = ArtifactStore(build)
    if not (build / "releases" / f"{args.artifact}.json").exists() and \
            not (Path(args.artifact).is_file()):
        # 允许直接给 sha/路径；标签缺失时自动构建默认制品库。
        build_all(capture, samples, build)

    input_spec = args.input
    if not input_spec:
        input_spec = "x_class" if direction == FORWARD else "x_recon"
    x, input_ref = resolve_input(input_spec, samples)

    qual = _load_qualification(build)
    dispatcher = JobDispatcher(store, qualification=qual)
    require_cred = replay and not args.allow_unqualified
    ticket = dispatcher.submit(
        direction, x, label=args.artifact if not Path(args.artifact).is_file() else None,
        ref=args.artifact if Path(args.artifact).is_file() else None,
        input_ref=input_ref,
        require_credential=require_cred,
    )
    result = dispatcher.run(ticket, x, board)
    ticket.status = "completed"

    out_dir = build / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_npy = out_dir / f"{ticket.artifact_label}-{direction}-{ticket.ticket_id}.npy"
    np.save(out_npy, result.y)
    receipt = {
        "ticket": ticket.to_dict(),
        "result": result.receipt(),
        "output_npy": str(out_npy),
        "caller_identity": {
            "artifact_id": ticket.artifact_label,
            "weight_sha256": ticket.artifact_sha256,
            "direction": direction,
            "verifiable": True,
        },
    }
    receipts_dir = build / "receipts"
    receipts_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = receipts_dir / f"{ticket.ticket_id}.json"
    write_json(receipt_path, receipt)

    print(f"[{ 'replay' if replay else 'invoke' }] ticket={ticket.ticket_id}")
    print(f"weight identity: {ticket.artifact_label} sha256={ticket.artifact_sha256}")
    print(f"direction={direction} output_shape={result.y.shape} "
          f"workspace_peak={result.workspace_peak_bytes}B "
          f"(board limit {board.scratch_bytes}B, plan {result.plan['peak_bytes']}B)")
    print(f"output: {out_npy}")
    print(f"receipt: {receipt_path}")
    if args.json:
        _print_json(receipt)
    return 0


def cmd_invoke(args: argparse.Namespace) -> int:
    return _run_request(args, replay=False)


def cmd_replay(args: argparse.Namespace) -> int:
    return _run_request(args, replay=True)


def cmd_concurrent(args: argparse.Namespace) -> int:
    samples, boards, build = _dirs(args)
    capture = load_capture(samples / "capture.json")
    specs, errors = load_boards_dir(boards, capture)
    if errors:
        raise TwinWeightError("发现页校验失败，无法并发检查", details=errors)
    store = ArtifactStore(build)
    if not (build / "releases" / "W20.json").exists():
        build_all(capture, samples, build)
    rep = concurrent_check(capture, samples, store, specs)
    write_json(build / "concurrent-report.json", rep)
    print(json.dumps({
        "ok": rep["ok"],
        "shared_bytes": rep["shared_bytes"],
        "ledger_peak_used": rep["ledger"]["peak_used_bytes"],
        "directions": {d: {"peak": o["peak_bytes"], "within_board": o["within_board"]}
                       for d, o in rep["directions"].items()},
        "errors": rep["errors"],
    }, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if rep["ok"] else 1


def cmd_edge(args: argparse.Namespace) -> int:
    root = _root(args)
    report = run_edge_check(args.fixture or root / "fixtures" / "edge_cases.json")
    out = Path(args.out) if args.out else _dirs(args)[2] / "edge-report.json"
    write_json(out, report)
    for c in report["cases"]:
        print(c["name"])
        for d, r in c["directions"].items():
            print(f"  {d:9s} ok={r['ok']} frac_err={r['max_abs_error_vs_independent_fraction']:.3e} "
                  f"real_err={r['max_abs_error_vs_real_import_gemm']:.3e} "
                  f"peak={r['workspace_peak_bytes']}")
        if "int64_overflow_oracle" in c:
            o = c["int64_overflow_oracle"]
            print(f"  overflow oracle ok={o['ok']} exact={o['exact']}")
    print("EDGE OK" if report["ok"] else "EDGE FAILED")
    return 0 if report["ok"] else 1


def cmd_wide(args: argparse.Namespace) -> int:
    samples, _, build = _dirs(args)
    capture = load_capture(samples / "capture.json")
    rep = independent_wide_exact(samples, capture)
    write_json(build / "wide-exact.json", rep)
    print(json.dumps(rep, indent=2))
    # 同时跑算子并对照。
    store = ArtifactStore(build)
    if not (build / "releases" / "WIDE.json").exists():
        build_all(capture, samples, build)
    art = store.resolve("WIDE")
    from .boards import BoardSpec
    from .kernel import run_direction
    from .workspace import plan_direction, Meter
    x = resolve_input("x_wide", samples)[0]
    board = BoardSpec("WIDE-BOARD", "wide", FORWARD, 1, 1024, 1 << 20, 1e12)
    plan = plan_direction(FORWARD, board, x.shape[0], 1, 32769, row_block=1, col_block=1024)
    res = run_direction(art, x, FORWARD, plan, meter=Meter())
    got = [float(res.y[i, 0]) for i in range(x.shape[0])]
    ok = all(abs(g - e) < 1.0 for g, e in zip(got, rep["exact_rows"]))
    print("operator vs exact int oracle:", "OK" if ok else "MISMATCH", got,
          "workspace_peak", res.workspace_peak_bytes)
    return 0 if ok and rep["ok"] else 1


def cmd_verify(args: argparse.Namespace) -> int:
    """加载制品并打印可核对身份（整文件摘要 + 各段摘要）。"""

    _, _, build = _dirs(args)
    store = ArtifactStore(build)
    ref = args.artifact
    expected = args.pin_sha
    if Path(ref).is_file() and ref.endswith(".twa"):
        from .artifact import load_artifact

        art = load_artifact(ref, expected_sha256=expected)
    else:
        art = store.resolve(ref, expected_sha256=expected)
    identity = art.identity()
    print(f"制品身份核对通过: {art.artifact_id}")
    print(f"  sha256 = {art.artifact_sha256}")
    print(f"  shape  = {art.shape}")
    print(f"  sections = {json.dumps(identity['section_sha256'], sort_keys=True)}")
    print(f"  outliers = {identity['outlier_coords']}")
    if args.json:
        _print_json(identity)
    return 0


def cmd_check_samples(args: argparse.Namespace) -> int:
    samples, _, _ = _dirs(args)
    capture = load_capture(samples / "capture.json")
    from .samples import load_tensor
    for name in capture["tensors"]:
        t = load_tensor(name, samples)
        print(f"{name:18s} {str(t.array.dtype):8s} {t.array.shape} {t.array.nbytes}B sha={t.sha256[:12]}")
    print("capture shape", capture["shape"], "groups", capture["group_k"])
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="twinweight",
        description="同一份稀疏整数量化权重的双向 GEMM 算子项目（构建/校准/发布/调用/重放）",
    )
    parser.add_argument("--version", action="version", version=f"twinweight {__version__}")
    parser.add_argument("--root", help="项目根目录（默认包上级目录）")
    parser.add_argument("--samples-dir", help="采集样本目录")
    parser.add_argument("--boards-dir", help="板端发现页目录")
    parser.add_argument("--build-dir", help="构建/报告输出目录")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("pipeline", help="运行完整可重复流水线")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_pipeline)

    p = sub.add_parser("build", help="编译 W20/W21/WIDE 制品")
    p.add_argument("--label", action="append", help="制品标签（可多次）")
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("boards", help="从采集清单生成并校验板端发现页")
    p.set_defaults(func=cmd_boards)

    p = sub.add_parser("discover", help="校验板端发现页")
    p.add_argument("--page", required=True)
    p.set_defaults(func=cmd_discover)

    p = sub.add_parser("qualify", help="对制品×方向出具校准凭据")
    p.set_defaults(func=cmd_qualify)

    p = sub.add_parser("release", help="产出成对发布决策并固定当前发布")
    p.add_argument("--prefer", default="W20")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_release)

    p = sub.add_parser("invoke", help="调用指定制品的一个方向")
    p.add_argument("-a", "--artifact", required=True, help="标签 W20/W21/WIDE、sha 或 .twa 路径")
    p.add_argument("-d", "--direction", required=True, choices=DIRECTIONS)
    p.add_argument("-i", "--input", help="样本名/张量 JSON/.npy（默认按方向选 x_class/x_recon）")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_invoke)

    p = sub.add_parser("replay", help="诊断重放（要求该方向有受支持凭据，身份可核对）")
    p.add_argument("-a", "--artifact", required=True)
    p.add_argument("-d", "--direction", default=TRANSPOSE, choices=DIRECTIONS)
    p.add_argument("-i", "--input")
    p.add_argument("--allow-unqualified", action="store_true",
                   help="显式跳过凭据门限检查（仍返回身份）")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_replay)

    p = sub.add_parser("concurrent", help="两方向线程并发工作区核验")
    p.set_defaults(func=cmd_concurrent)

    p = sub.add_parser("edge", help="运行独立边界夹具对照")
    p.add_argument("--fixture")
    p.add_argument("--out")
    p.set_defaults(func=cmd_edge)

    p = sub.add_parser("wide", help="宽行 int32 溢出精确对照")
    p.set_defaults(func=cmd_wide)

    p = sub.add_parser("check-samples", help="核对全部采集张量摘要")
    p.set_defaults(func=cmd_check_samples)

    p = sub.add_parser("verify", help="加载制品并输出可核对权重身份")
    p.add_argument("-a", "--artifact", required=True, help="标签 W20/W21/WIDE、sha 或 .twa 路径")
    p.add_argument("--pin-sha", help="要求与该整文件 SHA-256 一致")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_verify)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except TwinWeightError as exc:
        print(f"[ERROR {exc.code}] {exc.message}", file=sys.stderr)
        if exc.details:
            print(json.dumps(exc.details, ensure_ascii=False, sort_keys=True, default=str),
                  file=sys.stderr)
        return exit_code_for(exc)
    except FileNotFoundError as exc:
        print(f"[ERROR missing] {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
