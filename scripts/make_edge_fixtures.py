#!/usr/bin/env python3
"""生成 tests/算子共用的独立边界小样 ``fixtures/edge_cases.json``。

这个脚本**不导入 twinweight**，只用标准库与 ``fractions.Fraction`` 以
独立路径计算期望值：先按协议把码矩阵装填成半字节页，再从字节流独立
解回，按组零点/尺度做精确有理解码，最后做整数精确 GEMM。

覆盖的不规则情形：

* 分组尾端（组长不是列块整数倍）；
* 零长度空分组与整组无占据；
* 稀疏空位（mask=0，半字节非零）与非空位整数零码（code==z）的区别；
* 离群高精度同坐标替代（两个方向都验证）；
* 整数累加超过 32 位（K=8192、激活 ~3e4、码 15，和 > 2^31）。

运行：``python3 scripts/make_edge_fixtures.py``（确定性，无随机种子依赖）。
"""
from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "fixtures" / "edge_cases.json"


def pack_row(codes: list[int], k: int, tail_high: int = 0) -> list[int]:
    bpr = (k + 1) // 2
    page = []
    for j in range(bpr):
        low = codes[2 * j] if 2 * j < k else tail_high
        high = codes[2 * j + 1] if 2 * j + 1 < k else tail_high
        page.append(((high & 0x0F) << 4) | (low & 0x0F))
    return page


def independent_decode(page: list[list[int]], mask: list[list[int]],
                      groups: list[list], n: int, k: int) -> list[list[Fraction]]:
    """从装填字节独立解码为 Fraction 权重（含空位零）。"""

    W: list[list[Fraction]] = [[Fraction(0) for _ in range(k)] for _ in range(n)]
    for r in range(n):
        for c in range(k):
            byte = page[r][c // 2]
            code = (byte & 0x0F) if c % 2 == 0 else (byte >> 4)
            if not mask[r][c]:
                W[r][c] = Fraction(0)
                continue
            for s, e, z, scale in groups:
                if s <= c < e:
                    W[r][c] = (Fraction(code) - Fraction(int(z))) * Fraction(str(scale))
                    break
            else:  # pragma: no cover
                raise AssertionError(f"col {c} unbound")
    return W


def apply_outliers(W: list[list[Fraction]], outliers: list[list]) -> None:
    for r, c, v in outliers:
        W[r][c] = Fraction(str(v))


def gemm_forward(W: list[list[Fraction]], x: list[list[int]]) -> list[list[float]]:
    # Y[b, r] = sum_k x[b,k] W[r,k]
    b = len(x)
    n = len(W)
    out = []
    for row in x:
        y = []
        for r in range(n):
            total = sum((Fraction(int(xk)) * W[r][k] for k, xk in enumerate(row)),
                        Fraction(0))
            y.append(float(total))
        out.append(y)
    return out


def gemm_transpose(W: list[list[Fraction]], x: list[list[int]]) -> list[list[float]]:
    # Y[b, k] = sum_r x[b,r] W[r,k]
    b = len(x)
    k = len(W[0])
    out = []
    for row in x:
        y = []
        for c in range(k):
            total = sum((Fraction(int(xr)) * W[r][c] for r, xr in enumerate(row)),
                        Fraction(0))
            y.append(float(total))
        out.append(y)
    return out


def tensor_doc(values, dtype):
    return {"dtype": dtype, "shape": [len(values), len(values[0])] if isinstance(values[0], list)
            else [len(values)], "values": values}


def case_tail_sparse() -> dict:
    n, k = 3, 7
    groups = [[0, 3, 2, 0.5], [3, 7, 5, 0.25]]
    mask = [
        [1, 0, 1, 1, 0, 1, 1],
        [0, 1, 1, 0, 1, 1, 0],
        [1, 1, 0, 1, 1, 0, 1],
    ]
    # 码矩阵：空位位置也给了非零码（验证被忽略）；occupied 中含 code==z 的零码。
    codes = [
        [2, 15, 5, 7, 12, 5, 9],
        [15, 3, 2, 14, 6, 8, 13],
        [0, 1, 15, 5, 9, 11, 6],
    ]
    outliers = [[0, 3, -2.0], [2, 6, 3.125]]
    page = [pack_row(codes[r], k, tail_high=0x0F) for r in range(n)]
    W = independent_decode(page, mask, groups, n, k)
    apply_outliers(W, outliers)
    xf = [[1, -2, 3, 4, -5, 6, -7], [2, 3, -4, 5, 6, -7, 8]]
    xt = [[10, -10, 5], [-3, 7, -11]]
    return {
        "name": "tail_groups_sparse_zero_codes_outliers",
        "description": "分组尾端+空位非零半字节+占据零码+双方向离群替代",
        "shape": [n, k],
        "groups": groups,
        "packed": tensor_doc(page, "uint8"),
        "mask": tensor_doc([[bool(v) for v in row] for row in mask], "bool"),
        "outliers": outliers,
        "activations": {
            "forward": tensor_doc(xf, "int16"),
            "transpose": tensor_doc(xt, "int16"),
        },
        "real_import": tensor_doc([[float(v) for v in row] for row in W], "float64"),
        "expected": {
            "forward": gemm_forward(W, xf),
            "transpose": gemm_transpose(W, xt),
        },
        "plan": {"row_tile": 1, "col_tile": 2, "scratch_bytes": 4096},
    }


def case_empty_groups() -> dict:
    n, k = 2, 8
    groups = [[0, 2, 0, 1], [2, 2, 0, 1], [2, 5, 3, 0.5], [5, 8, 7, 0.125]]
    mask = [
        [1, 1, 0, 0, 0, 1, 1, 1],
        [1, 1, 0, 0, 0, 1, 1, 1],
    ]
    codes = [
        [1, 3, 15, 14, 13, 7, 9, 15],
        [0, 2, 1, 2, 3, 6, 7, 8],
    ]
    outliers: list[list] = []
    page = [pack_row(codes[r], k) for r in range(n)]
    W = independent_decode(page, mask, groups, n, k)
    apply_outliers(W, outliers)
    xf = [[0, 1, 2, -3, 4, -5, 6, -7], [8, -9, 10, -11, 12, -13, 14, -15],
          [1, 1, 1, 1, 1, 1, 1, 1]]
    xt = [[2, -4], [5, 6]]
    return {
        "name": "zero_length_and_occupancy_empty_groups",
        "description": "零长度组 [2,2) 与整组无占据 [2,5)",
        "shape": [n, k],
        "groups": groups,
        "packed": tensor_doc(page, "uint8"),
        "mask": tensor_doc([[bool(v) for v in row] for row in mask], "bool"),
        "outliers": outliers,
        "activations": {
            "forward": tensor_doc(xf, "int16"),
            "transpose": tensor_doc(xt, "int16"),
        },
        "real_import": tensor_doc([[float(v) for v in row] for row in W], "float64"),
        "expected": {
            "forward": gemm_forward(W, xf),
            "transpose": gemm_transpose(W, xt),
        },
        "plan": {"row_tile": 2, "col_tile": 3, "scratch_bytes": 4096},
    }


def _lcg(seed: int, count: int) -> list[int]:
    state = seed
    out = []
    for _ in range(count):
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        out.append(30000 + state % 2768)  # 30000..32767，落在 int16 正区间
    return out


def case_overflow32() -> dict:
    n, k = 1, 8192
    groups = [[0, k, 0, 1]]
    mask = [[1] * k]
    codes = [[15] * k]
    page = [pack_row(codes[0], k)]  # 全 0xFF
    W = independent_decode(page, mask, groups, n, k)
    xf = [_lcg(20261201, k), _lcg(777, k)]
    xt = [[1], [2]]
    return {
        "name": "int32_accumulation_overflow",
        "description": "K=8192 全码 15、激活 ~3e4；精确和约 3.9e9，超过 int32",
        "shape": [n, k],
        "groups": groups,
        "packed": tensor_doc(page, "uint8"),
        "mask": tensor_doc(mask, "int64"),
        "outliers": [],
        "activations": {
            "forward": tensor_doc(xf, "int16"),
            "transpose": tensor_doc(xt, "int16"),
        },
        "real_import": tensor_doc([[float(v) for v in row] for row in W], "float64"),
        "expected": {
            "forward": gemm_forward(W, xf),
            "transpose": gemm_transpose(W, xt),
        },
        "plan": {"row_tile": 1, "col_tile": 1024, "scratch_bytes": 1 << 20},
        "oracle_exact_forward": [15 * sum(row) for row in xf],
    }


def main() -> None:
    doc = {
        "format": "twinweight-edge-fixtures/v1",
        "description": "独立 Fraction 预言机生成的边界小样；期望值不经过 twinweight",
        "cases": [case_tail_sparse(), case_empty_groups(), case_overflow32()],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, sort_keys=True, indent=2, allow_nan=False) + "\n",
                   encoding="utf-8")
    for c in doc["cases"]:
        print(c["name"], "forward expected[0] =", c["expected"]["forward"][0],
              "transpose expected[0] =", c["expected"]["transpose"][0])
    print("wrote", OUT)


if __name__ == "__main__":
    main()
