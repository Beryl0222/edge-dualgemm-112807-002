#!/usr/bin/env bash
# 可重复复现：锁定 Python 3.11 + numpy==2.2.6，跑测试、重建夹具、
# 编译同一权重制品、校准判定、发布决策、并发/边界/损坏演练与两次调用。
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-python3}"

echo "== environment =="
"$PY" --version
"$PY" -c "import numpy; print('numpy', numpy.__version__)"

echo "== 1/7 协议与算子测试 =="
"$PY" -m unittest discover -s tests -v

echo "== 2/7 独立边界夹具（Fraction 预言机） =="
"$PY" scripts/make_edge_fixtures.py

echo "== 3/7 生成板端发现页并编译制品 =="
"$PY" -m twinweight boards
"$PY" -m twinweight build

echo "== 4/7 校准凭据与成对发布决策 =="
"$PY" -m twinweight qualify
"$PY" -m twinweight release

echo "== 5/7 边界/宽行溢出/并发 =="
"$PY" -m twinweight edge
"$PY" -m twinweight wide
"$PY" -m twinweight concurrent

echo "== 6/7 一键总流水线（含损坏/发现页演练与全部报告） =="
"$PY" -m twinweight pipeline

echo "== 7/7 两个生产方向调用 + 诊断重放 =="
"$PY" -m twinweight invoke -a W20 -d forward -i x_class
"$PY" -m twinweight replay -a W20 -d transpose -i x_recon

echo
echo "全部复现步骤完成。关键报告："
echo "  build/qualification.json      两制品×两方向凭据"
echo "  build/release-plan.json       成对发布决策（预期 W21 正向过/反向不过，生产保持 W20）"
echo "  build/pipeline-report.json     总判定"
echo "  build/demo-report.json         损坏/发现页演练"
