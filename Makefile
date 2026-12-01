.PHONY: help test fixtures boards build qualify release pipeline edge concurrent wide check-samples clean install

PY ?= python3

help:
	@echo "make test       运行全部 unittest（含既有 materials 协议测试与 twinweight 测试）"
	@echo "make fixtures   重新生成独立边界夹具"
	@echo "make boards     生成板端发现页"
	@echo "make build      可重复编译 W20/W21/WIDE 制品到 build/"
	@echo "make qualify    出具两方向校准凭据"
	@echo "make release    产出成对发布决策"
	@echo "make pipeline   一键跑完整流水线并写 build/pipeline-report.json"
	@echo "make edge       边界夹具对照"
	@echo "make concurrent 双方向并发工作区核验"
	@echo "make reproduce  测试 + 完整流水线 + 关键调用"

test:
	$(PY) -m unittest discover -s tests -v

fixtures:
	$(PY) scripts/make_edge_fixtures.py

boards:
	$(PY) -m twinweight boards

build:
	$(PY) -m twinweight build

qualify:
	$(PY) -m twinweight qualify

release:
	$(PY) -m twinweight release

pipeline:
	$(PY) -m twinweight pipeline

edge:
	$(PY) -m twinweight edge

concurrent:
	$(PY) -m twinweight concurrent

wide:
	$(PY) -m twinweight wide

check-samples:
	$(PY) -m twinweight check-samples

reproduce: test fixtures pipeline edge concurrent
	$(PY) -m twinweight invoke -a W20 -d forward -i x_class
	$(PY) -m twinweight replay -a W20 -d transpose -i x_recon

install:
	$(PY) -m pip install -e . --no-build-isolation --no-deps

clean:
	rm -rf build dist *.egg-info twinweight.egg-info
