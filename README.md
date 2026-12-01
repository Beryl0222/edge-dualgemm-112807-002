# twinweight：同一份稀疏整数量化权重的双向 GEMM

外观分拣的分类头与诊断重构头共用一块权重 `W[N,K]`：分类（forward）计算
`X[B,K] @ W.T -> Y[B,N]`，诊断重构（transpose）计算 `X[B,N] @ W -> Y[B,K]`
（即引用 `W` 的转置方向）。两块板卡的常驻空间只放一份权重数值，固件升级
还可以错开。本项目把采集协议编译成**一个两个方向共同引用的权重制品**，
并提供分块流式、工作区受控、身份可核对、门限分别判定的 Python 算子与
可重复流水线。

- Python 3.11 + 锁定的 NumPy 2.2.6（见 `requirements.txt` / `.python-version`）
- 纯 NumPy 实现，整数部分 int64 累加，不依赖 pytest；测试用 `unittest`
- 确定性制品：相同输入 => 相同 `.twa` 字节 => 相同 SHA-256 身份

## 快速开始

```sh
python3 -m pip install -r requirements.txt     # 环境已含 numpy 时可跳过
python3 -m unittest discover -s tests -v       # 全部 46 个测试
bash scripts/reproduce.sh                       # 测试+夹具+构建+校准+发布+调用+重放
# 或分步：
python3 -m twinweight pipeline                  # 一键全流程，写 build/pipeline-report.json
python3 -m twinweight build                     # 编译 W20/W21/WIDE 制品
python3 -m twinweight qualify                   # 两制品 × 两方向凭据
python3 -m twinweight release                   # 成对发布决策，固定当前生产发布
python3 -m twinweight invoke  -a W20 -d forward   -i x_class
python3 -m twinweight replay   -a W20 -d transpose -i x_recon
python3 -m twinweight verify   -a W20            # 打印可核对权重身份
python3 -m twinweight edge                      # 独立 Fraction 边界小样对照
python3 -m twinweight concurrent                 # 两方向线程并发工作区核验
```

也可以安装为控制台命令（离线、不重装依赖）：

```sh
python3 -m pip install -e . --no-build-isolation --no-deps
twinweight pipeline
```

`make reproduce` 等价于测试 + 流水线 + 边界/并发 + 两次生产调用。

## 仓库结构

```
materials.py                 # 采集样本只读器（原协议工具，保持不变）
samples/                     # 离线采集协议与合成样本（capture.json + 张量文档）
boards/                      # 两端板卡的发现页（带 body_length/body_sha256）
fixtures/edge_cases.json     # 独立 Fraction 预言机生成的边界小样
scripts/make_edge_fixtures.py# 边界夹具生成器（只用标准库，独立计算期望值）
scripts/reproduce.sh         # 一键可重复复现
twinweight/
  errors.py                  # 三类失败 taxonomy + CLI 退出码
  model.py                   # GroupBound/Outlier/WeightArtifact 坐标模型
  codec.py                   # 半字节装填、掩码位打包、规范 JSON、SHA
  samples.py                 # 样本/请求输入的校验加载
  artifact.py                # .twa 容器编译/解析/校验 + 内容寻址 ArtifactStore
  boards.py                  # BoardSpec 与板端发现页校验
  workspace.py               # Meter / TilePlan / WorkspaceLedger / 瓦片规划
  kernel.py                  # 双向流式 GEMM 算子（int64 累加 + 离群修正）
  calibrate.py               # 方向校准、观测分带证据、DirectionCredential
  release.py                 # 发布决策、JobTicket/JobDispatcher（接单固定身份）
  pipeline.py                # 端到端编排、并发检查、边界对照、损坏演练
  cli.py / __main__.py       # 命令行
tests/                       # 协议/编解码/制品/内核/工作区/发现页/发布/CLI 测试
build/                       # 运行后生成（gitignore）：store/、credentials/、报告、回执
```

## 样本协议（来自 samples/capture.json，本项目逐条实现）

权重形状 `N=9、K=11`。`packed_rows` 是每行独立的无符号四位码流，字节低半
先读（偶数列取低半字节、奇数列取高半字节）；`K` 为奇数时尾半字节无效、
**可非零**，解码忽略但仍是载荷与校验和的一部分。`mask` 为 0 缺失、1 占据。
`group_k` 沿逻辑 K 给出闭开分组 `[start,end,z,s]`，解码值
`(code - z) × s`（尺度在样本中是 1/8、1/16、1/4、1 等二进制精确值）。

- **稀疏空位**（mask=0）代表实数零：即使页面半字节非零也不参与计算。
- **非空位整数零码**（mask=1 且 code=z）数值也是 0，但它是占据单元、有
  码与组归属；两者在制品身份与测试中明确区分。
- `calibration.row_groups` / `col_groups` 是板侧校准样本的观测分带，三元组
  末项是分带编号（行带 1/4，列带 8/4）。forward 的输出轴是 N，对照行分带；
  transpose 的输出轴是 K，对照列分带。
- `board_class`（row_tile=3, col_tile=4, scratch=384B, 误差上限 0.15）服务
  forward；`board_diagnostic`（row_tile=2, col_tile=5, scratch=320B,
  误差上限 0.018，支持 `second-layout-v1`）服务 transpose；
  `shared_scratch_bytes=512` 是两方向同时发起时的共享工作区预算。
- `outliers` 是独立高精度权重区域 `[row,col,value]`，在同坐标替代码解单元；
  提交时该坐标必须有占据位，否则编译拒绝。两个方向共用同一份替代。
- `sources` 依次给出每个发布的「权重页、稀疏位、同一批未压缩导出数组」：
  W20 ↔ `packed_rows`/`mask`/`raw_reference`，W21 ↔ `packed_rows2`/`mask`/
  `raw_reference2`。校准比较用各方向的 `x_class`（[5,11]）/`x_recon`
  （[3,9]）；`heldout_class`（[4,11]）/`heldout_recon`（[2,9]）是额外请求。
- 宽行用例 `wide_case`：`W=[1,32769]`、单组 `z=0,s=1`、`wide_packed` 全 0xFF
  （每码 15）、`wide_mask` 全占据、`x_wide` 两行 int16（约 30000–32767）。
  精确点积为 `15424392645` 与 `15430587480`，远超 int32（int32 回绕为
  负数），算子用 int64 分块累加并与纯 Python 精确预言机对照。

## 一个制品，两个方向

`.twa` 是确定性单文件容器：`TWA1` 魔数 + 规范 JSON 头（形状/组表/离群区/
各段长度与 SHA-256）+ 三个定序帧：

1. `page`：半字节码页原始字节——**唯一的权重载荷，全容器只出现一次**；
2. `mask`：按行 LSB-first 打包的占据索引（索引，不是载荷副本）；
3. `outliers`：高精度替代区的规范 JSON。

整文件 SHA-256 即调用方可核对的权重身份；制品库按 `<sha256>.twa` 内容寻址，
`releases/<label>.json` 是标签指针，`current.json` 是生产成对发布绑定。
两个方向的凭据、调用回执都携带同一 `artifact_sha256`。

计算路径（`twinweight/kernel.py`）只解码当前瓦片：

- **forward**：按量化组遍历收缩轴 K，组内按 `col_block` 分块，整数差
  `code-z`（先转 int 再减，杜绝 NumPy uint8 标量回绕）与 int64 激活瓦片
  做 int64 GEMM 累加，组归并后一次性乘尺度写入 float64 输出；
- **transpose**：按板级 `col_block` 遍历输出轴 K，按 `row_block` 分块扫描
  收缩轴 N；每个输出列仍用其**逻辑 K 所属组**的零点/尺度，访存顺序改变而
  组绑定不变；
- 离群区以稀疏修正 `Y += x_contract · (v_outlier − q·s_g)` 施加，无需稠密
  离群缓冲；
- 全程不构造稠密 `W`/`Wᵀ`；所有暂存数组经 `Meter` 计数，实测峰值不超过
  `TilePlan.peak_bytes`（规划公式与内核缓冲区一一对应，含对齐余量）。

## 工作区准入

- 单方向规划 `plan_direction`：块尺寸对齐板卡物理粒度（row_tile/col_tile，
  尾块允许更小），批块取在 `scratch_bytes` 内最大的可行值；最小瓦片仍超限
  即抛 `ResourceAdmissionError(scope="board", required_bytes=..., limit=...)`。
- 双方向联合规划 `plan_pair`：枚举两方向批块组合，在各自单板上限之外再满足
  `forward_peak + transpose_peak ≤ shared_scratch_bytes`。样本配置下联合预留
  为 260B + 240B = 500B ≤ 512B。
- `WorkspaceLedger` 为在途请求预留峰值；`concurrent` 命令在两个真实线程中
  同时发起两方向并持有账本，核验账本高水位与各板计量峰值。

## 校准判定与发布凭据

`twinweight qualify` 对每个发布 × 每方向：

1. 校验板端发现页（JSON 可解析、`body_length` 与 `body_sha256` 相符、能力
   与 capture 一致）；
2. 规划工作区并运行流式算子；
3. 用该方向校准激活对**独立未量化导入数组**做 float64 GEMM，取最大绝对
   误差作为 `metric_max_abs_error`，并给出各观测分带误差；
4. `accepted = 误差 ≤ 板卡 max_abs_error 且工作区不越限且组边界被板端接受`，
   否则 `reject_reason` 为 `calibration_error_exceeded` /
   `workspace_limit_exceeded` / `resource_unavailable` /
   `group_boundary_unsupported` / `discovery_page_invalid` 之一。

本样本的判定结果（`build/qualification.json`）正是任务描述的分裂情形：

| 制品 | forward（板限 0.15） | transpose（板限 0.018） |
|---|---|---|
| W20 | 0.011500 ✅ | 0.006250 ✅ |
| W21 | 0.046000 ✅ | 0.025000 ❌ 校准超门限 |

`release` 据此产出 `build/release-plan.json`：W21 只拿到正向凭据，候选不
提升为成对发布；**两个生产头继续使用旧的成对发布 W20**（同一 SHA
`48f6d0a3…fb484` 供两方向引用）。`candidate` 字段分别记录两个方向的结论。

## 调用、诊断重放与切换固定

- `invoke` / `replay` 经 `JobDispatcher` 提交工单：接单时解析标签并把
  `artifact_sha256` 写入 `JobTicket`；执行时从内容寻址库按该摘要加载，
  不读当前标签指针。切换 `current.json` 到 W21 后，旧工单仍按 W20 字节
  计算（有测试覆盖）。
- `replay` 默认 transpose 并要求 `build/qualification.json` 中该方向有
  `accepted` 凭据；指定一个**仅单方向受支持**的制品也允许（库级
  `require_credential=True` 按方向判定），成功回执与输出旁路上报
  `caller_identity.weight_sha256`，调用方可用 `twinweight verify` 核对。
  对 W21 transpose 的重放会以退出码 12 拒绝；`--allow-unqualified` 仅供
  显式 override。
- 每次调用写 `build/receipts/JOB-*.json`（工单、制品身份、计划、计量、
  输出路径）与 `build/outputs/*.npy`。

## 损坏与资源失败的区分

| 类别 | 异常 / `reject_reason` | CLI 退出码 | 处理语义 |
|---|---|---|---|
| 量化误差超门限 | `CalibrationGateError` / `calibration_error_exceeded` | 12 | 制品完好，凭据不通过；保持旧成对发布 |
| 制品/发现页损坏、身份不符 | `ArtifactCorruptionError`、`DiscoveryPageError`、`IdentityMismatchError` | 10 / 13 | 拒收受影响制品/方向，**绝不按零页补入** |
| 工作区无法接纳 | `ResourceAdmissionError`（scope=board/shared） | 11 | 缩小瓦片/批块或降并发后重试 |
| 协议输入非法 | `ProtocolViolation` | 3 | 修正输入 |
| 其他运行错误 | `TwinWeightError` | 1 | — |

`pipeline` 的 `damage` 步骤会真实制造：码页载荷翻转（段摘要不符）、制品
截断、发现页截断、等长篡改发现页摘要，以及「损坏发现页目录下的整轮资格」
（反向凭据全部 `discovery_page_invalid`、正向不受影响），结果在
`build/demo-report.json`。

## 测试

```sh
python3 -m unittest discover -s tests -v
```

覆盖：半字节/位打包协议与尾半字节、空位 vs 零码、组坐标绑定；制品确定性
与内容寻址、翻转/截断/身份不符；内核与独立稠密/Fraction 预言机及
`raw_reference` 的数值对照、双向单位阵恒等、宽行 int64 溢出；工作区公式、
单板/共享准入、线程并发；发现页各类损坏；W20/W21 分裂凭据与发布决策；
接单固定身份；CLI 退出码与报告落盘。

## 复现性说明

- 所有构建产物由样本与 `boards/*.json` 确定性生成，无时间戳/随机输入；
  重复 `build` 的 W20/W21/WIDE 摘要保持不变（测试断言字节相等）。
- `requirements.txt` 锁定 `numpy==2.2.6`，`.python-version` 固定 3.11；
  离线环境可用 `/opt/ccusr/task-wheels` 中的 NumPy wheel。
- `build/`、`dist/`、`*.egg-info/` 已在 `.gitignore`；`boards/` 与
  `fixtures/` 是随仓库提交的确定性输入。
