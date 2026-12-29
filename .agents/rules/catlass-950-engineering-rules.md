# Ascend 950 CATLASS Python TLA 算子开发铁律（Agent 强制约束）

> 本规范为 `/Users/justbin/project/CANN/third-ops-ada`（及 `humming-npu` / `humming/backends/ascend/`）的强制工程约束。任何 Agent（Gemini / Claude / Codex / 子 Agent）在本项目做算子设计、重构、调优或归因前必须遵守以下 5 条铁律。

---

## 铁律 1：官方 Demo 彻底降级（严禁作为性能或架构蓝本）
- `catlass/examples/python/tla_dsl/**` 中的官方 Demo（如 `w4a8_mx_matmul.py`、`mx_matmul.py`）**降级为“仅查 API 语法签名”的最小参考，禁止直接继承其数据流、缓冲结构或布局设计**。
- Demo 常见反模式一律禁止带入生产实现：单缓冲串行、未做离线权重重排导致的 `RowMajor → zN` 在线碎包转置、未命中快速位码路径的 tile 传参、逐 K-step 碎包搬运 Scale、无 L2 Swizzle 的行优先分核。
- **架构蓝本必须来源于**：
  1. CANN 开源生产内核 `cann/ops-nn`（`arch35` / `Blaze` 架构，如 `quant_batch_matmul_v4`）与 `cann/catlass` C++ 模板；
  2. 官方知识库 `.cannbot/cannbot-knowledge/knowledge/ops/catlass-dsl/`；
  3. 官方 7 件套 Skill `.agents/skills/catlass-python-*` + Humming 硬件无关优化（`raster_group_m`、M-bucket 启发式）。

## 铁律 2：知识库 + Lowered MLIR + Bitcode 三重核查（禁止拍脑袋判停）
- 当 `kernel_details.csv` 中任一硬件管线（`aic_mac` / `aic_mte1` / `aic_mte2` / `aiv_vec` / `aiv_mte2` / `aiv_mte3`）占比 `>= 70%` 或落后 CANN AOT 时，**严禁未经源码核查就宣称“硬件/工具链天花板”**。
- 必须按顺序完成三步核查后再做判断：
  1. **查知识库**：按 `catlass-python-knowledge` 渐进检索 `.cannbot/cannbot-knowledge/knowledge/ops/catlass-dsl/{apis,optimizations,guides,runbooks}/index.md`（重点核查 `matmul_memory_and_layout.md`、`aiv_vector_layout_mte.md`、`gemm_optimization_ladder.md`、`tiling_and_capacity.md`）；
  2. **查 IR 与底层 Bitcode**：打开编译生成的 `lowered.mlir` 及 `catlass/csrc/mlir/bc/{Vector,Cube}/*.cpp`、`catlass/include/catlass/**`，逐行确认实际落地的硬件指令、DMA `burstLen` 与 fast-path 触发条件（例如 `mx_tensor.cpp` 中 `convertFp4W4A8Aligned` 要求 `rows==128 && cols==64`；`copy_ub_to_l1_tla.hpp` 中 `RowMajor→zN` 为 32B 碎包而 `zN→zN` 为整块连续突发）；
  3. **查 AOT 对标**：在同卡同 Shape 采集 CANN AOT 的 `kernel_details.csv` 逐管线对比，找出具体哪条管线存在倍数级差距及原因。

## 铁律 3：静态推理权重必须优先走离线分形预排（Humming 原生范式）
- **离线权重重排（Load-time）与算子 JIT 编译（Compile-time）完全正交，绝不冲突**（与 Humming CUDA 侧 `transform_weight` 同理）。
- 凡静态推理权重（如 MXFP4 / MXFP8 / INT4），必须在 `HummingBackend.transform_tensors()`（`humming_npu/transform/`）中一次性完成硬件亲和布局重排（如 tile 无关的 `zN` 分形布局 `(K//32, N*16)`），确保设备端：
  - `GM → UB`（`aiv_mte2`）走大块连续突发，消除 32B 跨步碎读；
  - `UB → L1B`（`aiv_mte3`）走 `copy_ub_zN_to_l1_zN` 零转置连续直灌，杜绝 `burstLen=1` 碎包循环。

## 铁律 4：技能与知识库联动规范
- **主工作流 Skill（Python TLA 算子必用）**：`catlass-python-workflow`、`catlass-python-design`、`catlass-python-develop`、`catlass-python-optimize`、`catlass-python-bench`、`catlass-python-code-review`、`catlass-python-knowledge`。
- **950 进阶实机调优 Skill（必读）**：`catlass-ascend950-advanced-tricks`（沉淀官方 Skill 与 `cannbot-knowledge` 尚未覆盖的 9 项 950 实机高价值 Trick：`ShiftW4ToW8_Wide512 + E8M0+6`、单调环 4-credit L1B / 4-stage UB、W4A8 非对称带宽 `128×256` L0C Ping-Pong + N-Group Swizzle、`unit_flag=3` `FIX→CUBE` Flag + 跨 Tile 预取、零 Padding `fixed_b_layout` 单波 `tn=160`、Direct ACL Fast-Launch + `_npu_getCurrentRawStream` 队列排空、AST Preprocessor 避坑）。
- **配套只读知识库**：`CANNBOT_KNOWLEDGE_ROOT=.cannbot/cannbot-knowledge/knowledge/ops/catlass-dsl`（首次拉仓执行 `scripts/setup_ascend_agent_env.sh`）。
- **框架/平台辅助 Skill（按需加载）**：`torch-custom-ops-guide`、`torch-npugraph-ex-compile-error-diagnosis`、`npu-arch`、`ops-precision-standard`、`ops-profiling`、`npu-op-benchmark`、`vllm-ascend`（`catlass-operator-design` 仅作 C++ 模板参考）。

## 铁律 5：实机验证、超时与单轴记账纪律
- 远端容器内单次算子运行/profiling 必须显式包裹 `timeout -k 5 60s`（全量测试/基准按分片或 180–300s 上限），超时即判死锁并立即回滚排查，严禁加时硬等。
- 每轮优化只改单一可证伪变量，必须在 `humming-npu/ITERATIONS.md` 记录：修改轴、底层指令/布局变化、精度（`rel_l2_vs_aot`）、`NPUGraph` 稳态耗时、Eager 耗时与 `kernel_details.csv` 关键管线占比。
- 严禁污染上游 PR 分支 `feat/pluggable-backend`；严禁触碰 179 服务器的 NPU 2 及他人容器（含 `jiazhibin_sglang_950`）。
