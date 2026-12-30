# GEMINI.md — Ascend 950 三方量化算子仓生态适配项目（Humming）

> 本文件为 `/Users/justbin/project/CANN/third-ops-ada` 项目的核心上下文与开发规范。后续在此目录下开展的所有设计、编码、测试与上游 PR 沟通均以本文件为准。

---

## 1. 项目背景与核心业务需求

### 1.1 业务定位
- **目标**：面向**华为昇腾 Ascend 950** 硬件，在业界标杆量化推理算子库 **`vllm-project/humming`** 中构建昇腾原生轻量化 JIT 量化 GEMM 生态后端（**第一优先主干原生 In-Tree `humming/backends/ascend/`**；若上游拒绝 In-Tree，则回退至 Out-of-Tree 插件 `humming-npu`），一次适配同时服务 **`vLLM-Ascend`** 与 **`SGLang`**，避免框架侧重复造量化算子轮子。
- **核心差异化价值（绝不偏离）**：
  - 不是做一个把 API 简单转发给 CANN `aclnn` 的“薄路由壳”（否则无法解决长尾量化组合爆炸，框架也没有接入动力）；
  - 而是守住 Humming 的核心基因：**轻量化 + 多量化组合覆盖 + 按需 JIT 编译 + 磁盘缓存**，支持 Dense GEMM 与 MoE GEMM（Indexed / Grouped）。
- **唯一目标硬件**：**仅面向 Ascend 950 系列硬件**（不背 Atlas A2/910B 历史兼容包袱），充分吃透 950 原生低比特算力（MXFP4 / MXFP8 / HiFloat8 / INT4 / INT8 + SIMT/SIMD）。

### 1.2 目标量化矩阵（Ascend 950 主航道，不盲目照搬 INT1–INT7 全位宽）
| 阶段 | 负载类型 | 重点量化组合 | 目标接入框架入口 |
|---|---|---|---|
| **Phase 1（M1）** | Dense GEMM | `MXFP4 × MXFP8`、`MXFP8 × MXFP8`、`W4A8`、`W4A16 (MXFP4/INT4)`、`HiFloat8` | `vLLM --linear-backend humming` |
| **Phase 2（M2）** | MoE GEMM（Grouped / Indexed） | `MXFP4 × MXFP8`、`MXFP8 × MXFP8`、`W4A4 (MXFP4)`、`W4A16`、`W4A8` | `vLLM --moe-backend humming` / `SGLang` |

---

## 2. 确定后的双层技术架构

### 2.1 上层：`vllm-project/humming` 多后端抽象与三阶上游演进策略（向上游提交 RFC & PR）
- **三阶演进策略（先争最优、保留退路）**：
  1. **Priority 1（首选 · 主干原生 In-Tree）**：先合入 **Phase 1 PR**（`humming/backends/{base,registry,cuda}.py` 轻量化多后端抽象），再合入 **Phase 2 PR**（主干原生纯 Python `humming/backends/ascend/` + 可选依赖 `pip install "humming-kernels[ascend]"` + 昇腾 950 CI 承诺），类似 `SGLang` 主干原生模式，避免生态割裂与长期跟上游同步成本；
  2. **Priority 2（回退 · Out-of-Tree 插件）**：若社区明确偏好类似 `vllm-ascend` 的仓外模式，则利用 Phase 1 已预留的 `importlib.metadata.entry_points(group="humming.backends")` 钩子，将昇腾实现放在独立包 `humming-npu` 发布（注意：此形态仍需上游先合入 Phase 1 抽象层 PR）；
  3. **Priority 3（兜底 · 独立包 / Fork）**：仅当社区彻底拒绝多后端抽象 PR 时，才完全脱离上游独立维护（零社区依赖，但需长期跟上游同步）。
- **参考范本**：
  1. **`SGLang` 主干原生 + `vLLM` Platform Plugin 双兼容**：`humming/backends/registry.py` 同时支持主干内置后端与可选 `entry_points(group="humming.backends")`；
  2. **`Triton` Backend / Driver 职责分离**：上层仅抽象硬件无关的量化语义与调用契约，底层微架构细节（CUDA TMA/WGMMA/SM vs 昇腾 Cube/Vector/UB）各归各家；
  3. **`PyTorch torch.library` 原生设备分发**：复用 `humming/ops/utils.py` 现有 `Library("humming", "FRAGMENT")` 机制，支持 `PrivateUse1` 分发键与 `FakeTensor` / `torch.compile(fullgraph=True)`。
- **上游 PR 铁律（4 条红线，改动前必须逐条自检）**：
  1. **CUDA 热路径零开销、零行为变更**：不修改 `humming/include/**/*.cuh`、`humming/csrc/**` 与任何 CUDA 性能代码；
  2. **默认核心包零非 CUDA 强依赖、零 Wheel 膨胀**：NPU 运行时依赖严格作为可选 extra（`[ascend]`），纯 Python CATLASS DSL 模块不引入任何 C++ 编译或二进制产物，保持 `humming-kernels` ~500KB 轻量化；
  3. **保住 `torch.compile(fullgraph=True)` 与 `FakeTensor`**：所有跨后端算子与配置解析必须对 Dynamo 透明；
  4. **保持上游 `vLLM` Public Contract 100% 兼容**：覆盖 `vllm/utils/humming.py` 暴露的全部 6 类符号（`dtypes`、`schema.*`、`LayerConfig`、`prepare_and_transform_humming_tensors`、`get_heuristics_config`、`humming_forward`/`process_input`）。

### 2.2 下层：Ascend 950 后端实现（In-Tree `humming/backends/ascend/` / 回退仓 `humming-npu/`）
- **核心算子底座**：主力采用 **`cann/catlass` v2.1–v2.3 Python DSL（`ascend-catlass-dsl` / `tla_dsl`）**（基于 AscendNPU-IR + TLA MLIR，官方实测相比 C++ 模板编译提速 80%+，原生支持 950 的 MXFP4/MXFP8/HiFloat8/L0C inline quant/SIMT/`tla.from_dlpack`）。
- **MoE Grouped GEMM 演进策略**：
  - 优先基于 CATLASS Python DSL 编写外层 Grouped/Indexed Tile Scheduler（底层矩阵乘原语已齐备）；
  - 过渡期可通过 `@tla.extern` 或轻量封装直接复用 `cann/catlass` `experimental/` 中已有的 950 MXFP8/A8W4 GroupedMatmul 模板，确保进度不阻塞。
- **缓存与集群稳定性（借鉴 `deepseek-ai/DeepJIT`）**：
  - 在 `humming_npu/cache.py` 复刻 DeepJIT 的生产级缓存协议：**5 要素缓存键**（extra_signature + DSL/CANN 版本 + 编译选项 + 后处理 + 源码/依赖哈希）+ **独享临时目录写入 → `fsync` → POSIX 原子 `rename`**，解决 950 多卡/超节点多进程并发冷启动写坏 `.so` 的竞态崩溃问题。

---

## 3. 项目目录组织

```text
/Users/justbin/project/CANN/third-ops-ada/
├── GEMINI.md                                      # 本文件：项目总上下文与约束规范
├── README.md                                      # 项目总览与快速入口
├── .agents/
│   ├── rules/
│   │   └── catlass-950-engineering-rules.md       # 【强制】5 条 950 CATLASS 工程铁律（Demo 降级 / Bitcode 核查 / 离线 zN 预排）
│   └── skills/                                    # 项目级精选昇腾/CANNBot Skills（16 个，按需加载）
│       ├── catlass-ascend950-advanced-tricks/     # 【自研沉淀】官方未覆盖的 13 项 950 实机优化 Trick（W4A8 ShiftW4ToW8 + W4A4 纯 Cube 离线 nZ / 双向 unit_flag=3 / AL1-OTF）
│       ├── catlass-python-workflow/               # 【官方主力】CATLASS Python TLA 算子开发总控工作流
│       ├── catlass-python-design/                 # 【官方主力】CATLASS Python 算子设计规范
│       ├── catlass-python-develop/                # 【官方主力】CATLASS Python 流水线骨架（gemm_pipelined）与开发门禁
│       ├── catlass-python-optimize/               # 【官方主力】CATLASS Python Profiler 驱动迭代调优与账本
│       ├── catlass-python-bench/                  # 【官方主力】CATLASS Python 配对 Benchmark 与口径规范
│       ├── catlass-python-code-review/            # 【官方主力】CATLASS Python 39 项交付代码质量审查
│       ├── catlass-python-knowledge/              # 【官方主力】OKF 知识库检索入口（配套 .cannbot/cannbot-knowledge）
│       ├── torch-custom-ops-guide/                # torch.library / PrivateUse1 / FakeTensor 入图
│       ├── torch-npugraph-ex-compile-error-diagnosis/ # torch.compile / 图模式报错定位
│       ├── npu-arch/                              # Ascend 950 NpuArch / SocVersion / 硬件参数
│       ├── ops-precision-standard/                # 昇腾算子精度验收标准
│       ├── ops-profiling/                         # 昇腾算子性能剖析
│       ├── npu-op-benchmark/                      # NPU 算子 Benchmark
│       ├── vllm-ascend/                           # vLLM-Ascend 集成开发指南
│       └── catlass-operator-design/               # C++ CATLASS 模板/Epilogue 参考（非 Python TLA 主力）
├── .cannbot/cannbot-knowledge/                    # 官方只读知识库（knowledge/ops/catlass-dsl/，由 scripts/setup_ascend_agent_env.sh 一键拉取）
├── scripts/
│   ├── check_humming_pr.sh                        # 上游 PR 零污染守门脚本（禁改 CUDA 内核 + lint + 单测）
│   └── setup_ascend_agent_env.sh                  # 一键拉取 cannbot-knowledge 并配置 CANNBOT_KNOWLEDGE_ROOT
├── humming/                                       # 上游 vllm-project/humming 克隆仓（PR 开发分支：feat/pluggable-backend）
├── humming-npu/                                   # 昇腾 950 后端原型 & Out-of-Tree 回退包（In-Tree 合入后模块可直接迁入 humming/backends/ascend/）
│   ├── pyproject.toml                             # 声明 [project.entry-points."humming.backends"]
│   └── humming_npu/
│       ├── backend.py                             # NpuHummingBackend 实现
│       ├── device.py                              # Ascend 950 DeviceInfo 实现
│       ├── cache.py                               # DeepJIT 风格原子分布式缓存层
│       ├── transform/                             # 权重离线重排 / Scale 转换
│       ├── kernels/                               # CATLASS Python DSL 量化 Dense & MoE 算子
│       └── tune/                                  # Ascend 950 Heuristics 调优策略
└── docs/
    ├── specs/
    │   ├── 01-business-context-and-roadmap.md     # 业务价值、950 量化矩阵、路线选型与排期
    │   ├── 02-humming-backend-abstraction-spec.md # 【核心】逐文件源码级 Backend 抽象 Spec 与 PR 改造清单
    │   └── 03-humming-npu-950-architecture.md     # 昇腾 950 插件内部架构与 CATLASS DSL/缓存设计
    ├── rfcs/
    │   ├── humming-backend-rfc-preview.html       # 中英文双语 RFC 高可读性 HTML 预览页（支持一键复制 Markdown）
    │   ├── pr-rfc-humming-backend-en.md           # 【可直接提交 GitHub】英文 RFC / PR 沟通稿
    │   └── pr-rfc-humming-backend-zh.md           # 中文评审与对齐稿
    └── research/
        ├── reference-benchmarks.md                # 业界范本参考（vLLM / Triton / PyTorch / DeepJIT / CATLASS）
        ├── stage1-179-950-audit.md                # Stage 1：179 实机环境、CATLASS 2.3.0 并发审计与 CANN AOT 基线
        ├── stage2-3-jit-vs-aot-950-report.md      # Stage 2/3：W4A8 MXFP CATLASS TLA JIT vs CANN 9.2.1 AOT 实测报告
        ├── ascend950-jit-vs-aot-benchmark.html    # W4A8 27-Shape 交互式性能评测看板（Speedup = AOT / JIT）
        ├── w4a4-jit-vs-aot-950-report.md          # 【新基线】W4A4 MXFP4 纯 Cube CATLASS TLA JIT vs CANN 9.2.1 AOT 实测报告（Decode 1.56×–3.36× 超越 AOT）
        ├── ascend950-w4a4-jit-vs-aot-benchmark.html # W4A4 27-Shape 交互式性能评测看板（Speedup = AOT / JIT）
        ├── catlass-950-optimization-playbook.md   # 官方 Skill/知识库未覆盖的 13 项 950 实机优化实战手册
        ├── jit_vs_aot_950.json                    # W4A8 27 个 Shape 的原始 JIT vs AOT 基准数据
        └── w4a4_jit_vs_aot_950.json               # W4A4 27 个 Shape 的原始 JIT vs AOT 基准数据（Eager + NPUGraph + Profiler）
```

---

## 4. 开发与 PR 协作规范

1. **`humming/` 仓严格遵循上游代码规范**：
   - 开发前先阅读 `humming/AGENTS.md`（代码风格、ruff 110 行宽、`ruff check` / `ruff format`、清晰变量命名）；
   - 所有上游解耦改动**必须新建独立分支**（Phase 1 抽象层 PR 使用 `feat/pluggable-backend`，Phase 2 主干昇腾 PR 单独拉分支），保持 `main` 与 `upstream/main` 干净同步；
   - 任何 Phase 1 抽象层 PR 必须附带 **纯 PyTorch Mock Backend 单测**（`tests/test_backend_abstraction.py`，不依赖 NPU/GPU 也能在 CI 跑绿），验证注册分发、`entry_points`、`FakeTensor`、`torch.compile(fullgraph=True)` 与 CUDA 路径零回归。
2. **Phase 1 与 Phase 2 严格边界隔离**：
   - **Phase 1 抽象层 PR（`feat/pluggable-backend`）** 严禁夹带任何 Ascend 专属代码，保持纯硬件无关抽象；
   - **Phase 2 昇腾后端（In-Tree `humming/backends/ascend/` 或回退 `humming-npu/`）** 将所有 950 特化逻辑（如 `FRACTAL_NZ` 重排、CATLASS DSL 调用、950 Heuristics）完整收敛在独立 `ascend/` 子模块内，不污染核心公共层。
3. **文档先行原则**：
   - 修改 `HummingBackend` 抽象契约时，同步更新 `docs/specs/02-humming-backend-abstraction-spec.md` 与 `docs/rfcs/pr-rfc-humming-backend-en.md`。
4. **Ascend 950 CATLASS Python TLA 算子开发铁律（详见 `.agents/rules/catlass-950-engineering-rules.md`）**：
   - **官方 Demo 降级**：`catlass/examples/python/tla_dsl/` 仅作 API 语法参考，禁止照搬其单缓冲、无离线重排 `RowMajor→zN` 碎包搬运等教学写法；设计蓝本必须源自 CANN `ops-nn`（`arch35`）+ `cannbot-knowledge` + `catlass-python-*` Skills；
   - **先查 Bitcode 与知识库再判停**：任何管线利用率 ≥70% 时必须核查 `cannbot-knowledge`、`lowered.mlir` 及 `catlass/csrc/mlir/bc/` 源码（如 `copy_ub_to_l1_tla.hpp`、`mx_tensor.cpp`），严禁未查底层指令就宣称硬件天花板；
   - **静态权重离线分形预排优先**：在 `HummingBackend.transform_tensors()` 一次性把静态权重转为硬件亲和 `zN` / `FRACTAL_NZ` 布局，使设备端走 `UB(zN)→L1(zN)` 连续大块突发直灌，同时确保 `mx_to` 命中 `128×64` 对齐 SIMD 快速路径（`convertFp4W4A8Aligned`）。
