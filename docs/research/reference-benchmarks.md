# 业界跨硬件 Backend 抽象与昇腾 JIT 范本参考汇总

本文档沉淀项目前期对 5 个业界标杆开源项目的源码级调研结果，作为 `docs/specs/02-humming-backend-abstraction-spec.md` 与 `docs/specs/03-humming-npu-950-architecture.md` 的设计依据。

---

## 1. `vLLM` Platform Plugin（`vllm/platforms/` + `vllm-ascend`）
- **核心机制**：通过 `importlib.metadata.entry_points(group="vllm.platform_plugins")` 懒加载外部硬件插件包；核心仓零 NPU 代码、零 NPU 依赖。
- **借鉴点**：`humming` 归属 `vllm-project` 组织，采用完全同构的 `entry_points("humming.backends")` 插件机制，上游维护者理解成本为零、排斥度最低。

## 2. `Triton` Backend / Driver 分离（`triton.backends`）
- **核心机制**：拆分为 `BaseBackend`（目标能力、编译管线、缓存）与 `DriverBase`（设备查询、流管理、内核发射），同样基于 `entry_points("triton.backends")` 发现。
- **借鉴点**：在 `HummingBackend` 中分离设备信息（`DeviceInfoProtocol`）、能力协商（`is_schema_compatible`）与执行/调优入口，不向公共层泄漏编译器私有细节。

## 3. `PyTorch` 原生设备分发（`torch.library` + `PrivateUse1`）
- **核心机制**：同一 `torch.ops.humming.*` 算子声明支持分别绑定 `"CUDA"` 与 `"PrivateUse1"`（NPU）实现，并共用 `FakeTensor` 元信息推导函数。
- **借鉴点**：本地审计确认 `humming/ops/utils.py` 已在使用 `torch.library.Library("humming", "FRAGMENT")`；只需暴露 `get_op_library()` 并让 `FakeTensor` 路径脱离 `torch.cuda.device`，即可原生打通 `torch.compile(fullgraph=True)` 与 ACLGraph。

## 4. `deepseek-ai/DeepJIT`（及 `DeepGEMM-Ascend`）
- **源码结构**：`include/deep_jit/backend/{cuda,ascend}/{backend,device,driver,kernel,options}.hpp` + `deep_jit::Runtime<Backend>`。
- **核心边界启示**：
  1. DeepSeek 彻底解耦了 GPU 内核（`DeepGEMM`）与昇腾内核（`DeepGEMM-Ascend`），绝不强行统一微架构模板；
  2. `DeepJIT` 是 C++20 静态模板运行时，**不适合直接照搬为 `humming` 的上层 Python 插件抽象**；但其 **5 要素缓存键 + 临时目录写入 + `fsync` + POSIX 原子 `rename` 分布式共享缓存协议**，是解决 950 多卡/超节点并发冷编译竞态崩溃的教科书范本，直接复刻到 `humming_npu/cache.py`。

## 5. `cann/catlass` v2.0–v2.3 Python DSL（`ascend-catlass-dsl`）
- **核实结论**：
  - 基于 **AscendNPU-IR + TLA Dialect（MLIR）**，相比传统 C++ 模板**编译时间缩短 80%+**；
  - v2.1–v2.3 重点面向 **Ascend 950**，已原生支持 **MXFP8 / MXFP4、HiFloat8、`PER_TENSOR/PER_CHANNEL` 量化、`L0C` 随路量化、SIMD/SIMT、`tla.from_dlpack`、`AutoSync` 与 `@tla.extern`**；
  - MoE Grouped Quantized Matmul 在公开样例中暂以 C++ `experimental/` 为主，在 `humming-npu` 中可采用“Dense 直接纯 DSL + MoE 自写 DSL Grouped Scheduler 或 `@tla.extern` 过渡”策略无缝推进。
