# 03 — `humming-npu` 面向 Ascend 950 的架构设计 Spec

## 1. 架构总览

`humming-npu` 是面向 **Ascend 950** 的独立 Python 插件包，通过 `entry_points("humming.backends")` 注册到 `vllm-project/humming`，对上层 `vLLM-Ascend` / `SGLang-NPU` 完全透明。

```text
vLLM-Ascend / SGLang-NPU
   └── humming (Core Public API: dtypes / schema / transform / tune / forward)
         └── entry_points("humming.backends")["npu"] -> NpuHummingBackend
               ├── 1. Device & Capability (device.py)
               │     └── Ascend 950 SoC 识别 + 950 量化能力矩阵校验 (is_schema_compatible)
               ├── 2. Weight Transform (transform/)
               │     └── 离线权重重排（FRACTAL_NZ / 950 MXFP 打包布局）与 Scale 对齐
               ├── 3. Input Preprocess (kernels/process_input.py)
               │     └── 在线动态量化（MXFP8/INT8）、Scale 计算与 Hadamard 变换
               ├── 4. Quantized GEMM Engine (kernels/)
               │     ├── Dense GEMM  ──► CATLASS Python DSL (ascend-catlass-dsl / TLA MLIR JIT)
               │     └── MoE GEMM    ──► 优先 DSL Grouped Scheduler；过渡期 @tla.extern / C++ 模板
               ├── 5. Atomic Shared Cache (cache.py)
               │     └── 借鉴 DeepJIT：5 要素缓存键 + 隔离临时目录 + fsync + POSIX 原子 rename
               └── 6. Tuning Heuristics (tune/)
                     └── Ascend 950 Tile / CV 配比 / SplitK 启发式策略表
```

---

## 2. 为什么选择 CATLASS Python DSL（`ascend-catlass-dsl`）作为 950 主底座？

经核实 `cann/catlass` v2.1.0–v2.3.0（2026 年 9–11 月）官方发布记录：
1. **原生面向 Ascend 950**：v2.1–v2.3 的低精度量化与新特性全面围绕 Ascend 950 构建，已覆盖 `MXFP8 / MXFP4`、`HiFloat8 × HiFloat8`、`PER_TENSOR / PER_CHANNEL` 量化、`L0C` 随路量化输出、SIMD/SIMT、`tla.from_dlpack`、`AutoSync` 与 `@tla.extern`。
2. **JIT 编译速度优势显著**：基于 **AscendNPU-IR + TLA Dialect（MLIR）** 绕开 C++ 模板元编程前端解析，相比传统 CATLASS C++ **编译耗时缩短 80%+**，最接近 CUDA Humming 秒级 JIT 体验。
3. **MoE Grouped GEMM 不阻塞路径**：
   - 底层 `tla.mmad` / `tla.copy` / SIMT 原语齐备，外层只需构建 Grouped/Indexed Tile Scheduler 即可用纯 DSL 表达 MoE；
   - 若 Phase 2 交付窗口紧，可通过 **`@tla.extern`** 或内部子路由过渡复用 `cann/catlass` `experimental/` 中已有的 950 MXFP8/A8W4 GroupedMatmul 模板，平滑切换，对上层接口零影响。

---

## 3. 关键工程细节：缓存并发安全与图捕获

### 3.1 多进程并发与共享磁盘缓存（借鉴 `deepseek-ai/DeepJIT`）
Ascend 950 大模型推理通常运行在 8/16 卡乃至超节点 64/128 卡多进程并行环境，所有 Worker 同时启动、同时编译相同算子并访问同一缓存目录。为彻底杜绝“半成品 `.so` 被并发加载引发 SegFault”，`humming_npu/cache.py` 强制采用 DeepJIT 经过大规模集群验证的发布协议：
1. **5 要素缓存键**：`extra_signature`（芯片型号 + 量化签名）+ `toolchain_version`（`ascend-catlass-dsl` & CANN 版本）+ `compile_options` + `post_hook_id` + `source_digest`（内核模板源码及依赖哈希）；
2. **原子发布**：每个进程先在同文件系统下的隔离临时目录 `.tmp_<key>_<pid>_<uuid>/` 编译落盘 → 对产物与目录执行 `fsync` → 通过原子 `os.rename()` 瞬间发布到 `<cache_root>/<key>/`；若并发进程抢先发布成功则安全丢弃临时目录直接复用成品；
3. **支持集群预热**：后续支持离线 Dry-Run 多线程预编译热点 `(N, K, quant_spec)` 组合并放入共享文件系统，实现集群新节点 0 秒冷启动。

### 3.2 图模式（ACLGraph / `torch.compile`）兼容
- 所有 `humming_npu` 前向算子需支持通过 `torch.library` 注册至 `PrivateUse1` 分发键（复用 `humming/ops/utils.py` 的 `get_op_library("humming")`），并配套无硬件副作用的 `FakeTensor` meta 推导函数；
- 权重离线重排严格发生在模型加载期（`transform_tensors`），确保推理热路径零重排开销与静态显存地址兼容 ACLGraph。

---

## 4. 与 `cann/catlass` PL 首次技术对齐清单（3 个必确认项）

1. **冷编译耗时实测**：在 Ascend 950 上，使用 `ascend-catlass-dsl` v2.3 冷编译 1 个 MXFP4/MXFP8 或 W4A8 Dense GEMM 的真实秒数是多少？是否支持多进程并行编译？
2. **MoE GroupedMatmul 路线**：CATLASS 团队在 Python DSL 侧是否已排期支持 Grouped Quantized Matmul（若已排期，预计时间点；若未排期，能否协同我们基于 DSL 共建或确认 `@tla.extern` 桥接最佳实践）？
3. **缓存并发机制现状**：`ascend-catlass-dsl` 内置的 `.so` 磁盘缓存目前是否已实现多进程原子写入与跨节点共享目录安全（以决定 `humming_npu/cache.py` 是否需要外层包装）？
