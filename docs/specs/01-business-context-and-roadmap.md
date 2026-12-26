# 01 — 业务需求背景、Ascend 950 量化矩阵与分阶段路标

## 1. 为什么在昇腾生态构建 Humming 适配仓？

1. **解决“多量化组合爆炸”与静态 AOT 算子库发版节奏的矛盾**
   - 大模型推理低比特量化已演进至 `MXFP4`、`MXFP8`、`HiFloat8`、`W4A8`、`W4A16`、`W4A4` + 多样化 scale 格式（BF16/FP16/E4M3/UE8M0）+ Dense/MoE 组合爆炸。
   - 传统 CANN 静态 AOT 预编译二进制库在全组合覆盖上包体膨胀、版本周期长；Humming 的本质差异化价值在于**轻量级参数化模板 + 按需 JIT 编译 + 统一量化后端协议**。
   - **明确不做“纯路由 `aclnn` 的薄壳”**：若底层仅做 `aclnn` 转发，则无法覆盖 CANN 缺失的量化组合，且框架侧可直接调 `aclnn`，无接入动力。技术路线必须从一开始就走**昇腾原生轻量化 JIT 路线**。

2. **一次适配同时服务 `vLLM-Ascend` 与 `SGLang-NPU`，避免框架重复造轮子**
   - `vllm-project/humming` 挂在 vLLM 官方组织下，已被 vLLM 原生集成（`--linear-backend humming` / `--moe-backend humming`）并对接 SGLang。
   - 昇腾侧通过插件化后端接入 `humming`，既可复用上游 10+ 种 checkpoint 量化 Schema（AWQ / GPTQ / FP8 / MXFP4 / ModelOpt / CompressedTensors），又能让两大主流推理框架共用同一套量化内核后端，消除重复适配成本。

3. **生态卡位紧迫性**
   - 上游 `vllm-project/humming` 已集成至 vLLM 主线测试矩阵（覆盖 Qwen3/3.5/3.6、DeepSeek、Nemotron、GPT-OSS 等主力模型）并开始拓展非 NVIDIA 硬件生态（如 PPU/ROCm 测试配置）。昇腾面向 **Ascend 950** 提前卡位，可确保新一代芯片发布后具备低比特量化模型 Day-0 接入能力。

---

## 2. 硬件与量化范围收敛（仅面向 Ascend 950）

为避免陷入低价值长尾位宽（如 INT1/2/3/5/6/7），首期与二期严格聚焦 **Ascend 950 硬件原生友好 + 头部模型刚需**的黄金量化矩阵：

| 阶段 | 负载形态 | 目标量化组合 | 对接框架能力 | 验收标准 |
|---|---|---|---|---|
| **M0（前置）** | 架构解耦 | 上游 `humming` Backend 抽象 RFC/PR + Mock Backend 闭环 | `humming` 主干 | CUDA 单测 100% 通过、零性能回退、`torch.compile(fullgraph=True)` 通过 |
| **M1（Phase 1）** | Dense GEMM | `MXFP4 × MXFP8`、`MXFP8 × MXFP8`、`W4A8`、`W4A16`、`HiFloat8` | `vLLM --linear-backend humming` | 端到端精度对齐、冷编译耗时达标、代表模型吞吐与显存收益实测 |
| **M2（Phase 2）** | MoE GEMM（Grouped / Indexed） | `MXFP4 × MXFP8`、`MXFP8 × MXFP8`、`W4A4 (MXFP4)`、`W4A16`、`W4A8` | `vLLM --moe-backend humming` + `SGLang` | 主流 MoE 模型（如 DeepSeek / Qwen3-MoE）端到端精度与多卡并发缓存压测通过 |

---

## 3. 风险清单与前置对齐项

| 风险项 | 说明 | 缓解措施 |
|---|---|---|
| **上游 RFC 接纳节奏** | `vllm-project/humming` 维护者可能对改动范围敏感 | 采用最小侵入 7 处 Python 分发改造 + 零 CUDA 代码改动 + 附纯 PyTorch Mock 单测；若上游排期慢，按同一契约先以独立兼容包在内部闭环验证 |
| **MoE Grouped DSL 示例缺口** | CATLASS v2.3 Python DSL 公开样例暂以 Dense/Attention/FFN 为主 | Dense 直接用 Python DSL；MoE 优先基于 DSL 现有原语自写外层 Grouped Scheduler，过渡期可用 `@tla.extern` 或复用 CATLASS C++ `experimental/` 950 Grouped 模板 |
| **冷编译耗时与多进程缓存竞态** | 950 多卡/超节点并行启动时，并发写同一缓存文件易引发 SegFault | 实测 `ascend-catlass-dsl` 单算子冷编译耗时，并在 `humming_npu/cache.py` 封装 DeepJIT 风格的临时目录 + `fsync` + POSIX 原子 `rename` 分布式共享缓存 |
| **`cuda-bindings` 打包依赖** | `humming/pyproject.toml` 当前将 `cuda-bindings` 列为强依赖 | 在上游 PR 中同步探讨将 `cuda-bindings` 设为条件/可选依赖，确保 NPU / ARM64 环境 `pip install` 顺畅 |
