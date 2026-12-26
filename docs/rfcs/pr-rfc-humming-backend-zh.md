# [RFC] Humming 轻量化多硬件后端插件化抽象方案（中文沟通与评审稿）

> 本文档与 `docs/rfcs/pr-rfc-humming-backend-en.md` 一一对应，用于内部研发/架构/PL 评审及 PR 前对齐；具体源码行号改造清单见 `docs/specs/02-humming-backend-abstraction-spec.md`。

---

## 1. 方案一句话总结

借鉴 **`vLLM` Platform Plugin（`entry_points`） + `Triton` Backend/Driver 分层 + `PyTorch torch.library` 原生设备分发**，在 `vllm-project/humming` 的 **7 处 Python 入口**插入极薄的 `HummingBackend` 分发层：
- **零 CUDA 代码改动**：`humming/include/**`、`humming/csrc/**`、`humming/jit/**`、`humming/tune/sm*.py` 一行不动；
- **零 CUDA 热路径开销**：CUDA 默认路径直达现有逻辑；
- **零非 CUDA 依赖侵入**：昇腾 950 后端独立维护在 `humming-npu` 仓（通过 `entry_points("humming.backends")` 自动注册），核心包保持 ~500KB 轻量化；
- **100% 兼容 `vLLM` 调用面与 `torch.compile(fullgraph=True)` / `FakeTensor`**。

---

## 2. 为什么这样切边界（不走过度抽象、不照搬 C++ 静态模板）

1. **为什么不直接照搬 `DeepJIT` 的 C++ 模板抽象到 `humming` 上层？**
   - `DeepJIT` 是 C++20 编译期静态模板抽象（`Runtime<CUDA>` vs `Runtime<Ascend>`），要求多硬件代码在同一头文件树内编译，违背 `vllm-project` “核心仓零非 CUDA 代码与依赖”的铁律；
   - `DeepJIT` 的精华（5 要素缓存键 + 临时目录 `fsync` + POSIX 原子 `rename` 分布式缓存）应借鉴到 **`humming-npu` 内部缓存层**，而非强加给 `humming` 上游。
2. **为什么只抽象 1 个基类 `HummingBackend`？**
   - 经逐文件审计 `vllm/utils/humming.py` 与本地 `humming`（`v0.1.22`），下游框架只依赖 **设备查询、Schema 兼容性判定、权重离线重排、Heuristics 调优、输入预处理、GEMM 前向** 6 项硬件相关动作；
   - 底层微架构细节（CUDA 的 TMA/WGMMA/SM vs Ascend 950 的 Cube/Vector/CATLASS DSL）全部封装在各自后端内部，不向上层泄漏。

---

## 3. 提交上游 PR 前的内部自检 Checklist

- [ ] 在 `humming/` 中基于 `origin/main` 切出干净特性分支 `feat/pluggable-backend`；
- [ ] 完成 7 处最小改动（详见 `docs/specs/02-humming-backend-abstraction-spec.md` 第 2 节）；
- [ ] 完成 `tests/test_backend_plugin.py` 纯 PyTorch `MockBackend` 单测（含 `entry_points` 发现、`priority` 消歧、`FakeTensor`、`torch.compile(fullgraph=True)`）；
- [ ] 跑通 `ruff check`、`ruff format --check` 及现有非 GPU 单元测试（如有 GPU 环境跑通全量 CUDA 回归）；
- [ ] 先在 `vllm-project/humming` 发 `pr-rfc-humming-backend-en.md` RFC Issue（或 Draft PR）与蚂蚁/vLLM 维护者对齐 3 个开放问题，拿到正向反馈后推进合入。
