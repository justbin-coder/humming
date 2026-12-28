# [RFC] 基于极简后端抽象支持 Ascend NPU（950）

## 1. 概述

感谢团队开源 **`humming`**——约 500 KB 的 JIT Wheel、8-bit 以下 `dtypes` 体系与统一的 `humming.schema.*` 层，让量化 GEMM 接入非常干净高效。

我们希望为 `humming` 贡献 **Ascend NPU（Ascend 950）** 支持。为了在不改动任何 CUDA 代码、不膨胀默认 Wheel 的前提下完成接入，我们提议分两阶段推进：
1. **Phase 1**：引入一层极简 Python `HummingBackend` 抽象，解耦少量顶层 CUDA 假设（所有 CUDA 内核与热路径一行不动）。
2. **Phase 2**：在主干合入纯 Python 的 **In-Tree** 后端 `humming/backends/ascend/` 以支持 Ascend 950（基于 `ascend-catlass-dsl`，声明为可选依赖 `pip install "humming-kernels[ascend]"`，配套专属维护者与 CI）；若维护者更倾向仓外模式，也可直接通过 `entry_points` 落地。

---

## 2. 当前 CUDA 耦合点

要让 Ascend NPU 这类非 CUDA 设备跑通 `humming` 现有公开 API（`dtypes`、`schema.*`、`transform`、`tune`、`forward`、`layer`），目前只有少量顶层 Python 路径直接隐含了 CUDA 假设：

- **设备与 Schema**：`humming/device.py` 拒绝 `device.type != "cuda"`；`schema/base.py` 直接调用 `torch.cuda.device(device)`；`schema/humming.py` 直接查 NVIDIA SM 表并调用 CUDA 专属的 `ops.convert_weight`。
- **配置、转换与调优**：`LayerConfig` 默认假定整型 `sm_version` 与 `current_device.is_ppu`；`transform.py` 与 `tune/__init__.py` 直接分发至 CUDA/PPU 排布与启发式表。
- **算子与导入路径**：`ops/gemm.py`、`ops/input.py`、`ops/utils.py` 与 `layer.py` 默认假定 CUDA 张量与 `dispatch_key="CUDA"`；同时 `ops/{bench,gemm,input,weight}.py` 在 `import humming` 时即顶层硬导入 `triton` 与 `humming.kernel.*`（依赖 `cuda-bindings`）。

---

## 3. 设计原则与非目标

- **对 CUDA 零影响**：`humming/include/**`、`humming/csrc/**`、`humming/jit/**`、`humming/kernel/**` 与 `humming/tune/sm*.py` **100% 一行不动**。CUDA 热路径仅保留一次常量折叠后的快速分支检查，零额外开销，C++ 生成代码字节级完全一致。
- **默认 Wheel 零膨胀**：核心包 `humming-kernels` 不增加任何非 CUDA 必选依赖。由于 Ascend 950 算子基于 `ascend-catlass-dsl` 以纯 Python 编写，`humming/backends/ascend/` 仅包含轻量化 Python 文件（无 C++ 编译或二进制产物），运行时依赖严格收敛在可选 extra `[ascend]` 中。
- **完整兼容 `torch.compile(fullgraph=True)` 与 `FakeTensor`**：后端查找均经 `@torch.compiler.assume_constant_result` 折叠；`LayerConfig` 保持可哈希且对 Dynamo 透明。
- **非目标（Non-Goal）**：不做底层微架构统一（不跨硬件抽象 `TMA`、`WGMMA`/`UMMA`、`cubin` Patch 或 NVRTC/NVCC 编译链）。昇腾侧在 `humming/backends/ascend/` 内完全自治其原生内核模板、JIT 缓存与调优启发式。

---

## 4. 方案设计

### 4.1 分层架构

```text
          vLLM / SGLang（通过 humming.* 保持公开 API 不变）
                                │
┌───────────────────────────────▼───────────────────────────────┐
│  humming Core（硬件无关公共层）                                 │
│  • dtypes、schema.*、LayerConfig（新增可选 backend 字段）       │
│  • humming.backends.registry（主干内置 + 可选 entry_points）    │
└──────────────────┬───────────────────────────┬────────────────┘
                   │ cuda                      │ npu (Ascend 950)
                   ▼                           ▼
┌────────────────────────────────┐ ┌────────────────────────────┐
│ humming/backends/cuda.py       │ │ humming/backends/ascend/   │
│ • 封装现有 CUDA 执行路径        │ │   （或 entry_points 插件）  │
│ • 既有 .cuh / JIT 一行不动      │ │ • 950 DeviceInfo 与能力表  │
└────────────────────────────────┘ │ • CATLASS DSL JIT 与缓存   │
                                   └────────────────────────────┘
```

### 4.2 极简接口契约（`humming/backends/base.py`）

仅定义 1 个 `DeviceInfoProtocol`（`index`、`device_type`、`name`、`arch_id`、`supports_bfloat16`）与 1 个 `HummingBackend` 基类，严格对齐 `vllm/utils/humming.py`：

```python
class HummingBackend(ABC):
    name: str          # 例如 "cuda"、"ascend"
    device_type: str   # 对应 torch.device.type（"cuda"、"npu" 等）
    priority: int = 0  # 必要时用于同 device_type 消歧

    @classmethod
    def is_available(cls) -> bool: ...
    @abstractmethod
    def get_current_device_index(self) -> int: ...
    @abstractmethod
    def get_device_info(self, device: int | torch.device | None = None) -> DeviceInfoProtocol: ...
    @abstractmethod
    def device_context(self, device: int | torch.device | None) -> AbstractContextManager[None]: ...
    def is_backend_tensor(self, tensor: torch.Tensor) -> bool: ...
    def check_device(self, layer_config: LayerConfig, device: int | torch.device) -> None: ...
    @abstractmethod
    def is_schema_compatible(
        self,
        input_schema: HummingInputSchema,
        weight_schema: HummingWeightSchema,
        *,
        param_dtype: torch.dtype | None = None,
        device: int | torch.device | None = None,
    ) -> bool: ...
    @abstractmethod
    def transform_tensors(
        self,
        layer_config: LayerConfig,
        tensors: dict[str, torch.Tensor],
        *,
        already_padded: bool = False,
        allow_inplace: bool = False,
    ) -> dict[str, torch.Tensor]: ...
    @abstractmethod
    def get_heuristics_config(
        self,
        layer_config: LayerConfig,
        *,
        shape_m: int | None = None,
        use_f16_accum: bool = False,
        use_batch_invariant: bool = False,
        use_m_major_input_scale: bool = False,
        gemm_type: str | GemmType | None = "dense",
        device: int | torch.device | None = None,
    ) -> dict[str, Any] | list[Any]: ...
    @abstractmethod
    def process_input(
        self, inputs: torch.Tensor, **kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]: ...
    @abstractmethod
    def gemm(
        self,
        *,
        layer_config: str,
        inputs: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor | None,
        **kwargs: Any,
    ) -> torch.Tensor: ...
    def create_locks(self, device: int | torch.device | None = None) -> torch.Tensor | None:
        return None
```

---

## 5. 分阶段 PR 计划（Phase 1 原型已实测通过）

### Phase 1 PR — 极简后端抽象层（7 处局部改造）

| # | 涉及文件 | 最小改动内容 |
|---|---|---|
| 1 | `humming/backends/{base,registry,cuda}.py` *(新增)* | 定义 `DeviceInfoProtocol`、`HummingBackend`、懒加载注册中心（支持主干内置与可选 `entry_points("humming.backends")`）以及内置 `CudaBackend`。 |
| 2 | `humming/device.py` | 非 CUDA 设备委托给 `get_backend(device)`；为 `DeviceInfo` 补齐 `device_type`、`arch_id`、`supports_bfloat16`。 |
| 3 | `humming/schema/{base,humming}.py` | 使用 `backend.device_context(device)`；路由 `is_humming_schema_compatible`；对非 CUDA 权重跳过 CUDA 专属的 `floatNe0m` 重写。 |
| 4 | `humming/config/config.py`、`humming/transform.py` | 在 `LayerConfig` 上新增可选、可哈希的 `backend: str \| None` 与 `backend_extra: str \| None`（排序 JSON 字符串）；在 `sm_version is None` 时保护 CUDA SM 属性（CUDA C++ 代码生成字节级不变）；分发非 CUDA `transform_humming_tensors`。 |
| 5 | `humming/tune/__init__.py` | 非 CUDA 设备的 `get_heuristics_config(...)` 分发至 `backend.get_heuristics_config(...)`。 |
| 6 | `humming/ops/{utils,gemm,input,weight,bench}.py`、`humming/layer.py` | 暴露 `get_op_library()` 以支持 `PrivateUse1` 注册；按需懒加载 `triton`、`cpp_extension` 与 `humming.kernel.*`；无 CUDA 时跳过 `build_humming_launcher_in_bg()`；分发非 CUDA `humming_gemm` / `process_input` / `HummingLayer`。 |
| 7 | `tests/test_backend_abstraction.py` *(新增)* | 纯 PyTorch CPU `MockBackend` 单测套件（共 8 项，无需 GPU/NPU/CUDA 头文件）：覆盖懒加载 `entry_points`、优先级回退、`LayerConfig` 哈希性与 CUDA C++ 代码生成一致性、`HummingLayer` + `humming_forward`、`FakeTensor` 及 `torch.compile(fullgraph=True)`。 |

### Phase 2 PR — Ascend 950 后端（`humming/backends/ascend/`）
- 合入纯 Python 的 Ascend 950 后端（首期覆盖 Dense GEMM：`MXFP4×MXFP8`、`MXFP8×MXFP8`、`W4A8`、`W4A16`、`HiFloat8`，随后扩展至 MoE），底层基于可选依赖 `[ascend]`（`ascend-catlass-dsl`）并配套 950 专属 CI 覆盖。
- *（可选跟进）*：在 `pyproject.toml` 中将 `cuda-bindings` 设为条件/可选依赖，方便非 CUDA 主机干净安装 `humming-kernels`。

---

## 6. 向维护者确认的 3 个问题

在提交 Phase 1 Draft PR（原型已完成且 8 项 CPU 单测全绿）前，希望能确认以下 3 点：

1. **In-Tree 与 Out-of-Tree 倾向**：是否接受纯 Python 的**主干原生（In-Tree）** `humming/backends/ascend/`（依赖全可选、零 Wheel 膨胀、专属维护者与 950 CI 保障），还是更倾向通过 `entry_points` 将 Ascend 放在**仓外（Out-of-Tree）**？Phase 1 对两种方式均可干净支持。
2. **`HummingBackend` 与 `LayerConfig`**：这个单一基类契约，以及在 `LayerConfig` 上新增可选、可哈希的 `backend` / `backend_extra` 字段，是否合理？
3. **`cuda-bindings` 依赖处理**：将 `pyproject.toml` 中的 `cuda-bindings` 改为可选依赖，是合并在 Phase 1 PR 一并处理，还是拆成后续独立 PR 更合适？

方向对齐后我们即可提交 Phase 1 Draft PR，谢谢！
