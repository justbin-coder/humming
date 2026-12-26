# [RFC] 面向多加速器的轻量化可插拔硬件后端抽象方案

## 1. 背景与致谢

首先，非常感谢蚂蚁集团与 vLLM 社区团队打造并开源了 **`humming`**！它在量化推理领域达到了极佳的工程平衡：约 500 KB 的超轻量化 JIT Wheel、清晰灵活的 8-bit 以下 `dtypes` 类型体系、覆盖 10+ 种 Checkpoint 格式的统一 `humming.schema.*` 层、在 NVIDIA 多代架构上极为出色的 Dense 与 MoE 性能，以及通过 `vllm/utils/humming.py` 实现的与 `vLLM` 的无缝集成。

我们正在开展 **华为昇腾 NPU（Ascend NPU）** 生态建设（当前重点面向原生支持低比特 MXFP4 / MXFP8 / HiFloat8 硬件指令的 **Ascend 950**，并配套 `vLLM-Ascend` 与 `SGLang` 推理框架）。相比 Hard Fork 维护私有分支或在推理框架内堆砌碎片化的量化胶水代码，**我们非常希望把 Humming 统一的量化 GEMM 工作流引入昇腾 NPU**——并通过一套**干净、厂商中立的可插拔后端抽象**，同步惠及 **AMD ROCm**、**Intel XPU** 等各类加速器，同时确保**对 `vllm-project/humming` 核心仓零维护负担、零性能影响**。

---

## 2. 动机与当前源码耦合点

由于 `humming` 以 CUDA 为首要目标构建（而类 CUDA 加速器如 PPU 可通过 `is_ppu` / `ppu_sm80.py` 自然复用 SM80 路径），目前有少量顶层 Python 入口直接隐含了 CUDA 假设：

1. **设备发现（`humming/device.py`）**：拒绝所有 `device.type != "cuda"` 的 `torch.device`，且仅暴露 SM 专属字段（`sm_version`、`sm_major`）。
2. **Schema 上下文与兼容性校验（`humming/schema/base.py`、`humming/schema/humming.py`）**：`convert_humming()` 无条件进入 `with torch.cuda.device(device):`；`is_humming_schema_compatible()` 直接查询 NVIDIA SM 能力表。
3. **权重转换与调优启发式（`humming/transform.py`、`humming/tune/__init__.py`）**：`prepare_layer_config()`、`transform_humming_tensors()` 与 `get_heuristics_config()` 默认依赖 `sm_version` 与 CUDA/PPU MMA 排布。
4. **算子注册与图追踪（`humming/ops/utils.py`、`humming/ops/gemm.py`、`humming/layer.py`）**：`register_op()` 仅注册 `dispatch_key="CUDA"`；`_prepare_kernels_op()` 在 `FakeTensor` 路径也调用了 `with torch.cuda.device(device):`；`layer.py` 直接判断 `param.is_cuda`。

只要在这些入口处建立一层极薄的 Python 插件边界，下游框架（`vLLM` / `SGLang`）即可在异构硬件上完整复用 `humming` 的 `dtypes`、`schema.*` 与 `forward` 契约，无需在框架侧增加任何硬件分支。

---

## 3. 设计目标与非目标

### 设计目标（Goals）
1. **CUDA 内核与 C++/CUDA 运行时零改动**：`humming/include/**`、`humming/csrc/**`、`humming/jit/**`、`humming/kernel/**` 与 `humming/tune/sm*.py` **100% 一行不动**。
2. **CUDA 热路径零开销**：当 `inputs.is_cuda` 且内置 CUDA 后端激活时，直接走现有执行路径，无额外间接开销，现有全部 CUDA 单元测试与性能基准 100% 通过。
3. **`vllm-project/humming` 核心仓零非 CUDA 代码与依赖**：保持 `humming-kernels` 核心包 ~500 KB 轻量化；外部硬件后端（如 `humming-npu`、`humming-rocm`）均在独立仓库维护，遵循 **`vLLM` 的 Platform Plugin 范式** 通过 Python `entry_points` 注册。
4. **完整兼容 `torch.compile(fullgraph=True)` 与 `FakeTensor`**：保留 `forward.py` 中的 Dynamo 常量折叠机制，确保 `FakeTensor` 元信息推导完全硬件无关。
5. **显式能力协商（Capability Negotiation）**：允许各后端按硬件代际声明支持的量化组合矩阵（如 `is_schema_compatible`），便于推理引擎在不支持时优雅回退。

### 非目标（Non-Goals）
- **不做底层微架构抽象**：明确**不试图**跨加速器统一 CUDA 专属原语（`TMA`、`WGMMA`/`UMMA`、`ldmatrix`、共享内存 Swizzle、`cubin` Patch 或 NVRTC/NVCC 编译链）。与 `Triton`、`flash-linear-attention` 及 `DeepJIT`/`DeepGEMM` 的实践一致，各硬件后端在独立包内完全自治其原生内核模板、JIT 编译/缓存与调优策略。
- **不向 `vllm-project/humming` 引入任何 Ascend / NPU / ROCm 内核代码**：所有非 CUDA 实现严格保持仓外解耦（out-of-tree）。

---

## 4. 推荐的轻量化插件架构

### 4.1 总体分层架构

```text
                vLLM / SGLang（通过 humming.* 保持公开 API 零改动）
                                       │
┌──────────────────────────────────────▼──────────────────────────────────────┐
│  humming Core（硬件无关公共层）                                              │
│  • humming.dtypes & humming.schema.*（共享低比特类型与 10+ Checkpoint Schema）│
│  • LayerConfig（共享量化语义；新增可选 backend_extra 透传字典）               │
│  • humming.backend.registry（懒加载 entry_points("humming.backends")）       │
│  • 统一门面入口：device / schema / transform / tune / forward / ops          │
└───────────────────┬─────────────────────────────────────┬───────────────────┘
                    │ device.type == "cuda"（内置）        │ device.type == "<xpu>"（插件）
                    ▼                                     ▼
┌────────────────────────────────────┐ ┌──────────────────────────────────────┐
│ 内置 CudaBackend                    │ │ 外部独立插件（如 humming-npu /        │
│ • 原有 DeviceInfo（SM 查询）        │ │ humming-rocm）                       │
│ • 原有 NVRTC/NVCC JIT 与 cubin      │ │ • 原生 DeviceInfo（架构 / SoC 信息） │
│ • 原有 sm75–sm121 / ppu_sm80 调优   │ │ • 原生量化能力矩阵校验               │
│ • 原有 .cuh 内核（一行不动）         │ │ • 原生权重重排与 JIT 编译引擎        │
└────────────────────────────────────┘ └──────────────────────────────────────┘
```

### 4.2 极简 `HummingBackend` 接口契约（`humming/backend/base.py`）

抽象保持高度克制——仅定义 1 个 `DeviceInfoProtocol` 与 1 个 `HummingBackend` 基类，严格对齐 `vLLM` 公开调用面（`vllm/utils/humming.py`）：

```python
class DeviceInfoProtocol(Protocol):
    @property
    def index(self) -> int: ...
    @property
    def device_type(self) -> str: ...   # 例如 "cuda"、"npu"、"xpu"
    @property
    def name(self) -> str: ...
    @property
    def arch_id(self) -> str: ...       # 例如 "sm90"、"gfx942"、"ascend950"
    @property
    def supports_bfloat16(self) -> bool: ...


class HummingBackend(ABC):
    name: str          # 例如 "cuda"、"rocm"、"npu"
    device_type: str   # 对应 torch.device.type
    priority: int = 0  # 用于同 device_type 消歧（例如 ROCm HIP 与 NVIDIA CUDA）

    @classmethod
    def is_available(cls) -> bool: ...
    @abstractmethod
    def get_current_device_index(self) -> int: ...
    @abstractmethod
    def get_device_info(self, device: int | torch.device | None = None) -> DeviceInfoProtocol: ...
    @abstractmethod
    def device_context(self, device: int | torch.device | None) -> AbstractContextManager[None]: ...
    @abstractmethod
    def is_schema_compatible(
        self,
        weight_schema: HummingWeightSchema,
        input_schema: HummingInputSchema,
        *,
        param_dtype: torch.dtype | None = None,
        device: int | torch.device | None = None,
    ) -> tuple[bool, str]: ...
    @abstractmethod
    def transform_tensors(
        self,
        layer_config: LayerConfig,
        tensors: dict[str, torch.Tensor],
        *,
        device: int | torch.device | None = None,
        allow_inplace: bool = False,
    ) -> dict[str, torch.Tensor]: ...
    @abstractmethod
    def get_heuristics_config(
        self,
        layer_config: LayerConfig,
        *,
        shape_m: int | None = None,
        gemm_type: GemmType | None = None,
        device: int | torch.device | None = None,
        **kwargs: Any,
    ) -> dict[str, Any] | list[dict[str, Any]]: ...
    @abstractmethod
    def process_input(self, inputs: torch.Tensor, **kwargs: Any) -> Any: ...
    @abstractmethod
    def gemm(
        self,
        *,
        layer_config: str,
        inputs: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor: ...
    def create_locks(self, device: int | torch.device | None = None) -> torch.Tensor | None:
        return None
```

### 4.3 懒加载插件发现与 ROCm 消歧（`humming/backend/registry.py`）

外部硬件后端包通过标准 Python Entry Points 注册——与 `vllm.platform_plugins` 及 `triton.backends` 保持一致：

```toml
[project.entry-points."humming.backends"]
npu = "humming_npu.backend:NpuHummingBackend"
```

- **懒加载机制**：`import humming` 阶段不导入任何外部插件；仅在首次非 CUDA 分发（或通过 `HUMMING_BACKEND` 环境变量显式指定）时才解析 entry points，并按 `device_type` 缓存单例。
- **ROCm 消歧**：由于 PyTorch ROCm 同样上报 `device.type == "cuda"`，通过 `is_available()` + `priority` 机制，ROCm 插件可在 HIP 环境（`torch.version.hip is not None`）下干净接管，不与 NVIDIA CUDA 冲突。
- **CUDA 快速路径**：内置 `CudaBackend` 在 `inputs.is_cuda` 场景下直达现有逻辑，热路径零额外开销。

---

## 5. 最小改动清单与测试计划

整个 PR 严格收敛在 **7 处局部 Python 改动点**：

| # | 涉及文件 | 最小改动内容 |
|---|---|---|
| 1 | `humming/backend/{base,registry,cuda}.py` *(新增)* | 定义 `DeviceInfoProtocol` 与 `HummingBackend`，实现懒加载 `entry_points` 注册中心，并将现有 CUDA 逻辑封装为内置 `CudaBackend`。 |
| 2 | `humming/device.py` | 在 `DeviceInfo` / `get_device_index` 中将非 CUDA 设备委托给 `get_backend(device)`；保留全部既有 CUDA 属性（`sm_version`、`is_ppu` 等）不变。 |
| 3 | `humming/schema/base.py`、`humming/schema/humming.py` | 将 `torch.cuda.device(device)` 替换为 `backend.device_context(device)`；将 `is_humming_schema_compatible` 路由至 `backend.is_schema_compatible(...)`。 |
| 4 | `humming/transform.py`、`humming/config/config.py` | 默认 dtype 选择改用 `info.supports_bfloat16`；`LayerConfig` 允许 `sm_version: int | None = None` 并新增可选 `backend_extra: dict[str, Any] | None = None`；非 CUDA 设备的 `transform_humming_tensors` 分发至 `backend.transform_tensors(...)`。 |
| 5 | `humming/tune/__init__.py` | 非 CUDA 设备的 `get_heuristics_config(...)` 分发至 `backend.get_heuristics_config(...)`。 |
| 6 | `humming/ops/{utils,gemm,input,weight}.py`、`humming/layer.py` | 在 `ops/utils.py` 暴露 `get_op_library()` 供插件注册原生 PyTorch `PrivateUse1` 实现；移除 `FakeTensor` 元信息推导中的 `torch.cuda.device`；非 CUDA 的 `humming_gemm` / `process_input` / `layer.py` 经由 `get_backend(...)` 分发。 |
| 7 | `tests/test_backend_plugin.py` *(新增)* | 新增纯 PyTorch `MockBackend` 单元测试套件（无需 GPU/NPU，在 CPU/meta 即可全绿），覆盖 `entry_points` 发现、优先级消歧、端到端分发、`FakeTensor` 与 `torch.compile(fullgraph=True)`。 |

*（可选打包跟进）*：评估将 `pyproject.toml` 中的 `cuda-bindings` 设为条件/可选依赖，以便非 CUDA 环境（如昇腾 NPU / ARM64）干净安装 `humming-kernels` 而不拉取 NVIDIA 专属包。

---

## 6. 向维护者请教的 3 个开放问题

在正式提交 Draft PR 前，非常希望能听取维护者团队对以下 3 点的建议：

1. **插件接口与命名**：`humming.backends` 这个 entry-point 组名以及“单一基类 `HummingBackend`”的极简契约，是否契合团队对 `humming` 的长期架构规划？
2. **`LayerConfig` 扩展方式**：鉴于 `humming_forward` 以 JSON 字符串传递 `layer_config` 以配合 Dynamo 常量折叠，是否赞成新增可选字段 `backend_extra: dict[str, Any] | None = None`，将硬件私有元数据隔离在核心字段之外？
3. **`cuda-bindings` 依赖处理**：将 `pyproject.toml` 中的 `cuda-bindings` 改为可选依赖，是建议合并在本次 PR 中一并处理，还是拆成后续独立 PR 更合适？

一旦方向对齐，我们非常乐意立即提交一份干净克制的 Draft PR（附纯 PyTorch Mock Backend 单测套件），并在 Review 过程中紧密配合维护者迭代。再次感谢团队打造了如此优秀的项目！
