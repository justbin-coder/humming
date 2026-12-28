# [RFC] 多加速器后端抽象与主干原生（In-Tree）昇腾 NPU 支持方案

## 1. 背景与致谢

首先，非常感谢蚂蚁集团与 vLLM 社区团队打造并开源了 **`humming`**！它在量化推理领域达到了极佳的工程平衡：约 500 KB 的超轻量化 JIT Wheel、清晰灵活的 8-bit 以下 `dtypes` 类型体系、覆盖 10+ 种 Checkpoint 格式的统一 `humming.schema.*` 层、在 NVIDIA 多代架构上极为出色的 Dense 与 MoE 性能，以及通过 `vllm/utils/humming.py` 实现的与 `vLLM` 的无缝集成。

我们正在开展 **华为昇腾 NPU（Ascend NPU）** 生态建设——重点面向原生支持低比特 MXFP4 / MXFP8 / HiFloat8 硬件指令的 **Ascend 950**，服务 **`vLLM-Ascend`** 与 **`SGLang`** 推理框架。相比通过独立 Fork 造成生态分裂，**我们非常希望向 `vllm-project/humming` 贡献一套干净、零开销的多后端抽象层，并推动在主干实现一等公民级别（In-Tree）的 Ascend 950 原生支持**（基于昇腾开源纯 Python 的 `cann/catlass` DSL），同时让这套架构对 **AMD ROCm**、**Intel XPU** 及其他加速器同样友好。

---

## 2. 动机与当前源码耦合点

由于 `humming` 以 CUDA 为首要目标构建（而类 CUDA 加速器如 PPU 可通过 `is_ppu` / `ppu_sm80.py` 自然复用 SM80 路径），目前有少量顶层 Python 入口直接隐含了 CUDA 假设：

1. **设备发现（`humming/device.py`）**：拒绝所有 `device.type != "cuda"` 的 `torch.device`，且仅暴露 SM 专属字段（`sm_version`、`sm_major`）。
2. **Schema 上下文与兼容性校验（`humming/schema/base.py`、`humming/schema/humming.py`）**：`convert_humming()` 无条件进入 `with torch.cuda.device(device):`；`is_humming_schema_compatible()` 直接查询 NVIDIA SM 能力表。
3. **权重转换与调优启发式（`humming/transform.py`、`humming/tune/__init__.py`）**：`prepare_layer_config()`、`transform_humming_tensors()` 与 `get_heuristics_config()` 默认依赖 `sm_version` 与 CUDA/PPU MMA 排布。
4. **算子注册与图追踪（`humming/ops/utils.py`、`humming/ops/gemm.py`、`humming/layer.py`）**：`register_op()` 仅注册 `dispatch_key="CUDA"`；`_prepare_kernels_op()` 在 `FakeTensor` 路径也调用了 `with torch.cuda.device(device):`；`layer.py` 直接判断 `param.is_cuda`。

将这些入口解耦到极薄的 Python `HummingBackend` 接口之后，下游框架（`vLLM` / `SGLang`）即可在异构硬件上完整复用 `humming` 的 `dtypes`、`schema.*` 与 `forward` 契约，无需在框架侧增加任何硬件分支。

---

## 3. 为什么主干原生（In-Tree）支持 Ascend 950 依然能保持极致轻量化

我们非常重视为 CUDA 用户守住 `humming` 快速、干净、轻量的核心优势。我们提出的**主干原生（In-Tree）** Ascend 950 后端（`humming/backends/ascend/`）经过专门设计，确保对现有代码库**零包体膨胀、零维护负担**：

1. **CUDA 内核与 C++/CUDA 运行时零改动**：`humming/include/**`、`humming/csrc/**`、`humming/jit/**`、`humming/kernel/**` 与 `humming/tune/sm*.py` **100% 一行不动**。
2. **CUDA 热路径零开销**：当 `inputs.is_cuda` 且 `CudaBackend` 激活时，直接走现有执行路径，无任何额外开销，现有全部 CUDA 单元测试与性能基准 100% 通过。
3. **纯 Python 实现、无 Wheel 膨胀、依赖全可选**：由于昇腾 950 算子基于开源纯 Python 的 **`cann/catlass` Python DSL（`ascend-catlass-dsl`）** 编写，主干 `humming/backends/ascend/` 仅包含几十 KB 轻量化 Python 模块（不向默认 Wheel 引入任何 C++ 编译或二进制产物），NPU 运行时依赖严格作为可选 extra 声明（`pip install "humming-kernels[ascend]"`）。
4. **专属维护者与 CI 承诺**：参考 `SGLang` 社区的昇腾主干集成模式，我们团队将投入专属维护人力，并与社区协作提供 **Ascend 950 CI 持续验证**，确保非 CUDA 改动绝不拖慢或破坏 CUDA 主线开发。
5. **完整兼容 `torch.compile(fullgraph=True)` 与 `FakeTensor`**：保留 `forward.py` 中的 Dynamo 常量折叠机制，确保 `FakeTensor` 元信息推导完全硬件无关。

### 非目标（Non-Goals）
- **不做底层微架构抽象**：明确**不试图**跨加速器统一 CUDA 专属原语（`TMA`、`WGMMA`/`UMMA`、`ldmatrix`、共享内存 Swizzle、`cubin` Patch 或 NVRTC/NVCC 编译链）。`humming/backends/<target>/` 下的各硬件后端完全自治其原生内核模板、JIT 编译/缓存与调优策略。

---

## 4. 推荐架构（主干原生优先，同时兼容外部插件）

### 4.1 总体分层架构

```text
                vLLM / SGLang（通过 humming.* 保持公开 API 零改动）
                                       │
┌──────────────────────────────────────▼──────────────────────────────────────┐
│  humming Core（硬件无关公共层）                                              │
│  • humming.dtypes & humming.schema.*（共享低比特类型与 10+ Checkpoint Schema）│
│  • LayerConfig（共享量化语义；新增可选 backend_extra 透传字典）               │
│  • humming.backends.registry（主干内置后端 + 可选 entry_points 扩展）         │
│  • 统一门面入口：device / schema / transform / tune / forward / ops          │
└───────────────────┬─────────────────────────────────────┬───────────────────┘
                    │ device.type == "cuda"               │ device.type == "npu"
                    ▼                                     ▼
┌────────────────────────────────────┐ ┌──────────────────────────────────────┐
│ humming/backends/cuda/             │ │ humming/backends/ascend/（主干原生）  │
│ • 原有 DeviceInfo（SM 查询）        │ │ • Ascend 950 DeviceInfo（SoC/架构）  │
│ • 原有 NVRTC/NVCC JIT 与 cubin      │ │ • 950 量化能力矩阵校验               │
│ • 原有 sm75–sm121 / ppu_sm80 调优   │ │   (MXFP4/MXFP8/HiFloat8/W4A8/W4A16)  │
│ • 原有 .cuh 内核（一行不动）         │ │ • 纯 Python CATLASS DSL JIT 与缓存   │
└────────────────────────────────────┘ └──────────────────────────────────────┘
```

*（注：在 `registry.py` 中顺带支持 `entry_points(group="humming.backends")` 仅需约 15 行代码，因此若部分加速器更偏好外部插件形态，同样可无缝兼容。）*

### 4.2 极简 `HummingBackend` 接口契约（`humming/backends/base.py`）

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
    name: str          # 例如 "cuda"、"ascend"、"rocm"
    device_type: str   # 对应 torch.device.type（"cuda"、"npu" 等）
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

---

## 5. 分阶段 PR 计划与最小改动清单

为确保每个 PR 小巧干净、易于 Review，我们建议分两个清晰阶段落地：

### Phase 1 PR — 仅合入硬件后端抽象层（7 处局部 Python 改动点）

| # | 涉及文件 | 最小改动内容 |
|---|---|---|
| 1 | `humming/backends/{base,registry,cuda}.py` *(新增)* | 定义 `DeviceInfoProtocol` 与 `HummingBackend`，实现懒加载后端注册中心（支持主干内置 + 可选 `entry_points`），并将现有 CUDA 逻辑封装为 `CudaBackend`。 |
| 2 | `humming/device.py` | 在 `DeviceInfo` / `get_device_index` 中将非 CUDA 设备委托给 `get_backend(device)`；保留全部既有 CUDA 属性（`sm_version`、`is_ppu` 等）不变。 |
| 3 | `humming/schema/base.py`、`humming/schema/humming.py` | 将 `torch.cuda.device(device)` 替换为 `backend.device_context(device)`；将 `is_humming_schema_compatible` 路由至 `backend.is_schema_compatible(...)`。 |
| 4 | `humming/transform.py`、`humming/config/config.py` | 默认 dtype 选择改用 `info.supports_bfloat16`；`LayerConfig` 允许 `sm_version: int | None = None` 并新增可选 `backend_extra: dict[str, Any] | None = None`；非 CUDA 设备的 `transform_humming_tensors` 分发至 `backend.transform_tensors(...)`。 |
| 5 | `humming/tune/__init__.py` | 非 CUDA 设备的 `get_heuristics_config(...)` 分发至 `backend.get_heuristics_config(...)`。 |
| 6 | `humming/ops/{utils,gemm,input,weight}.py`、`humming/layer.py` | 在 `ops/utils.py` 暴露 `get_op_library()` 供后端注册原生 PyTorch `PrivateUse1` 实现；移除 `FakeTensor` 元信息推导中的 `torch.cuda.device`；非 CUDA 的 `humming_gemm` / `process_input` / `layer.py` 经由 `get_backend(...)` 分发。 |
| 7 | `tests/test_backend_abstraction.py` *(新增)* | 新增纯 PyTorch `MockBackend` 单元测试套件（无需 GPU/NPU，在 CPU/meta 即可全绿），覆盖注册分发、ROCm/CUDA 优先级消歧、端到端前向、`FakeTensor` 与 `torch.compile(fullgraph=True)`。 |

### Phase 2 PR — 主干原生 Ascend 950 后端（`humming/backends/ascend/`）
- 新增纯 Python `humming/backends/ascend/`，首期落地 Ascend 950 Dense GEMM（`MXFP4 × MXFP8`、`MXFP8 × MXFP8`、`W4A8`、`W4A16`、`HiFloat8`），随后扩展至 MoE Grouped/Indexed GEMM，底层基于可选依赖 `ascend-catlass-dsl` 并配套 Ascend 950 CI 测试。

*（可选打包跟进）*：将 `pyproject.toml` 中的 `cuda-bindings` 设为条件/可选依赖，以便非 CUDA 环境（如昇腾 NPU / ARM64）干净安装 `humming-kernels` 而不拉取 NVIDIA 专属包。

---

## 6. 向维护者请教的 3 个开放问题

在正式提交 Phase 1 Draft PR 前，非常希望能听取维护者团队对以下 3 点的建议：

1. **In-Tree 与 Out-of-Tree 倾向**：维护者团队是否欢迎一个轻量化、纯 Python 的**主干原生（In-Tree）** `humming/backends/ascend/` 后端（依赖全可选、零 Wheel 膨胀，并由昇腾团队投入专属维护者与 CI 保障），还是更倾向于通过 `entry_points` 走**外部插件（Out-of-Tree）**模式（类似 `vllm-ascend`）？我们的 Phase 1 `HummingBackend` 抽象对两种方式均可无缝支持。
2. **接口与 `LayerConfig` 扩展方式**：单一基类 `HummingBackend` 契约，以及在 `LayerConfig` 上新增可选、可 JSON 序列化的 `backend_extra: dict[str, Any] | None = None` 字段，是否符合团队对 `humming` 的架构设计预期？
3. **`cuda-bindings` 依赖处理**：将 `pyproject.toml` 中的 `cuda-bindings` 改为可选依赖，是建议合并在 Phase 1 PR 中一并处理，还是拆成后续独立 PR 更合适？

一旦方向对齐，我们非常乐意立即提交一份干净克制的 Phase 1 Draft PR（附纯 PyTorch Mock Backend 单测套件），并在 Review 过程中紧密配合维护者迭代。再次感谢团队打造了如此优秀的项目！
