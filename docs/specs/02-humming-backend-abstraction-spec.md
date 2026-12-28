# 02 — Humming 轻量化硬件 Backend 抽象技术 Spec（源码级审视版）

> **基线代码版本**：`vllm-project/humming` @ `2692e0e`（`v0.1.22` 之后主干）  
> **设计目标**：对 CUDA 影响最小（Zero-Overhead / Zero-Regression）、业界最佳实践对齐（**主干原生 In-Tree 优先 + `vLLM entry_points` 插件兼容** + `Triton Backend/Driver` + `PyTorch torch.library`）、可直接支撑向 `vllm-project/humming` 提交 RFC 与分阶段 PR。

---

## 1. 设计红线与审视原则

任何提交给 `vllm-project/humming` 维护者的抽象 PR，必须严格满足以下 **4 条硬约束**：

1. **零 CUDA 内核与热路径侵入**：
   - `humming/include/**/*.cuh`、`humming/csrc/**`、`humming/jit/**`、`humming/kernel/**`、`humming/tune/sm*.py` **一行不改**。
   - CUDA 热路径直接命中缓存后的默认 `CudaBackend`（或在 `ops/gemm.py` 保留 `inputs.is_cuda` 快速分支），不引入任何额外开销。
2. **默认核心包零非 CUDA 强依赖、零 Wheel 膨胀**：
   - **三阶上游落地策略**：
     - **Priority 1（首选 · 主干原生 In-Tree）**：Phase 1 先合入纯硬件无关的 `humming/backends/` 抽象层；Phase 2 在主干合入纯 Python 的 `humming/backends/ascend/`（基于 `ascend-catlass-dsl`，仅几十 KB 源码、零 C++ 编译/二进制产物，NPU 依赖严格声明为可选 extra `pip install "humming-kernels[ascend]"`，由昇腾团队提供 950 CI 与维护者）；
     - **Priority 2（回退 · Out-of-Tree 插件）**：若维护者偏好仓外模式，则通过 `registry.py` 预留的 `importlib.metadata.entry_points(group="humming.backends")` 懒加载外部 `humming-npu` 包（与 `vllm.platform_plugins` 同构）；
     - **Priority 3（兜底 · 独立包）**：仅当社区明确拒绝抽象层 PR 时，才脱离上游自行维护。
   - 无论走 In-Tree 还是 Out-of-Tree，`humming-kernels` 默认 Wheel 均保持 ~500KB 轻量化、零非 CUDA 必选依赖。
3. **100% 保持 `vLLM` Public Contract 与向后兼容**：
   - `vllm/utils/humming.py` 暴露的全部 6 类符号（`dtypes`、`schema.*`、`LayerConfig`、`prepare_and_transform_humming_tensors`、`get_heuristics_config`、`humming_forward`/`may_process_input`/`process_input`）签名与语义保持 100% 兼容。
4. **完整兼容 `torch.compile(fullgraph=True)` 与 `FakeTensor`**：
   - 不破坏 `forward.py` 的 `@torch.compiler.assume_constant_result` 常量折叠机制；
   - 修正 `ops/gemm.py` 与 `ops/utils.py` 中 `FakeTensor` 分支对 `torch.cuda.device` 的硬编码，支持非 CUDA `FakeTensor` 元信息推导与 `PrivateUse1` `torch.library` 注册。

---

## 2. 本地源码级 CUDA 耦合审计（精确到文件与行号）

对本地 `humming/`（commit `2692e0e`）进行全量扫描，上层 Python 公共路径中实际泄漏 CUDA 假设的节点**高度收敛，仅有 7 个文件**：

| # | 文件路径 | 精确耦合点（行号） | 当前行为 | 解耦方式（最小改动） |
|---|---|---|---|---|
| 1 | `humming/backends/`（**新增**） | — | 无后端抽象 | 新增 `base.py`、`registry.py`、`cuda.py`（封装现有 CUDA 实现，约 200 行；同时支持主干内置后端与可选 `entry_points` 插件） |
| 2 | `humming/device.py` | L9–L28 (`get_device_index`, `DeviceInfo.__new__`) | 硬判 `index.type != "cuda"` 并调用 `torch.cuda.current_device()` | 当 `device` 为非 CUDA 设备时委托给 `get_backend(device).get_device_info(device)`；CUDA 默认路径保持完全不变 |
| 3 | `humming/schema/base.py` | L134, L326 (`convert_humming`) | `with torch.cuda.device(device):` | 替换为 `with get_backend(device).device_context(device):` |
| 4 | `humming/schema/humming.py` | L471–L585 (`is_humming_schema_compatible`) | 直接读 `current_device.sm_version` 与 SM 兼容矩阵 | 按当前激活/指定设备路由：`backend.is_schema_compatible(...)`；CUDA 后端直接调用原有函数 |
| 5 | `humming/transform.py` | L53–L115 (`prepare_layer_config`), L170 (`prepare_and_transform_humming_tensors`), L700 (`transform_humming_tensors`) | 读 `info.sm_version` / `info.sm_major >= 8`、调用 CUDA/PPU 专属权重重排 | `prepare_layer_config` 用 `info.supports_bfloat16` 替代 `sm_major >= 8`，非 CUDA 跳过 `sm_version` 强绑定；`transform_humming_tensors` 对非 CUDA 分发给 `backend.transform_tensors(...)` |
| 6 | `humming/tune/__init__.py` | L46 (`get_heuristics_class`), L107 (`_get_heuristics_config` / `get_heuristics_config`) | 按 `info.sm_version` 查 CUDA/PPU 表 | 在 `get_heuristics_config` 入口若为非 CUDA 设备，直接分发给 `backend.get_heuristics_config(...)` |
| 7 | `humming/ops/{utils,gemm,input,weight}.py` & `humming/forward.py` & `humming/layer.py` | `ops/utils.py:124–148`, `ops/gemm.py:30–40`, `ops/input.py`, `forward.py:64`, `layer.py:104,166,342,392,589` | `register_op` 只绑 `dispatch_key="CUDA"`；`_prepare_kernels_op` 硬写 `with torch.cuda.device`；`layer.py` 硬判 `param.is_cuda` | ① `ops/utils.py` 暴露 `get_op_library()` 供插件注册 `PrivateUse1`，`device_guarded_impl` 与 `FakeTensor` 不硬调 `torch.cuda.device`；② `ops/gemm.py` & `input.py` & `weight.py` 对非 CUDA tensor 路由到 `get_backend(inputs.device)`；③ `layer.py` 用 `backend.is_backend_tensor(p)` 替代 `p.is_cuda` |

> **打包细节顺带审视（`humming/pyproject.toml`）**：  
> 当前 L26 将 `"cuda-bindings"` 列为必选依赖。在非 CUDA/ARM64 环境安装 `humming-kernels` 时可能受阻。建议在 PR（或独立跟进 PR）中将 `cuda-bindings` 评估为条件依赖或放到 CUDA extra 中，并在 `humming/jit/runtime.py` 保持延迟导入（当前仅 CUDA 路径导入它）。

---

## 3. 极简抽象接口设计（1 个设备协议 + 1 个后端基类）

遵循 **“只抽象量化数学语义与外围契约，微架构参数各归各家”** 原则：

```python
# humming/backends/base.py
from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import AbstractContextManager
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import torch

if TYPE_CHECKING:
    from humming.config import GemmType, LayerConfig
    from humming.schema import HummingInputSchema, HummingWeightSchema


@runtime_checkable
class DeviceInfoProtocol(Protocol):
    @property
    def index(self) -> int: ...

    @property
    def device_type(self) -> str: ...  # e.g. "cuda", "npu", "xpu"

    @property
    def name(self) -> str: ...

    @property
    def arch_id(self) -> str: ...  # e.g. "sm90", "gfx942", "ascend950"

    @property
    def supports_bfloat16(self) -> bool: ...


class HummingBackend(ABC):
    """Minimal contract for in-tree and plugin hardware backends (inspired by SGLang, vLLM Platform & Triton Backend)."""

    name: str          # unique backend identifier, e.g. "cuda", "ascend", "rocm"
    device_type: str   # torch.device.type matched by this backend, e.g. "cuda", "npu"
    priority: int = 0  # higher priority wins when multiple backends share device_type (e.g. ROCm vs CUDA)

    @classmethod
    def is_available(cls) -> bool:
        """Return True if this backend can run in the current runtime environment."""
        return False

    @abstractmethod
    def get_current_device_index(self) -> int: ...

    @abstractmethod
    def get_device_info(self, device: int | torch.device | None = None) -> DeviceInfoProtocol: ...

    @abstractmethod
    def device_context(self, device: int | torch.device | None) -> AbstractContextManager[None]: ...

    def is_backend_tensor(self, tensor: torch.Tensor) -> bool:
        return tensor.device.type == self.device_type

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
        self,
        inputs: torch.Tensor,
        **kwargs: Any,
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

## 4. 后端发现（In-Tree 优先 + 插件兼容）、优先级消歧与零开销快速路径（`humming/backends/registry.py`）

1. **双模式后端注册（In-Tree 内置 + 可选 `entry_points`）**：
   - **主干原生（In-Tree，Priority 1）**：`registry.py` 维护内置后端映射（如 `"cuda"` → `humming.backends.cuda:CudaBackend`，Phase 2 新增 `"ascend"` → `humming.backends.ascend:AscendBackend`），通过惰性导入（lazy import）仅在对应硬件就绪时加载，不影响默认启动速度与 CUDA 路径；
   - **外部插件（Out-of-Tree 兼容，Priority 2）**：约 15 行代码即可顺带支持标准 Python Entry Points，外部包在 `pyproject.toml` 声明即可挂载：
   ```toml
   [project.entry-points."humming.backends"]
   npu = "humming_npu.backend:NpuHummingBackend"
   ```
2. **懒加载与缓存机制**：
   - `import humming` 阶段**不导入任何非 CUDA 后端或外部插件**，避免破坏 vLLM 的延迟导入要求；
   - 仅当首次解析非 CUDA 设备、或显式设置环境变量 `HUMMING_BACKEND=<name>` 时，才按需加载对应后端（内置 + `entry_points(group="humming.backends")`）并按 `(device_type, priority)` 缓存单例；
   - **ROCm / CUDA 消歧**：PyTorch ROCm 的 `device.type` 同样为 `"cuda"`（`torch.version.hip is not None`）。通过 `is_available()` + `priority`（`RocmBackend.priority = 10` > `CudaBackend.priority = 0`），ROCm 后端在 HIP 环境下可干净接管，无需修改核心分发逻辑。
3. **CUDA 零开销快速路径**：
   - 在 `humming_gemm`、`process_input` 等高频调用入口，当 `inputs.is_cuda` 且当前激活后端是内置 `CudaBackend` 时，**直接走原有编译/发射路径，不经过任何虚函数或字典查表**。
4. **`LayerConfig` 扩展字段与哈希/编译安全性（经实测验证）**：
   - `LayerConfig` 声明了 `@dataclasses.dataclass(kw_only=True, unsafe_hash=True)` 且作为 `@lru_cache` / `set` 的 Key，因此不能直接存可变 `dict`；
   - 新增两个可选且可哈希的字段：`backend: str | None = None` 与 `backend_extra: str | None = None`（初始化时若传入 `dict` 自动归一化为 `json.dumps(..., sort_keys=True)`，并提供 `get_backend_extra()` 读取）；
   - `to_cpp_str()` / `to_macro_cpp_str()` / `to_extern_cpp_str()` 天然跳过 `None`/`str` 字段，CUDA C++ 生成代码字节级 100% 不变；当 `sm_version is None`（非 CUDA 后端）时，所有 CUDA SM 专属属性安全返回 `False` 而不触碰 `current_device`。
5. **非 CUDA 环境零导入阻塞（经实测验证）**：
   - `humming/ops/{bench,gemm,input,weight}.py` 将 `triton` 与 `humming.kernel.*`（依赖 `cuda.bindings.driver`）改为函数内按需懒加载；
   - `humming/ops/utils.py` 懒加载 `torch.utils.cpp_extension`，并在 `not torch.cuda.is_available()` 时跳过 `build_humming_launcher_in_bg()`；
   - `humming/schema/humming.py` 的 `convert_symmetric_integer_weight()` 在非 CUDA 张量上跳过 CUDA 专属的 `floatNe0m` 重写。

---

## 5. 向 `vllm-project/humming` 提交 PR 的分阶段拆分与测试策略

为提高上游合入成功率，采用 **“RFC 先行 + 两阶段 PR”** 策略：
- **Phase 1 PR（纯抽象层）**：仅提交 `humming/backends/{base,registry,cuda}.py` 及上述 7 处最小解耦改造 + 纯 PyTorch 单测，不夹带任何 Ascend 业务代码，确保 Review 极度轻量、先拿到架构共识；
- **Phase 2 PR（Ascend 950 落地）**：
  - 若 RFC 确认走 **In-Tree**：提交纯 Python `humming/backends/ascend/`（先 Dense 后 MoE）+ `[ascend]` optional extra + 950 CI 配置；
  - 若 RFC 确认走 **Out-of-Tree**：基于 Phase 1 已合入的 `entry_points` 钩子，将 `humming-npu/` 独立发布至社区仓库。

### Phase 1 PR 验收测试矩阵（无需 GPU/NPU 即可在 CI 全绿）
在 `humming/tests/test_backend_abstraction.py` 新增纯 PyTorch 测试（使用 `MockBackend` 模拟非 CUDA 后端，可跑在 CPU / `meta` 设备）：
1. **后端注册与发现测试**：验证内置后端懒加载、缓存、`HUMMING_BACKEND` 覆盖、`monkeypatch` 注入 `entry_points("humming.backends")` 及 `priority` 消歧（含 ROCm/CUDA 场景）；
2. **端到端分发测试**：使用 `MockBackend` 走通 `DeviceInfo` → `is_humming_schema_compatible` → `prepare_and_transform_humming_tensors` → `get_heuristics_config` → `humming_forward`；
3. **图捕获测试**：验证 `FakeTensor` 与 `torch.compile(fullgraph=True)` 下不触发 `torch.cuda.device` 报错；
4. **CUDA 零回归验证**：运行现有全部 `tests/test_*` 单元测试 + `ruff check` / `ruff format`，确认 100% 通过。
