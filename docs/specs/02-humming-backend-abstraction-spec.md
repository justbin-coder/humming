# 02 — Humming 轻量化硬件 Backend 抽象技术 Spec（源码级审视版）

> **基线代码版本**：`vllm-project/humming` @ `2692e0e`（`v0.1.22` 之后主干）  
> **设计目标**：对 CUDA 影响最小（Zero-Overhead / Zero-Regression）、业界最佳实践对齐（`vLLM Platform Plugin` + `Triton Backend/Driver` + `PyTorch torch.library`）、可直接支撑向 `vllm-project/humming` 提交 RFC 与 PR。

---

## 1. 设计红线与审视原则

任何提交给 `vllm-project/humming` 维护者的抽象 PR，必须严格满足以下 **4 条硬约束**：

1. **零 CUDA 内核与热路径侵入**：
   - `humming/include/**/*.cuh`、`humming/csrc/**`、`humming/jit/**`、`humming/kernel/**`、`humming/tune/sm*.py` **一行不改**。
   - CUDA 热路径直接命中缓存后的默认 `CudaBackend`（或在 `ops/gemm.py` 保留 `inputs.is_cuda` 快速分支），不引入任何额外开销。
2. **核心包零非 CUDA 依赖**：
   - 核心仓不包含任何 `torch_npu` / CANN / ROCm 专属代码与依赖，保持 ~500KB 轻量化 wheel。
   - 外部硬件后端以独立 Python 包形式通过 `importlib.metadata.entry_points(group="humming.backends")` 懒加载发现（与 `vllm.platform_plugins` 完全同构）。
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
| 1 | `humming/backend/`（**新增**） | — | 无后端抽象 | 新增 `base.py`、`registry.py`、`cuda.py`（封装现有 CUDA 实现，约 200 行） |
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
# humming/backend/base.py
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
    """Minimal plugin contract for hardware backends (inspired by vLLM Platform & Triton Backend)."""

    name: str          # unique backend identifier, e.g. "cuda", "rocm", "npu"
    device_type: str   # torch.device.type matched by this backend, e.g. "cuda", "npu"
    priority: int = 0  # higher priority wins when multiple plugins share device_type (e.g. ROCm vs CUDA)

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

## 4. 插件发现、优先级消歧与零开销快速路径（`humming/backend/registry.py`）

1. **插件注册标准**：外部包在 `pyproject.toml` 声明：
   ```toml
   [project.entry-points."humming.backends"]
   npu = "humming_npu.backend:NpuHummingBackend"
   ```
2. **懒加载与缓存机制**：
   - `import humming` 阶段**不扫描/不导入任何外部插件**，避免破坏 vLLM 的延迟导入要求；
   - 仅当首次解析设备、或显式设置环境变量 `HUMMING_BACKEND=<name>` 时，才扫描 `entry_points(group="humming.backends")` 并按 `(device_type, priority)` 缓存单例；
   - **ROCm / CUDA 消歧**：PyTorch ROCm 的 `device.type` 同样为 `"cuda"`（`torch.version.hip is not None`）。通过 `is_available()` + `priority`（`RocmBackend.priority = 10` > `CudaBackend.priority = 0`），ROCm 插件在 HIP 环境下可干净接管，无需修改核心分发逻辑。
3. **CUDA 零开销快速路径**：
   - 在 `humming_gemm`、`process_input` 等高频调用入口，当 `inputs.is_cuda` 且当前激活后端是内置 `CudaBackend` 时，**直接走原有编译/发射路径，不经过任何虚函数或字典查表**。
4. **`LayerConfig` 扩展字段**：
   - 为避免各硬件往 `LayerConfig` 塞私有字段导致 schema 膨胀，`LayerConfig` 保持 `sm_version: int | None = None`（非 CUDA 可为 `None`），并新增一个可选硬件无关透传字段 `backend_extra: dict[str, Any] | None = None`（兼容 JSON 序列化与 Dynamo 常量折叠）。

---

## 5. 向 `vllm-project/humming` 提交 PR 的拆分与测试策略

为提高上游合入成功率，**强烈建议采取“RFC 先行 + 小而美单 PR”策略**：

### PR 验收测试矩阵（无需 GPU/NPU 即可在 CI 全绿）
在 `humming/tests/test_backend_plugin.py` 新增纯 PyTorch 测试（使用 `MockBackend` 模拟外部插件，可跑在 CPU / `meta` 设备）：
1. **插件发现测试**：通过 `monkeypatch` 注入模拟 `entry_points("humming.backends")`，验证懒加载、缓存、`HUMMING_BACKEND` 覆盖及 `priority` 消歧（含 ROCm/CUDA 场景）；
2. **端到端分发测试**：使用 `MockBackend` 走通 `DeviceInfo` → `is_humming_schema_compatible` → `prepare_and_transform_humming_tensors` → `get_heuristics_config` → `humming_forward`；
3. **图捕获测试**：验证 `FakeTensor` 与 `torch.compile(fullgraph=True)` 下不触发 `torch.cuda.device` 报错；
4. **CUDA 零回归验证**：运行现有全部 `tests/test_*` 单元测试 + `ruff check` / `ruff format`，确认 100% 通过。
