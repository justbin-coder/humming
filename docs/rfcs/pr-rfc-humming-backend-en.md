# [RFC] Lightweight Pluggable Hardware Backend Abstraction for Multi-Accelerator Support

## 1. Background & Appreciation

First, huge thanks to the Ant Group and vLLM teams for building and open-sourcing **`humming`**! Its design hits a rare sweet spot in quantized inference: an ultra-lightweight (~500 KB) JIT-compiled wheel, a clean and expressive sub-8-bit `dtypes` system, 10+ unified checkpoint schemas (`humming.schema.*`), standout Dense & MoE performance across NVIDIA architectures, and seamless integration into `vLLM` via `vllm/utils/humming.py`.

We are working on the **Huawei Ascend NPU** ecosystem (targeting **Ascend 950**, which provides native low-bit MXFP4/MXFP8/HiFloat8 hardware support, together with `vLLM-Ascend` and `SGLang`). Rather than hard-forking `humming` or building fragmented quantization glue inside serving frameworks, **we would love to bring Humming's unified quantized GEMM workflow to Ascend NPU**—and do so via a **clean, vendor-neutral plugin abstraction** that equally empowers **AMD ROCm**, **Intel XPU**, and other accelerators, with **zero maintenance burden and zero performance impact on `vllm-project/humming`**.

---

## 2. Motivation & Current Coupling Points

Because `humming` was built CUDA-first (and CUDA-compatible accelerators like PPU can naturally share the SM80 path via `is_ppu` / `ppu_sm80.py`), a small set of top-level Python entry points currently assume CUDA directly:

1. **Device discovery (`humming/device.py`)**: Rejects any `torch.device` where `device.type != "cuda"` and exposes SM-only fields (`sm_version`, `sm_major`).
2. **Schema context & compatibility (`humming/schema/base.py`, `humming/schema/humming.py`)**: `convert_humming()` unconditionally enters `with torch.cuda.device(device):`, and `is_humming_schema_compatible()` checks NVIDIA SM capability tables directly.
3. **Weight transform & heuristics (`humming/transform.py`, `humming/tune/__init__.py`)**: `prepare_layer_config()`, `transform_humming_tensors()`, and `get_heuristics_config()` assume `sm_version` and CUDA/PPU MMA layouts.
4. **Op registration & tracing (`humming/ops/utils.py`, `humming/ops/gemm.py`, `humming/layer.py`)**: `register_op()` registers only `dispatch_key="CUDA"`, `_prepare_kernels_op()` calls `with torch.cuda.device(device):` even on `FakeTensor`, and `layer.py` checks `param.is_cuda`.

With a thin Python-level plugin boundary around these entry points, downstream frameworks (`vLLM` / `SGLang`) can reuse Humming's entire `dtypes`, `schema.*`, and `forward` contract across heterogeneous hardware with zero framework-side branching.

---

## 3. Design Goals & Non-Goals

### Goals
1. **Zero changes to CUDA kernels & C++/CUDA runtime**: `humming/include/**`, `humming/csrc/**`, `humming/jit/**`, `humming/kernel/**`, and `humming/tune/sm*.py` remain **100% untouched**.
2. **Zero overhead on CUDA hot paths**: When `inputs.is_cuda` and the built-in CUDA backend is active, execution follows the exact existing path with no extra indirection and 100% pass rate on all existing CUDA tests and benchmarks.
3. **Zero non-CUDA code or dependencies in `vllm-project/humming`**: Keep the core `humming-kernels` wheel ultra-lightweight (~500 KB). External hardware backends (e.g., `humming-npu`, `humming-rocm`) live in independent repositories and register via Python `entry_points`, following **`vLLM`'s Platform Plugin pattern**.
4. **Full `torch.compile(fullgraph=True)` and `FakeTensor` compatibility**: Preserve Dynamo constant-folding in `forward.py` and keep `FakeTensor` meta inference completely hardware-agnostic.
5. **Explicit capability negotiation**: Allow each backend to declare supported quantization matrices per hardware generation (e.g., `is_schema_compatible`), enabling clean fallback in serving engines.

### Non-Goals
- **No low-level micro-architecture abstraction**: We explicitly do **not** attempt to unify CUDA-specific primitives (`TMA`, `WGMMA`/`UMMA`, `ldmatrix`, shared memory swizzling, `cubin` patching, or NVRTC/NVCC compilation) across accelerators. Consistent with `Triton`, `flash-linear-attention`, and `DeepJIT`/`DeepGEMM`, each backend fully owns its native kernel templates, JIT compiler/cache, and tuning heuristics in its own package.
- **No Ascend/NPU/ROCm kernel code in `vllm-project/humming`**: All non-CUDA implementations remain strictly out-of-tree.

---

## 4. Proposed Minimal Plugin Architecture

### 4.1 High-Level Layering

```text
                vLLM / SGLang (unchanged public API via humming.*)
                                       │
┌──────────────────────────────────────▼──────────────────────────────────────┐
│  humming Core (Hardware-Agnostic Layer)                                     │
│  • humming.dtypes & humming.schema.* (shared types & 10+ checkpoint schemas)│
│  • LayerConfig (quant semantics shared; optional backend_extra dict)        │
│  • humming.backend.registry (lazy entry_points("humming.backends") lookup)  │
│  • Public facades: device / schema / transform / tune / forward / ops       │
└───────────────────┬─────────────────────────────────────┬───────────────────┘
                    │ device.type == "cuda" (built-in)    │ device.type == "<xpu>" (plugin)
                    ▼                                     ▼
┌────────────────────────────────────┐ ┌──────────────────────────────────────┐
│ Built-in CudaBackend               │ │ External Plugin (e.g. humming-npu /  │
│ • Existing DeviceInfo (SM query)   │ │ humming-rocm)                        │
│ • Existing NVRTC/NVCC JIT & cubin  │ │ • Native DeviceInfo (arch/SoC)       │
│ • Existing sm75–sm121 / ppu_sm80   │ │ • Native quant capability matrix     │
│ • Existing .cuh kernels (untouched)│ │ • Native weight repack & JIT engine  │
└────────────────────────────────────┘ └──────────────────────────────────────┘
```

### 4.2 Minimal `HummingBackend` Contract (`humming/backend/base.py`)

We keep the abstraction deliberately thin—one `DeviceInfoProtocol` and one `HummingBackend` ABC matching the exact `vLLM` public surface (`vllm/utils/humming.py`):

```python
class DeviceInfoProtocol(Protocol):
    @property
    def index(self) -> int: ...
    @property
    def device_type(self) -> str: ...   # e.g. "cuda", "npu", "xpu"
    @property
    def name(self) -> str: ...
    @property
    def arch_id(self) -> str: ...       # e.g. "sm90", "gfx942", "ascend950"
    @property
    def supports_bfloat16(self) -> bool: ...


class HummingBackend(ABC):
    name: str          # e.g. "cuda", "rocm", "npu"
    device_type: str   # matches torch.device.type
    priority: int = 0  # resolves shared device_type (e.g. ROCm HIP vs NVIDIA CUDA)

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

### 4.3 Lazy Plugin Discovery & ROCm Disambiguation (`humming/backend/registry.py`)

External backend packages register via standard Python entry points—consistent with `vllm.platform_plugins` and `triton.backends`:

```toml
[project.entry-points."humming.backends"]
npu = "humming_npu.backend:NpuHummingBackend"
```

- **Lazy loading**: `import humming` triggers zero external plugin imports; entry points are resolved lazily on first non-CUDA dispatch (or via `HUMMING_BACKEND` override) and cached per `device_type`.
- **ROCm disambiguation**: Because PyTorch ROCm also reports `device.type == "cuda"`, `is_available()` + `priority` allows a ROCm plugin to cleanly claim HIP devices (`torch.version.hip is not None`) without colliding with NVIDIA CUDA.
- **CUDA fast path**: Built-in `CudaBackend` executes directly on `inputs.is_cuda` with zero added hot-path overhead.

---

## 5. Minimal Touchpoint Map & Test Plan

The entire PR is confined to **7 localized Python touchpoints**:

| # | File(s) | Minimal Change |
|---|---|---|
| 1 | `humming/backend/{base,registry,cuda}.py` *(new)* | Define `DeviceInfoProtocol` & `HummingBackend`, lazy `entry_points` registry, and wrap existing CUDA behavior in built-in `CudaBackend`. |
| 2 | `humming/device.py` | Delegate non-CUDA devices in `DeviceInfo` / `get_device_index` to `get_backend(device)`; keep all CUDA properties (`sm_version`, `is_ppu`, etc.) unchanged. |
| 3 | `humming/schema/base.py`, `humming/schema/humming.py` | Replace `torch.cuda.device(device)` with `backend.device_context(device)`; route `is_humming_schema_compatible` through `backend.is_schema_compatible(...)`. |
| 4 | `humming/transform.py`, `humming/config/config.py` | Use `info.supports_bfloat16` for default dtype selection; allow `sm_version: int | None = None` + optional `backend_extra: dict[str, Any] | None = None` on `LayerConfig`; dispatch non-CUDA `transform_humming_tensors` to `backend.transform_tensors(...)`. |
| 5 | `humming/tune/__init__.py` | Dispatch non-CUDA `get_heuristics_config(...)` to `backend.get_heuristics_config(...)`. |
| 6 | `humming/ops/{utils,gemm,input,weight}.py`, `humming/layer.py` | Expose `get_op_library()` in `ops/utils.py` for native PyTorch `PrivateUse1` registration; remove `torch.cuda.device` from `FakeTensor` meta inference; route non-CUDA `humming_gemm` / `process_input` / `layer.py` calls via `get_backend(...)`. |
| 7 | `tests/test_backend_plugin.py` *(new)* | Add a pure-PyTorch `MockBackend` unit test suite (runs on CPU/meta without GPU/NPU) covering `entry_points` discovery, priority resolution, end-to-end dispatch, `FakeTensor`, and `torch.compile(fullgraph=True)`. |

*(Optional packaging follow-up)*: Consider making `cuda-bindings` in `pyproject.toml` conditional/optional so non-CUDA environments (e.g., Ascend NPU / ARM64) can install `humming-kernels` without pulling NVIDIA-specific wheels.

---

## 6. Open Questions for Maintainers

We would greatly appreciate your feedback on three quick points before we open a Draft PR:

1. **Plugin interface & naming**: Does the `humming.backends` entry-point group name and the minimal 1-base-class `HummingBackend` contract fit your architectural vision for `humming`?
2. **`LayerConfig` extensibility**: Since `humming_forward` passes `layer_config` as a JSON string for Dynamo constant folding, would you prefer adding an optional `backend_extra: dict[str, Any] | None = None` field to keep backend-specific metadata out of core fields?
3. **`cuda-bindings` packaging**: Should making `cuda-bindings` optional in `pyproject.toml` be part of this PR or handled in a separate follow-up PR?

Once the direction is aligned, we are happy to submit a clean, minimal Draft PR along with the pure-PyTorch mock backend test suite and work closely with maintainers during review. Thanks again for creating such a great project!
