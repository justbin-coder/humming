# [RFC] Multi-Accelerator Backend Abstraction & In-Tree Ascend NPU Support

## 1. Background & Appreciation

First, huge thanks to the Ant Group and vLLM teams for building and open-sourcing **`humming`**! Its design hits a rare sweet spot in quantized inference: an ultra-lightweight (~500 KB) JIT-compiled wheel, a clean and expressive sub-8-bit `dtypes` system, 10+ unified checkpoint schemas (`humming.schema.*`), standout Dense & MoE performance across NVIDIA architectures, and seamless integration into `vLLM` via `vllm/utils/humming.py`.

We are working on the **Huawei Ascend NPU** ecosystem—specifically targeting **Ascend 950** (with native low-bit MXFP4 / MXFP8 / HiFloat8 hardware support) for **`vLLM-Ascend`** and **`SGLang`**. Rather than fragmenting the ecosystem with a separate fork, **we would love to contribute a clean, zero-overhead multi-backend abstraction to `vllm-project/humming` and bring first-class, in-tree Ascend 950 support** (powered by Ascend's pure-Python `cann/catlass` DSL), while keeping the architecture equally friendly for **AMD ROCm**, **Intel XPU**, and future accelerators.

---

## 2. Motivation & Current Coupling Points

Because `humming` was built CUDA-first (and CUDA-compatible accelerators like PPU can naturally share the SM80 path via `is_ppu` / `ppu_sm80.py`), a small set of top-level Python entry points currently assume CUDA directly:

1. **Device discovery (`humming/device.py`)**: Rejects any `torch.device` where `device.type != "cuda"` and exposes SM-only fields (`sm_version`, `sm_major`).
2. **Schema context & compatibility (`humming/schema/base.py`, `humming/schema/humming.py`)**: `convert_humming()` unconditionally enters `with torch.cuda.device(device):`, and `is_humming_schema_compatible()` checks NVIDIA SM capability tables directly.
3. **Weight transform & heuristics (`humming/transform.py`, `humming/tune/__init__.py`)**: `prepare_layer_config()`, `transform_humming_tensors()`, and `get_heuristics_config()` assume `sm_version` and CUDA/PPU MMA layouts.
4. **Op registration & tracing (`humming/ops/utils.py`, `humming/ops/gemm.py`, `humming/layer.py`)**: `register_op()` registers only `dispatch_key="CUDA"`, `_prepare_kernels_op()` calls `with torch.cuda.device(device):` even on `FakeTensor`, and `layer.py` checks `param.is_cuda`.

Decoupling these entry points behind a thin Python `HummingBackend` interface allows downstream frameworks (`vLLM` / `SGLang`) to reuse Humming's entire `dtypes`, `schema.*`, and `forward` contract across heterogeneous hardware with zero framework-side branching.

---

## 3. Why In-Tree Ascend 950 Support Stays Ultra-Lightweight

We are acutely mindful of keeping `humming` fast, clean, and lightweight for CUDA users. Our proposed **in-tree** Ascend 950 backend (`humming/backends/ascend/`) is specifically designed to impose **zero bloat and zero burden** on the existing codebase:

1. **Zero changes to CUDA kernels & C++/CUDA runtime**: `humming/include/**`, `humming/csrc/**`, `humming/jit/**`, `humming/kernel/**`, and `humming/tune/sm*.py` remain **100% untouched**.
2. **Zero overhead on CUDA hot paths**: When `inputs.is_cuda` and `CudaBackend` is active, execution follows the exact existing path with zero added overhead and 100% pass rate on all CUDA tests and benchmarks.
3. **Pure-Python backend, no wheel bloat & optional dependencies only**: Because our Ascend 950 kernels are authored via Ascend's open-source **`cann/catlass` Python DSL (`ascend-catlass-dsl`)**, the in-tree `humming/backends/ascend/` directory consists purely of lightweight Python modules (a few dozen KB—zero C++ compilation or binary artifacts added to the default wheel), with NPU runtime packages declared strictly as an optional extra (`pip install "humming-kernels[ascend]"`).
4. **Dedicated maintenance & CI commitment**: Following the `SGLang` Ascend integration model, our team will dedicate active maintainers and work with the community to provide **Ascend 950 CI verification**, ensuring non-CUDA changes never slow down or break CUDA development.
5. **Full `torch.compile(fullgraph=True)` & `FakeTensor` compatibility**: Preserve Dynamo constant-folding in `forward.py` and keep `FakeTensor` meta inference hardware-agnostic.

### Non-Goals
- **No low-level micro-architecture abstraction**: We explicitly do **not** attempt to unify CUDA-specific primitives (`TMA`, `WGMMA`/`UMMA`, `ldmatrix`, shared memory swizzling, `cubin` patching, or NVRTC/NVCC compilation) across accelerators. Each backend under `humming/backends/<target>/` fully owns its native kernel templates, JIT compilation/caching, and tuning heuristics.

---

## 4. Proposed Architecture (In-Tree First, Plugin-Compatible)

### 4.1 High-Level Layering

```text
                vLLM / SGLang (unchanged public API via humming.*)
                                       │
┌──────────────────────────────────────▼──────────────────────────────────────┐
│  humming Core (Hardware-Agnostic Layer)                                     │
│  • humming.dtypes & humming.schema.* (shared types & 10+ checkpoint schemas)│
│  • LayerConfig (quant semantics shared; optional backend_extra dict)        │
│  • humming.backends.registry (in-tree backends + optional entry_points)     │
│  • Public facades: device / schema / transform / tune / forward / ops       │
└───────────────────┬─────────────────────────────────────┬───────────────────┘
                    │ device.type == "cuda"               │ device.type == "npu"
                    ▼                                     ▼
┌────────────────────────────────────┐ ┌──────────────────────────────────────┐
│ humming/backends/cuda/             │ │ humming/backends/ascend/ (In-Tree)   │
│ • Existing DeviceInfo (SM query)   │ │ • Ascend 950 DeviceInfo (SoC/arch)   │
│ • Existing NVRTC/NVCC JIT & cubin  │ │ • 950 quant capability matrix        │
│ • Existing sm75–sm121 / ppu_sm80   │ │   (MXFP4/MXFP8/HiFloat8/W4A8/W4A16)  │
│ • Existing .cuh kernels (untouched)│ │ • Pure-Python CATLASS DSL JIT + cache│
└────────────────────────────────────┘ └──────────────────────────────────────┘
```

*(Note: Adding a lightweight `entry_points(group="humming.backends")` fallback in `registry.py` takes ~15 lines of code, so external out-of-tree plugins are also naturally supported if preferred for any accelerator.)*

### 4.2 Minimal `HummingBackend` Contract (`humming/backends/base.py`)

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
    name: str          # e.g. "cuda", "ascend", "rocm"
    device_type: str   # matches torch.device.type ("cuda", "npu", ...)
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

---

## 5. Phased PR Plan & Minimal Touchpoint Map

To keep every PR small, clean, and easy to review, we propose landing this in two clean phases:

### Phase 1 PR — Hardware Backend Abstraction Only (7 Localized Python Touchpoints)

| # | File(s) | Minimal Change |
|---|---|---|
| 1 | `humming/backends/{base,registry,cuda}.py` *(new)* | Define `DeviceInfoProtocol` & `HummingBackend`, lazy backend registry (in-tree + optional `entry_points`), and wrap existing CUDA behavior in `CudaBackend`. |
| 2 | `humming/device.py` | Delegate non-CUDA devices in `DeviceInfo` / `get_device_index` to `get_backend(device)`; keep all CUDA properties (`sm_version`, `is_ppu`, etc.) unchanged. |
| 3 | `humming/schema/base.py`, `humming/schema/humming.py` | Replace `torch.cuda.device(device)` with `backend.device_context(device)`; route `is_humming_schema_compatible` through `backend.is_schema_compatible(...)`. |
| 4 | `humming/transform.py`, `humming/config/config.py` | Use `info.supports_bfloat16` for default dtype selection; allow `sm_version: int | None = None` + optional `backend_extra: dict[str, Any] | None = None` on `LayerConfig`; dispatch non-CUDA `transform_humming_tensors` to `backend.transform_tensors(...)`. |
| 5 | `humming/tune/__init__.py` | Dispatch non-CUDA `get_heuristics_config(...)` to `backend.get_heuristics_config(...)`. |
| 6 | `humming/ops/{utils,gemm,input,weight}.py`, `humming/layer.py` | Expose `get_op_library()` in `ops/utils.py` for native PyTorch `PrivateUse1` registration; remove `torch.cuda.device` from `FakeTensor` meta inference; route non-CUDA `humming_gemm` / `process_input` / `layer.py` calls via `get_backend(...)`. |
| 7 | `tests/test_backend_abstraction.py` *(new)* | Add a pure-PyTorch `MockBackend` unit test suite (runs on CPU/meta without GPU/NPU) covering registry dispatch, ROCm/CUDA priority disambiguation, end-to-end forward, `FakeTensor`, and `torch.compile(fullgraph=True)`. |

### Phase 2 PR — In-Tree Ascend 950 Backend (`humming/backends/ascend/`)
- Add pure-Python `humming/backends/ascend/` covering Ascend 950 Dense GEMM (`MXFP4 × MXFP8`, `MXFP8 × MXFP8`, `W4A8`, `W4A16`, `HiFloat8`) first, followed by MoE Grouped/Indexed GEMM, backed by optional `ascend-catlass-dsl` and Ascend 950 CI tests.

*(Optional packaging follow-up)*: Make `cuda-bindings` in `pyproject.toml` conditional/optional so non-CUDA environments (e.g., Ascend NPU / ARM64) can install `humming-kernels` cleanly without pulling NVIDIA-specific wheels.

---

## 6. Open Questions for Maintainers

We would greatly appreciate your feedback on three quick points before opening the Phase 1 Draft PR:

1. **In-tree vs. Out-of-tree preference**: Would maintainers welcome a lightweight, pure-Python **in-tree** `humming/backends/ascend/` backend (with optional extra deps, zero wheel bloat, and Ascend-dedicated maintainers/CI), or does the project prefer keeping non-CUDA backends **out-of-tree** via `entry_points` (similar to `vllm-ascend`)? Our Phase 1 `HummingBackend` abstraction supports both cleanly.
2. **Interface & `LayerConfig` extensibility**: Does the minimal 1-base-class `HummingBackend` contract and adding an optional JSON-serializable `backend_extra: dict[str, Any] | None = None` field on `LayerConfig` align with your design goals?
3. **`cuda-bindings` packaging**: Should making `cuda-bindings` optional in `pyproject.toml` be included in Phase 1 or handled in a separate follow-up PR?

Once the direction is aligned, we are happy to submit a clean, minimal Phase 1 Draft PR along with the pure-PyTorch mock backend test suite and collaborate closely during review. Thanks again for creating such a great project!
