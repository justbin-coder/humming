# [RFC] Lightweight Pluggable Hardware Backend Abstraction for Multi-Accelerator Support

## Summary

This RFC proposes a **minimal, zero-overhead, plugin-based hardware backend abstraction** for `vllm-project/humming`, modeled directly after **`vLLM`'s Platform Plugin pattern** (`importlib.metadata.entry_points`), **`Triton`'s Backend/Driver separation**, and **PyTorch's native `torch.library` dispatch**.

**Key guarantees:**
- **Zero changes to CUDA kernels & C++/CUDA runtime** (`humming/include/**`, `humming/csrc/**`, `humming/jit/**`, `humming/tune/sm*.py` remain completely untouched).
- **Zero overhead on CUDA hot paths** and **100% pass rate on existing CUDA unit tests & benchmarks**.
- **Zero non-CUDA code or dependencies in `vllm-project/humming`** (core wheel stays ~500 KB; external hardware backends such as ROCm, Ascend NPU, or XPU live in independent packages registered via `entry_points`).
- **Full `torch.compile(fullgraph=True)` and `FakeTensor` compatibility**.

---

## Motivation

`humming` has become a core quantized GEMM & MoE backend in `vLLM` (exposed cleanly through `vllm/utils/humming.py`), providing a unified sub-8-bit `dtypes` system, 10+ checkpoint quantization schemas (`humming.schema.*`), tensor preparation (`humming.transform`), and JIT execution.

Today, however, a small number of top-level Python modules hardcode CUDA assumptions:
- `humming/device.py` rejects any `torch.device` where `device.type != "cuda"` and exposes SM-only attributes (`sm_version`, `sm_major`).
- `humming/schema/base.py` (L134, L326) enters `with torch.cuda.device(device):` unconditionally.
- `humming/schema/humming.py` (`is_humming_schema_compatible`) checks NVIDIA SM capability tables directly.
- `humming/transform.py` (`prepare_layer_config`, `transform_humming_tensors`) and `humming/tune/__init__.py` (`get_heuristics_config`) assume `sm_version` and CUDA/PPU MMA layouts.
- `humming/ops/utils.py` (`register_op`) registers only `dispatch_key="CUDA"`, and `humming/ops/gemm.py` (`_prepare_kernels_op`) calls `with torch.cuda.device(device):` even on `FakeTensor`.

Because CUDA-compatible accelerators (like PPU via `is_ppu` / `ppu_sm80.py`) reuse the SM80 CUDA path, no generic backend hook was needed initially. However, non-CUDA accelerators (**ROCm**, **Ascend NPU**, **Intel XPU**) cannot integrate cleanly into `vLLM`'s unified Humming codepath without either hard-forking `humming` or scattering hardware branches across `vLLM`.

---

## Design Principles & Scope

### What we abstract (Thin & Hardware-Agnostic)
Only the **high-level public contract** consumed by downstream serving frameworks (audited against `vllm/utils/humming.py` and `fused_humming_moe.py`):
1. Device discovery & context (`DeviceInfoProtocol`, `device_context`)
2. Quantization capability negotiation (`is_schema_compatible`)
3. Offline weight/scale layout transformation (`transform_tensors`)
4. Hardware-specific tuning heuristics (`get_heuristics_config`)
5. Input preprocessing & quantized GEMM execution (`process_input`, `gemm`)

### What we explicitly do NOT abstract (Non-Goals)
- We do **not** attempt to unify low-level micro-architecture concepts (`TMA`, `WGMMA`/`UMMA`, `ldmatrix`, shared memory swizzling, `cubin` patching, or NVRTC/NVCC compilation). As proven by `Triton`, `flash-linear-attention`, and `DeepJIT`/`DeepGEMM`, each accelerator backend should fully own its native kernel templates, JIT toolchain, and tuning policies in its own repository.
- We do **not** add any non-CUDA kernel code or dependencies into `vllm-project/humming`.

---

## Proposed Interface & Plugin Mechanism

### 1. Minimal `HummingBackend` Contract (`humming/backend/base.py`)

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

### 2. Lazy Plugin Discovery (`humming/backend/registry.py`)

External backend packages register via standard Python entry points—consistent with `vllm.platform_plugins` and `triton.backends`:

```toml
[project.entry-points."humming.backends"]
npu = "humming_npu.backend:NpuHummingBackend"
```

- **Lazy loading**: `import humming` does not import external plugins; entry points are resolved lazily on first non-CUDA dispatch (or via `HUMMING_BACKEND` override) and cached per `device_type`.
- **ROCm disambiguation**: Because PyTorch ROCm also reports `device.type == "cuda"`, `is_available()` + `priority` lets a ROCm plugin cleanly claim HIP devices when `torch.version.hip is not None`.
- **CUDA fast path**: When `inputs.is_cuda` and built-in `CudaBackend` is active, hot paths execute the exact existing CUDA implementation directly with zero indirection overhead.

---

## Minimal Touchpoint Map in `vllm-project/humming`

The entire refactoring is confined to ~7 localized Python touchpoints:

1. **Add `humming/backend/{base,registry,cuda}.py`**: Define `HummingBackend`, lazy `entry_points` registry, and wrap existing CUDA behavior in built-in `CudaBackend`.
2. **`humming/device.py`**: Delegate non-CUDA devices in `DeviceInfo` / `get_device_index` to `get_backend(device)`; keep CUDA `DeviceInfo` fields (`sm_version`, `is_ppu`, etc.) unchanged.
3. **`humming/schema/base.py` & `humming/schema/humming.py`**: Replace `torch.cuda.device(device)` with `backend.device_context(device)`; route `is_humming_schema_compatible` through `backend.is_schema_compatible(...)`.
4. **`humming/transform.py` & `humming/config/config.py`**: Use `info.supports_bfloat16` for default dtype selection, allow `sm_version: int | None = None` + optional `backend_extra: dict[str, Any] | None = None` on `LayerConfig`, and dispatch `transform_humming_tensors` for non-CUDA devices to `backend.transform_tensors(...)`.
5. **`humming/tune/__init__.py`**: Dispatch `get_heuristics_config(...)` for non-CUDA devices to `backend.get_heuristics_config(...)`.
6. **`humming/ops/{utils,gemm,input,weight}.py` & `humming/layer.py`**:
   - Expose `get_op_library()` in `ops/utils.py` so external plugins can register native PyTorch `PrivateUse1` / custom device kernels on `torch.ops.humming.*`;
   - Keep `FakeTensor` meta inference free of `torch.cuda.device`;
   - Dispatch non-CUDA execution in `humming_gemm` / `process_input` / `layer.py` via `get_backend(...)`.
7. **Tests (`tests/test_backend_plugin.py`)**: Add a self-contained pure-PyTorch mock backend test suite (runs on CPU/meta without GPU/NPU) covering `entry_points` discovery, priority resolution, end-to-end dispatch, `FakeTensor`, and `torch.compile(fullgraph=True)`.

*(Optional packaging follow-up)*: Consider making `cuda-bindings` in `pyproject.toml` conditional/optional so non-CUDA environments can install `humming-kernels` cleanly without pulling NVIDIA-specific wheels.

---

## Questions for Maintainers Before Opening the PR

1. Does the `humming.backends` entry-point group name and the minimal 1-base-class `HummingBackend` boundary align with your vision for `humming`?
2. On `LayerConfig`, would you prefer an optional `backend_extra: dict[str, Any] | None = None` field (JSON-serializable for Dynamo constant folding) to keep backend-specific metadata out of core fields?
3. Would you like us to include making `cuda-bindings` optional in the same PR or in a separate follow-up PR?

We are happy to open a clean, focused PR with the mock backend test suite once the interface direction is confirmed!
