# [RFC] Ascend NPU (950) Support via a Minimal Backend Abstraction

## 1. Summary

Thanks to the team for open-sourcing **`humming`**—its ~500 KB JIT wheel, sub-8-bit `dtypes`, and unified `humming.schema.*` layer make quantized GEMM integration remarkably clean.

We would like to contribute **Ascend NPU (Ascend 950)** support to `humming`. To avoid touching any CUDA code or bloating the default wheel, we propose doing this in two small phases:
1. **Phase 1**: Introduce a minimal Python `HummingBackend` abstraction to decouple the few top-level CUDA assumptions (leaving all CUDA kernels and hot paths untouched).
2. **Phase 2**: Add a pure-Python **in-tree** `humming/backends/ascend/` backend targeting Ascend 950 (built on `ascend-catlass-dsl`, declared under optional extra `pip install "humming-kernels[ascend]"`, with dedicated maintainers and CI)—or keep it out-of-tree via `entry_points` if maintainers prefer.

---

## 2. Current CUDA Coupling Points

To run a non-CUDA device like Ascend NPU through `humming`'s public API (`dtypes`, `schema.*`, `transform`, `tune`, `forward`, `layer`), only a small set of top-level Python paths currently assume CUDA directly:

- **Device & Schema**: `humming/device.py` rejects `device.type != "cuda"`; `schema/base.py` calls `torch.cuda.device(device)`; `schema/humming.py` checks NVIDIA SM tables and calls CUDA-only `ops.convert_weight`.
- **Config, Transform & Tuning**: `LayerConfig` assumes an integer `sm_version` and `current_device.is_ppu`; `transform.py` and `tune/__init__.py` dispatch directly to CUDA/PPU layouts and heuristics.
- **Ops & Import Path**: `ops/gemm.py`, `ops/input.py`, `ops/utils.py`, and `layer.py` assume CUDA tensors / `dispatch_key="CUDA"`, and `ops/{bench,gemm,input,weight}.py` eagerly import `triton` and `humming.kernel.*` (`cuda-bindings`) on `import humming`.

---

## 3. Design Principles & Non-Goals

- **Zero CUDA impact**: `humming/include/**`, `humming/csrc/**`, `humming/jit/**`, `humming/kernel/**`, and `humming/tune/sm*.py` remain **100% untouched**. CUDA hot paths keep a single constant-folded fast-path check with zero added overhead and byte-identical C++ codegen.
- **Zero default wheel bloat**: Core `humming-kernels` adds zero required non-CUDA dependencies. Because Ascend 950 kernels are authored in pure Python via `ascend-catlass-dsl`, `humming/backends/ascend/` contains only lightweight Python files (no C++ build or binaries), with runtime packages strictly under optional extra `[ascend]`.
- **Full `torch.compile(fullgraph=True)` & `FakeTensor` compatibility**: Backend lookup uses `@torch.compiler.assume_constant_result`; `LayerConfig` stays hashable and Dynamo-friendly.
- **Non-Goal**: No low-level micro-architecture unification (`TMA`, `WGMMA`/`UMMA`, `cubin` patching, or NVRTC/NVCC). Ascend fully owns its native kernel templates, JIT cache, and tuning heuristics under `humming/backends/ascend/`.

---

## 4. Proposed Design

### 4.1 Layering

```text
          vLLM / SGLang (unchanged humming.* public API)
                                │
┌───────────────────────────────▼───────────────────────────────┐
│  humming Core (hardware-agnostic)                             │
│  • dtypes, schema.*, LayerConfig (+ optional backend fields)  │
│  • humming.backends.registry (in-tree + optional entry_points)│
└──────────────────┬───────────────────────────┬────────────────┘
                   │ cuda                      │ npu (Ascend 950)
                   ▼                           ▼
┌────────────────────────────────┐ ┌────────────────────────────┐
│ humming/backends/cuda.py       │ │ humming/backends/ascend/   │
│ • Wraps existing CUDA path     │ │   (or entry_points plugin) │
│ • Existing .cuh / JIT untouched│ │ • 950 DeviceInfo & schema  │
└────────────────────────────────┘ │ • CATLASS DSL JIT & cache  │
                                   └────────────────────────────┘
```

### 4.2 Minimal Contract (`humming/backends/base.py`)

One `DeviceInfoProtocol` (`index`, `device_type`, `name`, `arch_id`, `supports_bfloat16`) and one `HummingBackend` ABC matching `vllm/utils/humming.py`:

```python
class HummingBackend(ABC):
    name: str          # e.g. "cuda", "ascend"
    device_type: str   # torch.device.type ("cuda", "npu", ...)
    priority: int = 0  # disambiguates shared device_type if needed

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

## 5. Phased PR Plan (Phase 1 Prototype Verified)

### Phase 1 PR — Minimal Backend Abstraction (7 Localized Touchpoints)

| # | Files | Minimal Change |
|---|---|---|
| 1 | `humming/backends/{base,registry,cuda}.py` *(new)* | `DeviceInfoProtocol`, `HummingBackend`, lazy registry (in-tree + optional `entry_points("humming.backends")`), and built-in `CudaBackend`. |
| 2 | `humming/device.py` | Delegate non-CUDA devices to `get_backend(device)`; add `device_type`, `arch_id`, `supports_bfloat16` to `DeviceInfo`. |
| 3 | `humming/schema/{base,humming}.py` | Use `backend.device_context(device)`; route `is_humming_schema_compatible`; skip CUDA-only `floatNe0m` rewrite on non-CUDA weights. |
| 4 | `humming/config/config.py`, `humming/transform.py` | Add optional hashable `backend: str \| None` and `backend_extra: str \| None` (sorted JSON) on `LayerConfig`; guard SM properties when `sm_version is None` (byte-identical CUDA C++ codegen); dispatch non-CUDA `transform_humming_tensors`. |
| 5 | `humming/tune/__init__.py` | Dispatch non-CUDA `get_heuristics_config(...)` to `backend.get_heuristics_config(...)`. |
| 6 | `humming/ops/{utils,gemm,input,weight,bench}.py`, `humming/layer.py` | Expose `get_op_library()` for `PrivateUse1`; lazily import `triton`, `cpp_extension`, and `humming.kernel.*`; guard `build_humming_launcher_in_bg()` when CUDA is unavailable; route non-CUDA `humming_gemm` / `process_input` / `HummingLayer`. |
| 7 | `tests/test_backend_abstraction.py` *(new)* | Pure-PyTorch CPU `MockBackend` unit test suite (8 tests, no GPU/NPU/CUDA headers needed): lazy `entry_points`, priority fallback, `LayerConfig` hashability & CUDA C++ codegen parity, `HummingLayer` + `humming_forward`, `FakeTensor`, and `torch.compile(fullgraph=True)`. |

### Phase 2 PR — Ascend 950 Backend (`humming/backends/ascend/`)
- Pure-Python Ascend 950 backend (Dense GEMM first: `MXFP4×MXFP8`, `MXFP8×MXFP8`, `W4A8`, `W4A16`, `HiFloat8`; then MoE), backed by optional `[ascend]` dependency (`ascend-catlass-dsl`) and dedicated 950 CI coverage.
- *(Optional follow-up)*: Make `cuda-bindings` conditional/optional in `pyproject.toml` so non-CUDA hosts can install `humming-kernels` cleanly.

---

## 6. Questions for Maintainers

Before opening the Phase 1 Draft PR (already prototyped and passing all 8 CPU unit tests), we'd appreciate feedback on:

1. **In-tree vs. Out-of-tree**: Would you accept a pure-Python **in-tree** `humming/backends/ascend/` (optional deps, zero wheel bloat, dedicated maintainers & 950 CI), or prefer keeping Ascend **out-of-tree** via `entry_points`? Phase 1 supports both cleanly.
2. **`HummingBackend` & `LayerConfig`**: Does this minimal single-ABC contract and adding optional hashable `backend` / `backend_extra` fields on `LayerConfig` look reasonable?
3. **`cuda-bindings` packaging**: Should making `cuda-bindings` optional in `pyproject.toml` go into Phase 1 or a separate follow-up PR?

Happy to submit the Phase 1 Draft PR once aligned. Thanks!
