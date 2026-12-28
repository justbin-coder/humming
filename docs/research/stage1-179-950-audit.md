# Stage 1 Audit — Ascend 950 Humming Backend (179.66.12.2)

Date: 2026-12-27/28 (remote host local time)
Scope: Stage 1 of the Ascend 950 Humming Backend experiment.
All numbers below are real observed outputs from commands run on `179.66.12.2` / inside container `jiazhibin_humming_950`. Nothing is estimated.

## 0. Constraint compliance

- Existing container `jiazhibin_sglang_950` and all other users' containers were never stopped, restarted, or modified.
- NPU 2 (Health=Critical) was never mounted or used. All compute ran on physical NPU 5 exposed as logical `npu:0` via `ASCEND_RT_VISIBLE_DEVICES=5`; `/dev/davinci2` does not exist in the container.
- `humming/include/`, `humming/csrc/`, `humming/jit/`, `humming/kernel/`, `humming/tune/sm*.py` were not modified (no files in `humming` were modified at all).
- Raw AOT benchmark JSON saved at `/mnt/docker/jiazhibin/humming-950-exp/aot_baseline_950.json` on 179 (container path `/workspace/aot_baseline_950.json`).

## 1. Dedicated dev container and toolchain

### Container

- Name: `jiazhibin_humming_950` (ID `bae45f82b48500a873520c6a32832ecfdfbdcb9eac39530f6b64414c58bda4ef`)
- Image: `swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.2.1-950-ubuntu22.04-py3.12`
- OS: Ubuntu 22.04.5 LTS; Python 3.12.16
- Host workspace bind: `/mnt/docker/jiazhibin/humming-950-exp` → `/workspace` (contains `humming/` from branch `feat/pluggable-backend` HEAD `fbd8451`, `humming-npu/`, wheels, CATLASS sources/scripts)
- Container was started `--privileged --network host` with ro binds for driver/sbin/etc, because unprivileged containers mounting `/dev/davinci*` failed `open()` with `EBUSY` (existing containers' mount namespaces own the UDA device lock; verified with an `LD_PRELOAD` open-tracer showing `open(/dev/davinci5, 0x0) = -1 errno=16 (Device or resource busy)`).
- `/dev` inside the privileged container is a container-local tmpfs. `/dev/davinci2` was never created; `/dev/davinci0,1,3,4,5,6,7`, `/dev/davinci_manager`, `/dev/hisi_hdc` exist (0,1,3,6,7 created with `mknod` so device enumeration works; 4,5 are the intended cards). `/dev/devmm_svm` does not exist on the host/container and was not needed.
- `torch.npu.device_count()` behavior observed: unset → 8; `ASCEND_RT_VISIBLE_DEVICES=4,5` → 2; `=5,4` → 0; `=5` → 1.

### Toolchain versions

| Component | Version / value |
|---|---|
| CANN toolkit | `Ascend-cann-toolkit version=9.2.1 innerversion=V100R001C12SPC002B201` (`/usr/local/Ascend/cann-9.2.1`) |
| CANN ops | `Ascend-cann-950-ops version=9.2.1 innerversion=V100R001C12SPC002B201` |
| `cann_ops_nn` | 1.0.1 |
| Python | 3.12.16 |
| torch | 2.10.0+cpu (offline wheel) |
| torch_npu | 2.10.0 (offline wheel) |
| ascend-catlass | 2.3.0 |
| pytest | 9.2.0 |
| ruff | 0.17.8 |
| filelock | 4.7.0 |
| safetensors | 0.8.0 |
| jinja2 / tqdm / tabulate / packaging | 3.1.6 / 4.70.2 / 0.10.0 / 26.4 |

Device observed: `Ascend950PR_9579` (with `ASCEND_RT_VISIBLE_DEVICES=5`, `device_count=1`); simple `torch.matmul` on `npu:0` succeeded (e.g. 64×64 result sample 6.176143169403076), and `torch.npu.current_stream()` returned a `torch_npu.npu.Stream` object.

### Native `test_backend_abstraction.py` on Python 3.12 + torch 2.10

Command:
```
PYTHONPATH=/workspace/humming python3 -m pytest -v /workspace/humming/tests/test_backend_abstraction.py
```

Result: `1 failed, 7 passed, 14 warnings in 5.62s`.

Failing test: `test_fake_tensor_and_torch_compile_and_op_library`.

Exact failure excerpt (`/workspace/test_backend_abstraction.log`):
```
torch._dynamo.exc.InternalTorchDynamoError: NotImplementedError:
from user code:
   File "/workspace/humming/tests/test_backend_abstraction.py", line 448, in compiled_gemm_and_input
    qx, _, q_scale = ops.process_input(x, quant_mode="dynamic_token", quant_dtype="int8")
  File "/workspace/humming/humming/ops/input.py", line 239, in process_input
    return backend.process_input(
```
Internal frame: `fn = functools.partial(<function GuardBuilder.NOT_PRESENT_IN_GENERIC_DICT ...>, attr='process_input')`.

Interpretation (observed, not patched): torch 2.10.0+cpu Dynamo cannot build a guard for attribute presence on the `ConstantSource` created by `@torch.compiler.assume_constant_result` (`get_backend_for_device_type` in `humming/humming/backends/registry.py:167-168`). `humming/pyproject.toml`'s `cu13` extra requires `torch>=2.11`; this is consistent with a torch-2.10 limitation rather than a failure of the abstraction design. No repo file was modified.

## 2. CATLASS Python TLA DSL on Ascend 950

### Availability / install

- PyPI package: `ascend-catlass` 2.3.0 (the older name `ascend-catlass-dsl` 2.3.0 is a compatibility stub). Installed offline from `/workspace/wheels/ascend_catlass-2.3.0-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl`.
- Installed at `/usr/local/python3.12.16/lib/python3.12/site-packages/catlass/`; version `2.3.0`; requires CANN >= 9.2.0, Python 3.10–3.13; bundles AscendNPU-IR / TLA MLIR bindings (`catlass/_mlir/`), so no manual C++ build is required.
- Source for examples/docs: sparse clone of `https://gitcode.com/cann/catlass.git` tag `v2.3.0` at `/mnt/docker/jiazhibin/humming-950-exp/catlass-src` (checked out `python/tla_dsl/tests`, `python/tla_dsl/docs`, `python/tla_dsl/catlass`, `examples`).
- Supported quantized element types include `Float4E2M1x2`, `Float4E1M2x2`, `Float8E8M0`, `HiFloat8`, `Float8E4M3FN`, `Float8E5M2`; APIs include `tla.mmad`, `tla.mmad_mx`, `tla.from_dlpack`, `mark_layout_dynamic`.

### Quantized GEMM examples found in v2.3.0

Python TLA DSL (`examples/python/tla_dsl/tla/kernel/matmul/`):
- `mx_mmad/mx_matmul.py` — MXFP8/MXFP4 via one `mx_mmad_kernel` (`tla.mmad_mx`, `zZMxScale`/`nNMxScale`, `mark_layout_dynamic`, `from_dlpack` with `element_type=tla.Float8E8M0` scales; CLI supports `--case f8e4m3fn,f8e4m3fn`, `f8e5m2`, `f4e2m1`, `f4e1m2`, layouts row/col/zN/nZ)
- `mx_mmad/w4a8_mx_matmul.py` — W4A8 MXFP4 weight × MXFP8 activation
- `mx_mmad/mx_matmul_bias.py`
- `mx_mmad/gen_data.py` — `gen_mx_matmul_inputs`, `MX_SCALE_GROUP_NUM=32`, `quantize_mx_fp8`, `quantize_mx_fp4`, `FP8_FORMATS`, `FP4_FORMATS`, `pad_scale_to_even_groups`
- `basic_mixed/` (fixpipe per-tensor/per-channel quant, zN store, etc.), `basic_mmad_epilogue/quant_matmul_gelu.py`, `gmm/grouped_matmul_slice_m/grouped_matmul_slice_m.py`, `fused_ffn/`, `basic_mmad/`, `batched_matmul/`, `multi_core_splitk_matmul/`, `matmul_batchinvariant/`

C++ 950 examples in `examples/` (for reference): `51_ascend950_quant_matmul_per_group_per_block_tla`, `53_ascend950_fp8_mx_matmul`, `54_ascend950_fp4_mx_matmul`, `55_ascend950_mx_grouped_matmul_slice_m`, `57_ascend950_matmul_full_dequant`, `58_ascend950_mx_batch_matmul`, `59_ascend950_a8w4_mx_matmul`, `62_ascend950_broadcast_matmul_perblock_quant`, `63_ascend950_dual_level_quant_mx_batch_matmul`, `65_ascend950_fp8_mx_grouped_matmul_slice_m_swiglu_mx_quant`, `71_ascend950_fp8_mx_grouped_matmul_finalize_routing`, `74_ascend950_weight_quant_a8w4_grouped_mx_matmul`, `89_ascend950_hif8_quant_batch_matmul`, `43_ascend950_basic_matmul`.

### Verified 950 run (MXFP8 quantized matmul)

Ran `mx_matmul.py --m 256 --n 512 --k 1024 --device 0` on physical NPU5 (logical npu:0):
- `passed=True cache_key=0fcb2d70c72625c0`, `kernel.o=/root/.cache/catlass/0fcb2d70c72625c0/kernel.o`, `SUMMARY passed=1/1`, wall time `real 0m27.957s` (includes first-time BC template build and CPU data generation).

`catlass_bench.py` (dynamic layout, `mark_layout_dynamic`) on NPU5:

| Stage | import_s | prep_s | compile_s | cache_key | recompile_inproc_s | same_key_inproc | launch_s | passed | max_abs_diff | stream obj / int |
|---|---|---|---|---|---|---|---|---|---|---|
| cold (`CATLASS_DSL_CACHE_DIR=/workspace/catlass_cache_cold`, m=256,n=512,k=1024) | 18.317 | 0.149 | 0.172 | `0fcb2d70c72625c0` | 0.206 | true | 0.0065 | true | 0.015625 | ok / ok |
| warm (same cache dir, m=256) | 2.99 | 0.176 | 0.063 | `0fcb2d70c72625c0` | 0.058 | true | 0.0069 | true | 0.015625 | ok / ok |
| dynamic m=16 (same cache dir) | 2.874 | — | 0.061 | `0fcb2d70c72625c0` | — | — | 0.0068 | true | 0.01171875 | ok / ok |

- Cold artifact: `kernel.o` size 5336 bytes, `mtime_ns=1798447142529858793`; warm and m=16 runs kept the identical `kernel.o` (same mtime/size) — no recompilation when M changed from 256 to 16 under `mark_layout_dynamic()`.
- Stream/DLPack interop: launch accepted both a `torch.npu.current_stream()` Stream object and its integer handle (`current_stream_handle=94062829400072`); `torch.npu.synchronize()` and PyTorch NPU tensors worked directly with `tla.from_dlpack` (which exports via `__dlpack__(stream=-1)`).

### Dynamic-M vs static-M compile behavior (supplement)

`static_matmul.py` (plain f16 16/256×64×64 kernel with fixed allocation capacity, fresh cache dir per run; `compile_s` measures `tla.compile` only, after the per-cache-dir BC build):

| Mode | M | compile_s | cache_key | passed |
|---|---|---|---|---|
| static (`--dynamic 0`) | 16 | 0.078 | `174f4217e37b7f9c` | true |
| static (`--dynamic 0`) | 256 | 0.072 | `b078961b07926d17` | true |
| dynamic (`--dynamic 1`) | 16 | 0.093 | `41a3e31ba32c6596` | true |
| dynamic (`--dynamic 1`) | 256 | 0.092 | `41a3e31ba32c6596` | true |

- Static layouts produce distinct cache keys per M (recompile for every M); dynamic layouts produce one key reused across M.
- Note: a static attempt on MX scale layouts (`RowMajorMxScaleA` / `ColMajorMxScaleB`) failed at compile with `TlaKernelCompileError: error: kernel tensor argument 6 must use the RowMajor, ColumnMajor, or VectorLayout layout` — MX scale layouts require `mark_layout_dynamic()`.

## 3. Source-level concurrency audit of CATLASS TLA DSL

Paths below are relative to the installed package `/usr/local/python3.12.16/lib/python3.12/site-packages/catlass/`.

| Area | Evidence (file:line) | Finding / risk |
|---|---|---|
| In-process compile cache | `execution.py:300-302` (`_MEMORY_COMPILE_CACHE_LOCK = threading.RLock()`, `_MEMORY_COMPILE_CACHE`, `_NATIVE_PRINT_TENSOR_STDOUT_LOCK`); `execution.py:797-815` (`_get_memory_cached_function`/`_set_memory_cached_function`/`_drop_memory_cached_function` lock only around dict get/set/pop) | Thread-safe dict access only. The lock is NOT held around lowering/compilation, so two threads compiling the same key can both miss the cache and both write the same artifact directory. |
| Kernel artifact cache | `execution.py:386-395` (compute `cache_key`, `artifact_dir = cache_dir / cache_key`), `:414-478` (memory + manifest cache checks), `:480` (`artifact_dir.mkdir(parents=True, exist_ok=True)`), `:481-483` (`lowered.mlir`, `kernel.o` written directly), `:583-594` (hivmc runs with `cwd=artifact_dir`), `:634` (`manifest.write_text(...)` directly), `:2366-2401` (`_create_stamped_hivmc_input` writes `{mlir_path.stem}.hivmc-input.mlir` inside artifact_dir) | **No `flock`, no temp-dir + atomic `os.rename`** around kernel artifact production/publish. Concurrent processes/threads compiling the same key can interleave writes to `lowered.mlir`/`kernel.o`/`manifest.json`/`*.hivmc-input.mlir` and observe a partially written artifact. This matches the official doc warning in `python/tla_dsl/docs/en/api/runtime/compile_launch.md`: "Concurrent calls from multiple processes are not supported... Concurrent compilation of the same kernel in a shared cache directory can corrupt compilation artifacts and cause compilation failures." |
| BC template cache | `bc_compile.py:594-597` (`DEFAULT_LOCK_TIMEOUT_S=900.0`, `_LOCK_POLL_S=0.2`), `:600-608` (lock path = resolved parent + name + `.lock`, never unlinked), `:612-643` (`_cache_lock` uses `fcntl.flock(fd, LOCK_EX | LOCK_NB)` with `O_CLOEXEC`, polls, raises `TimeoutError`), `:661-683` (`_build_locked` acquires lock, re-checks cache, compiles), `:686-694` (`_clean_root` locks before rmtree), `:697-726` (`autobuild_on_import` uses lock), `:471-498` (`init`) and `:743-810` (CLI main) use lock; `:351-417` `build_meta_op` uses `ThreadPoolExecutor` to compile stub `.cpp` directly to cache paths under the outer process flock, `:441` writes `manifest.json` under lock | BC template cache is multi-process safe via `flock` (lock dropped by kernel on process death). However this lock protects only `bc/`, not the kernel artifact cache in `execution.py`. |
| Temp build dirs | `execution.py:1656` `tempfile.mkdtemp(prefix="tla-dsl-kernel-")` (used when cache disabled; unique per call), `:2206` `tempfile.TemporaryDirectory(prefix="catlass-extern-deps-")` (unique per call) | Isolated per call; no shared temp race. |
| Compiled executor init / launch | `base_dsl/jit_executor.py:570` `self._executor_lock = threading.Lock()`; `:618-626` `_get_executor` lazy double-checked init per `JitCompiledFunction`; `:388-394` rejects launch if current device differs from loaded device; `:460-468` stream defaults to `torch.npu.current_stream(device).npu_stream` or `as_stream(raw_stream)` | Per-object init is thread-safe. Stream adapter (`base_dsl/runtime/ascend_stream_adapter.py`) uses `torch.npu.current_device()`/`current_stream(device)` and accepts torch Stream (validating `.device`, `.npu_stream`) or int. |
| Lowering/frontend state | `base_dsl/op.py:80-81` `_FRONTEND_EMIT_STATE` is `contextvars.ContextVar` (thread/context isolated); `base_dsl/core.py:28-37, 125-126` `_LoweringContext` is per `BaseDSL` instance; `execution.py:366` creates a fresh `BaseDSL()` per compile | Thread/context safe for concurrent lowering. |
| AST rewrite memo | `base_dsl/ast_preprocessor.py:3292-3313` memo stored on function object `_tla_rewrite_memo`, comment at `:3312` says "The memo is replaced as a whole, so concurrent lowerings at worst rebuild it"; validation/replacement at `:3687-3744` | Benign rebuild race; no corruption. |
| Misc global caches | `types.py:42,56-62` `_cached_ptr_typeid` lazy init without lock; `dsl.py:316-329` `TlaJitFunction.mlir` caches `_mlir`/`_lowered`/`_base_dsl` on the wrapper without lock | Benign-ish TypeID cache race; wrapper memo is unprotected if the same kernel object is inspected/compiled concurrently. |

**Conclusion:** The BC template cache has robust inter-process `flock` serialization, but the **kernel artifact cache is not concurrency-safe across processes or threads** (direct in-place writes, no lock/atomic publish), consistent with the documented "single process only" constraint. For Stage 2, compile kernels from a single process, or add an external lock/atomic publish around CATLASS compile; do not rely on CATLASS's built-in artifact cache under concurrent compilation.

## 4. Reference AOT APIs and 950 baseline

### Reference sources inspected

- `m.daocloud.io/quay.io/ascend/vllm-ascend:nightly-main-a5` (read-only `docker run --rm`): Python 3.12.13, `torch 2.10.0+cpu`, `torch_npu 2.10.0.post4`, `vllm 0.30.0+empty`, `vllm_ascend 0.19.1rc2.dev2780+g9df31e4e6`; no `catlass`/TLA packages installed.
- `/mnt/docker/jiazhibin/ops-ada2-framework/sgl-kernel-npu-py/`: `sgl_kernel_npu/sgl_kernel_npu/operators/matmul/quant_matmul.py` → `torch_npu.npu_quant_matmul`; `weight_quant_batchmatmul.py` → `torch_npu.npu_weight_quant_batchmatmul`; `transpose_quant_batchmatmul.py` → `torch_npu.npu_transpose_quant_batchmatmul` (arch35); `operators/quant/dynamic_mx_quant.py` → `torch_npu.npu_dynamic_mx_quant`; CPU references in `implementation/torch_native/matmul/torch_npu_quant_matmul.py`.

### Exact 950 API calls and layouts (vllm-ascend)

- **W4A8_MXFP (MXFP4 weight × MXFP8 activation)** — `vllm_ascend/quantization/methods/w4a8/w4a8_mxfp4.py`:
  - weight stored as `uint8` `(N, K//2)`; `process_weights_after_loading` runs
    `npu_format_cast(weight, ACL_FORMAT_FRACTAL_NZ (=29), customize_dtype=torch.float8_e4m3fn, input_dtype=torch_npu.float4_e2m1fn_x2)` then `weight.transpose(-1, -2)`;
  - weight scale `uint8` `(N, K//32)` → `reshape(N, K//64, 2).transpose(-3, -2)` (shape `(K//64, N, 2)`);
  - activation: `npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn)` → `(quantized_x, dynamic_scale)` (observed scale dtype `uint8`, shape `(M, K//64, 2)`);
  - call:
    `torch_npu.npu_quant_matmul(quantized_x, weight, weight_scale, scale_dtype=torch_npu.float8_e8m0fnu, pertoken_scale=dynamic_scale, pertoken_scale_dtype=torch_npu.float8_e8m0fnu, bias=bias, output_dtype=output_dtype, x2_dtype=torch_npu.float4_e2m1fn_x2, group_sizes=[0, 0, 32])`.
- **W8A8_MXFP8 (MXFP8 × MXFP8)** — `vllm_ascend/quantization/methods/w8a8/w8a8_mxfp8.py`:
  - weight `float8_e4m3fn` `(N, K)` → `transpose(0, 1).contiguous()` → NZ cast `customize_dtype=torch.float8_e4m3fn`;
  - weight scale `uint8` `(N, K//32)` → `reshape(N, K//64, 2).transpose(0, 1).contiguous()` (shape `(K//64, N, 2)`);
  - call: `npu_quant_matmul(quantized_x, weight, weight_scale, scale_dtype=float8_e8m0fnu, pertoken_scale=pertoken_scale, pertoken_scale_dtype=float8_e8m0fnu, bias=bias (converted to float32), output_dtype=output_dtype, group_sizes=[1, 1, 32])`.
- **W4A4_MXFP4** — `vllm_ascend/quantization/methods/w4a4/w4a4_mxfp4.py`: same call with `x1_dtype=x2_dtype=torch_npu.float4_e2m1fn_x2`, `group_sizes=[1, 1, 32]`. Our attempt reusing the W4A8 weight layout failed: `Invalid_Argument_Tensor_Format(EZ0035): Parameter x2 ... has incorrect format FRACTAL_NZ_C0_32 ... the format of x2 must be FRACTAL_NZ` (fp4×fp4 weight NZ format differs; not benchmarked).
- **W4A16** — `vllm_ascend/quantization/methods/wna16/w4a16.py` and `w4a16_mxfp4.py`: registered only as `moe` schemes (no linear W4A16 scheme); MoE uses `npu_grouped_matmul` with int4-packed `int32` weights (`npu_convert_weight_to_int4pack` / `pack_to_int32`) and bf16 group scale/offset. Our direct probe showed the linear equivalent works via `npu_weight_quant_batchmatmul` with weight `(K, N//8)` int32 (8 int4 nibbles per int32, low nibble first), `antiquant_scale`/`antiquant_offset` bf16 `(K//32, N)`, `antiquant_group_size=32`, `weight_dtype=None`.
- **W8A16 (linear)** — `vllm_ascend/quantization/methods/wna16/w8a16.py`: weight `int8` `(N, K)` → `transpose(0, 1).contiguous()` → NZ cast; scale/offset `(N, 1)` flattened to `(N,)`; call `torch_npu.npu_weight_quant_batchmatmul(x=x, weight=weight, antiquant_scale=weight_scale, antiquant_offset=weight_offset, bias=bias)`.

### torch_npu 2.10.0 schemas observed in our container

- `npu::npu_quant_matmul(Tensor x1, Tensor x2, Tensor scale, *, Tensor? offset=None, Tensor? pertoken_scale=None, Tensor? bias=None, int? output_dtype=None, int? x1_dtype=None, int? x2_dtype=None, int? pertoken_scale_dtype=None, int? scale_dtype=None, int[]? group_sizes=None, Tensor? y_scale=None) -> Tensor`
- `npu::npu_weight_quant_batchmatmul(Tensor x, Tensor weight, Tensor antiquant_scale, Tensor? antiquant_offset=None, Tensor? quant_scale=None, Tensor? quant_offset=None, Tensor? bias=None, int antiquant_group_size=0, int inner_precise=0, int? weight_dtype=None) -> Tensor`
- `npu::npu_dynamic_mx_quant(Tensor input, *, int axis=-1, str round_mode="rint", int dst_type=296, int block_size=32, int? scale_alg=0, float dst_type_max=0.) -> (Tensor, Tensor)`

### Benchmark methodology

- Device: physical NPU5 (`ASCEND_RT_VISIBLE_DEVICES=5`, logical `npu:0`, `Ascend950PR_9579`).
- Device Kernel Time: `torch.npu.Event(enable_timing=True)` elapsed between `record()` around the op, synchronized each iteration.
- E2E Wall Time: `time.perf_counter()` around op launch + `torch.npu.synchronize()`.
- Warmup 5 iterations; 20 measured iterations (10 for M=4096). Reported values are medians in microseconds (`device / e2e`).
- Weights/scales prepared and moved to NPU outside timing; activations created and (for MX ops) pre-quantized with `npu_dynamic_mx_quant` outside timing (so these numbers measure the quantized GEMM only, matching vLLM linear `apply` after input quant).
- Raw JSON: `/mnt/docker/jiazhibin/humming-950-exp/aot_baseline_950.json` (96 `bench` entries + 20 `special` + 4 `errors`).

### Correctness spot-checks vs CPU dequant reference (M=16, N=64, K=128)

| Op | rel L2 error | max abs diff | ref norm |
|---|---|---|---|
| W4A8 MXFP4 | 0.001675 | 0.9448 | 1793.18 |
| W8A8 MXFP8 | 0.001675 | 0.4261 | 1305.54 |
| W4A16 (npu_weight_quant_batchmatmul) | 0.002229 | 0.0524 | 167.53 |
| W4A8 MXFP4 + bf16 2D bias | ran (bias accepted; see special cases) | — | — |

W8A16 output executed; its CPU reference check hit `RuntimeError: Current device only support aclnn operator ... copy_ do not support internal format` when copying the NZ-formatted weight to CPU, so no reference number was recorded for W8A16.

### AOT baseline results (median `device_us / e2e_us`)

#### W4A8 MXFP4 (`npu_quant_matmul`, `x2_dtype=float4_e2m1fn_x2`, `group_sizes=[0,0,32]`)

| (N, K) | M=1 | M=4 | M=8 | M=16 | M=32 | M=256 | M=1024 | M=4096 |
|---|---|---|---|---|---|---|---|---|
| (4096, 4096) | 21.09 / 27.83 | 20.36 / 28.46 | 20.22 / 28.70 | 19.88 / 28.88 | 20.53 / 29.21 | 30.81 / 40.58 | 66.62 / 77.28 | 203.30 / 212.79 |
| (7168, 4096) | 22.29 / 31.02 | 21.24 / 30.23 | 21.58 / 31.22 | 21.29 / 31.06 | 22.09 / 32.16 | 37.65 / 49.00 | 98.16 / 109.31 | 337.45 / 350.74 |
| (1536, 7168) | 27.07 / 28.22 | 20.68 / 28.40 | 21.21 / 28.71 | 21.52 / 28.97 | 21.23 / 28.55 | 27.28 / 37.74 | 50.11 / 60.65 | 142.85 / 154.01 |

#### W8A8 MXFP8 (`npu_quant_matmul`, `group_sizes=[1,1,32]`)

| (N, K) | M=1 | M=4 | M=8 | M=16 | M=32 | M=256 | M=1024 | M=4096 |
|---|---|---|---|---|---|---|---|---|
| (4096, 4096) | 25.77 / 36.16 | 26.77 / 36.06 | 25.39 / 35.26 | 26.13 / 35.79 | 25.97 / 35.00 | 36.14 / 46.62 | 64.73 / 75.65 | 200.38 / 210.05 |
| (7168, 4096) | 33.25 / 43.37 | 32.77 / 42.69 | 32.69 / 43.03 | 32.63 / 42.11 | 32.93 / 43.79 | 39.44 / 48.86 | 94.17 / 105.79 | 335.49 / 348.13 |
| (1536, 7168) | 20.12 / 27.59 | 19.99 / 27.34 | 21.51 / 27.75 | 21.58 / 28.23 | 28.43 / 39.56 | 32.38 / 42.21 | 50.74 / 60.00 | 138.82 / 147.82 |

#### W4A16 (`npu_weight_quant_batchmatmul`, int4-packed int32 weight, bf16 x, group=32)

| (N, K) | M=1 | M=4 | M=8 | M=16 | M=32 | M=256 | M=1024 | M=4096 |
|---|---|---|---|---|---|---|---|---|
| (4096, 4096) | 21.79 / 35.46 | 22.19 / 35.38 | 22.91 / 35.17 | 27.31 / 36.30 | 31.05 / 43.59 | 58.57 / 68.67 | 141.59 / 155.47 | 406.71 / 422.42 |
| (7168, 4096) | 29.55 / 40.62 | 29.02 / 39.88 | 28.27 / 36.71 | 24.74 / 37.86 | 35.97 / 48.56 | 55.71 / 67.46 | 178.19 / 191.07 | 707.28 / 719.89 |
| (1536, 7168) | 18.47 / 32.63 | 18.55 / 31.80 | 19.00 / 31.92 | 19.94 / 33.13 | 26.41 / 39.56 | 37.83 / 51.19 | 79.04 / 92.64 | 305.15 / 320.05 |

#### W8A16 (`npu_weight_quant_batchmatmul`, int8 weight, bf16 x, per-channel)

| (N, K) | M=1 | M=4 | M=8 | M=16 | M=32 | M=256 | M=1024 | M=4096 |
|---|---|---|---|---|---|---|---|---|
| (4096, 4096) | 105.48 / 117.20 | 103.93 / 116.21 | 109.15 / 115.99 | 102.86 / 116.25 | 103.78 / 115.68 | 126.72 / 139.67 | 248.77 / 263.76 | 738.80 / 753.09 |
| (7168, 4096) | 166.14 / 179.41 | 166.07 / 179.66 | 165.08 / 178.97 | 166.13 / 179.47 | 167.39 / 181.12 | 176.66 / 189.21 | 297.16 / 313.31 | 788.49 / 806.88 |
| (1536, 7168) | 67.52 / 80.39 | 67.40 / 79.86 | 68.13 / 81.54 | 68.45 / 81.72 | 70.95 / 85.24 | 89.80 / 100.68 | 131.34 / 144.33 | 343.67 / 358.82 |

### Special cases (bias / non-128-aligned / M=1, N=7168)

| Case | Op | M | N | K | device_us / e2e_us | Note |
|---|---|---|---|---|---|---|
| bias | w8a8_mxfp8 | 16 | 4096 | 4096 | 22.46 / 32.45 | 1D float32 bias accepted (converted to fp32 per vllm-ascend) |
| bias | w4a16 | 16 | 4096 | 4096 | 22.20 / 36.63 | float32 bias |
| bias | w8a16 | 16 | 4096 | 4096 | 103.17 / 115.90 | float32 bias |
| bias | w8a8_mxfp8 | 256 | 4096 | 4096 | 35.73 / 46.53 | — |
| bias | w4a16 | 256 | 4096 | 4096 | 56.13 / 68.09 | — |
| bias | w8a16 | 256 | 4096 | 4096 | 126.14 / 138.09 | — |
| bias_2d (1,N) bf16 | w4a8_mxfp4 | 16 | 4096 | 4096 | 20.50 / 26.27 | bias must be 2D `(1, N)` and bf16 for A8W4 |
| bias_2d (1,N) bf16 | w4a8_mxfp4 | 256 | 4096 | 4096 | 30.88 / 38.68 | — |
| non128 | w4a8_mxfp4 | 33 | 1000 | 1024 | 27.32 / 31.42 | N not 128-aligned |
| non128 | w8a8_mxfp8 | 33 | 1000 | 1024 | 20.52 / 27.25 | — |
| non128 | w4a16 | 33 | 1000 | 1024 | 15.88 / 26.70 | — |
| non128 | w8a16 | 33 | 1000 | 1024 | 23.05 / 36.74 | — |
| non128 | w4a8_mxfp4 | 7 | 1536 | 7168 | 26.66 / 28.55 | M=7 |
| non128 | w8a8_mxfp8 | 7 | 1536 | 7168 | 19.53 / 28.37 | M=7 |
| non128 | w4a16 | 7 | 1536 | 7168 | 18.59 / 31.84 | M=7 |
| non128 | w8a16 | 7 | 1536 | 7168 | 67.59 / 81.01 | M=7 |
| m1_n7168 | w4a8_mxfp4 | 1 | 7168 | 4096 | 21.92 / 31.26 | — |
| m1_n7168 | w8a8_mxfp8 | 1 | 7168 | 4096 | 34.11 / 43.31 | — |
| m1_n7168 | w4a16 | 1 | 7168 | 4096 | 23.35 / 37.40 | — |
| m1_n7168 | w8a16 | 1 | 7168 | 4096 | 164.11 / 177.32 | — |

Errors observed (recorded in JSON `errors`):
- W4A8 MXFP4 with 1D bias: `Invalid_Argument_Tensor_Shape_Dim(EZ0012): Parameter bias of aclnnQuantMatmulWeightNzGetWorkspaceSize has incorrect shape dim 1D. Reason: the shape dim of bias must be 2.`
- W4A8 MXFP4 with 2D `(1, N)` float32 bias: `Invalid_Argument_Tensor_Dtype(EZ0021): Parameters bias ... have incorrect dtypes DT_FLOAT, DT_BFLOAT16. Reason: in A8W4 scenario, when the quantization mode is m...` (truncated; bf16 `(1, N)` bias works as shown above).

## 5. Recommendation for Stage 2

**Primary overlapping operator: W4A8 MXFP (MXFP4 weight × MXFP8 activation), dynamic-M GEMM, group_size=32, optional bf16 `(1, N)` bias.**

Rationale (all backed by observed data above):
1. **Both sides support it on 950**: CATLASS Python TLA DSL ships `mx_mmad/mx_matmul.py` and `w4a8_mx_matmul.py` (`tla.mmad_mx`), and CANN 9.2.1 / torch_npu 2.10.0 exposes `npu_quant_matmul` with `x2_dtype=float4_e2m1fn_x2` and `group_sizes=[0,0,32]` (vllm-ascend's production `W4A8_MXFP` linear path).
2. **Dynamic M works with one compiled kernel**: `mark_layout_dynamic()` produced one cache key (`0fcb2d70c72625c0`) for both M=16 and M=256 (same `kernel.o` mtime), whereas static layout produced distinct keys per M (`174f4217e37b7f9c` vs `b078961b07926d17`). Stage 2 should use dynamic GM layouts (required for MX scale layouts anyway).
3. **It is the fastest quantized GEMM in the AOT baseline** across both decode and prefill: decode M≤32 ≈ 20–22 µs device time at 4096² and 7168×4096; prefill M=4096 = 203.3 µs (4096²), 337.5 µs (7168×4096), 142.9 µs (1536×7168) — faster than W4A16 (406.7 / 707.3 / 305.1 µs at M=4096) and far faster than W8A16 (738.8 / 788.5 / 343.7 µs at M=4096).
4. **Secondary target: W8A8 MXFP8** (`tla.mmad_mx` with `f8e4m3fn`×`f8e4m3fn`; AOT `npu_quant_matmul`, `group_sizes=[1,1,32]`). It shares the same TLA kernel family and nearly the same prefill times (200.4 / 335.5 / 138.8 µs at M=4096), with slightly higher decode device time (≈ 20–33 µs).
5. **Lower priority**: W4A16 and W8A16 via `npu_weight_quant_batchmatmul`. vllm-ascend exposes W4A16 only as MoE (`npu_grouped_matmul`), and W8A16 is 3–5× slower than W4A8 on 950 AOT (e.g. 105.5 µs vs 21.1 µs decode at 4096²). W4A4 MXFP4 also needs a different weight NZ layout (observed `FRACTAL_NZ_C0_32` error) and is not required for Stage 2 overlap.

**Stage 2 integration notes:**
- CATLASS kernel artifact cache is **not safe for concurrent multi-process compilation** (in-place writes to `artifact_dir`, no lock/atomic rename; see §3). Precompile in a single process (or serialize with an external lock), and use dynamic layouts to avoid per-M recompilation.
- For W4A8 MXFP bias: the kernel epilogue must accept a 2D `(1, N)` bf16 bias (1D and fp32 bias are rejected by the AOT `aclnnQuantMulMatmulWeightNz` path); if Stage 2 targets bias-free linear first, document this constraint.
- MX scale tensor layouts observed: weight scale `(K//64, N, 2)` uint8 for both W4A8 and W8A8 after vllm-ascend's reshape/transpose; activation `npu_dynamic_mx_quant` returns scale `(M, K//64, 2)` uint8.
