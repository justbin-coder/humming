"""Ascend 950 W4A4 MXFP4 (MXFP4 weight x MXFP4 activation) CATLASS Python TLA DSL runner.

Features:
- Pure-Cube (`vec=0`) microscaled FP4 E2M1 x FP4 E2M1 (`E8M0, gs=32`) kernels with ZERO Vector
  AIV overhead and offline `nZ` FP4 weight pre-packing (`REGISTER_GM_TO_L1(nZ, nZ, float4_e2m1x2_t)`).
- Single-wave Decode (`16x160`, `16x256`, `16x64`) achieving `1.55x-3.27x` speedup over CANN 9.2.1 AOT.
- Balanced On-The-Fly AL1-Full-Load (`128x256`, L0C Ping-Pong) & Pure Bidirectional `unit_flag=3`
  (`256x256`) on Large-Prefill (`0.95x-0.98x` of CANN AOT; `1.01x-1.27x` on Mid-Prefill `M=256`).
- Direct ACL Fast-Launch (`acl.rt.launch_kernel_with_host_args`) with thread-local ABI buffers
  and `_npu_getCurrentRawStream(dev)` task-queue draining.
- Thread-safe and multi-process-safe compilation via `SafeCatlassCompileCache`.
- Registered as a native PyTorch `PrivateUse1` custom op (`humming::npu_w4a4_mxfp4_gemm`) with
  `_register_fake` for `FakeTensor` and NPUGraph capture compatibility.
"""

from __future__ import annotations

import ctypes
import hashlib
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch._subclasses.fake_tensor import FakeTensor

from humming_npu.cache import SafeCatlassCompileCache, compute_cache_key, get_toolchain_version
from humming_npu.transform.w4a4_mxfp4 import pack_fp4_weight_to_nz
from humming_npu.tune.heuristics_950 import select_w4a4_tiling_for_m

MX_SCALE_GROUP_NUM = 32
_NPU_ARCH_OPTION = "--npu-arch 3510"
_W4A4_OP_REGISTERED = False
_CACHE = SafeCatlassCompileCache()

_KERNEL_HANDLES: dict[tuple[Any, ...], Any] = {}
_HANDLE_LOCK = threading.Lock()
_SOURCE_DIGEST: str | None = None
_TLS = threading.local()


@dataclass
class _FastLaunchPlan:
    fn_handle: int
    dyn_cfg: list[dict[str, int]]
    host_len: int
    u64_arr: Any
    buf_addr: int
    ptr_slots: tuple[tuple[int, int], ...]
    has_bias: bool


def get_w4a4_compile_cache(cache_root: Path | str | None = None) -> SafeCatlassCompileCache:
    if cache_root is not None:
        return SafeCatlassCompileCache(cache_root=cache_root)
    return _CACHE


def set_default_w4a4_compile_cache(cache_root: Path | str | None = None) -> SafeCatlassCompileCache:
    global _CACHE
    _CACHE = SafeCatlassCompileCache(cache_root=cache_root)
    with _HANDLE_LOCK:
        _KERNEL_HANDLES.clear()
    if hasattr(_TLS, "plans"):
        _TLS.plans.clear()
    return _CACHE


def _get_tla_kernels() -> tuple[Any, Any, Any, Any, Any, str]:
    global _SOURCE_DIGEST
    from humming_npu.kernels import _w4a4_tla_defs as defs  # noqa: PLC0415

    if _SOURCE_DIGEST is None:
        src_bytes = Path(defs.__file__).read_bytes()
        _SOURCE_DIGEST = hashlib.sha256(src_bytes).hexdigest()[:16]
    return (
        defs.W4A4Tiling,
        defs.W4A4AL1BalTiling,
        defs.w4a4_mx_matmul_kernel,
        defs.w4a4_mx_matmul_bias_kernel,
        defs.w4a4_al1_bal_kernel,
        _SOURCE_DIGEST,
    )


def _wrap_tla_tensors(
    a_u8: torch.Tensor,
    b_nz_1d: torch.Tensor,
    sa_u8: torch.Tensor,
    sb_col_i8: torch.Tensor,
    c_out: torch.Tensor,
    *,
    n_eff: int,
    k_eff: int,
    bias_f32: torch.Tensor | None = None,
) -> tuple[Any, ...]:
    import catlass.tla as tla  # noqa: PLC0415
    from catlass.tla.runtime import from_dlpack  # noqa: PLC0415

    m = a_u8.shape[0]
    sk = k_eff // MX_SCALE_GROUP_NUM

    base = [
        from_dlpack(
            a_u8,
            layout_tag=tla.arch.RowMajor,
            origin_shape=(m, k_eff),
            element_type=tla.Float4E2M1,
        ).mark_layout_dynamic(),
        from_dlpack(
            b_nz_1d,
            layout_tag=tla.arch.nZ,
            origin_shape=(k_eff, n_eff),
            element_type=tla.Float4E2M1,
        ).mark_layout_dynamic(),
        from_dlpack(
            sa_u8,
            layout_tag=tla.arch.RowMajorMxScaleA,
            origin_shape=(m, sk),
            element_type=tla.Float8E8M0,
        ).mark_layout_dynamic(),
        from_dlpack(
            sb_col_i8,
            layout_tag=tla.arch.ColMajorMxScaleB,
            origin_shape=(sk, n_eff),
            element_type=tla.Float8E8M0,
        ).mark_layout_dynamic(),
    ]
    if bias_f32 is not None:
        base.append(
            from_dlpack(
                bias_f32,
                layout_tag=tla.arch.VectorLayout,
                origin_shape=(n_eff,),
                element_type=tla.Float32,
            ).mark_layout_dynamic()
        )
    base.append(from_dlpack(c_out, layout_tag=tla.arch.RowMajor).mark_layout_dynamic())
    return tuple(base)


def _get_tls_plans() -> dict[tuple[Any, ...], _FastLaunchPlan | None]:
    plans = getattr(_TLS, "plans", None)
    if plans is None:
        plans = {}
        _TLS.plans = plans
    return plans


def _build_fast_launch_plan(
    artifact: Any,
    wrapped: tuple[Any, ...],
    tensors: tuple[torch.Tensor, ...],
    has_bias: bool,
) -> _FastLaunchPlan | None:
    ex = getattr(artifact, "_executor", None)
    if ex is None:
        return None
    fn_handle = getattr(ex, "function_handle", None)
    jit_module = getattr(ex, "jit_module", None)
    if fn_handle is None or jit_module is None:
        return None
    print_cfg = getattr(jit_module, "print_config", None)
    if print_cfg is not None and (
        getattr(print_cfg, "uses_scalar_print", False)
        or getattr(print_cfg, "uses_tensor_print", False)
        or getattr(print_cfg, "print_argument_layout", None)
    ):
        return None
    try:
        payload = jit_module.execution_args.generate_launch_payload(wrapped)
    except Exception:
        return None
    if not payload or (len(payload) % 8) != 0:
        return None

    n_u64 = len(payload) // 8
    u64_arr = (ctypes.c_uint64 * n_u64).from_buffer_copy(payload)
    ptr_slots: list[tuple[int, int]] = []
    search_start = 0
    for t in tensors:
        ptr = int(t.data_ptr())
        found: tuple[int, int] | None = None
        for idx in range(search_start, n_u64 - 1):
            if int(u64_arr[idx]) == ptr and int(u64_arr[idx + 1]) == ptr:
                found = (idx, idx + 1)
                search_start = idx + 2
                break
        if found is None:
            return None
        ptr_slots.append(found)

    dyn_ubuf = int(getattr(jit_module, "dyn_ubuf_bytes", 0) or 0)
    dyn_cfg = [{"id": 2, "value": dyn_ubuf}] if dyn_ubuf > 0 else []
    return _FastLaunchPlan(
        fn_handle=int(fn_handle),
        dyn_cfg=dyn_cfg,
        host_len=len(payload),
        u64_arr=u64_arr,
        buf_addr=ctypes.addressof(u64_arr),
        ptr_slots=tuple(ptr_slots),
        has_bias=has_bias,
    )


def _fast_acl_launch(
    plan: _FastLaunchPlan,
    tensors: tuple[torch.Tensor, ...],
    launch_blocks: int,
    dev_idx: int,
) -> bool:
    import acl  # noqa: PLC0415
    import torch_npu  # noqa: PLC0415

    stream_ptr = int(torch_npu._C._npu_getCurrentRawStream(dev_idx))
    arr = plan.u64_arr
    for (i0, i1), t in zip(plan.ptr_slots, tensors):
        p = int(t.data_ptr())
        arr[i0] = p
        arr[i1] = p
    ret = acl.rt.launch_kernel_with_host_args(
        plan.fn_handle,
        int(launch_blocks),
        stream_ptr,
        plan.dyn_cfg,
        plan.buf_addr,
        plan.host_len,
        [],
        0,
    )
    if ret != 0:
        raise RuntimeError(f"acl.rt.launch_kernel_with_host_args failed with error code {ret}")
    return True


def compile_w4a4_mxfp4_kernel(
    *,
    a_u8: torch.Tensor,
    b_nz_1d: torch.Tensor,
    sa_u8: torch.Tensor,
    sb_col_i8: torch.Tensor,
    c_out: torch.Tensor,
    n_eff: int,
    k_eff: int,
    bias_f32: torch.Tensor | None = None,
    tm: int = 256,
    tn: int = 256,
    tk: int = 512,
    l0_tk: int = 256,
    swizzle_m: int = 8,
    swizzle_dir: int = 0,
    scale_k_mult: int = 8,
    tail_split_m: int = 1,
    l0c_stages: int = 1,
    cross_preload: int = 1,
    use_fix_flag: int = 0,
    kernel_mode: str = "standard",
    cache: SafeCatlassCompileCache | None = None,
    force_recompile: bool = False,
) -> tuple[Any, str, str]:
    """Thread-safe & multi-process-safe compile-or-load of the W4A4 MXFP4 CATLASS TLA kernel."""
    import catlass.tla as tla  # noqa: PLC0415

    has_bias = bias_f32 is not None
    if has_bias:
        kernel_mode = "standard"

    if kernel_mode == "al1_bal":
        tm, tn, tk, l0_tk = 128, 256, 512, 256
    else:
        while l0_tk > 64 and (tm * l0_tk > 65536 or l0_tk * tn > 65536):
            l0_tk //= 2
        if 2 * tm * tn * 4 > 256 * 1024:
            l0c_stages = 1
        sk = tk // MX_SCALE_GROUP_NUM
        l1_ab = 2 * (tm * tk // 2 + tk * tn // 2)
        max_sm = max(1, (480 * 1024 - l1_ab) // max(2 * (tm + tn) * sk, 1))
        scale_k_mult = max(1, min(scale_k_mult, max_sm))

    active_cache = cache or _CACHE
    out_dtype_str = str(c_out.dtype).removeprefix("torch.")
    handle_key = (
        str(active_cache.cache_root),
        kernel_mode,
        tm,
        tn,
        tk,
        l0_tk,
        swizzle_m,
        swizzle_dir,
        scale_k_mult,
        tail_split_m,
        l0c_stages,
        cross_preload,
        use_fix_flag,
        n_eff,
        k_eff,
        int(has_bias),
        out_dtype_str,
    )
    if not force_recompile:
        with _HANDLE_LOCK:
            cached = _KERNEL_HANDLES.get(handle_key)
        if cached is not None:
            artifact, ckey = cached
            return artifact, ckey, "memory_hit"

    W4A4Tiling, W4A4AL1BalTiling, k_std, k_bias, k_al1, source_digest = _get_tla_kernels()
    if kernel_mode == "al1_bal":
        kernel_fn = k_al1
        tiling = W4A4AL1BalTiling(tm=tm, tn=tn, tk=tk, l0_tk=l0_tk, static_n=n_eff, static_k=k_eff)
        sig = f"ascend950:w4a4_al1_bal_v1:out={out_dtype_str}:tm={tm}:tn={tn}:tk={tk}:l0tk={l0_tk}:sn={n_eff}:sk={k_eff}"
    else:
        kernel_fn = k_bias if has_bias else k_std
        tiling = W4A4Tiling(
            tm=tm,
            tn=tn,
            tk=tk,
            l0_tk=l0_tk,
            swizzle_m=swizzle_m,
            swizzle_dir=swizzle_dir,
            scale_k_mult=scale_k_mult,
            tail_split_m=tail_split_m,
            l0c_stages=l0c_stages,
            cross_preload=cross_preload,
            use_fix_flag=use_fix_flag,
            static_n=n_eff,
            static_k=k_eff,
        )
        sig = (
            f"ascend950:w4a4_std_v1:out={out_dtype_str}:tm={tm}:tn={tn}:tk={tk}:l0tk={l0_tk}:"
            f"sw={swizzle_m}:swd={swizzle_dir}:sm={scale_k_mult}:ts={tail_split_m}:"
            f"l0c={l0c_stages}:cp={cross_preload}:uf={use_fix_flag}:sn={n_eff}:sk={k_eff}"
        )

    key = compute_cache_key(
        extra_signature=sig,
        toolchain_version=get_toolchain_version(),
        compile_options=_NPU_ARCH_OPTION,
        post_hook_id="bias_c2" if has_bias else kernel_mode,
        source_digest=source_digest,
    )

    def _do_compile() -> Any:
        wrapped = _wrap_tla_tensors(
            a_u8, b_nz_1d, sa_u8, sb_col_i8, c_out, n_eff=n_eff, k_eff=k_eff, bias_f32=bias_f32
        )
        return tla.compile(kernel_fn, *wrapped, tiling, options=_NPU_ARCH_OPTION)

    artifact, status = active_cache.compile_or_load(
        key=key,
        compile_fn=_do_compile,
        metadata={
            "kernel_mode": kernel_mode,
            "tm": tm,
            "tn": tn,
            "tk": tk,
            "l0_tk": l0_tk,
            "n_eff": n_eff,
            "k_eff": k_eff,
            "has_bias": has_bias,
            "out_dtype": out_dtype_str,
        },
        force_recompile=force_recompile,
    )
    with _HANDLE_LOCK:
        _KERNEL_HANDLES[handle_key] = (artifact, key)
    return artifact, key, status


def _round_up(val: int, align: int) -> int:
    return (val + align - 1) // align * align


def run_w4a4_mxfp4_tla(
    *,
    inputs: torch.Tensor,
    input_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    outputs: torch.Tensor | None = None,
    output_dtype: torch.dtype = torch.bfloat16,
    tm: int = 0,
    tn: int = 0,
    tk: int = 0,
    l0_tk: int = 0,
    block_num: int = 28,
    swizzle_m: int = 0,
    swizzle_dir: int = -1,
    scale_k_mult: int = 0,
    tail_split_m: int = 0,
    l0c_stages: int = 0,
    cross_preload: int = -1,
    use_fix_flag: int = -1,
    kernel_mode: str = "",
    weight_is_nz: bool = True,
    use_fast_launch: bool = True,
    cache: SafeCatlassCompileCache | None = None,
) -> torch.Tensor:
    """Execute Ascend 950 Pure-Cube W4A4 MXFP4 GEMM via offline-nZ CATLASS Python TLA DSL."""
    m = inputs.shape[0]
    a_u8 = inputs.view(torch.uint8) if inputs.dtype != torch.uint8 else inputs
    if a_u8.ndim != 2:
        a_u8 = a_u8.reshape(m, -1)
    if not a_u8.is_contiguous():
        a_u8 = a_u8.contiguous()
    k = a_u8.shape[1] * 2
    sk = k // MX_SCALE_GROUP_NUM

    n_from_scale = weight_scale.numel() // sk
    n_pad16 = _round_up(n_from_scale, 16)
    k_pad64 = _round_up(k, 64)
    k1 = k_pad64 // 64
    n1 = n_pad16 // 16

    if weight_is_nz and weight.dtype in (torch.int8, torch.uint8):
        if weight.ndim == 2 and weight.shape == (k1, n1 * 512):
            b_nz_2d = weight.view(torch.int8) if weight.dtype != torch.int8 else weight
            if not b_nz_2d.is_contiguous():
                b_nz_2d = b_nz_2d.contiguous()
            n = n_from_scale
        elif weight.ndim == 1 and weight.numel() == k1 * n1 * 512:
            b_nz_2d = weight.view(torch.int8).contiguous().reshape(k1, n1 * 512)
            n = n_from_scale
        else:
            b_nz_2d = pack_fp4_weight_to_nz(weight)
            n = weight.shape[0]
    else:
        w_src = weight.contiguous().view(torch.int8).reshape(n_from_scale, k // 2) if weight.dtype == torch.int32 else weight
        b_nz_2d = pack_fp4_weight_to_nz(w_src)
        n = n_from_scale

    if tm <= 0 or tn <= 0 or tk <= 0:
        cfg = select_w4a4_tiling_for_m(m, n, k, has_bias=(bias is not None))
        tm = tm or int(cfg["tm"])
        tn = tn or int(cfg["tn"])
        tk = tk or int(cfg["tk"])
        if l0_tk <= 0:
            l0_tk = int(cfg.get("l0_tk", 256))
        if swizzle_m <= 0:
            swizzle_m = int(cfg.get("swizzle_m", 8))
        if swizzle_dir < 0:
            swizzle_dir = int(cfg.get("swizzle_dir", 0))
        if scale_k_mult <= 0:
            scale_k_mult = int(cfg.get("scale_k_mult", 8))
        if tail_split_m <= 0:
            tail_split_m = int(cfg.get("tail_split_m", 1))
        if l0c_stages <= 0:
            l0c_stages = int(cfg.get("l0c_stages", 1))
        if cross_preload < 0:
            cross_preload = int(cfg.get("cross_preload", 1))
        if use_fix_flag < 0:
            use_fix_flag = int(cfg.get("use_fix_flag", 0))
        if not kernel_mode:
            kernel_mode = str(cfg.get("kernel_mode", "standard"))
    else:
        if l0_tk <= 0:
            l0_tk = min(tk, 256)
        if swizzle_m <= 0:
            swizzle_m = 8
        if swizzle_dir < 0:
            swizzle_dir = 0
        if scale_k_mult <= 0:
            scale_k_mult = max(1, min(8, (k + tk - 1) // tk))
        if tail_split_m <= 0:
            tail_split_m = 1
        if l0c_stages <= 0:
            l0c_stages = 1
        if cross_preload < 0:
            cross_preload = 1
        if use_fix_flag < 0:
            use_fix_flag = 0
        if not kernel_mode:
            kernel_mode = "standard"

    if bias is not None:
        kernel_mode = "standard"

    sa_u8 = input_scale.view(torch.uint8)
    if sa_u8.shape != (m, sk):
        sa_u8 = sa_u8.reshape(m, sk)
    if not sa_u8.is_contiguous():
        sa_u8 = sa_u8.contiguous()

    ws_i8 = weight_scale.view(torch.int8) if weight_scale.dtype != torch.int8 else weight_scale
    if ws_i8.shape == (n, sk):
        sb_col_i8 = (ws_i8 if ws_i8.is_contiguous() else ws_i8.contiguous()).transpose(0, 1)
    elif ws_i8.shape == (sk, n):
        sb_col_i8 = ws_i8 if ws_i8.transpose(0, 1).is_contiguous() else ws_i8.transpose(0, 1).contiguous().transpose(0, 1)
    else:
        sb_col_i8 = ws_i8.reshape(n, sk).contiguous().transpose(0, 1)

    # Zero-pad N whenever N % 16 == 0 (including single-wave tn=160 on N=4096!);
    # pad N cleanly to tn only when N % 16 != 0 (e.g. N=1000) so nZ & scale DMA stay 32B-aligned.
    k_align = max(tk, 64)
    pad_k = _round_up(k, k_align) - k
    pad_n = 0 if (n % 16 == 0) else (_round_up(n, tn) - n)
    n_eff = n + pad_n
    k_eff = k + pad_k
    sk_eff = k_eff // MX_SCALE_GROUP_NUM

    if pad_k > 0:
        a_u8 = torch.nn.functional.pad(a_u8, (0, pad_k // 2), value=0)
        k1_eff = k_eff // 64
        if k1_eff > k1:
            b_nz_2d = torch.nn.functional.pad(b_nz_2d, (0, 0, 0, k1_eff - k1), value=0)
        sa_u8 = torch.nn.functional.pad(sa_u8, (0, sk_eff - sk), value=127)
        sb_n_k = torch.nn.functional.pad(sb_col_i8.transpose(0, 1).contiguous(), (0, sk_eff - sk), value=127)
        sb_col_i8 = sb_n_k.transpose(0, 1)

    if pad_n > 0:
        n1_eff = n_eff // 16
        if n1_eff > n1:
            b_nz_2d = torch.nn.functional.pad(b_nz_2d, (0, (n1_eff - n1) * 512), value=0)
        sb_n_k = torch.nn.functional.pad(sb_col_i8.transpose(0, 1).contiguous(), (0, 0, 0, pad_n), value=127)
        sb_col_i8 = sb_n_k.transpose(0, 1)

    b_nz_1d = b_nz_2d.reshape(-1)

    has_bias = bias is not None
    bias_f32: torch.Tensor | None = None
    if has_bias:
        b1d = bias.squeeze(0) if (bias.ndim == 2 and bias.shape[0] == 1) else bias
        bias_f32 = b1d if (b1d.dtype == torch.float32 and b1d.is_contiguous()) else b1d.to(torch.float32).contiguous()
        if pad_n > 0:
            bias_f32 = torch.nn.functional.pad(bias_f32, (0, pad_n), value=0.0)

    need_crop = pad_n > 0
    if outputs is not None and not need_crop and outputs.dtype == output_dtype and outputs.is_contiguous():
        c_buf = outputs
    else:
        c_buf = torch.empty((m, n_eff), dtype=output_dtype, device=inputs.device)

    artifact, ckey, _ = compile_w4a4_mxfp4_kernel(
        a_u8=a_u8,
        b_nz_1d=b_nz_1d,
        sa_u8=sa_u8,
        sb_col_i8=sb_col_i8,
        c_out=c_buf,
        n_eff=n_eff,
        k_eff=k_eff,
        bias_f32=bias_f32,
        tm=tm,
        tn=tn,
        tk=tk,
        l0_tk=l0_tk,
        swizzle_m=swizzle_m,
        swizzle_dir=swizzle_dir,
        scale_k_mult=scale_k_mult,
        tail_split_m=tail_split_m,
        l0c_stages=l0c_stages,
        cross_preload=cross_preload,
        use_fix_flag=use_fix_flag,
        kernel_mode=kernel_mode,
        cache=cache,
    )

    grid_m = (m + tm - 1) // tm
    grid_n = (n_eff + tn - 1) // tn
    total_blocks = grid_m * grid_n
    launch_blocks = max(1, min(total_blocks, block_num))
    dev_idx = inputs.device.index if inputs.device.index is not None else int(torch.npu.current_device())

    if has_bias:
        tensor_tuple: tuple[torch.Tensor, ...] = (a_u8, b_nz_1d, sa_u8, sb_col_i8, bias_f32, c_buf)  # type: ignore[assignment]
    else:
        tensor_tuple = (a_u8, b_nz_1d, sa_u8, sb_col_i8, c_buf)

    if use_fast_launch:
        plans = _get_tls_plans()
        plan_key = (ckey, dev_idx, m, n_eff, k_eff, int(has_bias))
        plan = plans.get(plan_key)
        if plan is not None:
            _fast_acl_launch(plan, tensor_tuple, launch_blocks, dev_idx)
        else:
            wrapped = _wrap_tla_tensors(
                a_u8, b_nz_1d, sa_u8, sb_col_i8, c_buf, n_eff=n_eff, k_eff=k_eff, bias_f32=bias_f32
            )
            stream = torch.npu.current_stream(inputs.device)
            artifact(*wrapped, block_num=launch_blocks, stream=stream)
            if not torch.npu.is_current_stream_capturing():
                plans[plan_key] = _build_fast_launch_plan(artifact, wrapped, tensor_tuple, has_bias)
    else:
        wrapped = _wrap_tla_tensors(
            a_u8, b_nz_1d, sa_u8, sb_col_i8, c_buf, n_eff=n_eff, k_eff=k_eff, bias_f32=bias_f32
        )
        stream = torch.npu.current_stream(inputs.device)
        artifact(*wrapped, block_num=launch_blocks, stream=stream)

    if need_crop:
        cropped = c_buf[:, :n].contiguous()
        if outputs is not None:
            outputs.copy_(cropped)
            return outputs
        return cropped
    return c_buf


def register_w4a4_npu_custom_ops() -> None:
    """Register `humming::npu_w4a4_mxfp4_gemm` on Humming's shared torch.library.Library."""
    global _W4A4_OP_REGISTERED
    if _W4A4_OP_REGISTERED:
        return
    from humming.ops.utils import get_op_library  # noqa: PLC0415

    lib = get_op_library("humming")
    lib.define(
        "npu_w4a4_mxfp4_gemm("
        "Tensor inputs, Tensor input_scale, Tensor weight, Tensor weight_scale, "
        "Tensor? bias, int output_dtype_id, int tm, int tn, int tk, int block_num, int swizzle_m"
        ") -> Tensor"
    )

    _DTYPE_BY_ID = {
        0: torch.bfloat16,
        1: torch.float16,
        2: torch.float32,
    }

    def _impl(
        inputs: torch.Tensor,
        input_scale: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: torch.Tensor | None,
        output_dtype_id: int,
        tm: int,
        tn: int,
        tk: int,
        block_num: int,
        swizzle_m: int,
    ) -> torch.Tensor:
        out_dtype = _DTYPE_BY_ID[output_dtype_id]
        if isinstance(inputs, FakeTensor):
            return torch.empty((inputs.size(0), weight_scale.size(0)), dtype=out_dtype, device=inputs.device)
        return run_w4a4_mxfp4_tla(
            inputs=inputs,
            input_scale=input_scale,
            weight=weight,
            weight_scale=weight_scale,
            bias=bias,
            output_dtype=out_dtype,
            tm=tm,
            tn=tn,
            tk=tk,
            block_num=block_num,
            swizzle_m=swizzle_m,
        )

    def _fake(
        inputs: torch.Tensor,
        input_scale: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: torch.Tensor | None,
        output_dtype_id: int,
        tm: int,
        tn: int,
        tk: int,
        block_num: int,
        swizzle_m: int,
    ) -> torch.Tensor:
        out_dtype = _DTYPE_BY_ID[output_dtype_id]
        return torch.empty((inputs.size(0), weight_scale.size(0)), dtype=out_dtype, device=inputs.device)

    lib.impl("npu_w4a4_mxfp4_gemm", _impl, dispatch_key="PrivateUse1")
    lib._register_fake("npu_w4a4_mxfp4_gemm", _fake)
    _W4A4_OP_REGISTERED = True
