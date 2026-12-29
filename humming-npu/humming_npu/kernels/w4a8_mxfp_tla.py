"""Ascend 950 W4A8 MXFP (MXFP4 weight x MXFP8 activation) CATLASS Python TLA DSL runner.

Features:
- Dynamic-M compilation via `mark_layout_dynamic()` (one compiled `.o` serves arbitrary M per bucket).
- Dual-subblock Vector core FP4 -> FP8 UB widening (`tla.experimental.mx_to`) overlapped with Cube
  `tla.mmad_mx` on double-buffered L1.
- Optional 1D `(N,)` or 2D `(1, N)` fp32/bf16 bias fused via hardware `biasbuf` (C2) on `kk == 0`.
- Thread-safe and multi-process-safe compilation via `SafeCatlassCompileCache`.
- Registered as a native PyTorch `PrivateUse1` custom op (`humming::npu_w4a8_mxfp_gemm`) with
  `_register_fake` for `FakeTensor` and graph-capture compatibility.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import torch
from torch._subclasses.fake_tensor import FakeTensor

from humming_npu.cache import SafeCatlassCompileCache, compute_cache_key, get_toolchain_version
from humming_npu.transform.w4a8_mxfp import pack_fp4_weight_to_zn
from humming_npu.tune.heuristics_950 import select_w4a8_tiling_for_m

MX_SCALE_GROUP_NUM = 32
_NPU_ARCH_OPTION = "--npu-arch 3510"
_OP_REGISTERED = False
_CACHE = SafeCatlassCompileCache()

_KERNEL_HANDLES: dict[tuple[Any, ...], Any] = {}
_SOURCE_DIGEST: str | None = None


def get_compile_cache(cache_root: Path | str | None = None) -> SafeCatlassCompileCache:
    if cache_root is not None:
        return SafeCatlassCompileCache(cache_root=cache_root)
    return _CACHE


def set_default_compile_cache(cache_root: Path | str | None) -> SafeCatlassCompileCache:
    global _CACHE
    _CACHE = SafeCatlassCompileCache(cache_root=cache_root)
    _KERNEL_HANDLES.clear()
    return _CACHE


def _get_tla_kernels() -> tuple[Any, Any, Any, str]:
    global _SOURCE_DIGEST
    from humming_npu.kernels import _w4a8_tla_defs as defs  # noqa: PLC0415

    if _SOURCE_DIGEST is None:
        src_bytes = Path(defs.__file__).read_bytes()
        _SOURCE_DIGEST = hashlib.sha256(src_bytes).hexdigest()[:16]
    return defs.W4A8Tiling, defs.w4a8_mx_matmul_kernel, defs.w4a8_mx_matmul_bias_kernel, _SOURCE_DIGEST


def _wrap_tla_tensors(
    a_i8: torch.Tensor,
    b_zn_i8: torch.Tensor,
    sa_i8: torch.Tensor,
    sb_col_i8: torch.Tensor,
    c_out: torch.Tensor,
    bias_f32: torch.Tensor | None = None,
) -> tuple[Any, ...]:
    import catlass.tla as tla  # noqa: PLC0415
    from catlass.tla.runtime import from_dlpack  # noqa: PLC0415

    m, k = a_i8.shape
    sk = k // MX_SCALE_GROUP_NUM
    n = b_zn_i8.shape[1] // 16

    base = [
        from_dlpack(
            a_i8,
            layout_tag=tla.arch.RowMajor,
            origin_shape=(m, k),
            element_type=tla.Float8E4M3FN,
        ).mark_layout_dynamic(),
        from_dlpack(
            b_zn_i8,
            layout_tag=tla.arch.RowMajor,
            origin_shape=(sk, n * 16),
        ).mark_layout_dynamic(),
        from_dlpack(
            b_zn_i8,
            layout_tag=tla.arch.ColumnMajor,
            origin_shape=(k, n),
            element_type=tla.Float4E2M1,
        ).mark_layout_dynamic(),
        from_dlpack(
            sa_i8,
            layout_tag=tla.arch.RowMajorMxScaleA,
            origin_shape=(m, sk),
            element_type=tla.Float8E8M0,
        ).mark_layout_dynamic(),
        from_dlpack(
            sb_col_i8,
            layout_tag=tla.arch.ColMajorMxScaleB,
            origin_shape=(sk, n),
            element_type=tla.Float8E8M0,
        ).mark_layout_dynamic(),
    ]
    if bias_f32 is not None:
        base.append(
            from_dlpack(
                bias_f32,
                layout_tag=tla.arch.VectorLayout,
                origin_shape=(n,),
                element_type=tla.Float32,
            ).mark_layout_dynamic()
        )
    base.append(from_dlpack(c_out, layout_tag=tla.arch.RowMajor).mark_layout_dynamic())
    return tuple(base)


def compile_w4a8_mxfp_kernel(
    *,
    a_i8: torch.Tensor,
    b_i8: torch.Tensor,
    sa_i8: torch.Tensor,
    sb_col_i8: torch.Tensor,
    c_out: torch.Tensor,
    bias_f32: torch.Tensor | None = None,
    tm: int = 128,
    tn: int = 128,
    tk: int = 128,
    l0_tk: int = 0,
    dual: int = 1,
    credits: int = 2,
    swizzle_m: int = 8,
    scale_k_mult: int = 16,
    cache: SafeCatlassCompileCache | None = None,
    force_recompile: bool = False,
) -> tuple[Any, str, str]:
    """Thread-safe & multi-process-safe compile-or-load of the W4A8 MXFP CATLASS TLA kernel."""
    import catlass.tla as tla  # noqa: PLC0415

    if l0_tk <= 0:
        l0_tk = 64 if (2 * tm * tk > 65536 or 2 * tk * tn > 65536) else tk
    has_bias = bias_f32 is not None
    active_cache = cache or _CACHE
    out_dtype_str = str(c_out.dtype).removeprefix("torch.")
    handle_key = (
        str(active_cache.cache_root),
        tm,
        tn,
        tk,
        l0_tk,
        dual,
        credits,
        swizzle_m,
        scale_k_mult,
        int(has_bias),
        out_dtype_str,
    )
    if not force_recompile and handle_key in _KERNEL_HANDLES:
        artifact, ckey = _KERNEL_HANDLES[handle_key]
        return artifact, ckey, "memory_hit"

    W4A8Tiling, kernel_no_bias, kernel_with_bias, source_digest = _get_tla_kernels()
    kernel_fn = kernel_with_bias if has_bias else kernel_no_bias
    tiling = W4A8Tiling(
        tm=tm,
        tn=tn,
        tk=tk,
        l0_tk=l0_tk,
        credits=credits,
        dual=dual,
        swizzle_m=swizzle_m,
        scale_k_mult=scale_k_mult,
    )
    key = compute_cache_key(
        extra_signature=(
            f"ascend950:w4a8_mxfp_zn:out={out_dtype_str}:tm={tm}:tn={tn}:tk={tk}:l0tk={l0_tk}:"
            f"dual={dual}:cr={credits}:sw={swizzle_m}:sm={scale_k_mult}"
        ),
        toolchain_version=get_toolchain_version(),
        compile_options=_NPU_ARCH_OPTION,
        post_hook_id="bias_c2" if has_bias else "no_bias",
        source_digest=source_digest,
    )

    def _do_compile() -> Any:
        wrapped = _wrap_tla_tensors(a_i8, b_i8, sa_i8, sb_col_i8, c_out, bias_f32)
        return tla.compile(kernel_fn, *wrapped, tiling, options=_NPU_ARCH_OPTION)

    artifact, status = active_cache.compile_or_load(
        key=key,
        compile_fn=_do_compile,
        metadata={
            "tm": tm,
            "tn": tn,
            "tk": tk,
            "l0_tk": l0_tk,
            "dual": dual,
            "credits": credits,
            "swizzle_m": swizzle_m,
            "scale_k_mult": scale_k_mult,
            "has_bias": has_bias,
            "out_dtype": out_dtype_str,
        },
        force_recompile=force_recompile,
    )
    _KERNEL_HANDLES[handle_key] = (artifact, key)
    return artifact, key, status


def _round_up(val: int, align: int) -> int:
    return (val + align - 1) // align * align


def run_w4a8_mxfp_tla(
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
    dual: int = 1,
    credits: int = 2,
    swizzle_m: int = 0,
    scale_k_mult: int = 0,
    weight_is_zn: bool = True,
    cache: SafeCatlassCompileCache | None = None,
) -> torch.Tensor:
    """Execute Ascend 950 W4A8 MXFP GEMM via refactored offline-zN CATLASS Python TLA DSL."""
    m, k = inputs.shape
    sk = k // MX_SCALE_GROUP_NUM
    n_from_scale = weight_scale.numel() // sk
    if weight_is_zn and weight.shape == (sk, n_from_scale * 16):
        b_zn_i8 = weight.view(torch.int8) if weight.dtype != torch.int8 else weight
        if not b_zn_i8.is_contiguous():
            b_zn_i8 = b_zn_i8.contiguous()
        n = n_from_scale
    else:
        b_zn_i8 = pack_fp4_weight_to_zn(weight)
        n = b_zn_i8.shape[1] // 16

    if tm <= 0 or tn <= 0 or tk <= 0:
        cfg = select_w4a8_tiling_for_m(m, n, k)
        tm = tm or int(cfg["tm"])
        tn = tn or int(cfg["tn"])
        tk = tk or int(cfg["tk"])
        if l0_tk <= 0:
            l0_tk = int(cfg.get("l0_tk", 0))
        if swizzle_m <= 0:
            swizzle_m = int(cfg.get("swizzle_m", 8))
        if scale_k_mult <= 0:
            scale_k_mult = int(cfg.get("scale_k_mult", 16))
    if swizzle_m <= 0:
        swizzle_m = 8
    if scale_k_mult <= 0:
        scale_k_mult = 16
    if l0_tk <= 0:
        l0_tk = 64 if (2 * tm * tk > 65536 or 2 * tk * tn > 65536) else tk

    a_i8 = inputs.view(torch.int8) if inputs.dtype != torch.int8 else inputs
    if not a_i8.is_contiguous():
        a_i8 = a_i8.contiguous()

    sa_i8 = input_scale.view(torch.int8)
    if sa_i8.shape != (m, sk):
        sa_i8 = sa_i8.reshape(m, sk)
    if not sa_i8.is_contiguous():
        sa_i8 = sa_i8.contiguous()

    ws_i8 = weight_scale.view(torch.int8) if weight_scale.dtype != torch.int8 else weight_scale
    if ws_i8.shape == (n, sk):
        sb_col_i8 = (ws_i8 if ws_i8.is_contiguous() else ws_i8.contiguous()).transpose(0, 1)
    elif ws_i8.shape == (sk, n):
        sb_col_i8 = ws_i8 if ws_i8.transpose(0, 1).is_contiguous() else ws_i8.transpose(0, 1).contiguous().transpose(0, 1)
    else:
        sb_col_i8 = ws_i8.reshape(n, sk).contiguous().transpose(0, 1)

    k_align = max(tk, 256)
    pad_n = _round_up(n, tn) - n
    pad_k = _round_up(k, k_align) - k
    n_eff = n + pad_n
    k_eff = k + pad_k
    sk_eff = k_eff // MX_SCALE_GROUP_NUM

    if pad_k > 0:
        a_i8 = torch.nn.functional.pad(a_i8, (0, pad_k), value=0)
        b_zn_i8 = torch.nn.functional.pad(b_zn_i8, (0, 0, 0, sk_eff - sk), value=0)
        sa_i8 = torch.nn.functional.pad(sa_i8, (0, sk_eff - sk), value=127)
        sb_n_k = torch.nn.functional.pad(sb_col_i8.transpose(0, 1).contiguous(), (0, sk_eff - sk), value=127)
        sb_col_i8 = sb_n_k.transpose(0, 1)

    if pad_n > 0:
        b_zn_i8 = torch.nn.functional.pad(b_zn_i8, (0, pad_n * 16), value=0)
        sb_n_k = torch.nn.functional.pad(sb_col_i8.transpose(0, 1).contiguous(), (0, 0, 0, pad_n), value=127)
        sb_col_i8 = sb_n_k.transpose(0, 1)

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

    artifact, _, _ = compile_w4a8_mxfp_kernel(
        a_i8=a_i8,
        b_i8=b_zn_i8,
        sa_i8=sa_i8,
        sb_col_i8=sb_col_i8,
        c_out=c_buf,
        bias_f32=bias_f32,
        tm=tm,
        tn=tn,
        tk=tk,
        l0_tk=l0_tk,
        dual=dual,
        credits=credits,
        swizzle_m=swizzle_m,
        scale_k_mult=scale_k_mult,
        cache=cache,
    )

    grid_m = (m + tm - 1) // tm
    grid_n = (n_eff + tn - 1) // tn
    launch_blocks = max(1, min(grid_m * grid_n, block_num))
    wrapped = _wrap_tla_tensors(a_i8, b_zn_i8, sa_i8, sb_col_i8, c_buf, bias_f32)
    stream = torch.npu.current_stream(inputs.device)
    artifact(*wrapped, block_num=launch_blocks, stream=stream)

    if need_crop:
        cropped = c_buf[:, :n].contiguous()
        if outputs is not None:
            outputs.copy_(cropped)
            return outputs
        return cropped
    return c_buf


def register_npu_custom_ops() -> None:
    """Register `humming::npu_w4a8_mxfp_gemm` on Humming's shared torch.library.Library."""
    global _OP_REGISTERED
    if _OP_REGISTERED:
        return
    from humming.ops.utils import get_op_library  # noqa: PLC0415

    lib = get_op_library("humming")
    lib.define(
        "npu_w4a8_mxfp_gemm("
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
        return run_w4a8_mxfp_tla(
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

    lib.impl("npu_w4a8_mxfp_gemm", _impl, dispatch_key="PrivateUse1")
    lib._register_fake("npu_w4a8_mxfp_gemm", _fake)
    _OP_REGISTERED = True


def dtype_to_id(dtype: torch.dtype) -> int:
    if dtype == torch.bfloat16:
        return 0
    if dtype == torch.float16:
        return 1
    if dtype == torch.float32:
        return 2
    raise ValueError(f"Unsupported output dtype {dtype}")
