"""End-to-end verification of HummingBackend + CATLASS TLA W4A8 MXFP on Ascend 950PR."""

from __future__ import annotations

import concurrent.futures
import multiprocessing as mp
import os
import sys
import tempfile
from pathlib import Path

import pytest
import torch
import torch_npu  # noqa: F401
from torch._subclasses.fake_tensor import FakeTensorMode

from humming import dtypes, ops
from humming.backends import get_backend, reset_backend_registry
from humming.config import InputQuantizationMode, WeightScaleType
from humming.forward import humming_forward
from humming.layer import HummingLayer
from humming.schema import HummingInputSchema, HummingWeightSchema, is_humming_schema_compatible
from humming.transform import prepare_and_transform_humming_tensors
from humming.tune import get_heuristics_config
from humming_npu.backend import NpuHummingBackend
from humming_npu.cache import SafeCatlassCompileCache
from humming_npu.kernels.w4a8_mxfp_tla import run_w4a8_mxfp_tla, set_default_compile_cache
from humming_npu.transform.w4a8_mxfp import pack_fp4_weight_to_zn, shift_e8m0_weight_scale

# Add CATLASS mx_mmad gen_data helper when running in 179 container.
_CATLASS_MX_DIR = "/workspace/catlass-src/examples/python/tla_dsl/tla/kernel/matmul/mx_mmad"
if os.path.isdir(_CATLASS_MX_DIR) and _CATLASS_MX_DIR not in sys.path:
    sys.path.insert(0, _CATLASS_MX_DIR)

import gen_data  # noqa: E402


def _make_w4a8_test_data(m: int, n: int, k: int, *, with_bias: bool = False, seed: int = 0):
    torch.manual_seed(seed)
    a_f32 = torch.randn(m, k, dtype=torch.float32) * 0.5
    b_f32 = torch.randn(k, n, dtype=torch.float32) * 0.5
    qa, sa, a_ref = gen_data.quantize_mx_fp8(a_f32, 1, torch.float8_e4m3fn)
    qb, sb, b_ref = gen_data.quantize_mx_fp4(b_f32, 0, "f4e2m1")

    # qb from gen_data is shape (N, K//2) uint8/int8; sb is (K//32, N) uint8 -> transpose to (N, K//32) for Humming.
    weight_u8 = qb.contiguous().view(torch.uint8).npu()
    weight_scale_u8 = sb.contiguous().view(torch.uint8).transpose(0, 1).contiguous().npu()
    a_fp8 = qa.contiguous().npu()
    sa_u8 = sa.contiguous().view(torch.uint8).npu()

    ref = (a_ref @ b_ref).to(torch.float32)
    bias_bf16 = None
    if with_bias:
        bias_f32 = torch.randn(n, dtype=torch.float32) * 0.25
        ref = ref + bias_f32.unsqueeze(0)
        bias_bf16 = bias_f32.to(torch.bfloat16).npu()

    return {
        "a_bf16": a_f32.to(torch.bfloat16).npu(),
        "a_fp8": a_fp8,
        "sa_u8": sa_u8,
        "weight_u8": weight_u8,
        "weight_scale_u8": weight_scale_u8,
        "bias_bf16": bias_bf16,
        "ref_f32": ref,
    }


def _aot_w4a8_reference(a_fp8, sa_u8, weight_u8, weight_scale_u8, bias_bf16=None):
    """Run CANN 9.2.1 AOT `npu_quant_matmul` (vllm-ascend W4A8_MXFP layout) as golden comparison."""
    n, half_k = weight_u8.shape
    k = half_k * 2
    w_nz = torch_npu.npu_format_cast(
        weight_u8.contiguous(),
        29,  # ACL_FORMAT_FRACTAL_NZ
        customize_dtype=torch.float8_e4m3fn,
        input_dtype=torch_npu.float4_e2m1fn_x2,
    ).transpose(-1, -2)
    ws_aot = weight_scale_u8.reshape(n, k // 64, 2).transpose(-3, -2)
    sa_aot = sa_u8.reshape(a_fp8.shape[0], k // 64, 2).contiguous()
    bias_2d = bias_bf16.unsqueeze(0).contiguous() if bias_bf16 is not None else None
    return torch_npu.npu_quant_matmul(
        a_fp8,
        w_nz,
        ws_aot,
        scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale=sa_aot,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        bias=bias_2d,
        output_dtype=torch.bfloat16,
        x2_dtype=torch_npu.float4_e2m1fn_x2,
        group_sizes=[0, 0, 32],
    )


def test_entry_point_discovery_and_schema_compatibility():
    reset_backend_registry()
    backend = get_backend(torch.device("npu", 0))
    assert isinstance(backend, NpuHummingBackend)
    info = backend.get_device_info(torch.device("npu", 0))
    assert info.device_type == "npu"
    assert info.supports_bfloat16 is True

    w_schema = HummingWeightSchema(
        b_dtype=dtypes.float4e2m1,
        bs_dtype=dtypes.float8e8m0,
        weight_scale_group_size=32,
        weight_scale_type=WeightScaleType.GROUP,
    )
    in_schema = HummingInputSchema(
        a_dtype=dtypes.float8e4m3,
        input_quant_mode=InputQuantizationMode.DynamicGroup,
        input_scale_group_size=32,
        input_scale_dtype=dtypes.float8e8m0,
    )
    assert is_humming_schema_compatible(in_schema, w_schema, torch.bfloat16, device=torch.device("npu", 0))


@pytest.mark.parametrize("shape_m,with_bias", [(16, False), (256, False), (16, True)])
def test_e2e_humming_forward_w4a8_accuracy(shape_m: int, with_bias: bool):
    shape_n, shape_k = 4096, 4096
    data = _make_w4a8_test_data(shape_m, shape_n, shape_k, with_bias=with_bias, seed=42 + shape_m)

    w_schema = HummingWeightSchema(
        b_dtype=dtypes.float4e2m1,
        bs_dtype=dtypes.float8e8m0,
        weight_scale_group_size=32,
        weight_scale_type=WeightScaleType.GROUP,
    )
    in_schema = HummingInputSchema(
        a_dtype=dtypes.float8e4m3,
        input_quant_mode=InputQuantizationMode.DynamicGroup,
        input_scale_group_size=32,
        input_scale_dtype=dtypes.float8e8m0,
    )
    tensors_in = {"weight": data["weight_u8"], "weight_scale": data["weight_scale_u8"]}
    if with_bias:
        tensors_in["bias"] = data["bias_bf16"]

    config, transformed = prepare_and_transform_humming_tensors(
        tensors_in,
        shape_n=shape_n,
        shape_k=shape_k,
        weight_schema=w_schema,
        input_schema=in_schema,
        has_bias=with_bias,
        torch_dtype=torch.bfloat16,
        device=torch.device("npu", 0),
    )
    assert config.backend == "ascend"

    heuristics = get_heuristics_config(config, shape_m=shape_m, device=torch.device("npu", 0))
    assert "tm" in heuristics and "tn" in heuristics

    # 1) Pre-quantized MXFP8 input path (direct GEMM comparison with AOT)
    out_jit = humming_forward(
        config,
        data["a_fp8"],
        input_scale=data["sa_u8"],
        **transformed,
    )
    torch.npu.synchronize()
    out_aot = _aot_w4a8_reference(
        data["a_fp8"], data["sa_u8"], data["weight_u8"], data["weight_scale_u8"], data["bias_bf16"]
    )
    torch.npu.synchronize()

    jit_f32 = out_jit.float().cpu()
    aot_f32 = out_aot.float().cpu()
    ref_f32 = data["ref_f32"]

    rel_l2_ref = (jit_f32 - ref_f32).norm().item() / max(ref_f32.norm().item(), 1e-12)
    rel_l2_aot = (jit_f32 - aot_f32).norm().item() / max(aot_f32.norm().item(), 1e-12)
    cos_sim = torch.nn.functional.cosine_similarity(jit_f32.flatten(), ref_f32.flatten(), dim=0).item()
    print(f"[M={shape_m} bias={with_bias}] rel_l2_vs_ref={rel_l2_ref:.5f} rel_l2_vs_aot={rel_l2_aot:.5f} cos={cos_sim:.6f}")
    assert rel_l2_ref < 0.02
    assert rel_l2_aot < 0.02
    assert cos_sim > 0.999

    # 2) Raw BF16 input path (triggers may_process_input -> npu_dynamic_mx_quant -> GEMM)
    if not with_bias and shape_m == 16:
        out_raw = humming_forward(config, data["a_bf16"], **transformed)
        torch.npu.synchronize()
        assert out_raw.shape == (shape_m, shape_n)
        assert out_raw.dtype == torch.bfloat16


def test_concurrency_8_threads_cold_start():
    with tempfile.TemporaryDirectory(prefix="humming_npu_t8_") as tmpdir:
        cache = SafeCatlassCompileCache(tmpdir)
        data = _make_w4a8_test_data(16, 256, 256, with_bias=False, seed=7)
        weight_zn = pack_fp4_weight_to_zn(data["weight_u8"])
        ws_shifted = shift_e8m0_weight_scale(data["weight_scale_u8"])

        def worker(tid: int) -> torch.Tensor:
            torch.npu.set_device(0)
            out = run_w4a8_mxfp_tla(
                inputs=data["a_fp8"],
                input_scale=data["sa_u8"],
                weight=weight_zn,
                weight_scale=ws_shifted,
                output_dtype=torch.bfloat16,
                tm=128,
                tn=128,
                tk=128,
                block_num=4,
                cache=cache,
            )
            torch.npu.synchronize()
            return out.float().cpu()

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(worker, range(8)))

        ref = data["ref_f32"]
        for r in results:
            rel = (r - ref).norm().item() / max(ref.norm().item(), 1e-12)
            assert rel < 0.02
            torch.testing.assert_close(r, results[0])


def _mp_worker(args: tuple[int, str, int]) -> float:
    rank, cache_dir, dev_idx = args
    import torch  # noqa: PLC0415
    import torch_npu  # noqa: F401, PLC0415

    torch.npu.set_device(dev_idx)
    cache = SafeCatlassCompileCache(cache_dir)
    data = _make_w4a8_test_data(16, 256, 256, with_bias=False, seed=11)
    weight_zn = pack_fp4_weight_to_zn(data["weight_u8"])
    ws_shifted = shift_e8m0_weight_scale(data["weight_scale_u8"])
    out = run_w4a8_mxfp_tla(
        inputs=data["a_fp8"],
        input_scale=data["sa_u8"],
        weight=weight_zn,
        weight_scale=ws_shifted,
        output_dtype=torch.bfloat16,
        tm=128,
        tn=128,
        tk=128,
        block_num=4,
        cache=cache,
    )
    torch.npu.synchronize()
    rel = (out.float().cpu() - data["ref_f32"]).norm().item() / max(data["ref_f32"].norm().item(), 1e-12)
    return rel


def test_concurrency_4_processes_cold_start():
    num_devs = torch.npu.device_count()
    with tempfile.TemporaryDirectory(prefix="humming_npu_mp4_") as tmpdir:
        ctx = mp.get_context("spawn")
        work_args = [(r, tmpdir, r % num_devs) for r in range(4)]
        with ctx.Pool(processes=4) as pool:
            rels = pool.map(_mp_worker, work_args)
        print(f"[4-process cold start on {num_devs} NPU(s)] rel_l2={rels}")
        for rel in rels:
            assert rel < 0.02


def test_fake_tensor_and_npugraph_capture():
    shape_m, shape_n, shape_k = 16, 256, 256
    data = _make_w4a8_test_data(shape_m, shape_n, shape_k, with_bias=False, seed=99)
    w_schema = HummingWeightSchema(
        b_dtype=dtypes.float4e2m1,
        bs_dtype=dtypes.float8e8m0,
        weight_scale_group_size=32,
        weight_scale_type=WeightScaleType.GROUP,
    )
    in_schema = HummingInputSchema(
        a_dtype=dtypes.float8e4m3,
        input_quant_mode=InputQuantizationMode.DynamicGroup,
        input_scale_group_size=32,
        input_scale_dtype=dtypes.float8e8m0,
    )
    config, transformed = prepare_and_transform_humming_tensors(
        {"weight": data["weight_u8"], "weight_scale": data["weight_scale_u8"]},
        shape_n=shape_n,
        shape_k=shape_k,
        weight_schema=w_schema,
        input_schema=in_schema,
        torch_dtype=torch.bfloat16,
        device=torch.device("npu", 0),
    )

    # 1) FakeTensor meta inference
    with FakeTensorMode():
        fx = torch.empty((shape_m, shape_k), dtype=torch.float8_e4m3fn, device="npu:0")
        fsa = torch.empty((shape_m, shape_k // 32), dtype=torch.uint8, device="npu:0")
        fw = torch.empty((shape_k // 32, shape_n * 16), dtype=torch.int8, device="npu:0")
        fws = torch.empty((shape_n, shape_k // 32), dtype=torch.int8, device="npu:0")
        fout = ops.humming_gemm(
            layer_config=config.to_str(),
            inputs=fx,
            input_scale=fsa,
            weight=fw,
            weight_scale=fws,
        )
        assert fout.shape == (shape_m, shape_n)
        assert fout.dtype == torch.bfloat16

    # 2) NPUGraph (ACLGraph) capture & replay after 1 warmup compile
    warmup_out = ops.humming_gemm(
        layer_config=config.to_str(),
        inputs=data["a_fp8"],
        input_scale=data["sa_u8"],
        **transformed,
    )
    torch.npu.synchronize()

    static_out = torch.empty_like(warmup_out)
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        ops.humming_gemm(
            layer_config=config.to_str(),
            inputs=data["a_fp8"],
            input_scale=data["sa_u8"],
            outputs=static_out,
            **transformed,
        )
    static_out.zero_()
    g.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(static_out.float().cpu(), warmup_out.float().cpu())


def test_fast_acl_launch_async_queue_ordering():
    """Verify Direct ACL fast-launch drains torch_npu async task queue (zero race with prior ops)."""
    data = _make_w4a8_test_data(16, 4096, 4096, with_bias=False, seed=123)
    weight_zn = pack_fp4_weight_to_zn(data["weight_u8"])
    ws_shifted = shift_e8m0_weight_scale(data["weight_scale_u8"])
    out_ref = _aot_w4a8_reference(data["a_fp8"], data["sa_u8"], data["weight_u8"], data["weight_scale_u8"])
    torch.npu.synchronize()

    # Warm up once to bind the thread-local Direct ACL fast-launch plan.
    out_buf = torch.empty((16, 4096), dtype=torch.bfloat16, device="npu:0")
    run_w4a8_mxfp_tla(
        inputs=data["a_fp8"],
        input_scale=data["sa_u8"],
        weight=weight_zn,
        weight_scale=ws_shifted,
        outputs=out_buf,
    )
    torch.npu.synchronize()

    # Queue heavy PyTorch ops + in-place input/output mutations WITHOUT manual sync before fast-launch.
    a_dyn = torch.empty_like(data["a_fp8"])
    for _ in range(3):
        dummy = torch.ones((512, 512), dtype=torch.bfloat16, device="npu:0")
        for _ in range(25):
            dummy = dummy * 1.0001
        a_dyn.view(torch.int8).zero_()
        a_dyn.view(torch.int8).copy_(data["a_fp8"].view(torch.int8))
        out_buf.fill_(99.0)
        run_w4a8_mxfp_tla(
            inputs=a_dyn,
            input_scale=data["sa_u8"],
            weight=weight_zn,
            weight_scale=ws_shifted,
            outputs=out_buf,
        )
        torch.npu.synchronize()
        rel = (out_buf.float() - out_ref.float()).norm().item() / max(out_ref.float().norm().item(), 1e-12)
        assert rel == 0.0, f"Async queue race detected: rel_aot={rel}"
