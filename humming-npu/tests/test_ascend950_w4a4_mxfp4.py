"""End-to-end verification of HummingBackend + CATLASS TLA W4A4 MXFP4 on Ascend 950PR."""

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
from humming.schema import HummingInputSchema, HummingWeightSchema, is_humming_schema_compatible
from humming.transform import prepare_and_transform_humming_tensors
from humming.tune import get_heuristics_config
from humming_npu.backend import NpuHummingBackend
from humming_npu.cache import SafeCatlassCompileCache
from humming_npu.kernels.w4a4_mxfp4_tla import run_w4a4_mxfp4_tla, set_default_w4a4_compile_cache
from humming_npu.transform.w4a4_mxfp4 import pack_fp4_weight_to_nz

_CATLASS_MX_DIR = "/workspace/catlass-src/examples/python/tla_dsl/tla/kernel/matmul/mx_mmad"
if os.path.isdir(_CATLASS_MX_DIR) and _CATLASS_MX_DIR not in sys.path:
    sys.path.insert(0, _CATLASS_MX_DIR)

import gen_data  # noqa: E402


def _make_w4a4_test_data(m: int, n: int, k: int, *, with_bias: bool = False, seed: int = 0):
    torch.manual_seed(seed)
    a_f32 = torch.randn(m, k, dtype=torch.float32) * 0.5
    b_f32 = torch.randn(k, n, dtype=torch.float32) * 0.5
    qa, sa, a_ref = gen_data.quantize_mx_fp4(a_f32, 1, "f4e2m1")
    qb, sb, b_ref = gen_data.quantize_mx_fp4(b_f32, 0, "f4e2m1")

    a_u8 = qa.contiguous().view(torch.uint8).npu()
    sa_u8 = sa.contiguous().view(torch.uint8).npu()
    weight_u8 = qb.contiguous().view(torch.uint8).npu()
    weight_scale_u8 = sb.contiguous().view(torch.uint8).transpose(0, 1).contiguous().npu()

    ref = (a_ref @ b_ref).to(torch.float32)
    bias_bf16 = None
    bias_f32 = None
    if with_bias:
        bias_cpu = torch.randn(n, dtype=torch.float32) * 0.25
        ref = ref + bias_cpu.unsqueeze(0)
        bias_bf16 = bias_cpu.to(torch.bfloat16).npu()
        bias_f32 = bias_cpu.npu()

    return {
        "a_bf16": a_f32.to(torch.bfloat16).npu(),
        "a_u8": a_u8,
        "sa_u8": sa_u8,
        "weight_u8": weight_u8,
        "weight_scale_u8": weight_scale_u8,
        "bias_bf16": bias_bf16,
        "bias_f32": bias_f32,
        "ref_f32": ref,
    }


def _aot_w4a4_reference(a_u8, sa_u8, weight_u8, weight_scale_u8, bias_f32=None):
    """Run CANN 9.2.1 AOT `npu_quant_matmul` (ND FP4xFP4 path) as golden comparison."""
    n, half_k = weight_u8.shape
    k = half_k * 2
    w_aot = weight_u8.transpose(-1, -2)
    ws_aot = weight_scale_u8.reshape(n, k // 64, 2).transpose(-3, -2)
    sa_aot = sa_u8.reshape(a_u8.shape[0], k // 64, 2)
    return torch_npu.npu_quant_matmul(
        a_u8,
        w_aot,
        ws_aot,
        pertoken_scale=sa_aot,
        bias=bias_f32,
        output_dtype=torch.bfloat16,
        x1_dtype=torch_npu.float4_e2m1fn_x2,
        x2_dtype=torch_npu.float4_e2m1fn_x2,
        scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        group_sizes=[0, 0, 32],
    )


def test_w4a4_schema_compatibility_and_heuristics():
    reset_backend_registry()
    backend = get_backend(torch.device("npu", 0))
    assert isinstance(backend, NpuHummingBackend)

    w_schema = HummingWeightSchema(
        b_dtype=dtypes.float4e2m1,
        bs_dtype=dtypes.float8e8m0,
        weight_scale_group_size=32,
        weight_scale_type=WeightScaleType.GROUP,
    )
    in_schema = HummingInputSchema(
        a_dtype=dtypes.float4e2m1,
        input_quant_mode=InputQuantizationMode.DynamicGroup,
        input_scale_group_size=32,
        input_scale_dtype=dtypes.float8e8m0,
    )
    assert is_humming_schema_compatible(in_schema, w_schema, torch.bfloat16, device=torch.device("npu", 0))


@pytest.mark.parametrize(
    "shape_m,shape_n,shape_k,with_bias",
    [
        (16, 4096, 4096, False),
        (256, 4096, 4096, False),
        (1024, 4096, 4096, False),
        (1024, 7168, 4096, False),
        (16, 4096, 4096, True),
        (33, 1000, 1024, False),
    ],
)
def test_e2e_humming_forward_w4a4_accuracy(shape_m: int, shape_n: int, shape_k: int, with_bias: bool):
    data = _make_w4a4_test_data(shape_m, shape_n, shape_k, with_bias=with_bias, seed=11)
    w_schema = HummingWeightSchema(
        b_dtype=dtypes.float4e2m1,
        bs_dtype=dtypes.float8e8m0,
        weight_scale_group_size=32,
        weight_scale_type=WeightScaleType.GROUP,
    )
    in_schema = HummingInputSchema(
        a_dtype=dtypes.float4e2m1,
        input_quant_mode=InputQuantizationMode.DynamicGroup,
        input_scale_group_size=32,
        input_scale_dtype=dtypes.float8e8m0,
    )
    raw_tensors = {
        "weight": data["weight_u8"],
        "weight_scale": data["weight_scale_u8"],
    }
    if with_bias:
        raw_tensors["bias"] = data["bias_f32"]

    layer_config, transformed = prepare_and_transform_humming_tensors(
        raw_tensors,
        shape_n=shape_n,
        shape_k=shape_k,
        weight_schema=w_schema,
        input_schema=in_schema,
        has_bias=with_bias,
        torch_dtype=torch.bfloat16,
        device=torch.device("npu", 0),
    )
    assert layer_config.backend == "ascend"
    cfg = get_heuristics_config(layer_config, shape_m=shape_m, device=torch.device("npu", 0))
    assert cfg["block_num"] == 28

    out = humming_forward(
        layer_config,
        data["a_u8"],
        input_scale=data["sa_u8"],
        **transformed,
    )
    torch.npu.synchronize()

    ref = data["ref_f32"]
    out_cpu = out.float().cpu()
    rel_err = (out_cpu - ref).norm().item() / max(ref.norm().item(), 1e-12)
    cos_sim = torch.nn.functional.cosine_similarity(out_cpu.flatten(), ref.flatten(), dim=0).item()
    assert cos_sim > 0.9999, f"cos_sim={cos_sim}"
    assert rel_err < 0.01, f"rel_err={rel_err}"

    # Bit-exact check against CANN 9.2.1 AOT on aligned shapes (AOT requires N % 16 == 0).
    if shape_n % 16 == 0:
        aot_out = _aot_w4a4_reference(
            data["a_u8"],
            data["sa_u8"],
            data["weight_u8"],
            data["weight_scale_u8"],
            bias_f32=data["bias_f32"],
        )
        torch.npu.synchronize()
        rel_vs_aot = (out.float() - aot_out.float()).norm().item() / max(aot_out.float().norm().item(), 1e-12)
        assert rel_vs_aot < (1e-4 if with_bias else 1e-6), f"rel_vs_aot={rel_vs_aot}"


def test_w4a4_dynamic_mx_quant_process_input_e2e():
    """Verify full BF16 -> ops.process_input(FP4) -> humming_forward W4A4 pipeline."""
    m, n, k = 16, 4096, 4096
    data = _make_w4a4_test_data(m, n, k, with_bias=False, seed=21)
    w_schema = HummingWeightSchema(
        b_dtype=dtypes.float4e2m1,
        bs_dtype=dtypes.float8e8m0,
        weight_scale_group_size=32,
        weight_scale_type=WeightScaleType.GROUP,
    )
    in_schema = HummingInputSchema(
        a_dtype=dtypes.float4e2m1,
        input_quant_mode=InputQuantizationMode.DynamicGroup,
        input_scale_group_size=32,
        input_scale_dtype=dtypes.float8e8m0,
    )
    layer_config, transformed = prepare_and_transform_humming_tensors(
        {"weight": data["weight_u8"], "weight_scale": data["weight_scale_u8"]},
        shape_n=n,
        shape_k=k,
        weight_schema=w_schema,
        input_schema=in_schema,
        has_bias=False,
        torch_dtype=torch.bfloat16,
        device=torch.device("npu", 0),
    )
    out = humming_forward(
        layer_config,
        data["a_bf16"],
        **transformed,
    )
    torch.npu.synchronize()
    assert out.shape == (m, n)
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()


def test_w4a4_direct_acl_fast_launch_stream_ordering():
    """Verify Direct ACL Fast-Launch drains torch_npu's async task queue cleanly."""
    m, n, k = 16, 4096, 4096
    data = _make_w4a4_test_data(m, n, k, seed=31)
    w_nz = pack_fp4_weight_to_nz(data["weight_u8"])

    # Warm up fast-launch plan
    _ = run_w4a4_mxfp4_tla(
        inputs=data["a_u8"],
        input_scale=data["sa_u8"],
        weight=w_nz,
        weight_scale=data["weight_scale_u8"],
    )
    torch.npu.synchronize()

    # Overwrite input asynchronously via PyTorch ops immediately before Direct ACL launch
    a_dyn = torch.empty_like(data["a_u8"])
    for rep in range(5):
        a_dyn.copy_(data["a_u8"])
        out = run_w4a4_mxfp4_tla(
            inputs=a_dyn,
            input_scale=data["sa_u8"],
            weight=w_nz,
            weight_scale=data["weight_scale_u8"],
        )
        aot = _aot_w4a4_reference(data["a_u8"], data["sa_u8"], data["weight_u8"], data["weight_scale_u8"])
        torch.npu.synchronize()
        rel = (out.float() - aot.float()).norm().item() / max(aot.float().norm().item(), 1e-12)
        assert rel == 0.0, f"rep={rep} stream ordering race: rel={rel}"


def test_w4a4_multithread_cold_start_compilation():
    m, n, k = 16, 512, 512
    data = _make_w4a4_test_data(m, n, k, seed=41)
    w_nz = pack_fp4_weight_to_nz(data["weight_u8"])
    aot = _aot_w4a4_reference(data["a_u8"], data["sa_u8"], data["weight_u8"], data["weight_scale_u8"])
    torch.npu.synchronize()

    with tempfile.TemporaryDirectory(prefix="humming_w4a4_mt_") as tmpdir:
        cache = set_default_w4a4_compile_cache(tmpdir)

        def _worker(_idx: int) -> float:
            torch.npu.set_device(0)
            out = run_w4a4_mxfp4_tla(
                inputs=data["a_u8"],
                input_scale=data["sa_u8"],
                weight=w_nz,
                weight_scale=data["weight_scale_u8"],
                cache=cache,
            )
            torch.npu.synchronize()
            return (out.float() - aot.float()).norm().item() / max(aot.float().norm().item(), 1e-12)

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            errs = list(pool.map(_worker, range(8)))
        assert all(e == 0.0 for e in errs), f"Thread errors: {errs}"


def _mp_w4a4_worker(cache_dir: str, worker_id: int, out_q: mp.Queue) -> None:
    try:
        torch.npu.set_device(0)
        data = _make_w4a4_test_data(16, 512, 512, seed=51)
        w_nz = pack_fp4_weight_to_nz(data["weight_u8"])
        cache = SafeCatlassCompileCache(cache_root=Path(cache_dir))
        out = run_w4a4_mxfp4_tla(
            inputs=data["a_u8"],
            input_scale=data["sa_u8"],
            weight=w_nz,
            weight_scale=data["weight_scale_u8"],
            cache=cache,
        )
        aot = _aot_w4a4_reference(data["a_u8"], data["sa_u8"], data["weight_u8"], data["weight_scale_u8"])
        torch.npu.synchronize()
        rel = (out.float() - aot.float()).norm().item() / max(aot.float().norm().item(), 1e-12)
        out_q.put((worker_id, True, rel))
    except Exception as exc:  # noqa: BLE001
        out_q.put((worker_id, False, repr(exc)))


def test_w4a4_multiprocess_cold_start_compilation():
    with tempfile.TemporaryDirectory(prefix="humming_w4a4_mp_") as tmpdir:
        ctx = mp.get_context("spawn")
        q: mp.Queue = ctx.Queue()
        procs = [ctx.Process(target=_mp_w4a4_worker, args=(tmpdir, i, q)) for i in range(4)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=180)
            assert p.exitcode == 0, f"Worker failed with exitcode={p.exitcode}"
        results = [q.get(timeout=10) for _ in range(4)]
        for wid, ok, val in results:
            assert ok, f"Worker {wid} failed: {val}"
            assert val == 0.0, f"Worker {wid} rel={val}"


def test_w4a4_faketensor_and_npugraph_capture():
    m, n, k = 16, 4096, 4096
    data = _make_w4a4_test_data(m, n, k, seed=61)
    w_nz = pack_fp4_weight_to_nz(data["weight_u8"])
    aot = _aot_w4a4_reference(data["a_u8"], data["sa_u8"], data["weight_u8"], data["weight_scale_u8"])
    torch.npu.synchronize()

    # FakeTensor shape & dtype check via custom op
    reset_backend_registry()
    _ = get_backend(torch.device("npu", 0))
    with FakeTensorMode():
        fa = torch.empty((m, k // 2), dtype=torch.uint8, device="npu")
        fsa = torch.empty((m, k // 32), dtype=torch.uint8, device="npu")
        fw = torch.empty((k // 64, (n // 16) * 512), dtype=torch.int8, device="npu")
        fws = torch.empty((n, k // 32), dtype=torch.uint8, device="npu")
        fout = torch.ops.humming.npu_w4a4_mxfp4_gemm(fa, fsa, fw, fws, None, 0, 0, 0, 0, 28, 0)
        assert fout.shape == (m, n)
        assert fout.dtype == torch.bfloat16

    # NPUGraph capture + replay
    static_out = torch.empty((m, n), dtype=torch.bfloat16, device="npu")
    for _ in range(2):
        run_w4a4_mxfp4_tla(
            inputs=data["a_u8"],
            input_scale=data["sa_u8"],
            weight=w_nz,
            weight_scale=data["weight_scale_u8"],
            outputs=static_out,
        )
    torch.npu.synchronize()

    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        run_w4a4_mxfp4_tla(
            inputs=data["a_u8"],
            input_scale=data["sa_u8"],
            weight=w_nz,
            weight_scale=data["weight_scale_u8"],
            outputs=static_out,
        )
    static_out.zero_()
    g.replay()
    torch.npu.synchronize()
    rel = (static_out.float() - aot.float()).norm().item() / max(aot.float().norm().item(), 1e-12)
    assert rel == 0.0, f"NPUGraph replay rel={rel}"
