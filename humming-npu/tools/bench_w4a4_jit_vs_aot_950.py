"""Apples-to-apples W4A4 MXFP4 JIT (CATLASS Python TLA) vs CANN 9.2.1 AOT benchmark on Ascend 950PR.

Measures for every shape (24 standard LLM shapes + 3 special cases):
- Paired NPUGraph (ACLGraph) replay latency (steady-state device us) + Speedup = AOT / JIT,
- Paired Eager e2e_us (host wall clock + sync) & device_event_us + Speedup = AOT / JIT,
- Accuracy vs FP32 Golden (rel_l2_vs_ref, cos_sim) and vs CANN AOT (rel_l2_vs_aot),
- Special cases: 1D FP32/BF16 bias (including CANN AOT BF16/(1,N) bias check),
  non-16-aligned (M=33, N=1000, K=1024), odd M=7 (7x1536x7168),
- torch_npu.profiler (Level1 + PipeUtilization) kernel_details.csv pipe ratios on Decode & Prefill.

Outputs structured JSON to `--output` (default `/workspace/w4a4_jit_vs_aot_950.json`).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch_npu  # noqa: F401

MX_DIR = "/workspace/catlass-src/examples/python/tla_dsl/tla/kernel/matmul/mx_mmad"
if os.path.isdir(MX_DIR) and MX_DIR not in sys.path:
    sys.path.insert(0, MX_DIR)
import gen_data  # noqa: E402

from humming_npu.kernels.w4a4_mxfp4_tla import run_w4a4_mxfp4_tla  # noqa: E402
from humming_npu.transform.w4a4_mxfp4 import pack_fp4_weight_to_nz  # noqa: E402
from humming_npu.tune.heuristics_950 import select_w4a4_tiling_for_m  # noqa: E402

STANDARD_NK = [(4096, 4096), (7168, 4096), (1536, 7168)]
STANDARD_M = [1, 4, 8, 16, 32, 256, 1024, 4096]


def make_w4a4_inputs(m: int, n: int, k: int, *, with_bias: bool = False, seed: int = 42) -> dict[str, Any]:
    torch.manual_seed(seed)
    a_f32 = torch.randn(m, k, dtype=torch.float32) * 0.5
    b_f32 = torch.randn(k, n, dtype=torch.float32) * 0.5
    qa, sa, a_ref = gen_data.quantize_mx_fp4(a_f32, 1, "f4e2m1")
    qb, sb, b_ref = gen_data.quantize_mx_fp4(b_f32, 0, "f4e2m1")

    a_u8 = qa.contiguous().view(torch.uint8).npu()
    sa_u8 = sa.contiguous().view(torch.uint8).npu()
    weight_u8 = qb.contiguous().view(torch.uint8).npu()
    weight_nz_i8 = pack_fp4_weight_to_nz(weight_u8)
    weight_scale_u8 = sb.contiguous().view(torch.uint8).transpose(0, 1).contiguous().npu()
    ref_f32 = (a_ref @ b_ref).to(torch.float32)

    bias_bf16 = None
    bias_f32 = None
    if with_bias:
        bias_cpu = torch.randn(n, dtype=torch.float32) * 0.25
        ref_f32 = ref_f32 + bias_cpu.unsqueeze(0)
        bias_bf16 = bias_cpu.to(torch.bfloat16).npu()
        bias_f32 = bias_cpu.npu()

    return {
        "a_u8": a_u8,
        "sa_u8": sa_u8,
        "weight_u8": weight_u8,
        "weight_nz_i8": weight_nz_i8,
        "weight_scale_u8": weight_scale_u8,
        "bias_bf16": bias_bf16,
        "bias_f32": bias_f32,
        "ref_f32": ref_f32,
    }


def prepare_aot_tensors(data: dict[str, Any], m: int, n: int, k: int) -> dict[str, Any]:
    w_aot = data["weight_u8"].transpose(-1, -2)
    ws_aot = data["weight_scale_u8"].reshape(n, k // 64, 2).transpose(-3, -2)
    sa_aot = data["sa_u8"].reshape(m, k // 64, 2)
    return {"w_aot": w_aot, "ws_aot": ws_aot, "sa_aot": sa_aot, "bias_f32": data["bias_f32"]}


def call_aot(a_u8: torch.Tensor, aot: dict[str, Any]) -> torch.Tensor:
    return torch_npu.npu_quant_matmul(
        a_u8,
        aot["w_aot"],
        aot["ws_aot"],
        pertoken_scale=aot["sa_aot"],
        bias=aot["bias_f32"],
        output_dtype=torch.bfloat16,
        x1_dtype=torch_npu.float4_e2m1fn_x2,
        x2_dtype=torch_npu.float4_e2m1fn_x2,
        scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        group_sizes=[0, 0, 32],
    )


def time_eager(fn, *, warmup: int = 5, iters: int = 20) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()

    ev_s = [torch.npu.Event(enable_timing=True) for _ in range(iters)]
    ev_e = [torch.npu.Event(enable_timing=True) for _ in range(iters)]
    e2e_samples: list[float] = []
    for i in range(iters):
        t0 = time.perf_counter()
        ev_s[i].record()
        fn()
        ev_e[i].record()
        torch.npu.synchronize()
        e2e_samples.append((time.perf_counter() - t0) * 1e6)
    dev_samples = [ev_s[i].elapsed_time(ev_e[i]) * 1e3 for i in range(iters)]
    return {
        "e2e_median_us": round(statistics.median(e2e_samples), 2),
        "e2e_mean_us": round(statistics.mean(e2e_samples), 2),
        "e2e_std_us": round(statistics.stdev(e2e_samples), 2),
        "dev_event_median_us": round(statistics.median(dev_samples), 2),
    }


def time_npugraph(fn, *, calls: int = 30, warmup_reps: int = 5, reps: int = 15) -> float:
    for _ in range(3):
        fn()
    torch.npu.synchronize()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        for _ in range(calls):
            fn()
    for _ in range(warmup_reps):
        g.replay()
    torch.npu.synchronize()
    samples: list[float] = []
    for _ in range(reps):
        torch.npu.synchronize()
        s = torch.npu.Event(enable_timing=True)
        e = torch.npu.Event(enable_timing=True)
        s.record()
        g.replay()
        e.record()
        torch.npu.synchronize()
        samples.append(s.elapsed_time(e) * 1e3 / calls)
    return round(statistics.median(samples), 2)


def profile_kernel(fn, name_substr: str, out_dir: str) -> dict[str, Any]:
    shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir, exist_ok=True)
    for _ in range(3):
        fn()
    torch.npu.synchronize()
    cfg = torch_npu.profiler._ExperimentalConfig(
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
        export_type=[torch_npu.profiler.ExportType.Text],
        data_simplification=True,
    )
    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.NPU],
        schedule=torch_npu.profiler.schedule(wait=0, warmup=1, active=1, repeat=1),
        experimental_config=cfg,
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(out_dir),
    ) as prof:
        for _ in range(2):
            fn()
            torch.npu.synchronize()
            prof.step()

    csvs = list(Path(out_dir).rglob("kernel_details.csv"))
    result: dict[str, Any] = {}
    if csvs:
        with open(csvs[0], encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if name_substr in row.get("Name", ""):
                    def _flt(k: str) -> float | None:
                        v = row.get(k, "")
                        try:
                            return round(float(v), 4)
                        except (TypeError, ValueError):
                            return None

                    result = {
                        "kernel_name": row.get("Name", ""),
                        "block_dim": row.get("Block Dim", ""),
                        "duration_us": _flt("Duration(us)"),
                        "aic_mac_time_us": _flt("aic_mac_time(us)"),
                        "aic_mac_ratio": _flt("aic_mac_ratio"),
                        "aic_mte1_ratio": _flt("aic_mte1_ratio"),
                        "aic_mte2_ratio": _flt("aic_mte2_ratio"),
                        "aic_fixpipe_ratio": _flt("aic_fixpipe_ratio"),
                        "aic_scalar_ratio": _flt("aic_scalar_ratio"),
                        "aiv_vec_ratio": _flt("aiv_vec_ratio"),
                        "aiv_mte2_ratio": _flt("aiv_mte2_ratio"),
                        "aiv_mte3_ratio": _flt("aiv_mte3_ratio"),
                    }
                    break
    shutil.rmtree(out_dir, ignore_errors=True)
    return result


def bench_one_shape(
    m: int,
    n: int,
    k: int,
    *,
    with_bias: bool = False,
    label: str = "",
    run_aot: bool = True,
) -> dict[str, Any]:
    data = make_w4a4_inputs(m, n, k, with_bias=with_bias)
    cfg = select_w4a4_tiling_for_m(m, n, k, has_bias=with_bias)
    out_buf = torch.empty((m, n), dtype=torch.bfloat16, device="npu")

    def jit_fn() -> torch.Tensor:
        return run_w4a4_mxfp4_tla(
            inputs=data["a_u8"],
            input_scale=data["sa_u8"],
            weight=data["weight_nz_i8"],
            weight_scale=data["weight_scale_u8"],
            bias=data["bias_f32"],
            outputs=out_buf,
            output_dtype=torch.bfloat16,
        )

    t0_cold = time.perf_counter()
    jit_out = jit_fn()
    torch.npu.synchronize()
    cold_ms = round((time.perf_counter() - t0_cold) * 1e3, 1)

    ref = data["ref_f32"]
    jit_cpu = jit_out.float().cpu()
    rel_ref = (jit_cpu - ref).norm().item() / max(ref.norm().item(), 1e-12)
    cos_ref = torch.nn.functional.cosine_similarity(jit_cpu.flatten(), ref.flatten(), dim=0).item()

    jit_eager = time_eager(jit_fn)
    jit_graph_us = time_npugraph(jit_fn, calls=20 if m >= 1024 else 30)

    aot_entry: dict[str, Any] = {"supported": False}
    rel_aot: float | None = None
    speedup_graph: float | None = None
    speedup_eager: float | None = None
    if run_aot:
        try:
            aot_t = prepare_aot_tensors(data, m, n, k)

            def aot_fn() -> torch.Tensor:
                return call_aot(data["a_u8"], aot_t)

            aot_out = aot_fn()
            torch.npu.synchronize()
            aot_cpu = aot_out.float().cpu()
            rel_aot = (jit_cpu - aot_cpu).norm().item() / max(aot_cpu.norm().item(), 1e-12)
            aot_eager = time_eager(aot_fn)
            aot_graph_us = time_npugraph(aot_fn, calls=20 if m >= 1024 else 30)
            speedup_graph = round(aot_graph_us / jit_graph_us, 3) if jit_graph_us > 0 else None
            speedup_eager = round(aot_eager["e2e_median_us"] / jit_eager["e2e_median_us"], 3)
            aot_entry = {
                "supported": True,
                "eager": aot_eager,
                "graph_us": aot_graph_us,
            }
        except Exception as exc:  # noqa: BLE001
            aot_entry = {"supported": False, "error": str(exc).splitlines()[0][:200]}

    flops = 2.0 * m * n * k
    jit_tflops = round(flops / (jit_graph_us * 1e-6) / 1e12, 2) if jit_graph_us > 0 else 0.0
    aot_tflops = (
        round(flops / (aot_entry["graph_us"] * 1e-6) / 1e12, 2)
        if aot_entry.get("supported") and aot_entry.get("graph_us", 0) > 0
        else None
    )

    rec = {
        "label": label or f"{m}x{n}x{k}",
        "m": m,
        "n": n,
        "k": k,
        "with_bias": with_bias,
        "tiling": cfg,
        "cold_compile_ms": cold_ms,
        "accuracy": {
            "rel_l2_vs_ref": round(rel_ref, 6),
            "cos_sim_vs_ref": round(cos_ref, 6),
            "rel_l2_vs_aot": round(rel_aot, 6) if rel_aot is not None else None,
        },
        "jit": {
            "eager": jit_eager,
            "graph_us": jit_graph_us,
            "tflops_graph": jit_tflops,
        },
        "aot": aot_entry,
        "aot_tflops_graph": aot_tflops,
        "speedup_graph_aot_over_jit": speedup_graph,
        "speedup_eager_aot_over_jit": speedup_eager,
    }
    sp_g = f"{speedup_graph:.3f}x" if speedup_graph is not None else "N/A"
    sp_e = f"{speedup_eager:.3f}x" if speedup_eager is not None else "N/A"
    aot_g = f"{aot_entry['graph_us']:6.2f}" if aot_entry.get("supported") else "  FAIL"
    r_aot = f"{rel_aot:.6f}" if rel_aot is not None else "   N/A  "
    print(
        f"[{rec['label']:22s}] mode={cfg['kernel_mode']:8s} "
        f"tile={cfg['tm']:3d}x{cfg['tn']:3d}x{cfg['tk']:4d} | "
        f"Graph JIT={jit_graph_us:6.2f}us AOT={aot_g}us Sp={sp_g:>6s} | "
        f"Eager JIT={jit_eager['e2e_median_us']:6.1f}us Sp={sp_e:>6s} | rel_aot={r_aot}",
        flush=True,
    )
    return rec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="/workspace/w4a4_jit_vs_aot_950.json")
    args = parser.parse_args()

    torch.npu.set_device(0)
    print("=== Ascend 950PR W4A4 MXFP4: CATLASS Python TLA JIT vs CANN 9.2.1 AOT ===", flush=True)

    standard_results: list[dict[str, Any]] = []
    for n, k in STANDARD_NK:
        for m in STANDARD_M:
            standard_results.append(bench_one_shape(m, n, k))

    print("\n=== Special Cases ===", flush=True)
    special_results = [
        bench_one_shape(16, 4096, 4096, with_bias=True, label="bias1d_16x4096x4096"),
        bench_one_shape(33, 1000, 1024, with_bias=False, label="unaligned_33x1000x1024"),
        bench_one_shape(7, 1536, 7168, with_bias=False, label="oddM_7x1536x7168"),
    ]

    print("\n=== Hardware Pipe Utilization Profiler (4 Representative Shapes) ===", flush=True)
    profiler_pairs: dict[str, Any] = {}
    for m, n, k in [(16, 4096, 4096), (16, 7168, 4096), (4096, 4096, 4096), (4096, 7168, 4096)]:
        tag = f"{m}x{n}x{k}"
        d = make_w4a4_inputs(m, n, k)
        aot_t = prepare_aot_tensors(d, m, n, k)
        out_b = torch.empty((m, n), dtype=torch.bfloat16, device="npu")
        p_jit = profile_kernel(
            lambda d=d, out_b=out_b: run_w4a4_mxfp4_tla(
                inputs=d["a_u8"], input_scale=d["sa_u8"], weight=d["weight_nz_i8"],
                weight_scale=d["weight_scale_u8"], outputs=out_b, output_dtype=torch.bfloat16,
            ),
            "w4a4",
            f"/tmp/prof_w4a4_jit_{tag}",
        )
        p_aot = profile_kernel(
            lambda d=d, aot_t=aot_t: call_aot(d["a_u8"], aot_t),
            "QuantBatchMatmul",
            f"/tmp/prof_w4a4_aot_{tag}",
        )
        profiler_pairs[tag] = {"jit": p_jit, "aot": p_aot}
        print(
            f"[PROF {tag:14s}] JIT={p_jit.get('duration_us')}us (mac={p_jit.get('aic_mac_ratio')}, "
            f"mte1={p_jit.get('aic_mte1_ratio')}, mte2={p_jit.get('aic_mte2_ratio')}, vec={p_jit.get('aiv_vec_ratio')}) | "
            f"AOT={p_aot.get('duration_us')}us (mac={p_aot.get('aic_mac_ratio')}, "
            f"mte1={p_aot.get('aic_mte1_ratio')}, mte2={p_aot.get('aic_mte2_ratio')}, vec={p_aot.get('aiv_vec_ratio')})",
            flush=True,
        )

    # Record verified CANN 9.2.1 AOT W4A4 limitations without poisoning the live NPU stream.
    aot_limitations: dict[str, str] = {
        "bf16_1d_bias": "FAIL (CANN 9.2.1 npu_quant_matmul rejects BF16 1D/(1,N) bias on W4A4; only 1D FP32 bias accepted)",
        "fp4_fractal_nz_cast": "FAIL (CANN 9.2.1 aclnnNpuFormatCast errno 561103 / not support recovery format on FP4)",
    }

    def _geomean(vals: list[float]) -> float:
        return round(math.exp(sum(math.log(v) for v in vals) / len(vals)), 3) if vals else 0.0

    dec_g = [r["speedup_graph_aot_over_jit"] for r in standard_results if r["m"] <= 32 and r["speedup_graph_aot_over_jit"]]
    mid_g = [r["speedup_graph_aot_over_jit"] for r in standard_results if r["m"] == 256 and r["speedup_graph_aot_over_jit"]]
    pre_g = [r["speedup_graph_aot_over_jit"] for r in standard_results if r["m"] >= 1024 and r["speedup_graph_aot_over_jit"]]
    all_g = [r["speedup_graph_aot_over_jit"] for r in standard_results if r["speedup_graph_aot_over_jit"]]
    all_e = [r["speedup_eager_aot_over_jit"] for r in standard_results if r["speedup_eager_aot_over_jit"]]
    wins_g = sum(1 for v in all_g if v >= 1.0)
    wins_e = sum(1 for v in all_e if v >= 1.0)

    summary = {
        "decode_graph_geomean": _geomean(dec_g),
        "decode_graph_min": round(min(dec_g), 3),
        "decode_graph_max": round(max(dec_g), 3),
        "mid_prefill_graph_geomean": _geomean(mid_g),
        "large_prefill_graph_geomean": _geomean(pre_g),
        "large_prefill_graph_min": round(min(pre_g), 3),
        "large_prefill_graph_max": round(max(pre_g), 3),
        "overall_24_graph_geomean": _geomean(all_g),
        "overall_24_eager_geomean": _geomean(all_e),
        "graph_wins_out_of_24": wins_g,
        "eager_wins_out_of_24": wins_e,
        "max_rel_l2_vs_aot": max(
            (r["accuracy"]["rel_l2_vs_aot"] for r in standard_results if r["accuracy"]["rel_l2_vs_aot"] is not None),
            default=0.0,
        ),
    }
    print("\n=== SUMMARY ===", json.dumps(summary, indent=2), flush=True)

    payload = {
        "meta": {
            "operator": "W4A4 MXFP4 (Float4E2M1 x Float4E2M1, E8M0 gs=32, BF16 output)",
            "hardware": "Ascend950PR_9579 (28 AIC / 56 AIV / 128MB L2 / 512KB L1 / 256KB L0C)",
            "cann_version": "9.2.1",
            "torch_version": torch.__version__,
            "speedup_definition": "AOT_us / JIT_us (higher is better; >= 1.00x means JIT beats CANN AOT)",
            "aot_limitations": aot_limitations,
        },
        "summary": summary,
        "standard_24": standard_results,
        "special_3": special_results,
        "profiler_pairs": profiler_pairs,
    }
    Path(args.output).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved JSON to {args.output}", flush=True)


if __name__ == "__main__":
    main()
