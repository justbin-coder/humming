"""Apples-to-apples JIT (CATLASS Python TLA) vs CANN 9.2.1 AOT (npu_quant_matmul) benchmark on Ascend 950PR.

Measures for every shape:
- Paired Eager e2e_us (host wall clock + sync), device_event_us (NPU Event),
- Paired NPUGraph (ACLGraph) replay latency (10-call captured loop / 10 = pure steady-state device us),
- Accuracy vs FP32 Golden (rel_l2_vs_ref, cos_sim) and vs AOT (rel_l2_vs_aot),
- Special cases: 1D (N,) bias (including AOT EZ0012 check), non-128-aligned (M=33, N=1000, K=1024), odd M=7,
- torch_npu.profiler (Level1 + PipeUtilization) kernel_details.csv pipe ratios on M=16 and M=4096.

Outputs structured JSON to `--output` (default `/workspace/jit_vs_aot_950.json`).
"""

from __future__ import annotations

import argparse
import csv
import json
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

from humming_npu.kernels.w4a8_mxfp_tla import run_w4a8_mxfp_tla  # noqa: E402
from humming_npu.transform.w4a8_mxfp import pack_fp4_weight_to_zn, shift_e8m0_weight_scale  # noqa: E402
from humming_npu.tune.heuristics_950 import select_w4a8_tiling_for_m  # noqa: E402

STANDARD_NK = [(4096, 4096), (7168, 4096), (1536, 7168)]
STANDARD_M = [1, 4, 8, 16, 32, 256, 1024, 4096]


def make_w4a8_inputs(m: int, n: int, k: int, *, with_bias: bool = False, seed: int = 42) -> dict[str, Any]:
    torch.manual_seed(seed)
    a_f32 = torch.randn(m, k, dtype=torch.float32) * 0.5
    b_f32 = torch.randn(k, n, dtype=torch.float32) * 0.5
    qa, sa, a_ref = gen_data.quantize_mx_fp8(a_f32, 1, torch.float8_e4m3fn)
    qb, sb, b_ref = gen_data.quantize_mx_fp4(b_f32, 0, "f4e2m1")

    a_fp8 = qa.contiguous().npu()
    sa_u8 = sa.contiguous().view(torch.uint8).npu()
    weight_u8 = qb.contiguous().view(torch.uint8).npu()
    weight_zn_i8 = pack_fp4_weight_to_zn(weight_u8)
    weight_scale_u8 = sb.contiguous().view(torch.uint8).transpose(0, 1).contiguous().npu()
    weight_scale_shifted_i8 = shift_e8m0_weight_scale(weight_scale_u8)
    ref_f32 = (a_ref @ b_ref).to(torch.float32)

    bias_bf16 = None
    bias_f32 = None
    if with_bias:
        bias_cpu = torch.randn(n, dtype=torch.float32) * 0.25
        ref_f32 = ref_f32 + bias_cpu.unsqueeze(0)
        bias_bf16 = bias_cpu.to(torch.bfloat16).npu()
        bias_f32 = bias_cpu.npu()

    return {
        "a_fp8": a_fp8,
        "sa_u8": sa_u8,
        "weight_u8": weight_u8,
        "weight_scale_u8": weight_scale_u8,
        "weight_zn_i8": weight_zn_i8,
        "weight_scale_i8": weight_scale_shifted_i8,
        "bias_bf16": bias_bf16,
        "bias_f32": bias_f32,
        "ref_f32": ref_f32,
    }


def prepare_aot_tensors(data: dict[str, Any], m: int, n: int, k: int) -> dict[str, Any]:
    w_nz = torch_npu.npu_format_cast(
        data["weight_u8"].contiguous(),
        29,
        customize_dtype=torch.float8_e4m3fn,
        input_dtype=torch_npu.float4_e2m1fn_x2,
    ).transpose(-1, -2)
    ws_aot = data["weight_scale_u8"].reshape(n, k // 64, 2).transpose(-3, -2)
    sa_aot = data["sa_u8"].reshape(m, k // 64, 2).contiguous()
    bias_2d = data["bias_bf16"].unsqueeze(0).contiguous() if data["bias_bf16"] is not None else None
    return {"w_nz": w_nz, "ws_aot": ws_aot, "sa_aot": sa_aot, "bias_2d": bias_2d}


def call_aot(a_fp8: torch.Tensor, aot: dict[str, Any]) -> torch.Tensor:
    return torch_npu.npu_quant_matmul(
        a_fp8,
        aot["w_nz"],
        aot["ws_aot"],
        scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale=aot["sa_aot"],
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        bias=aot["bias_2d"],
        output_dtype=torch.bfloat16,
        x2_dtype=torch_npu.float4_e2m1fn_x2,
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
    if not csvs:
        return {"error": "no kernel_details.csv"}
    fields = [
        "Name",
        "Duration(us)",
        "Block Num",
        "Mix Block Num",
        "aic_mac_time(us)",
        "aic_mac_ratio",
        "aic_mte1_time(us)",
        "aic_mte1_ratio",
        "aic_mte2_time(us)",
        "aic_mte2_ratio",
        "aic_fixpipe_time(us)",
        "aic_fixpipe_ratio",
        "aiv_vec_time(us)",
        "aiv_vec_ratio",
        "aiv_mte2_time(us)",
        "aiv_mte2_ratio",
        "aiv_mte3_time(us)",
        "aiv_mte3_ratio",
    ]
    with open(csvs[0], newline="") as f:
        for row in csv.DictReader(f):
            if name_substr in row.get("Name", ""):
                return {k: row[k] for k in fields if k in row}
    return {"error": f"kernel containing {name_substr!r} not found"}


def eval_case(
    *,
    case_id: str,
    m: int,
    n: int,
    k: int,
    with_bias: bool = False,
    test_aot_1d_bias: bool = False,
    iters: int = 20,
) -> dict[str, Any]:
    data = make_w4a8_inputs(m, n, k, with_bias=with_bias, seed=42 + m + n)
    tiling_cfg = select_w4a8_tiling_for_m(m, n, k)
    out_jit_buf = torch.empty((m, n), dtype=torch.bfloat16, device=data["a_fp8"].device)

    def run_jit():
        return run_w4a8_mxfp_tla(
            inputs=data["a_fp8"],
            input_scale=data["sa_u8"],
            weight=data["weight_zn_i8"],
            weight_scale=data["weight_scale_i8"],
            bias=data["bias_f32"] if with_bias else None,
            outputs=out_jit_buf,
            output_dtype=torch.bfloat16,
            block_num=28,
        )

    t0 = time.perf_counter()
    out_jit = run_jit()
    torch.npu.synchronize()
    first_call_s = round(time.perf_counter() - t0, 3)

    jit_f32 = out_jit.float().cpu()
    ref_f32 = data["ref_f32"]
    rel_l2_vs_ref = round((jit_f32 - ref_f32).norm().item() / max(ref_f32.norm().item(), 1e-12), 6)
    cos_vs_ref = round(
        torch.nn.functional.cosine_similarity(jit_f32.flatten(), ref_f32.flatten(), dim=0).item(), 6
    )

    jit_eager = time_eager(run_jit, iters=iters)
    graph_calls = 15 if (m * n * k >= 4096 * 4096 * 4096) else 30
    jit_graph_us = time_npugraph(run_jit, calls=graph_calls)

    entry: dict[str, Any] = {
        "case_id": case_id,
        "m": m,
        "n": n,
        "k": k,
        "with_bias": with_bias,
        "tiling": tiling_cfg,
        "jit_first_call_s": first_call_s,
        "jit": {
            **jit_eager,
            "npugraph_replay_us": jit_graph_us,
            "host_overhead_us": round(jit_eager["e2e_median_us"] - jit_graph_us, 2),
        },
        "accuracy": {
            "rel_l2_vs_ref": rel_l2_vs_ref,
            "cos_vs_ref": cos_vs_ref,
        },
    }

    # Check AOT 1D bias rejection if requested
    if test_aot_1d_bias and data["bias_bf16"] is not None:
        try:
            aot_t = prepare_aot_tensors(data, m, n, k)
            torch_npu.npu_quant_matmul(
                data["a_fp8"],
                aot_t["w_nz"],
                aot_t["ws_aot"],
                scale_dtype=torch_npu.float8_e8m0fnu,
                pertoken_scale=aot_t["sa_aot"],
                pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
                bias=data["bias_bf16"],  # 1D (N,)
                output_dtype=torch.bfloat16,
                x2_dtype=torch_npu.float4_e2m1fn_x2,
                group_sizes=[0, 0, 32],
            )
            entry["aot_1d_bias_status"] = "accepted"
        except Exception as exc:  # noqa: BLE001
            entry["aot_1d_bias_status"] = f"rejected: {str(exc).splitlines()[0]}"

    # Run AOT baseline (with 2D bias if with_bias)
    try:
        aot_t = prepare_aot_tensors(data, m, n, k)
        out_aot = call_aot(data["a_fp8"], aot_t)
        torch.npu.synchronize()
        aot_f32 = out_aot.float().cpu()
        rel_l2_vs_aot = round((jit_f32 - aot_f32).norm().item() / max(aot_f32.norm().item(), 1e-12), 6)
        entry["accuracy"]["rel_l2_vs_aot"] = rel_l2_vs_aot

        def run_aot():
            return call_aot(data["a_fp8"], aot_t)

        aot_eager = time_eager(run_aot, iters=iters)
        aot_graph_us = time_npugraph(run_aot, calls=graph_calls)
        entry["aot"] = {
            **aot_eager,
            "npugraph_replay_us": aot_graph_us,
            "host_overhead_us": round(aot_eager["e2e_median_us"] - aot_graph_us, 2),
        }
        entry["speedup_vs_aot"] = {
            "npugraph": round(aot_graph_us / max(jit_graph_us, 1e-6), 3),
            "e2e": round(aot_eager["e2e_median_us"] / max(jit_eager["e2e_median_us"], 1e-6), 3),
        }
        entry["ratio_jit_over_aot"] = {
            "npugraph": round(jit_graph_us / max(aot_graph_us, 1e-6), 3),
            "e2e": round(jit_eager["e2e_median_us"] / max(aot_eager["e2e_median_us"], 1e-6), 3),
        }
    except Exception as exc:  # noqa: BLE001
        entry["aot"] = {"error": str(exc).splitlines()[0]}
        entry["speedup_vs_aot"] = None
        entry["ratio_jit_over_aot"] = None

    sp_g = entry["speedup_vs_aot"]["npugraph"] if entry.get("speedup_vs_aot") else "N/A"
    sp_e = entry["speedup_vs_aot"]["e2e"] if entry.get("speedup_vs_aot") else "N/A"
    print(
        f"[{case_id}] M={m:4d} N={n:4d} K={k:4d} | "
        f"JIT graph={jit_graph_us:6.2f}us e2e={jit_eager['e2e_median_us']:6.1f}us | "
        f"AOT graph={entry['aot'].get('npugraph_replay_us', 'ERR')} e2e={entry['aot'].get('e2e_median_us', 'ERR')} | "
        f"sp_graph={sp_g}x sp_e2e={sp_e}x rel_aot={entry['accuracy'].get('rel_l2_vs_aot', 'N/A')}",
        flush=True,
    )
    return entry


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="/workspace/jit_vs_aot_950.json")
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()

    torch.npu.set_device(0)
    props = torch.npu.get_device_properties(0)
    report: dict[str, Any] = {
        "hardware": {
            "device_name": torch.npu.get_device_name(0),
            "cube_core_num": int(getattr(props, "cube_core_num", 28)),
            "vector_core_num": int(getattr(props, "vector_core_num", 56)),
            "l2_cache_mb": int(getattr(props, "L2_cache_size", 128 * 1024 * 1024)) // (1024 * 1024),
            "total_memory_mb": int(getattr(props, "total_memory", 0)) // (1024 * 1024),
            "torch": torch.__version__,
            "torch_npu": torch_npu.__version__,
        },
        "standard_cases": [],
        "special_cases": [],
        "profiles": {},
    }

    for n, k in STANDARD_NK:
        for m in STANDARD_M:
            report["standard_cases"].append(
                eval_case(case_id=f"std_{m}x{n}x{k}", m=m, n=n, k=k, iters=args.iters)
            )

    report["special_cases"].append(
        eval_case(
            case_id="special_bias_1d_16x4096x4096",
            m=16,
            n=4096,
            k=4096,
            with_bias=True,
            test_aot_1d_bias=True,
            iters=args.iters,
        )
    )
    report["special_cases"].append(
        eval_case(
            case_id="special_unaligned_33x1000x1024",
            m=33,
            n=1000,
            k=1024,
            with_bias=False,
            iters=args.iters,
        )
    )
    report["special_cases"].append(
        eval_case(
            case_id="special_decode_odd_m_7x1536x7168",
            m=7,
            n=1536,
            k=7168,
            with_bias=False,
            iters=args.iters,
        )
    )

    # Profile final best JIT vs AOT on M=16 (4096^2), M=4096 (4096^2), and M=4096 (7168x4096)
    for m, n, k, tag in [
        (16, 4096, 4096, "m16_4096x4096"),
        (4096, 4096, 4096, "m4096_4096x4096"),
        (4096, 7168, 4096, "m4096_7168x4096"),
    ]:
        data = make_w4a8_inputs(m, n, k, seed=77 + m + n)
        out_buf = torch.empty((m, n), dtype=torch.bfloat16, device="npu:0")
        aot_t = prepare_aot_tensors(data, m, n, k)
        report["profiles"][f"jit_{tag}"] = profile_kernel(
            lambda: run_w4a8_mxfp_tla(
                inputs=data["a_fp8"],
                input_scale=data["sa_u8"],
                weight=data["weight_zn_i8"],
                weight_scale=data["weight_scale_i8"],
                outputs=out_buf,
                output_dtype=torch.bfloat16,
                block_num=28,
            ),
            "w4a8_mx_matmul",
            f"/tmp/prof_final_jit_{tag}",
        )
        report["profiles"][f"aot_{tag}"] = profile_kernel(
            lambda: call_aot(data["a_fp8"], aot_t),
            "QuantBatchMatmulV4",
            f"/tmp/prof_final_aot_{tag}",
        )

    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote benchmark report to {args.output}")


if __name__ == "__main__":
    main()
