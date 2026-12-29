"""Evaluation / profiling helper for Ascend 950 W4A8 MXFP CATLASS TLA kernel.

Usage:
  python3 tools/eval_w4a8.py --m 4096 --n 4096 --k 4096 --tm 128 --tn 128 --tk 128 \
      --swizzle 8 [--bias] [--profile] [--label name]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401

MX_DIR = "/workspace/catlass-src/examples/python/tla_dsl/tla/kernel/matmul/mx_mmad"
if os.path.isdir(MX_DIR) and MX_DIR not in sys.path:
    sys.path.insert(0, MX_DIR)
import gen_data  # noqa: E402

from humming_npu.kernels.w4a8_mxfp_tla import run_w4a8_mxfp_tla  # noqa: E402
from humming_npu.transform.w4a8_mxfp import pack_fp4_weight_to_zn, shift_e8m0_weight_scale  # noqa: E402


def make_data(m: int, n: int, k: int, with_bias: bool, seed: int = 0):
    torch.manual_seed(seed)
    a_f32 = torch.randn(m, k, dtype=torch.float32) * 0.5
    b_f32 = torch.randn(k, n, dtype=torch.float32) * 0.5
    qa, sa, a_ref = gen_data.quantize_mx_fp8(a_f32, 1, torch.float8_e4m3fn)
    qb, sb, b_ref = gen_data.quantize_mx_fp4(b_f32, 0, "f4e2m1")
    weight_u8 = qb.contiguous().view(torch.uint8).npu()
    weight_zn = pack_fp4_weight_to_zn(weight_u8)
    weight_scale_u8 = sb.contiguous().view(torch.uint8).transpose(0, 1).contiguous().npu()
    weight_scale_shifted = shift_e8m0_weight_scale(weight_scale_u8)
    a_fp8 = qa.contiguous().npu()
    sa_u8 = sa.contiguous().view(torch.uint8).npu()
    ref = (a_ref @ b_ref).to(torch.float32)
    bias_bf16 = None
    if with_bias:
        bias_f32 = torch.randn(n, dtype=torch.float32) * 0.25
        ref = ref + bias_f32.unsqueeze(0)
        bias_bf16 = bias_f32.to(torch.bfloat16).npu()
    return {
        "a_fp8": a_fp8,
        "sa_u8": sa_u8,
        "weight_u8": weight_u8,
        "weight_zn": weight_zn,
        "weight_scale_u8": weight_scale_u8,
        "weight_scale_shifted": weight_scale_shifted,
        "bias": bias_bf16,
        "ref": ref,
    }


def aot_ref(a_fp8, sa_u8, weight_u8, weight_scale_u8, bias_bf16=None):
    n, half_k = weight_u8.shape
    k = half_k * 2
    w_nz = torch_npu.npu_format_cast(
        weight_u8.contiguous(),
        29,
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


def run_jit(
    data, tm, tn, tk, swizzle, block_num=28, with_bias=False, outputs=None, credits=2, l0_tk=0, scale_mult=16
):
    return run_w4a8_mxfp_tla(
        inputs=data["a_fp8"],
        input_scale=data["sa_u8"],
        weight=data["weight_zn"],
        weight_scale=data["weight_scale_shifted"],
        bias=data["bias"] if with_bias else None,
        outputs=outputs,
        output_dtype=torch.bfloat16,
        tm=tm,
        tn=tn,
        tk=tk,
        l0_tk=l0_tk,
        block_num=block_num,
        swizzle_m=swizzle,
        credits=credits,
        scale_k_mult=scale_mult,
    )


def graph_replay_us(
    data, tm, tn, tk, swizzle, block_num, with_bias, credits=2, l0_tk=0, scale_mult=16, calls=10, reps=10
):
    out = torch.empty((data["a_fp8"].shape[0], data["weight_u8"].shape[0]),
                      dtype=torch.bfloat16, device=data["a_fp8"].device)
    # warmup eager
    for _ in range(3):
        run_jit(data, tm, tn, tk, swizzle, block_num, with_bias, outputs=out, credits=credits, l0_tk=l0_tk, scale_mult=scale_mult)
    torch.npu.synchronize()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        for _ in range(calls):
            run_jit(data, tm, tn, tk, swizzle, block_num, with_bias, outputs=out, credits=credits, l0_tk=l0_tk, scale_mult=scale_mult)
    for _ in range(3):
        g.replay()
    torch.npu.synchronize()
    times = []
    for _ in range(reps):
        s = torch.npu.Event(enable_timing=True)
        e = torch.npu.Event(enable_timing=True)
        s.record()
        g.replay()
        e.record()
        torch.npu.synchronize()
        times.append(s.elapsed_time(e) * 1000.0 / calls)
    times.sort()
    return times[reps // 2]


def profile_run(data, tm, tn, tk, swizzle, block_num, with_bias, out_dir, credits=2, l0_tk=0, scale_mult=16):
    from torch_npu.profiler import ProfilerActivity, profile

    if os.path.isdir(out_dir):
        import shutil

        shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    exp_config = torch_npu.profiler._ExperimentalConfig(
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
        l2_cache=False,
    )
    # warmup outside profiler
    for _ in range(3):
        run_jit(data, tm, tn, tk, swizzle, block_num, with_bias, credits=credits, l0_tk=l0_tk, scale_mult=scale_mult)
    torch.npu.synchronize()
    with profile(
        activities=[ProfilerActivity.NPU],
        experimental_config=exp_config,
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(out_dir),
    ):
        for _ in range(5):
            run_jit(data, tm, tn, tk, swizzle, block_num, with_bias, credits=credits, l0_tk=l0_tk, scale_mult=scale_mult)
        torch.npu.synchronize()

    csv_files = list(Path(out_dir).rglob("kernel_details.csv"))
    if not csv_files:
        print("[profile] no kernel_details.csv found")
        return []
    rows = []
    with open(csv_files[0], newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    # print unique kernel names and metrics
    keys = [
        "Name",
        "Duration(us)",
        "Block Dim",
        "aic_mac_ratio",
        "aic_mte1_ratio",
        "aic_mte2_ratio",
        "aic_fixpipe_ratio",
        "aiv_vec_ratio",
        "aiv_mte2_ratio",
        "aiv_mte3_ratio",
    ]
    print("[profile] csv:", csv_files[0])
    print("[profile] columns:", list(rows[0].keys()) if rows else [])
    for row in rows:
        print("[profile]", {k: row.get(k) for k in keys if k in row})
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--m", type=int, required=True)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--k", type=int, required=True)
    p.add_argument("--tm", type=int, default=128)
    p.add_argument("--tn", type=int, default=128)
    p.add_argument("--tk", type=int, default=128)
    p.add_argument("--l0-tk", type=int, default=0)
    p.add_argument("--scale-mult", type=int, default=16)
    p.add_argument("--swizzle", type=int, default=8)
    p.add_argument("--block-num", type=int, default=28)
    p.add_argument("--credits", type=int, default=2)
    p.add_argument("--bias", action="store_true")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--profile-dir", default="/workspace/prof_out")
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--label", default="")
    p.add_argument("--skip-aot", action="store_true")
    p.add_argument("--skip-acc", action="store_true")
    args = p.parse_args()

    torch.npu.set_device(0)
    data = make_data(args.m, args.n, args.k, args.bias)

    t0 = time.perf_counter()
    out = run_jit(data, args.tm, args.tn, args.tk, args.swizzle, args.block_num, args.bias, credits=args.credits, l0_tk=args.l0_tk, scale_mult=args.scale_mult)
    torch.npu.synchronize()
    compile_s = time.perf_counter() - t0

    rel_ref = rel_aot = cos = float("nan")
    if not args.skip_acc:
        jit_f32 = out.float().cpu()
        ref = data["ref"]
        rel_ref = (jit_f32 - ref).norm().item() / max(ref.norm().item(), 1e-12)
        cos = torch.nn.functional.cosine_similarity(
            jit_f32.flatten(), ref.flatten(), dim=0
        ).item()
        if not args.skip_aot:
            aot = aot_ref(
                data["a_fp8"], data["sa_u8"], data["weight_u8"], data["weight_scale_u8"],
                data["bias"] if args.bias else None,
            )
            torch.npu.synchronize()
            aot_f32 = aot.float().cpu()
            rel_aot = (jit_f32 - aot_f32).norm().item() / max(aot_f32.norm().item(), 1e-12)

    # timing
    for _ in range(5):
        run_jit(data, args.tm, args.tn, args.tk, args.swizzle, args.block_num, args.bias, credits=args.credits, l0_tk=args.l0_tk, scale_mult=args.scale_mult)
    torch.npu.synchronize()
    ev_s = [torch.npu.Event(enable_timing=True) for _ in range(args.iters)]
    ev_e = [torch.npu.Event(enable_timing=True) for _ in range(args.iters)]
    e2e = []
    for i in range(args.iters):
        t = time.perf_counter()
        ev_s[i].record()
        run_jit(data, args.tm, args.tn, args.tk, args.swizzle, args.block_num, args.bias, credits=args.credits, l0_tk=args.l0_tk, scale_mult=args.scale_mult)
        ev_e[i].record()
        torch.npu.synchronize()
        e2e.append((time.perf_counter() - t) * 1e6)
    dev = [ev_s[i].elapsed_time(ev_e[i]) * 1000.0 for i in range(args.iters)]
    dev.sort()
    e2e.sort()
    graph_us = float("nan")
    try:
        graph_us = graph_replay_us(
            data, args.tm, args.tn, args.tk, args.swizzle, args.block_num, args.bias,
            credits=args.credits, l0_tk=args.l0_tk, scale_mult=args.scale_mult,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[eval] graph replay failed: {exc}")
    print(
        f"[eval] {args.label} M={args.m} N={args.n} K={args.k} "
        f"tm={args.tm} tn={args.tn} tk={args.tk} l0tk={args.l0_tk} sm={args.scale_mult} sw={args.swizzle} cr={args.credits} bias={int(args.bias)} "
        f"compile={compile_s:.2f}s rel_ref={rel_ref:.5f} rel_aot={rel_aot:.5f} cos={cos:.6f} "
        f"dev_us_med={dev[args.iters // 2]:.1f} e2e_us_med={e2e[args.iters // 2]:.1f} "
        f"graph_us={graph_us:.1f}"
    )
    if args.profile:
        profile_run(
            data, args.tm, args.tn, args.tk, args.swizzle, args.block_num, args.bias,
            args.profile_dir, credits=args.credits, l0_tk=args.l0_tk, scale_mult=args.scale_mult,
        )


if __name__ == "__main__":
    main()
