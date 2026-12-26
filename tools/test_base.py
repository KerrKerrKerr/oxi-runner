"""Verify Burn Base (EDMUnet2D) accuracy and benchmark vs PyTorch for 64L2 / 96L2 / teacher."""

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
BASE_EXP = ROOT.parent / "oxi-base"
DEC_EXP = ROOT.parent / "oxi-decoder"
VAL_SAMPLE = BASE_EXP / "data/validation/1001466510-200-301-3.pt"

T_STAGE1 = math.atan(160.0)
T_STAGE2 = math.atan(0.7)

sys.path.insert(0, str(BASE_EXP))
sys.path.insert(0, str(DEC_EXP))
TD_REPO = os.environ.get("TERRAIN_DIFFUSION_DIR")
if TD_REPO:
    sys.path.insert(0, TD_REPO)

from models import build_student  # noqa: E402
import teacher_cuda  # noqa: E402
from terrain_diffusion.models.edm_unet import EDMUnet2D  # noqa: E402


def load_torch_model(variant: str, weights_path: Path):
    if variant == "teacher_192L3":
        net = EDMUnet2D.from_pretrained(str(DEC_EXP / "model-30m"), subfolder="base_model")
    else:
        net = build_student(variant, device="cpu", channels_last=False)
        sd = load_file(str(weights_path))
        missing, unexpected = net.load_state_dict(sd, strict=False)
        assert not unexpected, f"unexpected keys: {unexpected}"
        assert all(k.startswith("logvar_") for k in missing), f"missing non-logvar keys: {missing}"
    return net.eval().requires_grad_(False)


@torch.inference_mode()
def make_fixture(net_cpu, val_rec: dict, batch: int, stage: int, out_path: Path):
    if stage == 1:
        x = val_rec["x_init"][:batch].float().contiguous()
        cond = val_rec["cond_init"][:batch].float().contiguous()
        angle = T_STAGE1
    else:
        m, n = val_rec["s2_shape"]
        mi, ni = m + 2, n + 2
        cond_s2 = val_rec["cond_init"].view(mi, ni, 58)[1 : 1 + m, 1 : 1 + n].reshape(m * n, 58)
        x = val_rec["x_step2"][:batch].float().contiguous()
        cond = cond_s2[:batch].float().contiguous()
        angle = T_STAGE2
    t = torch.full((batch,), angle, dtype=torch.float32)
    expected = net_cpu(x, noise_labels=t, conditional_inputs=[cond]).float().contiguous()
    assert torch.isfinite(expected).all()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        {
            "x": x,
            "condition": cond,
            "angle": torch.tensor([angle], dtype=torch.float32),
            "expected": expected,
        },
        str(out_path),
    )
    return x, cond, angle, expected


@torch.inference_mode()
def bench_torch_gpu(net_cpu, x, cond, angle: float, dtype: torch.dtype, warmup: int, runs: int):
    torch.backends.cudnn.benchmark = True
    teacher_cuda._patch_global_mp_ops()
    net = net_cpu.to(device="cuda", dtype=dtype)
    teacher_cuda._patch_model_modules(net, use_channels_last=True)
    b = x.shape[0]
    xg = x.to(device="cuda", dtype=dtype).to(memory_format=torch.channels_last)
    cg = cond.to(device="cuda", dtype=dtype)
    tg = torch.full((b,), angle, device="cuda", dtype=dtype)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            _ = net(xg, noise_labels=tg, conditional_inputs=[cg])
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    eager = []
    for _ in range(min(runs, 20)):
        t0 = time.perf_counter()
        y = net(xg, noise_labels=tg, conditional_inputs=[cg])
        torch.cuda.synchronize()
        eager.append((time.perf_counter() - t0) * 1e3)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        yg = net(xg, noise_labels=tg, conditional_inputs=[cg])
    torch.cuda.synchronize()
    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize()

    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    gt = []
    for _ in range(runs):
        ev0.record()
        g.replay()
        ev1.record()
        torch.cuda.synchronize()
        gt.append(ev0.elapsed_time(ev1))

    y_cpu = yg.float().cpu()
    del g, yg, y, xg, cg, tg, net
    torch.cuda.empty_cache()
    return dict(
        eager_p50_ms=float(np.median(eager)),
        graph_p50_ms=float(np.median(gt)),
        out=y_cpu,
    )


@torch.inference_mode()
def bench_torch_cpu(net_cpu, x, cond, angle: float, threads: int, runs: int):
    teacher_cuda._patch_global_mp_ops()
    teacher_cuda._patch_model_modules(net_cpu, use_channels_last=False)
    prev = torch.get_num_threads()
    torch.set_num_threads(threads)
    t = torch.full((x.shape[0],), angle, dtype=torch.float32)
    _ = net_cpu(x, noise_labels=t, conditional_inputs=[cond])
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = net_cpu(x, noise_labels=t, conditional_inputs=[cond])
        times.append((time.perf_counter() - t0) * 1e3)
    torch.set_num_threads(prev)
    return float(np.median(times))


def run_burn(exe: Path, weights: Path, fixture: Path, device: str, dtype: str, graph: bool, warmup: int, runs: int, extra_env: dict):
    cmd = [
        str(exe),
        "--device", device,
        "--dtype", dtype,
        "--weights", str(weights),
        "base", str(fixture),
        "--warmup", str(warmup),
        "--runs", str(runs),
    ]
    if graph:
        cmd.append("--graph")
    env = dict(os.environ, **extra_env)
    proc = subprocess.run(cmd, check=True, text=True, stdout=subprocess.PIPE, env=env)
    return json.loads(proc.stdout.splitlines()[-1])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exe", type=Path, default=ROOT / "target/release/oxi-runner")
    p.add_argument("--cpu-exe", type=Path, default=ROOT / "target/cpu/release/oxi-runner")
    p.add_argument("--variants", nargs="+", default=["64L2", "96L2"])
    p.add_argument("--batches", nargs="+", type=int, default=[1, 4, 8, 16])
    p.add_argument("--mode", choices=["cpu", "cuda", "both"], default="both")
    p.add_argument("--tiles", default="4,8,2", help="OXI_TILES value (empty to unset)")
    p.add_argument("--warmup", type=int, default=8)
    p.add_argument("--runs", type=int, default=30)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--report", type=Path, default=ROOT / "results/base-bench.json")
    args = p.parse_args()

    val_rec = torch.load(VAL_SAMPLE, map_location="cpu", weights_only=True)
    summary = {}

    for variant in args.variants:
        weights = (
            DEC_EXP / "model-30m/base_model/diffusion_pytorch_model.safetensors"
            if variant == "teacher_192L3"
            else BASE_EXP / f"exports/{variant}.safetensors"
        )
        print(f"\n================ {variant} ({weights.name}) ================", flush=True)
        net_cpu = load_torch_model(variant, weights)
        v_res = {"weights": str(weights), "cpu": {}, "cuda": {}}

        # Generate fixtures for Stage 1 (all requested batches) + Stage 2 (batch 4)
        fixtures = {}
        for bs in args.batches:
            fpath = ROOT / "scratch" / f"base-{variant}-s1-b{bs}.safetensors"
            fixtures[("s1", bs)] = (fpath, *make_fixture(net_cpu, val_rec, bs, stage=1, out_path=fpath))
        f_s2 = ROOT / "scratch" / f"base-{variant}-s2-b4.safetensors"
        fixtures[("s2", 4)] = (f_s2, *make_fixture(net_cpu, val_rec, 4, stage=2, out_path=f_s2))

        if args.mode in ("cpu", "both"):
            for key in [("s1", 1), ("s1", 4), ("s2", 4)]:
                if key not in fixtures:
                    continue
                fpath, x, cond, angle, _ = fixtures[key]
                b_runs = 5 if key[1] == 1 else 3
                res = run_burn(
                    args.cpu_exe if args.cpu_exe.exists() else args.exe,
                    weights, fpath, "cpu", "fp32", False, warmup=1, runs=b_runs,
                    extra_env={"RAYON_NUM_THREADS": str(args.threads)},
                )
                net_fresh = load_torch_model(variant, weights)
                t_ms = bench_torch_cpu(net_fresh, x, cond, angle, threads=args.threads, runs=b_runs)
                del net_fresh
                mae, mx = res["error"]["mae"], res["error"]["max"]
                assert mae < 1e-4 and mx < 5e-3, f"CPU FP32 accuracy fail {variant} {key}: {res['error']}"
                ratio = t_ms / res["p50_ms"] * 100.0
                print(
                    f"  CPU FP32 {args.threads}t {key[0]} b={key[1]:2d} | Burn={res['p50_ms']:7.2f}ms "
                    f"Torch={t_ms:7.2f}ms ({ratio:5.1f}% of Torch) | MAE={mae:.2e} max={mx:.2e}",
                    flush=True,
                )
                v_res["cpu"][f"{key[0]}_b{key[1]}"] = dict(
                    burn_p50_ms=res["p50_ms"], torch_p50_ms=t_ms, pct_of_torch=round(ratio, 1), error=res["error"]
                )

        if args.mode in ("cuda", "both"):
            tile_env = {"OXI_TILES": args.tiles} if args.tiles else {}
            # First check CUDA FP32 accuracy on Stage 1 b=4 and Stage 2 b=4
            for key in [("s1", 4), ("s2", 4)]:
                if key not in fixtures:
                    continue
                fpath = fixtures[key][0]
                res32 = run_burn(args.exe, weights, fpath, "cuda", "fp32", False, warmup=2, runs=5, extra_env=tile_env)
                mae, mx = res32["error"]["mae"], res32["error"]["max"]
                assert mae < 1e-4 and mx < 5e-3, f"CUDA FP32 accuracy fail {variant} {key}: {res32['error']}"
                print(
                    f"  CUDA FP32 eager {key[0]} b= 4 | Burn={res32['p50_ms']:7.2f}ms | MAE={mae:.2e} max={mx:.2e}",
                    flush=True,
                )
                v_res["cuda"][f"fp32_{key[0]}_b4"] = dict(burn_p50_ms=res32["p50_ms"], error=res32["error"])

            # Now benchmark CUDA FP16 across all batch sizes (eager & graph) vs PyTorch CUDA FP16
            for bs in args.batches:
                fpath, x, cond, angle, expected = fixtures[("s1", bs)]
                burn_eager = run_burn(args.exe, weights, fpath, "cuda", "fp16", False, args.warmup, args.runs, tile_env)
                burn_graph = run_burn(args.exe, weights, fpath, "cuda", "fp16", True, args.warmup, args.runs, tile_env)
                net_fresh = load_torch_model(variant, weights)
                torch_fp16 = bench_torch_gpu(net_fresh, x, cond, angle, torch.float16, args.warmup, args.runs)
                del net_fresh
                t_err = (torch_fp16["out"] - expected).abs()
                t_mae, t_max = float(t_err.mean()), float(t_err.max())
                for tag, r in (("eager", burn_eager), ("graph", burn_graph)):
                    assert r["error"]["mae"] < 0.02 and r["error"]["max"] < 0.5, f"CUDA FP16 fail {variant} b={bs} {tag}: {r['error']}"
                pct_graph = torch_fp16["graph_p50_ms"] / burn_graph["p50_ms"] * 100.0
                pct_eager = torch_fp16["eager_p50_ms"] / burn_eager["p50_ms"] * 100.0
                print(
                    f"  CUDA FP16 b={bs:2d} | Graph: Burn={burn_graph['p50_ms']:6.2f}ms ({burn_graph['per_win_ms']:.2f}ms/w) "
                    f"vs Torch={torch_fp16['graph_p50_ms']:6.2f}ms ({pct_graph:5.1f}% of Torch) | "
                    f"Eager: Burn={burn_eager['p50_ms']:6.2f}ms vs Torch={torch_fp16['eager_p50_ms']:6.2f}ms ({pct_eager:5.1f}%) | "
                    f"Burn MAE={burn_graph['error']['mae']:.4f} (Torch FP16 MAE={t_mae:.4f})",
                    flush=True,
                )
                v_res["cuda"][f"fp16_b{bs}"] = dict(
                    burn_graph_ms=burn_graph["p50_ms"],
                    burn_eager_ms=burn_eager["p50_ms"],
                    torch_graph_ms=torch_fp16["graph_p50_ms"],
                    torch_eager_ms=torch_fp16["eager_p50_ms"],
                    graph_pct_of_torch=round(pct_graph, 1),
                    burn_error=burn_graph["error"],
                    torch_fp16_error=dict(mae=t_mae, max=t_max),
                )

            # Stage 2 FP16 accuracy check
            f_s2, x2, c2, a2, exp2 = fixtures[("s2", 4)]
            b2 = run_burn(args.exe, weights, f_s2, "cuda", "fp16", True, warmup=3, runs=10, extra_env=tile_env)
            assert b2["error"]["mae"] < 0.02 and b2["error"]["max"] < 0.5, b2["error"]
            print(f"  CUDA FP16 s2 b= 4 | Burn graph={b2['p50_ms']:6.2f}ms | MAE={b2['error']['mae']:.4f} max={b2['error']['max']:.4f}", flush=True)
            v_res["cuda"]["fp16_s2_b4"] = dict(burn_graph_ms=b2["p50_ms"], error=b2["error"])

        summary[variant] = v_res

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved benchmark report to {args.report}", flush=True)


if __name__ == "__main__":
    main()
