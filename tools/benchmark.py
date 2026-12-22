"""Compare two separate processes on the same visible GPU. Run in the training venv."""

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def pytorch(args, paths):
    import torch
    from decoder import LowResDecoder
    from safetensors.torch import load_file, save_file

    torch.set_num_threads(4)
    if args.device == "cuda":
        assert torch.cuda.device_count() == 1, "isolate GPU with CUDA_VISIBLE_DEVICES"
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.benchmark = True
        sync = torch.cuda.synchronize
    else:
        sync = lambda: None
    layout = torch.channels_last if args.layout == "nhwc" else torch.contiguous_format
    dtype = torch.float32 if args.dtype == "fp32" else torch.float16
    with torch.inference_mode():
        start = time.perf_counter()
        model = LowResDecoder().eval()
        model.load_state_dict(load_file(args.reference / "proposed.safetensors"))
        model.layout = layout
        model.to(device=args.device, dtype=dtype, memory_format=layout)
        sync()
        init = (time.perf_counter() - start) * 1000
        samples = [load_file(p) for p in paths]
        z, noise = [
            torch.cat([s[k] for s in samples]).to(args.device, dtype=dtype)
            for k in ("z", "noise")
        ]
        sync()
        timings = []
        if args.graph:
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                for _ in range(3):
                    model(z, noise)
            sync()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                y = model(z, noise)
        for i in range(1 + args.warmup + args.runs):
            start = time.perf_counter()
            if args.graph:
                graph.replay()
            else:
                y = model(z, noise)
            sync()
            ms = (time.perf_counter() - start) * 1000
            if i == 0:
                first = ms
            elif i > args.warmup:
                timings.append(ms)
        y = y.float().cpu().contiguous()
        assert torch.isfinite(y).all()
        save_file({"residual": y}, args.output)
        errors = (y - torch.cat([s["expected"] for s in samples])).abs()
        median = statistics.median(timings)
        print(
            json.dumps(
                {
                    "backend": "torch-" + args.layout,
                    "graph": args.graph,
                    "torch": str(torch.__version__),
                    "cudnn": torch.backends.cudnn.version(),
                    "device": args.device,
                    "dtype": args.dtype,
                    "batch": len(paths),
                    "warmup": args.warmup,
                    "init_ms": init,
                    "first_ms": first,
                    "times_ms": timings,
                    "p50_ms": median,
                    "p95_ms": sorted(timings)[math.ceil(0.95 * len(timings)) - 1],
                    "windows_per_s": 1000 * len(paths) / median,
                    "errors": [
                        {"mae": e.mean().item(), "max": e.max().item()} for e in errors
                    ],
                }
            )
        )


def compare(a, paths):
    import numpy as np
    from safetensors.numpy import load_file

    scratch = ROOT / "scratch"
    scratch.mkdir(exist_ok=True)
    weights = a.reference / "proposed.safetensors"
    sha = hashlib.sha256(weights.read_bytes()).hexdigest()
    common = ["--warmup", str(a.warmup), "--runs", str(a.runs)]
    if a.graph:
        common.append("--graph")
    device = ["--device", a.device, "--dtype", a.dtype]
    env = dict(os.environ, RAYON_NUM_THREADS="4")
    runs = {
        "burn": [
            a.exe,
            "--weights",
            weights,
            *device,
            "bench",
            *common,
            "--output",
            scratch / "burn.safetensors",
            *paths,
        ]
    }
    for layout in ("nchw", "nhwc"):
        runs[layout] = [
            sys.executable,
            Path(__file__).resolve(),
            "--torch",
            "--reference",
            a.reference,
            *device,
            *common,
            "--layout",
            layout,
            "--batch",
            str(a.batch),
            "--output",
            scratch / f"{layout}.safetensors",
        ]
    outputs = {}
    rows = []
    for name, cmd in runs.items():
        print(
            f"{a.device} {a.dtype} batch={a.batch} {name}", file=sys.stderr, flush=True
        )
        proc = subprocess.run(
            cmd, check=True, stdout=subprocess.PIPE, text=True, env=env
        )
        row = json.loads(proc.stdout.strip().splitlines()[-1])
        rows.append(row)
        print(
            f"  median {row['p50_ms']:.3f} ms, p95 {row['p95_ms']:.3f} ms, errors {row['errors'][0]}",
            file=sys.stderr,
        )
        outputs[name] = load_file(scratch / f"{name}.safetensors")["residual"]
        assert (
            outputs[name].shape == (a.batch, 1, 512, 512)
            and np.isfinite(outputs[name]).all()
        )
    differences = {}
    for k in ("nchw", "nhwc"):
        e = np.abs(outputs["burn"] - outputs[k])
        differences[k] = {"mae": float(e.mean()), "max": float(e.max())}
    report = {
        "weights_sha256": sha,
        "inputs": [p.name for p in paths],
        "runs": rows,
        "burn_vs_torch": differences,
    }
    a.output.parent.mkdir(exist_ok=True, parents=True)
    a.output.write_text(json.dumps(report, indent=2) + "\n")
    print(differences)
    mae, peak = (1e-4, 2e-3) if a.dtype == "fp32" else (0.02, 0.3)
    for row in rows:
        for e in row["errors"]:
            if e["mae"] > mae or e["max"] > peak:
                raise ValueError(f"{row['backend']} outside expected error range: {e}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--reference", type=Path, default=ROOT.parent / "oxi-decoder/handoff/reference"
    )
    p.add_argument("--exe", type=Path, default=ROOT / "target/release/oxi-runner")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--dtype", choices=("fp32", "fp16"), default="fp32")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--runs", type=int, default=50)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--torch", action="store_true")
    p.add_argument("--graph", action="store_true")
    p.add_argument("--layout", choices=("nhwc", "nchw"), default="nhwc")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.graph and a.device != "cuda":
        p.error("--graph requires CUDA")
    paths = [
        a.reference / ("coast.safetensors" if i % 2 else "mountains.safetensors")
        for i in range(a.batch)
    ]
    (pytorch if a.torch else compare)(a, paths)
