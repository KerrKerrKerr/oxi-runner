"""Compare stitched heights for the same checkpoint on the LAND validation split."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from decoder import LowResDecoder
from records import heights, load, split
from safetensors.torch import load_file, save_file

root = Path(__file__).resolve().parents[1]
land = root.parent / "oxi-decoder/runs/land"
weights = root.parent / "oxi-decoder/handoff/reference/proposed.safetensors"


@torch.inference_mode()
def validate(exe, folder, graph):
    torch.set_num_threads(8)
    net = LowResDecoder().eval()
    net.load_state_dict(load_file(weights))
    net.layout = torch.channels_last
    net.to(memory_format=net.layout)
    rows = json.loads((land / "validation.json").read_text())
    paths = []
    groups = []
    for row in rows:
        rec = load(land / "validation" / row["file"])
        assert split(rec["seed"]) == "validation" and rec["n"] == 3
        z, noise = rec["z"].float(), rec["noise"].float()
        expected = net(z, noise)
        groups.append((rec, expected))
        for zi, ni, yi in zip(z, noise, expected, strict=True):
            paths.append(folder / f"{len(paths)}.safetensors")
            save_file(
                {"z": zi[None], "noise": ni[None], "expected": yi[None]}, paths[-1]
            )
    out = folder / "out.safetensors"
    outputs = []
    mode = ["bench", "--graph", "--warmup", "1", "--runs", "3"] if graph else ["decode"]
    for i in range(0, len(paths), 18):
        subprocess.run(
            [
                exe,
                "--device",
                "cuda",
                "--dtype",
                "fp16",
                "--weights",
                weights,
                *mode,
                "--output",
                out,
                *paths[i : i + 18],
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        outputs.append(load_file(out)["residual"].clone())
    outputs = torch.cat(outputs)
    assert torch.isfinite(outputs).all()
    for row, (rec, ref), pred in zip(rows, groups, outputs.split(9), strict=True):
        diff = (heights(rec, pred) - heights(rec, ref)).abs()
        del row["max_m"], row["min_m"]
        row.update(
            mae_m=diff.mean().item(),
            p99_m=diff.quantile(0.99).item(),
            max_m=diff.max().item(),
            max_residual=(pred - ref).abs().max().item(),
        )
    return {
        "reference": "Proposed 100319 CPU fp32",
        "graph": graph,
        "batch": 18,
        "windows": len(paths),
        "groups": rows,
        "mae_m": sum(r["mae_m"] for r in rows) / len(rows),
        "max_m": max(r["max_m"] for r in rows),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("exe", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--graph", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory(dir=root / "scratch") as temp:
        report = validate(args.exe, Path(temp), args.graph)
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(report["windows"], report["mae_m"], report["max_m"])
