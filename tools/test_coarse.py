"""Use the unmodified upstream 20-step CPU path as the Coarse oracle."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from terrain_diffusion.inference.world_pipeline import (
    EDMUnet2D,
    WorldPipeline,
    gaussian_noise_patch,
)
from terrain_diffusion.scheduler.dpmsolver import EDMDPMSolverMultistepScheduler
from upstream import coarse_inputs

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT.parent / "oxi-decoder/model-30m"
WEIGHTS = MODEL / "coarse_model/diffusion_pytorch_model.safetensors"


@torch.inference_mode()
def reference(seed, i, j, snr, folder):
    config = WorldPipeline.load_config(str(MODEL))
    config.update(
        seed=seed,
        cond_snr=snr,
        torch_compile=False,
        dtype=None,
        caching_strategy="direct",
    )
    world = WorldPipeline(**config)
    net = EDMUnet2D.from_pretrained(str(MODEL), subfolder=world.COARSE_MODEL_FOLDER)
    world.coarse_model = net.eval().requires_grad_(False)
    world._init_conditioning()
    scheduler = EDMDPMSolverMultistepScheduler(
        sigma_min=0.002, sigma_max=80, sigma_data=0.5
    )
    angles = torch.tensor(snr).atan()
    labels = (angles.tan() / 8).log()
    inputs = []
    net.register_forward_pre_hook(lambda module, args: inputs.append(args[0]))
    output = world._coarse_inference(
        (0, i, j), scheduler, torch.ones(64, 64), angles, list(labels.split(1))
    )
    assert len(inputs) == 20
    noise = gaussian_noise_patch(
        seed + 1, i * 48, j * 48, 64, 64, channels=6, tile_h=64, tile_w=64
    )
    fixture = {
        "noise": torch.as_tensor(noise).float()[None].contiguous(),
        "condition": inputs[0][:, 6:].contiguous(),
        "labels": labels,
    }
    means = torch.tensor(world.kwargs["coarse_means"])
    stds = torch.tensor(world.kwargs["coarse_stds"])
    fields = coarse_inputs(world, (0, i, j), means, stds)
    for field, target in zip(fields, fixture.values(), strict=True):
        torch.testing.assert_close(field, target.squeeze(0), atol=0, rtol=0)
    save_file(fixture, folder / "input.safetensors")
    # Undo WorldPipeline's units and elevation-minus-depth transform.
    sample = output[:6].clone()
    sample[1] = sample[0] - sample[1]
    expected = ((sample - means[:, None, None]) / stds[:, None, None])[None]
    save_file({"sample": expected}, folder / "expected.safetensors")
    return expected


def main(args):
    torch.set_num_threads(8)
    rows = []
    cases = [(12345, -1, 0, [0.5] * 5), (717171, 2, -3, [0.3, 0.1, 1.0, 0.2, 0.7])]
    for seed, i, j, snr in cases[: args.cases]:
        folder = ROOT / "scratch" / f"coarse-{seed}"
        folder.mkdir(parents=True, exist_ok=True)
        expected = reference(seed, i, j, snr, folder)
        for variant in args.variants:
            device, dtype = variant.split("-")
            out = folder / f"{variant}.safetensors"
            cmd = [
                args.exe,
                "--device",
                device,
                "--dtype",
                dtype,
                "--weights",
                WEIGHTS,
                "coarse",
                folder / "input.safetensors",
                "--output",
                out,
                "--runs",
                str(args.runs),
            ]
            proc = subprocess.run(
                cmd,
                check=True,
                text=True,
                stdout=subprocess.PIPE,
                env=dict(os.environ, RAYON_NUM_THREADS="8"),
            )
            actual = load_file(out)["sample"]
            assert actual.shape == expected.shape and torch.isfinite(actual).all()
            delta = (actual - expected).abs()
            row = dict(
                seed=seed,
                tile=[i, j],
                snr=snr,
                variant=variant,
                mae=delta.mean().item(),
                max=delta.max().item(),
                channels=delta.mean((0, 2, 3)).tolist(),
                **json.loads(proc.stdout.splitlines()[-1]),
            )
            print(json.dumps(row), flush=True)
            rows.append(row)
    if args.report:
        report = {
            "weights_sha256": hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
            "reference": "WorldPipeline Coarse CPU FP32, 20 steps",
            "runs": rows,
        }
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for row in rows:
        mae, peak = (0.02, 0.5) if row["variant"].endswith("fp16") else (1e-4, 0.005)
        assert row["mae"] < mae and row["max"] < peak, row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--exe", type=Path, default=ROOT / "target/release/oxi-runner")
    p.add_argument("--cases", type=int, choices=[1, 2], default=2)
    p.add_argument("--runs", type=int, default=0)
    p.add_argument("--report", type=Path)
    p.add_argument(
        "variants", nargs="+", choices=["cpu-fp32", "cuda-fp32", "cuda-fp16"]
    )
    main(p.parse_args())
