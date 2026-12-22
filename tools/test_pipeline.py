"""Compare post-Coarse math to the pinned WorldPipeline, sharing Coarse and Base.

Run via the decoder experiment's launcher; requires Oxidation's native_runner
adapter and the Proposed model definition. Test-only, no HTTP listener.
"""

import os
import subprocess
import sys
from pathlib import Path


def compare():
    ready = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    import base
    import torch
    from decoder import LowResDecoder
    from native_runner import NativeWorld
    from safetensors.torch import load_file
    from terrain_diffusion.inference.world_pipeline import (
        InfiniteTensor,
        TensorWindow,
        WorldPipeline,
        gaussian_noise_patch,
    )

    class Reference(WorldPipeline):
        def _build_coarse_stage(self):
            def f(ctx):
                _, a, b = ctx
                data = rust.coarse_field((a * 16, b * 16, (a + 1) * 16, (b + 1) * 16))
                return torch.cat([data, torch.ones_like(data[:1])])

            return InfiniteTensor(
                shape=(7, None, None),
                f=f,
                output_window=TensorWindow(size=(7, 16, 16), stride=(7, 16, 16)),
                tile_store=self.tile_store,
                tensor_id="shared",
            )

        def _decoder_inference(
            self, ctx, latents, scheduler, window, t_list, tile_size, tile_stride
        ):
            z = latents[:4] / latents[-1:]
            noise = gaussian_noise_patch(
                self.seed + 5819,
                ctx[1] * 384,
                ctx[2] * 384,
                512,
                512,
                channels=1,
                tile_h=512,
                tile_w=512,
            )
            out = decoder(z[None].cuda(), torch.as_tensor(noise)[None].cuda())[
                0, 0
            ].cpu()
            return torch.stack([out * window, window])

    class HalfBase(torch.nn.Module):
        # Match the runner: FP32 trigflow surrounding FP16 network calls.
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, x, noise_labels, conditional_inputs):
            return self.net(
                x.half(),
                noise_labels=noise_labels.half(),
                conditional_inputs=[conditional_inputs[0].half()],
            ).float()

    def report(name, a, b, tolerance):
        error = (a - b).abs()
        print(name, "MAE", error.mean().item(), "max", error.max().item(), flush=True)
        assert error.mean().item() <= tolerance

    with torch.inference_mode():
        assert Path(base.__file__).read_text() == os.environ["OXI_BASE_SRC"]
        rust = NativeWorld(12345, "cuda", ready, base, None)
        decoder = LowResDecoder()
        decoder.load_state_dict(load_file("handoff/reference/proposed.safetensors"))
        decoder.eval().cuda()
        cfg = WorldPipeline.load_config("./model-30m")
        cfg.update(
            seed=12345,
            latents_batch_size=4,
            torch_compile=False,
            dtype=None,
            caching_strategy="direct",
            cache_limit=512 << 20,
        )
        world = Reference(**cfg)
        world.base_model = HalfBase(rust.base.net)
        world._init_tile_store(None, "a", None, 0)
        world._build_hierarchy()
        for i, j in [(-64, -64), (20992, 38656)]:
            rect = (i, j, i + 192, j + 192)
            actual = rust.terrain(rect, 1)
            expected = world._compute_elev(*rect, world.residual, scale=8)
            climate = world._compute_climate(*rect, expected, scale=8)
            report("altitude (m)", actual["elev"], expected, 1.0)
            for name, a, b in zip(
                ("temp", "season", "rain", "cv", "beta"),
                actual["climate"],
                climate,
                strict=True,
            ):
                report(name, a, b, 0.02)
            low = world.latents[:, i // 8 : i // 8 + 24, j // 8 : j // 8 + 24]
            report(
                "low sqrt",
                rust.latent_elevation((i // 8, j // 8, i // 8 + 24, j // 8 + 24)),
                low[4] / low[-1] * 38.6 - 31.4,
                0.03,
            )
            crop = (i + 52, j + 68, i + 71, j + 99)
            small = rust.terrain(crop, 1)
            for key, grid in small.items():
                assert torch.equal(grid, actual[key][..., 52:71, 68:99]), key
            # Upstream scalar resize can alter the result of a wide crop.
            previous = world._compute_elev(*crop, world.residual, scale=8)
            print(
                "upstream crop MAE (m)",
                (previous - expected[52:71, 68:99]).abs().mean().item(),
            )


if __name__ == "__main__":
    if "OXI_BASE_SRC" in os.environ:
        compare()
    else:
        exe = Path(__file__).resolve().parents[1] / "target/release/oxi-runner"
        for mode, bias in [("perlin", "0"), ("tectonic", "50")]:
            env = dict(
                os.environ,
                VS_TERRAIN_DIFFUSION_PLAINS_BIAS=bias,
                VS_TERRAIN_DIFFUSION_NOISE=mode,
                VS_TERRAIN_DIFFUSION_TECTONICS_BPP=str(30 / 11),
            )
            subprocess.run(
                [
                    exe,
                    "--device",
                    "cuda",
                    "--dtype",
                    "fp16",
                    "--weights",
                    "handoff/reference/proposed.safetensors",
                    "managed",
                    "--seed",
                    "12345",
                    "--",
                    sys.executable,
                    "-Bu",
                    __file__,
                ],
                env=env,
                check=True,
            )
