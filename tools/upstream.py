"""Private pipe for WorldPipeline; stdout is reserved for framed binary replies."""

import json
import os
import sys

pipe = os.fdopen(os.dup(1), "wb")
os.dup2(2, 1)
worker, seed = sys.argv[1:]
if worker.startswith("GPU-"):
    os.environ["CUDA_VISIBLE_DEVICES"] = worker

import numpy as np
import torch
from terrain_diffusion.inference.api import _elev_to_int16, _get_terrain
from terrain_diffusion.inference.world_pipeline import (
    EDMUnet2D,
    WorldPipeline,
    gaussian_noise_patch,
)


class HybridWorld(WorldPipeline):
    def _decoder_inference(
        self, ctx, latents, scheduler, weight_window, t_list, tile_size, tile_stride
    ):
        assert tile_size == 512 and tile_stride == 384 and len(t_list) == 1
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
        assert z.shape == (4, 64, 64) and noise.shape == (1, 512, 512)
        pipe.write(b"D")
        for field in (z, torch.as_tensor(noise)):
            # Match the conditioning precision of the decoder training captures.
            pipe.write(
                field.to(self._dtype or torch.float32)
                .float()
                .cpu()
                .numpy()
                .astype("<f4", copy=False)
                .tobytes()
            )
        pipe.flush()
        raw = sys.stdin.buffer.read(512 * 512 * 4)
        if len(raw) != 512 * 512 * 4:
            raise EOFError("Rust decoder disconnected")
        result = torch.from_numpy(np.frombuffer(raw, "<f4").copy().reshape(512, 512))
        return torch.stack([result * weight_window, weight_window])


@torch.inference_mode()
def run():
    path = "./model-30m"
    device = "cpu" if worker == "cpu" else "cuda"
    config = WorldPipeline.load_config(path)
    config.update(
        seed=int(seed),
        latents_batch_size=4,
        torch_compile=False,
        dtype="fp16" if device == "cuda" else None,
        caching_strategy="direct",
        cache_limit=512 << 20,
    )
    world = HybridWorld(**config)
    assert world.native_resolution == 30 and world.latent_compression == 8
    for attr, folder in (
        ("coarse_model", world.COARSE_MODEL_FOLDER),
        ("base_model", world.BASE_MODEL_FOLDER),
    ):
        net = EDMUnet2D.from_pretrained(path, subfolder=folder)
        setattr(world, attr, net.eval().requires_grad_(False))
    world._apply_dtype_and_compile()
    with world.to(device).bind() as world:
        pipe.write(b"OXI1")
        pipe.flush()
        for line in sys.stdin.buffer:
            q = json.loads(line)
            seed_arg = q.pop("seed")
            if seed_arg is not None:
                world.change_seed(seed_arg)
            result = _get_terrain(world, **q)
            h, w = q["i2"] - q["i1"], q["j2"] - q["j1"]
            assert (
                result["elev"].shape == (h, w) and torch.isfinite(result["elev"]).all()
            )
            heights = _elev_to_int16(result["elev"])
            climate = result["climate"][:4].cpu().numpy().astype("<f4", copy=False)
            assert climate.shape == (4, h, w) and np.isfinite(climate).all()
            pipe.write(b"T")
            pipe.write(heights.tobytes())
            pipe.write(climate.transpose(1, 2, 0).tobytes())
            pipe.flush()


run()
