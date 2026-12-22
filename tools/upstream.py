"""Private pipe for WorldPipeline; stdout is reserved for framed binary replies."""

import json
import os
import sys

if __name__ == "__main__":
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


def coarse_inputs(world, ctx, means, stds):
    # Keep host inputs in FP32 independently of the Base worker's precision.
    # WorldPipeline requires pool_size to divide the stride exactly.
    _, i, j = ctx
    i, j = i * 48, j * 48
    indices = [0, 2, 3, 4, 5]
    raw = world._conditioning_model_input(i, i + 64, j, j + 64)
    raw = (raw - means[indices, None, None]) / stds[indices, None, None]

    def noise(seed, channels):
        return torch.as_tensor(
            gaussian_noise_patch(
                seed, i, j, 64, 64, channels=channels, tile_h=64, tile_w=64
            ),
            dtype=torch.float32,
        )

    angles = torch.tensor(world.kwargs["cond_snr"]).atan()
    labels = (angles.tan() / 8).log()
    angles = angles.view(5, 1, 1)
    condition = angles.cos() * raw + angles.sin() * noise(world.seed, 5)
    return noise(world.seed + 1, 6), condition, labels


class HybridWorld(WorldPipeline):
    def _coarse_inference(
        self, ctx, scheduler, weight_window, t_cond, cond_inputs, pool_size=1
    ):
        means = torch.tensor(self.kwargs["coarse_means"])
        stds = torch.tensor(self.kwargs["coarse_stds"])
        fields = coarse_inputs(self, ctx, means, stds)
        assert [tuple(x.shape) for x in fields] == [(6, 64, 64), (5, 64, 64), (5,)]
        pipe.write(b"C")
        for field in fields:
            pipe.write(field.float().cpu().numpy().astype("<f4", copy=False).tobytes())
        pipe.flush()
        data = sys.stdin.buffer.read(6 * 64 * 64 * 4)
        if len(data) != 6 * 64 * 64 * 4:
            raise EOFError("Rust Coarse disconnected")
        sample = torch.from_numpy(np.frombuffer(data, "<f4").copy().reshape(6, 64, 64))
        sample = sample * stds[:, None, None] + means[:, None, None]
        sample[1] = sample[0] - sample[1]
        if pool_size > 1:
            sample = self._pool_coarse_conditioning(sample, pool_size)
        return torch.cat([sample * weight_window[None], weight_window[None]])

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
    net = EDMUnet2D.from_pretrained(path, subfolder=world.BASE_MODEL_FOLDER)
    world.base_model = net.eval().requires_grad_(False)
    world._apply_dtype_and_compile()
    with world.to(device).bind() as world:
        pipe.write(b"OXI2")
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


if __name__ == "__main__":
    run()
