"""The only neural network still run by PyTorch. Shared with the managed planner."""

import os
import struct
import sys
import time

if __name__ == "__main__":
    pipe = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    if sys.argv[1].startswith("GPU-"):
        os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[1]

import numpy as np
import torch
from terrain_diffusion.models.edm_unet import EDMUnet2D


def read(size):
    buf = sys.stdin.buffer.read(size)
    if len(buf) != size:
        raise EOFError("oxi-runner disconnected")
    return buf


class Base:
    def __init__(self, device, stream, fast=None):
        self.stream = stream
        self.device = device
        gpu = device == "cuda"
        self.dtype = torch.float16 if gpu else torch.float32
        net = EDMUnet2D.from_pretrained(
            "./model-30m", subfolder="base_model", torch_dtype=self.dtype
        )
        self.net = net.eval().requires_grad_(False).to(device=device)
        batch, decoder = (4, 1) if gpu else (1, 1)
        if fast is not None:
            fast._patch_global_mp_ops()
            fast._patch_model_modules(net, use_channels_last=gpu)
            if gpu:
                _, batch, decoder = fast._default_cuda_batches(torch.device(device))
                # Re-benchmarking on each launch can choose a different FP16
                # reduction order and move watershed paths in the same world.
                torch.backends.cudnn.benchmark = False
                torch.backends.cudnn.deterministic = True
                if os.environ.get("VS_TERRAIN_DIFFUSION_NO_CUDAGRAPH") != "1":
                    self.net = fast._CUDAGraphModel(net, batch, name="base_model")
        self.batch = batch
        self.calls = 0
        self.read_s = 0.0
        self.forward_s = 0.0
        self.write_s = 0.0
        self.reported = time.monotonic()
        stream.write(b"OXI3" + bytes([batch, decoder]))
        stream.flush()

    @torch.inference_mode()
    def predict(self):
        started = time.perf_counter()
        n, angle = struct.unpack("<Bf", read(5))
        if not 1 <= n <= self.batch:
            raise ValueError(f"invalid Base batch {n}")

        def tensor(width):
            arr = np.frombuffer(read(n * width * 4), "<f4").copy()
            return torch.from_numpy(arr).to(self.device, self.dtype)

        cond = tensor(58).view(n, 58)
        x = tensor(5 * 64 * 64).view(n, 5, 64, 64)
        self.read_s += time.perf_counter() - started
        started = time.perf_counter()
        # Use the same convolution shapes for sparse cache misses and cold
        # batches even when CUDA graphs are disabled or unavailable.
        if n < self.batch:
            pad = self.batch - n
            x = torch.cat((x, x[:1].expand(pad, -1, -1, -1)))
            cond = torch.cat((cond, cond[:1].expand(pad, -1)))
        labels = torch.full((self.batch,), angle, device=self.device, dtype=self.dtype)
        y = self.net(x, noise_labels=labels, conditional_inputs=[cond])
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        self.forward_s += time.perf_counter() - started
        if y.shape != x.shape:
            raise ValueError(f"invalid Base shape {y.shape}")
        started = time.perf_counter()
        self.stream.write(
            y[:n].float().cpu().numpy().astype("<f4", copy=False).tobytes()
        )
        self.stream.flush()
        self.write_s += time.perf_counter() - started
        self.calls += 1
        now = time.monotonic()
        if now - self.reported >= 10:
            print(
                "worldgen: base timing "
                f"calls={self.calls} read={self.read_s * 1e3:.1f}ms "
                f"forward={self.forward_s * 1e3:.1f}ms "
                f"write={self.write_s * 1e3:.1f}ms",
                file=sys.stderr,
                flush=True,
            )
            self.calls = 0
            self.read_s = self.forward_s = self.write_s = 0.0
            self.reported = now


if __name__ == "__main__":
    base = Base("cpu" if sys.argv[1] == "cpu" else "cuda", pipe)
    while tag := sys.stdin.buffer.read(1):
        if tag != b"B":
            raise ValueError("unexpected Base message")
        base.predict()
