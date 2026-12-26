"""End-to-end check with trained weights and no persistent listener."""

import argparse
import http.client
import json
import math
import os
import signal
import struct
import subprocess
from contextlib import contextmanager
from pathlib import Path

root = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument("--exe", type=Path, default=root / "target/release/oxi-runner")
p.add_argument("--experiment", type=Path, default=root.parent / "oxi-decoder")
p.add_argument("--device", default="cuda")
p.add_argument("--dtype", choices=["fp16", "fp32"], default="fp32")
p.add_argument("--tectonic-bpp", type=float)
p.add_argument("--plains-bias", type=int, default=0)
p.add_argument(
    "--base-weights",
    type=Path,
    default=root.parent / "oxi-base/exports/64L2.safetensors",
    help="Burn Base SafeTensors checkpoint",
)
p.add_argument("--latent-batch", type=int)
p.add_argument("--restart", action="store_true", help="compare two cold processes")
opts = p.parse_args()


def get(url, code=200, shape=(19, 31)):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
    try:
        conn.request("GET", url)
        r = conn.getresponse()
        body = r.read()
        assert r.status == code, (url, r.status, body[:256])
        if r.headers.get_content_type() == "application/json":
            return json.loads(body)
        assert r.headers.get_content_type() == "application/octet-stream"
        h, w = int(r.headers["X-Height"]), int(r.headers["X-Width"])
        assert (h, w) == shape and len(body) == h * w * 18
        heights = struct.unpack_from(f"<{h * w}h", body)
        climate = struct.unpack_from(f"<{h * w * 4}f", body, 2 * h * w)
        assert all(map(math.isfinite, climate)) and any(climate)
        print(url, len(body), min(heights), max(heights), climate[:4], flush=True)
        return body
    finally:
        conn.close()


@contextmanager
def server():
    cmd = [
        opts.exe,
        "--weights",
        opts.experiment / "handoff/reference/proposed.safetensors",
        "--device",
        opts.device,
        "--dtype",
        opts.dtype,
        "serve",
        "--port",
        "0",
        "--plains-bias",
        str(opts.plains_bias),
        *(["--tectonic-bpp", str(opts.tectonic_bpp)] if opts.tectonic_bpp else []),
        "--base-weights",
        opts.base_weights,
        "--coarse-weights",
        opts.experiment / "model-30m/coarse_model/diffusion_pytorch_model.safetensors",
        *(["--latent-batch", str(opts.latent_batch)] if opts.latent_batch else []),
    ]
    proc = subprocess.Popen(
        cmd, start_new_session=True, stderr=subprocess.PIPE, text=True
    )
    try:
        for line in proc.stderr:
            print(line, end="", flush=True)
            if line.startswith("listening on "):
                yield int(line.split()[2].split(":")[-1])
                return
        raise RuntimeError("startup failed")
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
        print(proc.stderr.read(), flush=True)
        proc.wait()


with server() as port:
    health = get("/health")
    assert health.get("status") == "ok", health
    info = get("/")
    assert info.get("name") == "oxi-runner" and info.get("rivers") is False, info
    domains = get("/map/domains?bpp=2.727272727272727&vmpb=5.5")
    assert domains["planner"] == "none" and domains["domains"] == [], domains
    assert "error" in get("/terrain?i1=1", 400)
    url = "/terrain?i1=-12&j1=4&i2=7&j2=35"
    first = get(url)
    assert first == get(url + "&scale=1")
    scaled = get(url + "&scale=2")
    assert first != scaled
    # Query the same pixels as a crop of a larger square that also crosses
    # zero. Check all bytes, including climate, for both native and scaled grids.
    for scale, small in [(1, first), (2, scaled)]:
        large = get(
            f"/terrain?i1=-64&j1=-64&i2=64&j2=64&scale={scale}", shape=(128, 128)
        )
        for offset, step in [(0, 2), (2, 16)]:
            for row in range(19):
                a = offset * 19 * 31 + row * 31 * step
                b = offset * 128 * 128 + ((row + 52) * 128 + 68) * step
                assert small[a : a + 31 * step] == large[b : b + 31 * step], (
                    scale,
                    offset,
                    row,
                )
    get("/terrain?i1=0&j1=0&i2=1&j2=1&scale=1&seed=717171", shape=(1, 1))
    changed = get(url)
    assert changed != first and changed == get(url + "&seed=717171")
    assert first == get(url + "&seed=12345")

if opts.restart:
    with server() as port:
        assert first == get(url), "different terrain after restart"
