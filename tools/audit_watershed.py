"""Replay a cold managed CUDA watershed and check reuse under eviction pressure."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import struct
import subprocess
import time
import urllib.request


def replay(exe, weights, mb, out):
    out.mkdir(parents=True, exist_ok=False)
    env = {k: v for k, v in os.environ.items() if not k.startswith("VS_TERRAIN_DIFFUSION_")}
    env.update(
        OXI_TILES="4,8,4,2",
        VS_TERRAIN_DIFFUSION_CACHE_SIZE=f"{mb}M",
        VS_TERRAIN_DIFFUSION_PREGEN_CACHE=str(out.resolve() / "cache"),
        VS_TERRAIN_DIFFUSION_PLAINS_BIAS="50",
    )
    base = weights / "64L2.safetensors"
    coarse = weights / "coarse_model/diffusion_pytorch_model.safetensors"
    cmd = [
        exe.resolve(), "--device", "cuda", "--dtype", "fp16",
        "--weights", weights / "proposed.safetensors", "managed", "--seed", "3418907665",
        "--base-weights", base if base.exists() else weights / "base-64L2.safetensors",
        "--coarse-weights", coarse if coarse.exists() else weights / "model-30m" / coarse.relative_to(weights),
        "--bpp", str(30 / 11), "--vmpb", "5.5", "--warmup-i", "187646", "--warmup-j", "187646",
        "--latent-batch", "8", "--decoder-batch", "2", "--rivers",
    ]
    with (out / "log").open("wb") as log:
        start = time.monotonic()
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=log)
        try:
            line = proc.stdout.readline().strip()
            if not line.isdigit():
                raise RuntimeError(f"worker startup failed; see {log.name}")
            print(f"ready in {time.monotonic() - start:.2f}s", flush=True)
            for n, j in enumerate([187646, 187902, 187646]):
                url = f"http://127.0.0.1:{int(line)}/terrain?i1=187646&i2=187906&j1={j}&j2={j+260}&scale=1"
                with urllib.request.urlopen(url, timeout=1200) as response:
                    (out / f"{n}.tile").write_bytes(response.read())
        finally:
            proc.terminate()
            proc.wait()
    print("peak RSS (KiB):", resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)


def report(out, baseline):
    lines = (out / "log").read_text().splitlines()
    tiles = [line for line in lines if line.startswith("worldgen: tile #")]
    for line in lines:
        if line.startswith(("worldgen: tile #", "worldgen: routes ", "worldgen: route pipeline ")):
            print(line)
    if len(tiles) != 4 or "surveyed=1" not in tiles[1]:
        raise ValueError("expected warm-up, one fresh continent, neighbour and repeat")
    if not baseline:
        for n, line in enumerate(tiles):
            evaluations = int(re.search(r"decode=[\d.]+ms\(win=(\d+)", line)[1])
            new, repeats, disk, evictions = map(int, re.search(
                r"decoder_keys\(new=(\d+),repeat=(\d+),pad=\d+,ram=\d+,disk=(\d+),evict=(\d+)\)", line
            ).groups())
            if repeats or new != evaluations or (n >= 2 and new):
                raise ValueError(f"unexpected Decoder work: {line}")
            if n == 1 and not (disk and evictions and re.search(r"elevation_tiles\([^)]*disk=[1-9]", line)):
                raise ValueError("expected both Decoder and elevation spill hits")
    hashes = [hashlib.sha256((out / f"{n}.tile").read_bytes()).hexdigest() for n in range(3)]
    if hashes[0] != hashes[2]:
        raise ValueError("repeated tile changed")
    print("tile SHA-256:", *hashes)
    # OXWP v1 stores variable elapsed time and diagnostic overlays before
    # the frozen hydrograph. Hash the part used to project terrain separately.
    plan, = (out / "cache").glob("*/continents/*.plan")
    raw = memoryview(plan.read_bytes())
    if raw[:8] != b"OXWP\x01\0\0\0" or hashlib.sha256(raw[:-32]).digest() != raw[-32:]:
        raise ValueError("bad plan header or checksum")
    size = struct.unpack_from("<I", raw, 8)[0]
    stats = json.loads(bytes(raw[12:12+size]))["stats"]
    offset = 12 + size
    offset += 4 + 2 * struct.unpack_from("<I", raw, offset)[0]
    count = struct.unpack_from("<I", raw, offset)[0]
    offset += 4
    for _ in range(count):
        offset += 12 + struct.unpack_from("<I", raw, offset + 8)[0]
    print({k: stats[k] for k in ("retained", "rejected", "lakes", "totalLength")})
    print("hydrograph SHA-256:", hashlib.sha256(raw[offset:-32]).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new directory for isolated cache, log and tiles")
    parser.add_argument("--exe", type=Path, default=Path("target/release/oxi-runner"))
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--cache-mb", type=int, choices=[64, 768], default=768)
    parser.add_argument("--baseline", action="store_true", help="allow old binaries without reuse counters")
    parser.add_argument("--report-only", action="store_true", help="inspect a previous replay")
    args = parser.parse_args()
    if not args.report_only:
        replay(args.exe, args.weights, args.cache_mb, args.out)
    report(args.out, args.baseline)
