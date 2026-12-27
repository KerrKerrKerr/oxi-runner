"""Compare CPU Coarse and Base kernels on Linux (Python 3.11+, standard library)."""

import argparse
from array import array
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import struct
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
SEED = 3418907665
WEIGHTS = {
    "coarse": "coarse_model/diffusion_pytorch_model.safetensors",
    "64L2": "64L2.safetensors",
    "96L2": "96L2.safetensors",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fixture(path, coarse, batch):
    rng = random.Random(SEED)
    header = {}
    data = bytearray()

    def tensor(name, shape, values=None):
        if values is None:
            values = (rng.gauss(0, 1) for _ in range(math.prod(shape)))
        packed = array("f", values)
        if sys.byteorder == "big":
            packed.byteswap()
        start = len(data)
        data.extend(packed.tobytes())
        header[name] = dict(dtype="F32", shape=shape, data_offsets=[start, len(data)])

    if coarse:
        tensor("noise", [1, 6, 64, 64])
        tensor("condition", [1, 5, 64, 64])
        tensor("labels", [5], [math.log(x / 8) for x in (0.1, 0.5, 0.5, 0.5, 0.5)])
    else:
        tensor("x", [batch, 5, 64, 64])
        condition = []
        for _ in range(batch):
            condition.extend(rng.gauss(0, math.sqrt(58 / 96)) for _ in range(32))
            condition.extend(rng.gauss(0, math.sqrt(58 / 24)) for _ in range(4))
            condition.extend([(1 - 0.66) / 0.47] * 16 + [0] * 5 + [-math.sqrt(58 / 2)])
        tensor("condition", [batch, 58], condition)
        tensor("angle", [1], [math.atan(160)])
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + data)


def run(args, model, kernel, threads, batch, src, dst):
    coarse = model == "coarse"
    cmd = [args.exe, "--device", "cpu", "--edm-kernel", kernel,
           "--weights", args.weights[model], "coarse" if coarse else "base",
           src, "--output", dst, "--runs", str(args.runs)]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE,
                          env=dict(os.environ, RAYON_NUM_THREADS=str(threads))) as p:
        stdout = p.stdout.read()
        _, status, usage = os.wait4(p.pid, 0)
        p.returncode = os.waitstatus_to_exitcode(status)
        if p.returncode:
            raise subprocess.CalledProcessError(p.returncode, cmd)
    row = json.loads(stdout)
    if row["edm_kernel"] != kernel or row["batch"] != batch or len(row["times_ms"]) != args.runs:
        raise ValueError(f"unexpected benchmark result: {row}")
    raw = dst.read_bytes()
    pos = 8 + struct.unpack_from("<Q", raw)[0]
    tensor = json.loads(raw[8:pos])["sample" if coarse else "pred"]
    shape = [batch, 6 if coarse else 5, 64, 64]
    if tensor["shape"] != shape or tensor["dtype"] != "F32" or len(raw) - pos != math.prod(shape) * 4:
        raise ValueError("unexpected output tensor")
    row["rss_mib"] = usage.ru_maxrss / 1024
    return row, raw[pos:]


def compare(args, directory, threads, model):
    batch = 1 if model == "coarse" else args.base_batch
    src, dst = directory / "input.st", directory / "output.st"
    fixture(src, model == "coarse", batch)
    results = {}
    reference = None
    for kernel in ("matmul", "direct", "direct", "matmul"):
        row, raw = run(args, model, kernel, threads, batch, src, dst)
        if reference is None:
            reference = raw
        stats = results.setdefault(kernel, dict(times_ms=[], first_ms=[], init_ms=[], rss_mib=0,
                                                max_error=0, byte_identical=True))
        stats["times_ms"].extend(row["times_ms"])
        stats["first_ms"].append(row["first_ms"])
        stats["init_ms"].append(row["init_ms"])
        stats["rss_mib"] = max(stats["rss_mib"], row["rss_mib"])
        if raw != reference:
            stats["byte_identical"] = False
            peak = max(abs(x - y) for (x,), (y,) in
                       zip(struct.iter_unpack("<f", raw), struct.iter_unpack("<f", reference)))
            stats["max_error"] = max(stats["max_error"], peak)
            if not math.isfinite(peak) or peak > 1e-4:
                raise ValueError(f"{model} {kernel} differs from reference by {peak}")
    for stats in results.values():
        timings = stats["times_ms"]
        stats["median_ms"] = statistics.median(timings)
        stats["windows_per_s"] = 1000 * batch / stats["median_ms"]
    old, new = results["matmul"], results["direct"]
    speedup = old["median_ms"] / new["median_ms"]
    print(f"{model}, {threads} threads, batch {batch}: {old['median_ms']:.2f} → "
          f"{new['median_ms']:.2f} ms ({speedup:.2f}x), RSS {old['rss_mib']:.1f} → "
          f"{new['rss_mib']:.1f} MiB, max error {new['max_error']:.3g}", file=sys.stderr, flush=True)
    return dict(model=model, threads=threads, batch=batch, affinity=sorted(os.sched_getaffinity(0)),
                input_sha256=digest(src),
                reference_sha256=hashlib.sha256(reference).hexdigest(), results=results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe", type=Path, default=ROOT / "target/release/oxi-runner")
    p.add_argument("--model-dir", type=Path, default=ROOT / "weights")
    p.add_argument("--models", nargs="+", choices=list(WEIGHTS), default=list(WEIGHTS))
    p.add_argument("--threads", type=int, nargs="+", default=[8])
    p.add_argument("--runs", type=int, default=3, help="timed forwards in each of two sweeps")
    p.add_argument("--base-batch", type=int, default=4)
    p.add_argument("--unpin", action="store_true", help="inherit normal CPU affinity")
    args = p.parse_args()
    cpus = sorted(os.sched_getaffinity(0))
    if min(*args.threads, args.runs, args.base_batch) < 1 or max(args.threads) > len(cpus):
        p.error("use positive counts and at most one thread per available CPU")
    args.weights = {name: args.model_dir / WEIGHTS[name] for name in args.models}
    report = dict(start_utc=datetime.now(timezone.utc).isoformat(), seed=SEED, cases=[],
                  exe_sha256=digest(args.exe), weights_sha256={
                      name: digest(path) for name, path in args.weights.items()
                  })
    with tempfile.TemporaryDirectory() as directory:
        for threads in args.threads:
            if not args.unpin:
                os.sched_setaffinity(0, cpus[:threads])
            for model in args.models:
                report["cases"].append(compare(args, Path(directory), threads, model))
    report["end_utc"] = datetime.now(timezone.utc).isoformat()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
