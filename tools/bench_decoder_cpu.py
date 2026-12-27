"""Reproduce the CPU Decoder comparison on Linux (Python standard library only)."""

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


def fixture(path, z, noise, expected):
    """Write the three FP32 SafeTensors consumed by `bench`."""
    header = {}
    data = bytearray()
    for key, shape, raw in (
        ("z", [1, 4, 64, 64], z),
        ("noise", [1, 1, 512, 512], noise),
        ("expected", [1, 1, 512, 512], expected),
    ):
        start = len(data)
        data.extend(raw)
        header[key] = dict(dtype="F32", shape=shape, data_offsets=[start, len(data)])
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + data)


def run(args, inputs, output, threads, kernel, runs):
    cmd = [args.exe, "--device", "cpu", "--weights", args.weights, "bench",
           *inputs, "--output", output, "--warmup", "0", "--runs", str(runs)]
    if kernel:
        cmd += ["--cpu-kernel", kernel]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE,
                          env=dict(os.environ, RAYON_NUM_THREADS=str(threads))) as p:
        result = p.stdout.read()
        _, status, usage = os.wait4(p.pid, 0)
        p.returncode = os.waitstatus_to_exitcode(status)
        if p.returncode:
            raise subprocess.CalledProcessError(p.returncode, cmd)
    row = json.loads(result)
    row["peak_rss_mib"] = usage.ru_maxrss / 1024
    raw = output.read_bytes()
    start = 8 + struct.unpack_from("<Q", raw)[0]
    tensor = json.loads(raw[8:start])["residual"]
    if (tensor["shape"] != [len(inputs), 1, 512, 512] or tensor["dtype"] != "F32"
            or len(raw) - start != len(inputs) * 512 * 512 * 4):
        raise ValueError("unexpected Decoder output")
    return row, raw[start:]


def compare(args, directory, threads, batch):
    rng = random.Random(SEED)

    def noise(n):
        values = array("f", (rng.gauss(0, 1) for _ in range(n)))
        if sys.byteorder == "big":
            values.byteswap()
        return values.tobytes()

    inputs = [directory / f"{i}.st" for i in range(batch)]
    output = directory / "output.st"
    samples = [(noise(4 * 64 * 64), noise(512 * 512)) for _ in inputs]
    size = 512 * 512 * 4
    for path, (z, n) in zip(inputs, samples):
        fixture(path, z, n, bytes(size))
    # Generate the reference outside the timing sweeps, with the original conv2d.
    _, reference = run(args, inputs, output, threads, "generic", 1)
    for i, (path, (z, n)) in enumerate(zip(inputs, samples)):
        fixture(path, z, n, reference[i * size:(i + 1) * size])

    records = {}
    order = ["generic", "matmul", None]  # None exercises production dispatch.
    for sweep in (order, reversed(order)):
        for requested in sweep:
            row, values = run(args, inputs, output, threads, requested, args.runs)
            name = row["cpu_kernel"]
            if requested and name != requested:
                raise ValueError(f"requested {requested}, got {name}")
            peak = max(e["max"] for e in row["errors"])
            if not math.isfinite(peak) or peak > 1e-4:
                raise ValueError(f"{name} maximum absolute error: {peak}")
            key = requested or "default"
            item = records.setdefault(key, dict(kernel=name, times_ms=[], init_ms=[],
                                                 first_ms=[], peak_rss_mib=0, max_error=0,
                                                 byte_identical=True))
            item["times_ms"].extend(row["times_ms"])
            item["init_ms"].append(row["init_ms"])
            item["first_ms"].append(row["first_ms"])
            item["peak_rss_mib"] = max(item["peak_rss_mib"], row["peak_rss_mib"])
            item["max_error"] = max(item["max_error"], peak)
            item["byte_identical"] &= values == reference
    for key, item in records.items():
        times = sorted(item["times_ms"])
        item["p50_ms"] = statistics.median(times)
        item["p95_ms"] = times[math.ceil(0.95 * len(times)) - 1]
        item["windows_per_s"] = batch * 1000 / item["p50_ms"]
        print(f"{threads} threads, batch {batch}, {key} ({item['kernel']}): "
              f"{item['p50_ms']:.2f} ms, RSS {item['peak_rss_mib']:.1f} MiB, "
              f"max error {item['max_error']:.3g}", file=sys.stderr, flush=True)
    return dict(threads=threads, batch=batch, affinity=sorted(os.sched_getaffinity(0)),
                results=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, default=ROOT / "target/release/oxi-runner")
    parser.add_argument("--weights", type=Path, default=ROOT.parent / "proposed.safetensors")
    parser.add_argument("--runs", type=int, default=5, help="timed passes per sweep")
    parser.add_argument("--unpin", action="store_true", help="inherit CPU affinity")
    parser.add_argument("cases", nargs="+", help="threads:batch, e.g. 4:1 8:1 8:2")
    args = parser.parse_args()
    cpus = sorted(os.sched_getaffinity(0))
    report = dict(start_utc=datetime.now(timezone.utc).isoformat(), seed=SEED, cases=[])
    for name in ("exe", "weights"):
        with getattr(args, name).open("rb") as f:
            report[name + "_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    with tempfile.TemporaryDirectory() as directory:
        for case in args.cases:
            threads, batch = map(int, case.split(":"))
            if min(threads, batch, args.runs) < 1 or threads > len(cpus):
                parser.error("use positive counts and at most one thread per available CPU")
            if not args.unpin:
                os.sched_setaffinity(0, cpus[:threads])
            report["cases"].append(compare(args, Path(directory), threads, batch))
    report["end_utc"] = datetime.now(timezone.utc).isoformat()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
