"""Replay three adjacent CPU terrain requests and a repeat, with a fresh cache per server."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import urllib.request

from bench_edm_cpu import ROOT, SEED, WEIGHTS, digest


def replay(args, kernel):
    with tempfile.TemporaryDirectory() as cache:
        cmd = [args.exe, "--device", "cpu", "--edm-kernel", kernel, "serve",
               "--port", "0", "--seed", str(SEED), "--tectonic-bpp", str(30 / 11),
               "--plains-bias", "50", "--cache-dir", cache,
               "--base-weights", args.model_dir / WEIGHTS[args.base],
               "--coarse-weights", args.model_dir / WEIGHTS["coarse"],
               "--decoder-weights", args.model_dir / "proposed.safetensors"]
        response_bodies = []
        logs = []
        with subprocess.Popen(cmd, stderr=subprocess.PIPE, text=True,
                              env=dict(os.environ, RAYON_NUM_THREADS=str(args.threads))) as p:
            try:
                for line in p.stderr:
                    port = re.search(r"listening on 127\.0\.0\.1:(\d+)", line)
                    if port:
                        break
                    print(line.rstrip(), file=sys.stderr)
                else:
                    raise RuntimeError("terrain server exited before listening")
                for j in (187646, 187902, 188158, 187646):
                    url = (f"http://127.0.0.1:{port[1]}/terrain?i1=187646&i2=187906"
                           f"&j1={j}&j2={j + 260}&scale=1")
                    with urllib.request.urlopen(url, timeout=600) as response:
                        body = response.read()
                    if len(body) != 260 * 260 * 18:
                        raise ValueError(f"unexpected tile size: {len(body)}")
                    response_bodies.append(body)
            finally:
                p.terminate()
                logs = [line.strip() for line in p.stderr if line.startswith("worldgen: tile #")]
        if len(logs) != 4 or response_bodies[-1] != response_bodies[0]:
            raise ValueError(f"missing tile logs or mismatched repeat: {logs}")
    times = {key + "_ms": round(sum(float(re.search(rf"\b{key}=([\d.]+)ms", line)[1])
                                   for line in logs), 1)
             for key in ("wall", "coarse", "base", "model")}
    times["decoder_ms"] = times.pop("model_ms")
    print(kernel, times, file=sys.stderr, flush=True)
    return dict(kernel=kernel, **times, logs=logs,
                sha256=[hashlib.sha256(body).hexdigest() for body in response_bodies]), response_bodies


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe", type=Path, default=ROOT / "target/release/oxi-runner")
    p.add_argument("--model-dir", type=Path, default=ROOT / "weights")
    p.add_argument("--base", choices=["64L2", "96L2"], default="64L2")
    p.add_argument("--threads", type=int, default=8)
    args = p.parse_args()
    cpus = sorted(os.sched_getaffinity(0))
    if not 1 <= args.threads <= len(cpus):
        p.error("use one thread or more, up to the number of available CPUs")
    os.sched_setaffinity(0, cpus[:args.threads])
    report = dict(start_utc=datetime.now(timezone.utc).isoformat(), seed=SEED,
                  affinity=cpus[:args.threads], base=args.base, exe_sha256=digest(args.exe),
                  weights_sha256={k: digest(args.model_dir / v) for k, v in [
                      ("coarse", WEIGHTS["coarse"]), (args.base, WEIGHTS[args.base]),
                      ("decoder", "proposed.safetensors")]}, cases=[])
    reference = None
    for kernel in ("matmul", "direct", "direct", "matmul"):
        row, bodies = replay(args, kernel)
        if reference is None:
            reference = bodies
        if bodies != reference:
            raise ValueError(f"{kernel} terrain responses differ from first matrix replay")
        report["cases"].append(row)
    report["end_utc"] = datetime.now(timezone.utc).isoformat()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
