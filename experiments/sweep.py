"""Screen CubeK schedules, one isolated GPU, fresh process per candidate."""

import argparse
import json
import os
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parents[1]
ref = root.parent / "oxi-decoder/handoff/reference"
parser = argparse.ArgumentParser()
parser.add_argument("--fusion", action="store_true")
args = parser.parse_args()
cmd = [
    root / ("scratch/fusion" if args.fusion else "scratch/plane"),
    "--device",
    "cuda",
    "--dtype",
    "fp16",
    "--weights",
    ref / "proposed.safetensors",
    "bench",
    *(["--graph"] if args.fusion else []),
    "--runs",
    "30" if args.fusion else "12",
    "--warmup",
    "5",
    ref / "mountains.safetensors",
]
for tiles in (
    "4,4,2",
    "4,8,2",
    "2,8,2",
    "2,4,2",
    "8,4,2",
    "8,2,2",
    "4,4,1",
    "4,8,1",
    "2,8,1",
    "4,4,4",
    "2,4,4",
    "4,2,4",
    "8,2,4",
    "4,2,2",
    "2,2,2",
    "8,4,1",
    "4,4,2,2",
    "2,4,2,2",
):
    env = dict(
        os.environ,
        OXI_TILES=tiles,
        CUBECL_AUTOTUNE_CACHE="0",
        CUBECL_AUTOTUNE_SHORT_CIRCUIT="0",
    )
    p = subprocess.run(cmd, check=False, env=env, text=True, capture_output=True)
    if p.returncode:
        print(tiles, p.stderr[-300:], flush=True)
        continue
    r = json.loads(p.stdout.splitlines()[-1])
    print(tiles, round(r["p50_ms"], 3), r["errors"], flush=True)
