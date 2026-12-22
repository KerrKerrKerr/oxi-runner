"""Reproduce the two isolated GPU experiments from the locked registry sources."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parents[1]
scratch = root / "scratch"
parser = argparse.ArgumentParser()
parser.add_argument("variant", choices=["plane", "fusion", "cudnn", "cudnn-fusion"])
args = parser.parse_args()
patch = "cudnn" if args.variant.startswith("cudnn") else "plane"
features = "tuned,http" + (",burn/fusion" if args.variant.endswith("fusion") else "")
packages = {"plane": ["cubek-matmul"], "cudnn": ["burn-cubecl", "cubecl-cuda"]}
work = scratch / f"build-{args.variant}"
work.mkdir(exist_ok=True, parents=True)
metadata = subprocess.check_output(
    [
        "cargo",
        "metadata",
        "--locked",
        "--format-version=1",
        "--features",
        features,
        "--filter-platform",
        "x86_64-unknown-linux-gnu",
    ],
    cwd=root,
)
for file in ("Cargo.toml", "Cargo.lock"):
    shutil.copy(root / file, work)
for directory in ("src", "tools"):
    dest = work / directory
    if not dest.exists():
        dest.symlink_to(root / directory, target_is_directory=True)
for name in packages[patch]:
    (pkg,) = [p for p in json.loads(metadata)["packages"] if p["name"] == name]
    assert pkg["source"].startswith("registry+")
    dest = work / name
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(Path(pkg["manifest_path"]).parent, dest)
    with (work / "Cargo.toml").open("a") as f:
        f.write(f'\n[patch.crates-io.{name}]\npath = "{name}"\n')
subprocess.run(
    ["patch", "-p0", "--batch", "-i", root / f"experiments/{patch}.patch"],
    cwd=work,
    check=True,
)
if patch == "cudnn":
    shutil.copy(root / "experiments/oxi_cudnn.rs", work / "burn-cubecl/src/kernel/conv")
target = scratch / "target"
subprocess.run(
    [
        "cargo",
        "build",
        "--quiet",
        "--release",
        "--offline",
        "--features",
        features,
        "--target-dir",
        target,
        "-j",
        "12",
    ],
    cwd=work,
    check=True,
)
shutil.copy(target / "release/oxi-runner", scratch / args.variant)
