# oxi-runner

Pure-Rust inference runner, continental watershed river & lake planner, and HTTP
terrain server for **Terrain Diffusion 30 m** (zero Python at runtime).

Built on [Burn 0.22](https://github.com/tracel-ai/burn) (`burn-flex` on CPU and
CubeCL on CUDA), `oxi-runner` runs the full 30 m Terrain Diffusion pipeline —
**Coarse**, **Base (Latent)**, **Decoder**, conditioning, Laplacian
reconstruction, local climate regression, and optional `continental-v2`
watershed rivers & lakes — inside a single standalone binary.

It can be used **standalone** by any game engine, procedural world tool, or
script over HTTP, or in `managed` mode by
[Oxidation](https://github.com/KerrKerrKerr/Oxidation).

---

## Features

- **All three neural stages in Rust / Burn (CPU FP32 & CUDA FP16/FP32):**
  - **Coarse 30 m** (`src/coarse.rs`): 20-step DPM-Solver++ running the
    unmodified upstream `xandergos/terrain-diffusion-30m` Coarse weights.
  - **Base / Latent `EDMUnet2D`** (`src/base.rs`): 2-step trigflow denoiser that
    auto-infers channel width (`model_channels`), block depth
    (`layers_per_block`), and attention blocks from SafeTensors — supports
    distilled checkpoints (`64L2`, `96L2`, `128L3`, `192L1`) as well as the
    unmodified upstream `192L3` teacher checkpoint.
  - **Decoder `LowResDecoder`** (`src/decoder.rs`): distilled single-pass
    512×512 residual decoder (`proposed.safetensors`).
- **Full 30 m terrain pipeline (`src/pipeline/`):** absolute-coordinate tiled
  Gaussian noise (PCG + Marsaglia), Perlin or tectonic-plate elevation
  conditioning, synthetic climate, plains bias, multi-layer window LRU with
  optional disk persistence, 56 px halo Laplacian reconstruction, and local
  temperature regression.
- **Pure-Rust `continental-v2` watershed planner (`src/watershed/`):**
  coastline discovery (splitting low beach bridges), rainfall-weighted drainage
  routing, trunk-first river network & corridor grading, valley/floodplain
  carving, off-channel lake detection, and binary plan persistence.
- **Concurrent HTTP server (`src/http.rs`, `src/overview.rs`):**
  `/`, `/health`, `/terrain`, `/map/domains`, and `/map/overview` (base64 PNG
  previews). Heavy neural/CUDA work stays pinned to the GPU owner thread while
  health checks and cached map overviews respond concurrently.

---

## Building

Requires Linux x86-64 (other platforms are untested for CUDA) and Rust **1.95+**
(tested on Rust 1.100.1, edition 2024). Keep `Cargo.lock` (`--locked`):
`llvm-sys 231.0.2` is pinned for `pliron-llvm 0.19.0` compatibility on CUDA
builds.

```bash
git clone git@github.com:KerrKerrKerr/oxi-runner.git
cd oxi-runner

# CPU (Burn Flex FP32) + HTTP server + watershed planner (default features include `http`)
cargo build --locked --release

# NVIDIA CUDA (FP16/FP32) + HTTP server + autotune + fusion + Turing matmul tile patch
cargo build --locked --release --features cuda,tuned

# Lean CLI-only build (no HTTP server / watershed planner)
cargo build --locked --release --no-default-features
```

> **Note:** The first CUDA build downloads LLVM via Tracel (`tracel-llvm-bundler`).

---

## Model Weights

All three stages are bundled in a single MIT-licensed Hugging Face repository —
[**BurntSynapse/oxi-terrain-diffusion**](https://huggingface.co/BurntSynapse/oxi-terrain-diffusion)
— with an **optional GitHub Git LFS mirror** on the orphan `weights` branch of
this repo for environments where Hugging Face is unreachable (regular `master`
clones stay ~4 MB and do not pull LFS weights).

```bash
# Automatic (tries Hugging Face first, falls back to GitHub Git LFS, verifies SHA256SUMS):
bash tools/fetch_weights.sh ./weights

# Or explicitly from Hugging Face:
hf download BurntSynapse/oxi-terrain-diffusion --local-dir ./weights

# Or explicitly from the GitHub Git LFS `weights` branch (requires git-lfs):
git lfs install
git clone --branch weights --single-branch --depth 1 \
  https://github.com/KerrKerrKerr/oxi-runner.git ./weights
# (or: bash tools/fetch_weights.sh ./weights --source gh-lfs)
```

| Stage | Weight File | Source |
|---|---|---|
| **Coarse 30 m** | `coarse_model/diffusion_pytorch_model.safetensors` (or `coarse.safetensors`) | Upstream [`xandergos/terrain-diffusion-30m`](https://huggingface.co/xandergos/terrain-diffusion-30m) (MIT, unmodified; also bundled in `BurntSynapse/oxi-terrain-diffusion`) |
| **Base (Latent)** | `96L2.safetensors` *(default)*, `64L2.safetensors` *(faster)*, `base.safetensors`, or upstream `base_model/diffusion_pytorch_model.safetensors` | [`BurntSynapse/oxi-terrain-diffusion`](https://huggingface.co/BurntSynapse/oxi-terrain-diffusion) (distilled FP16), or unmodified upstream `192L3` teacher |
| **Decoder** | `proposed.safetensors` (or `decoder.safetensors`) | [`BurntSynapse/oxi-terrain-diffusion`](https://huggingface.co/BurntSynapse/oxi-terrain-diffusion) (distilled `LowResDecoder`, FP32, 3.07M params) |

Pass `--model-dir ./weights` to auto-discover all three files (selects
`proposed.safetensors`, `96L2.safetensors`, and
`coarse_model/diffusion_pytorch_model.safetensors` automatically), or pass each
path explicitly with `--weights` / `--decoder-weights`, `--base-weights`, and
`--coarse-weights` (or env vars `OXI_DECODER_WEIGHTS`, `OXI_BASE_WEIGHTS`,
`OXI_COARSE_WEIGHTS`).

Example `./weights/` layout:

```text
weights/
  proposed.safetensors
  96L2.safetensors                                    # default when --base-weights is omitted
  64L2.safetensors                                    # optional faster/smaller Base checkpoint
  coarse_model/diffusion_pytorch_model.safetensors
```

---

## Standalone Quick Start

### 1. Start the HTTP server

```bash
# CPU (FP32)
target/release/oxi-runner serve \
  --model-dir ./weights \
  --host 127.0.0.1 --port 8000 \
  --seed 12345

# CUDA (FP16) with tectonic continents, plains bias, watershed rivers, and disk cache
OXI_TILES=4,8,4,2 target/release/oxi-runner --device cuda --dtype fp16 serve \
  --model-dir ./weights \
  --host 127.0.0.1 --port 8000 \
  --seed 12345 \
  --noise tectonic --plains-bias 50 \
  --rivers \
  --cache-dir ./terrain-cache
```

Pass `--host 0.0.0.0` only on a trusted LAN (there is no authentication).
Pass `--warmup` to run an initial inference tile before opening the listening
socket.

### 2. Query terrain over HTTP

```bash
# Server status & active configuration
curl -fsS http://127.0.0.1:8000/
curl -fsS http://127.0.0.1:8000/health

# Request a 128x128 native-pixel tile ([i1, i2) x [j1, j2))
curl -fsS -D - -o tile.bin \
  'http://127.0.0.1:8000/terrain?i1=0&j1=0&i2=128&j2=128&scale=1'

# Inspect surveyed domains / continents and render an overview PNG (JSON with base64 PNG)
curl -fsS 'http://127.0.0.1:8000/map/domains'
curl -fsS 'http://127.0.0.1:8000/map/overview?di=0&dj=0&mode=auto'
```

---

## HTTP API & Binary Wire Format

Compatible with the `terrain_diffusion.inference.api` contract, extended with
optional watershed water/lake channels and map overview endpoints.

### `GET /`

Returns JSON server metadata (`name`, `version`, `seed`, `noise`,
`plains_bias`, `rivers`, `blocks_per_pixel`, `vertical_mpb`, `busy`,
`endpoints`).

### `GET /health`

Returns `200 OK` with `{"status":"ok","busy":null}` (or the currently running
job description in `busy`).

### `GET /terrain?i1=…&j1=…&i2=…&j2=…[&scale=1][&seed=…]`

Requests the half-open pixel rectangle `[i1, i2) × [j1, j2)` (`H = i2 - i1`,
`W = j2 - j1`; side ≤ 4096, area ≤ 4,194,304, `scale` in `1..=64`).

Response headers:

- `Content-Type: application/octet-stream`
- `X-Height: <H>`
- `X-Width: <W>`
- `X-VS-River-Bed: paired-lakes` (present when `--rivers` is enabled)

Binary body layout (row-major `[i, j]`, `N = H × W` pixels, little-endian):

1. **Without `--rivers` (`18 × N` bytes):**
   - `2 × N` bytes: `i16` elevation in metres (`floor`, clamped to `i16`)
   - `16 × N` bytes: `4 × f32` interleaved climate per pixel —
     `[temperature, temperature_seasonality, precipitation, precipitation_variability]`
2. **With `--rivers` (`20 × N` bytes + optional lake metadata trailer):**
   - `2 × N` bytes: `i16` terrain/bed elevation in metres
   - `16 × N` bytes: `4 × f32` interleaved climate per pixel
   - `2 × N` bytes: `i16` water surface offset above sea level (`0` = no river/lake water above bed)
   - Optional trailing lake metadata blob (when lakes intersect the tile; up to 96 KiB).
   - Note: `--rivers` requires `scale=1`. Passing a different `&seed=` resets
     in-memory state when no `--cache-dir` is configured; when `--cache-dir` is
     active (or in `managed` mode), the seed is fixed for cache integrity.

### `GET /map/domains` and `GET /map/overview?di=…&dj=…&mode=auto|coarse|full|continent`

- `/map/domains` returns JSON describing surveyed domains / continents and
  explored bounds.
- `/map/overview` returns JSON containing a base64-encoded PNG overview plus
  domain/river metadata (`mode=continent` requires `--rivers`).

---

## CLI Reference

```text
oxi-runner [--weights PATH] [--device cpu|cuda] [--dtype fp32|fp16] <COMMAND>
```

| Subcommand | Purpose |
|---|---|
| `serve` | Standalone HTTP terrain server (`--host`, `--port`, `--model-dir`, `--decoder-weights`, `--base-weights`, `--coarse-weights`, `--seed`, `--noise perlin\|tectonic`, `--tectonic-bpp`, `--plains-bias`, `--rivers`, `--bpp`, `--vmpb`, `--cache-dir`, `--warmup`, `--latent-batch`, `--decoder-batch`, `--cache-mb`). |
| `managed` | Oxidation-managed server mode: runs warm-up, binds `127.0.0.1:0`, prints the bound port on `stdout`, and reads `VS_TERRAIN_DIFFUSION_*` tunables. |
| `base` | Run or benchmark a standalone Base (`EDMUnet2D`) forward pass (`--graph`, `--warmup`, `--runs`, `--output`). |
| `coarse` | Run or benchmark 20-step Coarse sampling from SafeTensors inputs (`--graph`, `--batch`, `--warmup`, `--runs`, `--output`). |
| `decode` | Decode one or more `[1,4,64,64]` + `[1,1,512,512]` SafeTensors windows into `[B,1,512,512]` residuals. |
| `bench` | Benchmark synchronized Decoder forward passes with optional CUDA Graph replay (`--graph`, `--warmup`, `--runs`). |

Run `oxi-runner <subcommand> --help` for all options.

---

## CUDA Turing (`sm_75`) Tuning (`OXI_TILES`)

On Turing GPUs (e.g. NVIDIA CMP 50HX, `sm_75`), stock `cubek-matmul 0.3.1`
rejects tensor-core MMA kernels on several decoder/unet convolutions due to the
64 KiB shared-memory limit, falling back to `DirectConv2dKernel` (~43 ms/window
in FP16).

`Cargo.toml` patches `cubek-matmul` with a vendored copy
([`experiments/cubek-matmul`](experiments/cubek-matmul), diff in
[`experiments/plane.patch`](experiments/plane.patch)) that reads `OXI_TILES`
(`stage_m,part_n,part_k[,rows_per_plane]`). When `OXI_TILES` is unset, the
selector behaves identically to upstream.

With `--features cuda,tuned` and `OXI_TILES=4,8,4,2` (or `4,8,2`) on a CMP 50HX
(see [`results/`](results/) for full JSON logs):

| Stage (CMP 50HX, FP16) | Burn (`tuned` + `OXI_TILES`) | PyTorch (cuDNN 9.1) |
|---|---:|---:|
| Decoder `proposed` (batch 1 / 2 / 4, CUDA graph, `4,8,2`) | **2.38 / 4.43 / 8.06 ms** | 1.98 / 3.88 / 7.23 ms |
| Base `64L2` (batch 1 / 4 / 16, CUDA graph, `4,8,4,2`) | **4.15 / 5.16 / 12.68 ms** | 2.42 / 4.42 / 13.01 ms |
| Base `96L2` (batch 1 / 4 / 16, CUDA graph, `4,8,4,2`) | **5.98 / 9.11 / 25.74 ms** | 3.13 / 7.06 / 23.16 ms |
| Coarse 30 m (20-step DPM-Solver++, eager) | **~68–78 ms** | — |

On non-Turing NVIDIA architectures (Ampere, Ada, Hopper), test with `OXI_TILES`
unset first and compare against tuned values.

---

## Testing

Model-free unit tests (neural math, conditioning, tectonic plates,
reconstruction, window caching, watershed planner, HTTP contract, and disk tile
cache):

```bash
cargo test --locked --release --all-features
```

Optional Python end-to-end / parity scripts live in [`tools/`](tools/)
(`test_http.py`, `test_coarse.py`, `test_base.py`, `benchmark.py`) for comparing
against PyTorch references when weights are present locally.

---

## License & Attribution

- `oxi-runner` is licensed under the **MIT License** — see [`LICENSE`](LICENSE).
- Derived from **Terrain Diffusion** (`xandergos/terrain-diffusion`,
  `xandergos/terrain-diffusion-30m`, [arXiv:2512.08309](https://arxiv.org/abs/2512.08309)),
  Copyright (c) 2025 Alexander Goslin (MIT License).
- Includes a patched vendored copy of `cubek-matmul 0.3.1` (`MIT OR Apache-2.0`).
  See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
