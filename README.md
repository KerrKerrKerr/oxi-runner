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
    unmodified upstream `192L3` teacher checkpoint. Coarse and Base share a
    [direct CPU convolution kernel](#cpu-coarse-and-base) with the Decoder.
  - **Decoder `LowResDecoder`** (`src/decoder.rs`): distilled single-pass
    512×512 residual decoder (`proposed.safetensors`), with a
    [direct CPU convolution kernel](#cpu-decoder) on x86-64 AVX2/FMA.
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

#### Cache pressure and watershed diagnostics

For one active seed, the runner computes each model window (Coarse, both Base
steps and Decoder), 512×512 Decoder noise tile and 384×384 watershed elevation
tile at most once. `--cache-mb` still limits resident model windows. Noise and
watershed elevations keep their separate fixed LRUs (128 and 54 MiB).
A cache hit can come from RAM, an existing persistent Coarse/Latent file,
or private scratch space.
The first eviction of an unbacked grid writes an exact copy; later evictions
reuse it. The index retains one small record per distinct key. Prefetch skips
already reconstructed tiles, including spilled tiles.

Scratch files are unnamed and released on seed change or process exit. They
use the recipe's `windows/` directory when attached, otherwise
`$XDG_CACHE_HOME/oxi-runner` (default `~/.cache/oxi-runner`, falling back to
the system temporary directory if both variables are absent). Choose a disk
filesystem with enough free space. Scratch grows with distinct evictions:
1 MiB per Decoder window or noise tile, 576 KiB per elevation tile, 80 KiB
per Base window, 96 KiB per Coarse window. Persistent grids need
no second copy. Failed spills and damaged or missing backing for known keys
are errors; a failed survey cannot publish a partial river plan. Restore disk
space and restart the worker after a spill failure. Persistent recipe files
and completed plans retain their existing restart behavior.

Read `worldgen: tile` deltas in stderr or the managed terrain log:

- `decoder_keys`: new unique keys, repeat evaluations, fixed-batch padding
  slots, RAM hits, disk hits and evictions. `win` counts actual requested
  windows, excluding padding. `window_spill` covers all model layers.
- `noise_tiles`, `elevation_tiles`: first builds, RAM hits, disk hits, evictions
  and newly spilled bytes. An elevation hit bypasses stitching and reconstruction.
- `worldgen: routes exclusive`: milliseconds/calls/pixels for the candidate
  loop. Nested work is charged once; `other` includes bookkeeping. Pixel
  counts include revisits and halos; Dijkstra counts walkable cells. The
  rejected-candidate time overlaps the phases. `worldgen: route pipeline`
  breaks down the model work **inside** terrain fetches. Closed basins are
  timed separately. The plan's `decoderWindows` is a coverage estimate;
  use the live counters to measure work including warm-up and prefetch.

#### Reproduce the eviction test

With the CUDA `tuned` release build and the weights above, run these separately
on Linux. Each command needs a fresh output directory and about 6 GiB free for
this seed. The [replay](tools/audit_watershed.py) starts a managed worker, then
requests a river tile, its neighbour and the original tile again. It checks for
spill hits, zero repeated evaluations and identical responses on the repeat.
Keep the output to inspect the logs, tiles and plan (`--report-only`).

```bash
python3 tools/audit_watershed.py target/audit/normal --cache-mb 768
python3 tools/audit_watershed.py target/audit/pressure --cache-mb 64
```

The fixture uses seed `3418907665`, 260×260 at `(187646,187646)`, tectonic
30/11 blocks per pixel, 5.5 m per block, plains bias 50, CUDA FP16, Base 64L2
batch 8, Decoder batch 2 and `OXI_TILES=4,8,4,2`. For comparison use
`--baseline --exe /path/to/old/oxi-runner` with an earlier binary. The original
`39243a8` counters count evaluations; the reference measurement also inserted
each successfully evaluated window key into a per-layer set and counted each
elevation reconstruction and distinct tile coordinate.

On a Xeon E5-2682 v4 with an RTX 2060 SUPER and NVMe, the first request after
warm-up took 398.67 s before spill and 174.62 s with spill at 768 MiB. These
are individual wall times. Warm-up accounted for four keys. Of the original
15,717 further Decoder evaluations **during planning**, 2,058 were new and
13,659 were repeats. Serving the tile added 16 more repeats. With spill the
whole request ran 2,058 evaluations, hit RAM 14,570 times and disk 3,267 times,
and rebuilt none of the 1,648 elevation tiles. Batch padding fell from 1,769
lanes to 440; unused lanes now receive zeros. The neighbour and repeat needed
no Decoder work. Peak worker RSS rose from 1,995 to 2,273 MiB; scratch grew
by 4,606 MiB including noise and elevations.

The 64 MiB run took 179.84 s, peaked at 1,563 MiB RSS and added 4,664 MiB of
scratch. The eviction order protects Latent ahead of Decoder, so **all 17,837
Decoder hits came from disk** across 19,899 evictions, with zero repeats.
These are logical reads; the OS can serve them from its page cache.

Of the original 13,659 planning repeats, 11,564 occurred in the candidate loop
(13,611 evaluations for 2,047 new keys), and 2,095 in closed basins (2,106
for 11). The candidate loop alone rebuilt 3,520 elevations. Its measured
pipeline time fell from 187.64 to 32.38 s, including a drop from 100.41 to
16.09 s in the Decoder model.

The detailed candidate loop fell from 322.36 s to 129.99 s at 768 MiB. Its
remaining wall time breaks down as follows:

- **49.00 s** projecting channels, flooding, grading banks and carving terraces.
  `project_channel` processes overlapping rectangles with margins. The 875
  projection attempts touched 4,479 rectangles (313 million pixels). Bank
  relaxation alone ran 5,823 full 3×3 minimum-filter passes (427 million pixels).
- **37.08 s** obtaining terrain, including 16.09 s in Decoder inference, 5.27 s
  preparing noise and 8.26 s stitching and reconstructing grids.
- **31.35 s** finding paths through 2,404 pieces. The eight-neighbour Dijkstra
  loop took 14.05 s; the rest prepared the cost surfaces and search grids,
  recovered the path and adjusted bends.
- **8.92 s** tracing and estimating channel profiles, including three relief
  filters per rectangle. The remaining 3.64 s covered admission, fitness,
  mouths, guides, lake sections and bookkeeping.

The 260 rejected candidates took 23.46 s **within** these times. The most
common reasons were excessive cut depth (64) and insufficient exposed length
(49). Previously accepted channels constrain later tributaries. The first
targets for further work are the full-rectangle filters and distance transforms in
`project_channel`, `bank_stages` and `grade_banks`. Preserve their wet masks,
boundary conditions and tie order. Closed lakes run separately (30.12 → 1.12 s).

The 768 MiB comparison matched all three response bodies and the complete
frozen hydrograph (556 retained routes, 146 lakes). Only diagnostic fitness
values differed in the overlays, by at most 2.85e-14. Separate tuned CUDA
processes can produce different fields: the first 64 MiB run retained 555
routes. A second 64 MiB run (180.10 s) matched the original 556-route
hydrograph and tile bytes with exactly the same eviction and Decoder counters
as the first pressure run. The pre-spill `decode` command also produced two
distinct outputs in four fresh processes given identical inputs. Use
within-worker equality and the grid reload checks to distinguish reuse from
cross-process repeatability.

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
oxi-runner [--weights PATH] [--device cpu|cuda] [--dtype fp32|fp16] [--edm-kernel matmul|direct] <COMMAND>
```

| Subcommand | Purpose |
|---|---|
| `serve` | Standalone HTTP terrain server (`--host`, `--port`, `--model-dir`, `--decoder-weights`, `--base-weights`, `--coarse-weights`, `--seed`, `--noise perlin\|tectonic`, `--tectonic-bpp`, `--plains-bias`, `--rivers`, `--bpp`, `--vmpb`, `--cache-dir`, `--warmup`, `--latent-batch`, `--decoder-batch`, `--cache-mb`). |
| `managed` | Oxidation-managed server mode: runs warm-up, binds `127.0.0.1:0`, prints the bound port on `stdout`, and reads `VS_TERRAIN_DIFFUSION_*` tunables. |
| `base` | Run or benchmark a standalone Base (`EDMUnet2D`) forward pass (`--graph`, `--warmup`, `--runs`, `--output`). |
| `coarse` | Run or benchmark 20-step Coarse sampling from SafeTensors inputs (`--graph`, `--batch`, `--warmup`, `--runs`, `--output`). |
| `decode` | Decode one or more `[1,4,64,64]` + `[1,1,512,512]` SafeTensors windows into `[B,1,512,512]` residuals. |
| `bench` | Benchmark synchronized Decoder forward passes (`--warmup`, `--runs`), compare CPU kernels (`--cpu-kernel`) or replay a CUDA Graph (`--graph`). |

Run `oxi-runner <subcommand> --help` for all options.

---

## CPU Coarse and Base

On x86-64 CPUs with AVX2 and FMA, Coarse uses the
[direct FP32 kernel](src/direct.rs) for supported 3×3 convolutions. Base
uses it with two or more Rayon workers. Single-worker Base, other
CPUs, unsupported shapes and all 1×1 projections use the existing
[Flex matrix path](src/edm.rs). Attention and CUDA inference are unchanged.
To compare paths, put `--edm-kernel matmul` or `--edm-kernel direct` **before**
`coarse`, `base`, `serve` or `managed`. This override leaves the Decoder
alone. Explicit `direct` requires an AVX2/FMA CPU. The disk cache signature
includes the executable and, on CPU, the selected kernels. Switching builds
or kernels starts a separate cache for model windows, tiles and plans.

Both paths keep each pixel's channels contiguous, normalize and pack weights
once, and split skip inputs identically. The matrix path copies each 3×3
neighborhood into a row of a temporary matrix (`im2col`). For a 64×64
input with 128 channels this fills 18 MiB in several strips. The direct
kernel copies the input once into a reusable 66×66 buffer (2.13 MiB),
including a zero border. Rayon workers process independent output rows.
One pair of eight-lane AVX2 vectors holds weights for 16 outputs. Six
adjacent pixels share the same weights, with 12 independent accumulators
to keep fused multiply-add instructions in flight. The weights for each
partial dot product occupy at most 32 KiB. Short final strips follow
`gemm-common` 0.19's small-matrix reduction order to limit rounding drift.

Coarse performs 17 internal 128→128 convolutions per step for 20 steps.
Including the two input branches (one computed once) and output, that is
381 direct 3×3 operations. Across one sample, the temporary matrices would
contain 6,498 MiB of values, versus 768 MiB of padded inputs. The two
tested Base checkpoints use 70 such operations per forward across 64×64
down to 8×8. Per window the corresponding totals are
287.3 → 35.7 MiB (64L2) and 430.5 → 53.5 MiB
(96L2). These are sums of buffer contents from layer shapes:
`4 × 9 × H × W × Cin` versus `4 × (H+2) × (W+2) × Cin` bytes per operation.
They exclude weights, outputs and other layers. Peak process memory and
traffic to physical RAM are separate quantities.

### CPU model timings

The [pinned sweep](results/edm-cpu.json) used a single native release
executable on a Xeon E5-2682 v4 with 16 cores and 32 logical CPUs. These
are medians of six timed forwards per kernel at eight threads:

- **Coarse** (one sample): 5.094 → 2.197 s (**2.32×**). Peak process RSS
  went from 49.2 to 50.8 MiB.
- **Base 64L2** (batch four): 893.88 → 429.00 ms (**2.08×**), or
  223.47 → 107.25 ms/window. RSS went from 158.0 to 164.8 MiB.
- **Base 96L2** (batch four): 1,588.62 → 873.75 ms (**1.82×**), or
  397.16 → 218.44 ms/window. RSS went from 294.4 to 304.6 MiB.

The fastest direct times among 4, 8, 16 and 32 threads came at **16**:
1.566 s per Coarse sample, 88.26 ms/window for 64L2 and 149.49 ms/window
for 96L2. Using both hardware threads per core was slower for all three.
The runner's thread defaults are unchanged. Other applications were active
during the sweep. Treat the results as comparisons on this host. Other
CPUs or matrix libraries can group floating-point additions differently.

With eight workers and [normal scheduler affinity](results/edm-cpu-unpinned.json),
the speedups were 1.99×, 1.83× and 1.55×, respectively. With
[single-window Base batches](results/edm-cpu-b1.json) on CPUs 0–7, the
medians were 243.82 → 155.74 ms (64L2) and 461.31 → 303.24 ms (96L2).

The [one-worker check](results/edm-cpu-serial.json) had only two timed
passes per kernel and overlapped other build work on separate cores.
Coarse improved from 14.90 to 13.19 s. Base 64L2 was 2.5% slower and
96L2 was 14.4% slower. A [six-pass Base repeat](results/edm-cpu-serial-base.json)
found a 6.3% time saving for 64L2 but an 11.8% penalty for 96L2.
With [two workers](results/edm-cpu-two.json) direct won by 1.18× and
1.04× respectively. The automatic choice keeps single-worker Base on
the matrix path because the 64L2 gain was inconsistent and both 96L2
comparisons favored matrix multiplication.

Across all 24 benchmark cases, including repeats, each process's final
tensor matched the matrix reference byte for byte. Timings use explicit
kernel choices in one CPU build, before enabling automatic selection.
As a separate check, the final portable CPU and native `cuda,tuned`
releases matched `a641fcd` on the same fixtures with CPU FP32. The native
release also matched that version's CUDA FP16 results for each checkpoint
on a GeForce RTX 2060 SUPER (`OXI_TILES=4,8,4,2`).

Coarse has hundreds of full-size layers with 64 independent rows each.
Base also runs smaller layers (as few as eight rows per window), attention
and 1×1 projections. Those last two still take the same paths. Both kernels
already use SIMD and parallel work. The direct path reduces copying,
keeps weights near the arithmetic and avoids waiting for each `im2col`
strip and matrix product before starting the next one. Hardware counters
were unavailable, so the timings cannot separate those effects.

### Terrain replay

The [eight-thread HTTP comparison](results/edm-http.json) used Base 64L2,
the direct Decoder in both paths and rivers off. Over four requests from an
empty cache, mean total server time fell from **40.99 to 21.16 s** (1.94×,
48.4% less time). The two matrix replays took 41.46 and 40.53 s; the two
direct replays took 21.05 and 21.26 s. All response bytes matched, including
height and climate. The first request alone averaged 38.06 → 19.31 s.
The last two requests reused cached model outputs and took 5–8 ms each.

An additional replay with automatic selection in the installed `cuda,tuned`
build on CPU matched all four responses. Each replay evaluated four Coarse
windows, 86 Base windows across the two steps, and six Decoder windows.
Coarse including conditioning and plains
bias fell from 21.15 to 9.69 s. Base inference fell from 18.66 to 10.28 s.
Decoder inference stayed near 1.08 s. The two optimized stages still take
about 94% of this workload. These log timings exclude server startup,
network transfer and watershed planning.

### Reproduce the Coarse and Base comparison

Use the [weights layout](#model-weights) above, Linux and Python 3.11+
(standard library). Build on the benchmark machine:

```bash
RUSTFLAGS='-C target-cpu=native' cargo build --locked --release --target-dir target/edm
exe=target/edm/release/oxi-runner
python3 tools/bench_edm_cpu.py --exe "$exe" --threads 8 16 32 4 > target/edm-cpu.json
python3 tools/bench_edm_cpu.py --exe "$exe" --unpin > target/edm-cpu-unpinned.json
python3 tools/bench_edm_cpu.py --exe "$exe" --models 64L2 96L2 --base-batch 1 > target/edm-cpu-b1.json
python3 tools/bench_edm_cpu.py --exe "$exe" --threads 1 --runs 1 > target/edm-cpu-serial.json
python3 tools/bench_edm_cpu.py --exe "$exe" --threads 1 --models 64L2 96L2 > target/edm-cpu-serial-base.json
python3 tools/bench_edm_cpu.py --exe "$exe" --threads 2 --models 64L2 96L2 > target/edm-cpu-two.json
python3 tools/bench_edm_http.py --exe "$exe" > target/edm-http.json
```

The [model benchmark](tools/bench_edm_cpu.py) generates seeded Gaussian
fixtures. It runs `matmul`, `direct`, `direct`, `matmul` as fresh processes
on the first N allowed logical CPUs, each with `RAYON_NUM_THREADS=N`.
It records initialization and the first pass separately, pools the next
`--runs` synchronized passes (default three) per process, and checks each
process's final FP32 tensor against the first matrix result. Peak RSS is
the larger process high-water mark per kernel. Coarse measures a complete
20-step sample. Base measures **one forward** at the first noise angle;
terrain generation also runs a second denoising step with overlapping
windows. Use `--unpin` to inherit scheduler affinity, `--base-batch` to
vary the batch, or `--model-dir` to point either script at another directory.

The [HTTP replay](tools/bench_edm_http.py) starts each server with an empty
cache in the same order. It compares all four terrain response bodies,
including the repeat. It uses the seed, coordinates and settings described
in the [Decoder measurements](#measurements) below.

---

## CPU Decoder

`decode`, `serve`, `managed` and `bench` automatically select the
[direct kernel](src/direct.rs) on x86-64 with AVX2 and FMA.
Other CPUs use the Coarse/Base `im2col` + Flex matrix multiplication path.
The CPU kernel choice participates in the tile and plan cache signature.
CUDA still uses the original Burn tensor path.

All 30 convolutions have 3×3 filters, stride one and one pixel of zero
padding. The [FP32 implementation](src/decoder/cpu.rs) keeps each pixel's
channels together through all three upsampling levels, packs weights once at
load, and adds bias during activation, residual addition or pixel shuffle
where possible. The direct kernel processes six adjacent pixels and up to
16 output channels together. It reuses each group of weights across those
pixels and splits the dot products into strips containing at most 24 KiB of
weights. Rayon distributes whole output rows across threads.

Burn Flex 0.22.1's generic `conv2d` already uses tiled matrix multiplication.
It also converts each input layout, repacks each filter and copies overlapping
3×3 neighborhoods into temporary matrices. Across one 512×512 window the
input features total 103.06 MiB, so those matrices contain 927.56 MiB of
FP32 values. Direct convolution reads the neighborhoods from one reusable
buffer with a zero border (106.80 MiB filled across all layers). These are
logical buffer sizes summed over the pass; peak RSS and physical memory
traffic are different quantities.

### Measurements

On a Xeon E5-2682 v4 (16 cores, 32 logical CPUs), the
[pinned comparison](results/decoder-cpu.json) used one native release build
with `cuda,tuned` enabled, `--device cpu`, FP32 and ten timed forwards per
case. At eight threads, batch one, median latency went from **499.45 ms**
with generic Flex to **470.35 ms** with the channels-last matrix path and
**121.75 ms** with the direct kernel (4.10×, 8.21 windows/s). The two
channels-last paths share the input, activation, residual and upsampling code.
Switching just their convolution implementation accounted for 349 of the
378 ms saved. Peak process RSS went from 132.9 MiB to 102.6 MiB versus
generic. Packing weights at startup added about 9 ms to model initialization.

The fastest measured batch-one setting was 16 threads (79.80 ms); 32 took
88.22 ms. With [normal OS scheduling](results/decoder-cpu-unpinned.json),
eight threads took 626.17 ms for generic Flex and 128.66 ms for direct
(4.87×). The direct and matrix paths matched the generic reference bytes
for all measured thread counts and the two-window batch on this host.
Other processors and GEMM implementations may use different FP32 reduction
orders.

A separate cold HTTP replay compared the pre-change binary (`dc5916c`) and
the new build on CPUs 0–7. All four response bodies matched byte for byte.
Six Decoder evaluations took 3.000 s and 0.785 s respectively. Total server
time over the four requests fell from 39.05 s to 36.96 s (5.4%); Coarse
and Base dominated the first request. This was one replay with rivers off.
To repeat it, use fresh cache directories, `serve --seed 3418907665
--tectonic-bpp 2.727272727272727 --plains-bias 50`, Base 64L2 batch four
and Decoder batch one. Request `/terrain` at `scale=1` with `i1=187646`,
`i2=187906`, `j1` successively 187646, 187902, 188158, 187646 and `j2=j1+260`.

### Reproduce the comparison

The [Linux benchmark](tools/bench_decoder_cpu.py) uses Python 3.11+ with
the standard library. Each `threads:batch` case uses identical seeded
Gaussian inputs for `bench --cpu-kernel generic` (original Flex), `matmul`
(channels-last with the same bias and shuffle code as direct), and the
production default. `--cpu-kernel direct` explicitly requires AVX2/FMA.
Only `bench` accepts Decoder overrides. Each sweep starts fresh processes and
discards the first forward pass; the second sweep reverses the order.
The script checks each process's final output against the generic reference
and reports peak process RSS, initialization and forward times separately.
It pins each case to the first N allowed logical CPUs; use `--unpin` to
inherit the normal scheduler affinity.

```bash
# CPU-only build from the Building section, or pass --exe for another binary.
python3 tools/bench_decoder_cpu.py --weights ../proposed.safetensors \
  1:1 4:1 8:1 16:1 32:1 8:2 > target/decoder-cpu.json
python3 tools/bench_decoder_cpu.py --weights ../proposed.safetensors \
  --unpin 8:1 > target/decoder-cpu-unpinned.json
```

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
