//! Unified Rust HTTP web server for both standalone `serve` and Oxidation-owned
//! `managed` modes. Owns `/health`, `/terrain`, `/map/domains`, `/map/overview`,
//! warmup, `terrain-tile-v2` disk cache, and pure-Rust `continental-v2` watershed
//! rivers/lakes — zero Python, zero subprocesses.
use super::{
    Backend, Precision,
    tile_cache::{CacheSpec, TileCache, collect_env_settings, valid_tile_size, weights_recipe},
};
use anyhow::{Context, Result, bail, ensure};
use oxi_runner::{
    base::{BaseModel, BurnBase},
    coarse::Coarse,
    decoder::Decoder,
    overview::OverviewCache,
    pipeline::{CacheStats, Rect, Settings, Timings, World},
    tile_log::{OverviewRequestLog, TileRequestLog, next_req_id},
    watershed::{
        Settings as WatershedSettings,
        plan::{MapSnapshot, WatershedEngine},
    },
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    io::{Cursor, Write},
    panic::{AssertUnwindSafe, catch_unwind},
    path::{Path, PathBuf},
    sync::{
        Arc, RwLock,
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};
use tiny_http::{Header, Method, Request, Response, Server};

pub const DEFAULT_COARSE: &str = "model-30m/coarse_model/diffusion_pytorch_model.safetensors";
pub const DEFAULT_BASE: &str = "model-30m/base_model/diffusion_pytorch_model.safetensors";
pub const DEFAULT_BPP: f64 = 30.0 / 11.0;
pub const DEFAULT_VMPB: f64 = 5.5;
const PLANNER_FINGERPRINT_TAG: &[u8] = b"rust-watershed-continental-v2-plan-v3";

pub fn resolve_base_weights(explicit: Option<&Path>) -> PathBuf {
    if let Some(p) = explicit {
        return p.to_path_buf();
    }
    if let Some(env_p) = std::env::var_os("OXI_BASE_WEIGHTS").filter(|v| !v.is_empty()) {
        return PathBuf::from(env_p);
    }
    let local = Path::new("base.safetensors");
    if local.exists() {
        return local.to_path_buf();
    }
    PathBuf::from(DEFAULT_BASE)
}

fn first_existing(dir: &Path, candidates: &[&str]) -> Option<PathBuf> {
    candidates.iter().map(|rel| dir.join(rel)).find(|p| p.is_file())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum NoiseMode {
    Perlin,
    Tectonic,
}

#[derive(clap::Args)]
pub struct Options {
    /// Interface/address to bind (use `0.0.0.0` to expose on LAN).
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,
    /// TCP port to listen on (`0` picks an ephemeral port).
    #[arg(long, default_value_t = 8000)]
    pub port: u16,
    /// Directory containing model SafeTensors (auto-discovers decoder, base, and coarse weights).
    #[arg(long)]
    pub model_dir: Option<PathBuf>,
    /// Decoder (`LowResDecoder`) SafeTensors path (alternative to top-level `--weights`).
    #[arg(long)]
    pub decoder_weights: Option<PathBuf>,
    /// Burn Base (Latent) EDMUnet2D SafeTensors (defaults to base.safetensors or model-30m/base_model).
    #[arg(long)]
    pub base_weights: Option<PathBuf>,
    /// Original 30 m Coarse SafeTensors (defaults to coarse.safetensors or model-30m/coarse_model).
    #[arg(long)]
    pub coarse_weights: Option<PathBuf>,
    /// Base batch size (defaults to 16 on CUDA, 4 on CPU).
    #[arg(long)]
    pub latent_batch: Option<usize>,
    /// Decoder batch size (defaults to 2 on CUDA, 1 on CPU).
    #[arg(long)]
    pub decoder_batch: Option<usize>,
    /// Window cache size in MiB (defaults to auto 512..8192 on CUDA, 256..8192 on CPU).
    #[arg(long)]
    pub cache_mb: Option<usize>,
    /// Initial world seed.
    #[arg(long, default_value_t = 12345)]
    pub seed: u64,
    /// Coarse elevation conditioning noise (`perlin` or `tectonic`).
    /// Defaults to `tectonic` when `--tectonic-bpp` is set, otherwise `perlin`.
    #[arg(long, value_enum)]
    pub noise: Option<NoiseMode>,
    /// Enable tectonic elevation at this many horizontal blocks per native 30 m pixel.
    #[arg(long)]
    pub tectonic_bpp: Option<f64>,
    /// Plains conditioning strength (`0..=100`; `0` disables plains bias).
    #[arg(long, default_value_t = 0)]
    pub plains_bias: u8,
    /// Enable the pure-Rust `continental-v2` watershed river and lake planner.
    #[arg(long)]
    pub rivers: bool,
    /// Horizontal blocks per native 30 m pixel (used by `--rivers`, overviews, and `--noise tectonic`).
    #[arg(long, default_value_t = DEFAULT_BPP)]
    pub bpp: f64,
    /// Vertical metres per block (used by `--rivers` and overviews).
    #[arg(long, default_value_t = DEFAULT_VMPB)]
    pub vmpb: f64,
    /// Optional disk cache directory for tiles, watershed plans, windows, and overviews.
    /// Fixes the server seed to `--seed` so cached artifacts stay consistent across restarts.
    #[arg(long)]
    pub cache_dir: Option<PathBuf>,
    /// Run a warm-up terrain tile before accepting HTTP requests.
    #[arg(long)]
    pub warmup: bool,
}

impl Options {
    pub fn resolve_weights(&self, top_weights: Option<&Path>) -> Result<(PathBuf, PathBuf, PathBuf)> {
        let model_dir = self.model_dir.as_deref();

        let decoder = if let Some(p) = self.decoder_weights.as_deref().or(top_weights) {
            p.to_path_buf()
        } else if let Some(env_p) = std::env::var_os("OXI_DECODER_WEIGHTS").filter(|v| !v.is_empty())
        {
            PathBuf::from(env_p)
        } else if let Some(dir) = model_dir {
            first_existing(
                dir,
                &[
                    "proposed.safetensors",
                    "decoder.safetensors",
                    "decoder_model/diffusion_pytorch_model.safetensors",
                    "model-30m/decoder_model/diffusion_pytorch_model.safetensors",
                ],
            )
            .with_context(|| {
                format!(
                    "no decoder weights found in {} (expected proposed.safetensors or decoder.safetensors); \
                     pass --weights or --decoder-weights",
                    dir.display()
                )
            })?
        } else if Path::new("proposed.safetensors").is_file() {
            PathBuf::from("proposed.safetensors")
        } else {
            bail!(
                "missing decoder weights: pass --weights PATH, --decoder-weights PATH, or --model-dir DIR"
            );
        };

        let coarse = if let Some(p) = &self.coarse_weights {
            p.clone()
        } else if let Some(env_p) = std::env::var_os("OXI_COARSE_WEIGHTS").filter(|v| !v.is_empty())
        {
            PathBuf::from(env_p)
        } else if let Some(dir) = model_dir {
            first_existing(
                dir,
                &[
                    "coarse.safetensors",
                    "coarse_model/diffusion_pytorch_model.safetensors",
                    "model-30m/coarse_model/diffusion_pytorch_model.safetensors",
                ],
            )
            .unwrap_or_else(|| dir.join("coarse.safetensors"))
        } else if Path::new("coarse.safetensors").is_file() {
            PathBuf::from("coarse.safetensors")
        } else {
            PathBuf::from(DEFAULT_COARSE)
        };

        let base = if let Some(p) = &self.base_weights {
            p.clone()
        } else if let Some(env_p) = std::env::var_os("OXI_BASE_WEIGHTS").filter(|v| !v.is_empty())
        {
            PathBuf::from(env_p)
        } else if let Some(dir) = model_dir {
            first_existing(
                dir,
                &[
                    "base.safetensors",
                    "96L2.safetensors",
                    "64L2.safetensors",
                    "base_model/diffusion_pytorch_model.safetensors",
                    "model-30m/base_model/diffusion_pytorch_model.safetensors",
                ],
            )
            .unwrap_or_else(|| dir.join("base.safetensors"))
        } else {
            resolve_base_weights(None)
        };

        Ok((decoder, coarse, base))
    }

    pub fn resolve_noise(&self) -> Result<(&'static str, Option<f64>)> {
        ensure!(
            self.bpp.is_finite() && self.bpp > 0.0,
            "--bpp must be finite and > 0"
        );
        ensure!(
            self.vmpb.is_finite() && self.vmpb > 0.0,
            "--vmpb must be finite and > 0"
        );
        ensure!(self.plains_bias <= 100, "--plains-bias must be in 0..=100");
        if let Some(t) = self.tectonic_bpp {
            ensure!(t.is_finite() && t > 0.0, "--tectonic-bpp must be finite and > 0");
        }
        match self.noise {
            Some(NoiseMode::Perlin) => {
                ensure!(
                    self.tectonic_bpp.is_none(),
                    "--noise perlin cannot be combined with --tectonic-bpp"
                );
                Ok(("perlin", None))
            }
            Some(NoiseMode::Tectonic) => Ok(("tectonic", Some(self.tectonic_bpp.unwrap_or(self.bpp)))),
            None => match self.tectonic_bpp {
                Some(bpp) => Ok(("tectonic", Some(bpp))),
                None => Ok(("perlin", None)),
            },
        }
    }
}

#[derive(clap::Args)]
pub struct ManagedOptions {
    #[arg(long)]
    pub seed: u64,
    /// Burn Base (Latent) EDMUnet2D SafeTensors (defaults to base.safetensors or model-30m/base_model).
    #[arg(long)]
    pub base_weights: Option<PathBuf>,
    /// Original 30 m Coarse SafeTensors (defaults to model-30m/coarse_model).
    #[arg(long)]
    pub coarse_weights: Option<PathBuf>,
    /// Model identifier recorded in `manifest.json`.
    #[arg(long, default_value = "xandergos/terrain-diffusion-30m")]
    pub model: String,
    #[arg(long, default_value_t = 0, allow_hyphen_values = true)]
    pub warmup_i: i32,
    #[arg(long, default_value_t = 0, allow_hyphen_values = true)]
    pub warmup_j: i32,
    #[arg(long, default_value_t = 260)]
    pub warmup_extent: i32,
    #[arg(long, default_value_t = 1)]
    pub warmup_scale: u32,
    /// Horizontal blocks per native pixel (used for rivers, manifest, and overview defaults).
    #[arg(long)]
    pub bpp: Option<String>,
    /// Vertical metres per block (used for rivers, manifest, and overview defaults).
    #[arg(long)]
    pub vmpb: Option<String>,
    /// Override Base batch size.
    #[arg(long)]
    pub latent_batch: Option<usize>,
    /// Override Decoder batch size.
    #[arg(long)]
    pub decoder_batch: Option<usize>,
    /// Enable pure-Rust continental-v2 watershed rivers and lakes.
    #[arg(long)]
    pub rivers: bool,
}

impl ManagedOptions {
    pub fn coarse_path(&self) -> PathBuf {
        self.coarse_weights
            .clone()
            .unwrap_or_else(|| PathBuf::from(DEFAULT_COARSE))
    }
}

#[derive(Debug)]
struct TerrainQuery {
    i1: i32,
    j1: i32,
    i2: i32,
    j2: i32,
    scale: u32,
    seed: Option<u64>,
    pregen: bool,
    warmup: bool,
}

impl TerrainQuery {
    fn parse(raw: &str) -> Result<Self> {
        let pairs: Vec<_> = form_urlencoded::parse(raw.as_bytes()).collect();
        let get = |k: &str| {
            pairs
                .iter()
                .find(|(name, _)| name == k)
                .map(|p| p.1.as_ref())
        };
        let coord = |k: &str| {
            get(k)
                .and_then(|v| v.parse().ok())
                .with_context(|| format!("Missing required query param '{k}'"))
        };
        let scale = get("scale")
            .and_then(|s| s.parse::<i64>().ok())
            .unwrap_or(1);
        ensure!(scale >= 1, "scale must be >= 1");
        ensure!(scale <= 64, "scale exceeds 64");
        let q = Self {
            i1: coord("i1")?,
            j1: coord("j1")?,
            i2: coord("i2")?,
            j2: coord("j2")?,
            scale: scale as u32,
            seed: get("seed")
                .and_then(|s| s.parse::<i128>().ok())
                .map(|n| n as u64),
            pregen: get("pregen") == Some("1"),
            warmup: get("warmup") == Some("1"),
        };
        Rect::checked(q.i1, q.j1, q.i2, q.j2)?;
        Ok(q)
    }

    fn shape(&self) -> (usize, usize) {
        (
            self.i2.abs_diff(self.i1) as usize,
            self.j2.abs_diff(self.j1) as usize,
        )
    }
}

#[derive(Debug)]
struct OverviewQuery {
    di: i32,
    dj: i32,
    mode: String,
    bpp: f64,
    vmpb: f64,
}

impl OverviewQuery {
    fn parse(raw: &str, has_rivers: bool) -> Result<Self> {
        let pairs: Vec<_> = form_urlencoded::parse(raw.as_bytes()).collect();
        let get = |k: &str| {
            pairs
                .iter()
                .find(|(name, _)| name == k)
                .map(|p| p.1.as_ref())
        };
        let di = get("di").and_then(|s| s.parse::<i32>().ok()).unwrap_or(0);
        let dj = get("dj").and_then(|s| s.parse::<i32>().ok()).unwrap_or(0);
        ensure!(
            (-10_000..=10_000).contains(&di) && (-10_000..=10_000).contains(&dj),
            "domain coordinates out of range"
        );
        let mode = get("mode").unwrap_or("auto").to_owned();
        let valid_mode = matches!(mode.as_str(), "auto" | "coarse" | "full")
            || (mode == "continent" && has_rivers);
        ensure!(valid_mode, "invalid overview mode for this planner");
        let bpp = get("bpp")
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(30.0 / 11.0);
        let vmpb = get("vmpb")
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(5.5);
        ensure!(
            bpp.is_finite() && bpp > 0.0 && vmpb.is_finite() && vmpb > 0.0,
            "invalid terrain scale"
        );
        Ok(Self {
            di,
            dj,
            mode,
            bpp,
            vmpb,
        })
    }
}

fn parse_domains_scales(raw: &str) -> (f64, f64) {
    let pairs: Vec<_> = form_urlencoded::parse(raw.as_bytes()).collect();
    let get = |k: &str| {
        pairs
            .iter()
            .find(|(name, _)| name == k)
            .map(|p| p.1.as_ref())
    };
    let bpp = get("bpp")
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(30.0 / 11.0);
    let vmpb = get("vmpb")
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(5.5);
    (bpp, vmpb)
}

enum RouteResult {
    Reply(Reply),
    Fatal(anyhow::Error),
}

#[cfg(test)]
trait HttpHandler {
    fn terrain(&mut self, q: &TerrainQuery) -> RouteResult;
    fn domains(&mut self, bpp: f64, vmpb: f64) -> RouteResult;
    fn overview(&mut self, q: &OverviewQuery) -> RouteResult;
    fn has_rivers(&self) -> bool {
        false
    }
}

struct NativeServer {
    world: World<BurnBase>,
    seed: u64,
    fixed_seed: bool,
    overviews: OverviewCache,
    rivers: Option<WatershedEngine>,
    tile_cache: Option<TileCache>,
}

impl NativeServer {
    fn encode_plain_terrain(&mut self, q: &TerrainQuery) -> Result<Vec<u8>> {
        let r = Rect::checked(q.i1, q.j1, q.i2, q.j2)?;
        if let Some(req_seed) = q.seed {
            if self.fixed_seed {
                ensure!(
                    req_seed == self.seed,
                    "the managed v2 worker has a fixed seed"
                );
            } else if req_seed != self.seed {
                self.seed = req_seed;
                self.world.change_seed(req_seed);
                self.overviews.clear();
            }
        }
        let req_id = next_req_id();
        let prev_timings = self.world.timings();
        let prev_counts = self.world.counts;
        let prev_cache = self.world.cache_stats();
        let started = Instant::now();
        let (elev, climate) = self.world.terrain(r, q.scale)?;
        ensure!(
            elev.data.iter().chain(&climate.data).all(|x| x.is_finite()),
            "invalid terrain"
        );
        let pixels = r.h * r.w;
        let mut payload = Vec::with_capacity(pixels * 18);
        for value in elev.data {
            let clamped = value.floor().clamp(-32768.0, 32767.0) as i16;
            payload.extend(clamped.to_le_bytes());
        }
        for p in 0..pixels {
            for c in 0..4 {
                payload.extend(climate.data[c * pixels + p].to_le_bytes());
            }
        }
        let log_line = TileRequestLog {
            req_id,
            endpoint: "/terrain",
            bounds: [q.i1, q.j1, q.i2, q.j2],
            scale: q.scale,
            pregen: q.pregen,
            warmup: q.warmup,
            rivers: false,
            source: "plain",
            wall: started.elapsed(),
            timings_delta: self.world.timings().since(&prev_timings),
            windows_delta: std::array::from_fn(|i| self.world.counts[i] - prev_counts[i]),
            cache_delta: self.world.cache_stats().since(&prev_cache),
            water: None,
            payload_bytes: payload.len(),
        }
        .format_line();
        eprintln!("{log_line}");
        Ok(payload)
    }

    fn terrain_with_rivers(&mut self, q: &TerrainQuery) -> RouteResult {
        if q.scale != 1 {
            return RouteResult::Reply(json_reply(
                400,
                json!({"error": "diffusion rivers require the native pixel scale"}),
            ));
        }
        if let Some(req_seed) = q.seed
            && req_seed != self.seed
        {
            if self.fixed_seed {
                return RouteResult::Reply(json_reply(
                    400,
                    json!({"error": "this river server has a fixed seed"}),
                ));
            }
            self.seed = req_seed;
            self.world.change_seed(req_seed);
            self.overviews.clear();
        }
        if q.pregen && self.tile_cache.is_none() {
            return RouteResult::Reply(json_reply(
                400,
                json!({"error": "height pregeneration requires a cache path"}),
            ));
        }
        let (h, w) = q.shape();
        let pixels = h * w;
        let expected = pixels * 20;
        let req_id = next_req_id();
        let started = Instant::now();

        if q.pregen
            && let Some(cache) = &mut self.tile_cache
            && let Err(e) = cache.ensure_manifest(true)
        {
            return RouteResult::Reply(json_reply(400, json!({"error": e.to_string()})));
        }

        if !q.warmup
            && let Some(cache) = &self.tile_cache
        {
            match cache.get_tile(q.i1, q.j1, q.i2, q.j2, pixels, q.pregen) {
                Ok(Some(hit)) => {
                    if let Some(engine) = &mut self.rivers {
                        engine.record_explored_tile([q.i1, q.j1, q.i2, q.j2]);
                    }
                    let line = TileRequestLog {
                        req_id,
                        endpoint: "/terrain",
                        bounds: [q.i1, q.j1, q.i2, q.j2],
                        scale: q.scale,
                        pregen: q.pregen,
                        warmup: q.warmup,
                        rivers: true,
                        source: "disk_cache",
                        wall: started.elapsed(),
                        timings_delta: Timings::default(),
                        windows_delta: [0; 3],
                        cache_delta: self.world.cache_stats().since(&self.world.cache_stats()),
                        water: None,
                        payload_bytes: hit.len(),
                    }
                    .format_line();
                    eprintln!("{line}");
                    if q.pregen {
                        let mut out = b"existing\n".to_vec();
                        out.extend_from_slice(&hit);
                        return RouteResult::Reply(
                            Response::from_data(out)
                                .with_header(header("Content-Type", "application/octet-stream")),
                        );
                    }
                    return RouteResult::Reply(
                        Response::from_data(hit)
                            .with_header(header("Content-Type", "application/octet-stream"))
                            .with_header(header("X-Height", &h.to_string()))
                            .with_header(header("X-Width", &w.to_string()))
                            .with_header(header("X-VS-River-Bed", "paired-lakes")),
                    );
                }
                Ok(None) => {}
                Err(e) => {
                    return RouteResult::Reply(json_reply(400, json!({"error": e.to_string()})));
                }
            }
        }

        let prev_timings = self.world.timings();
        let prev_counts = self.world.counts;
        let prev_cache = self.world.cache_stats();
        let Some(engine) = &mut self.rivers else {
            return RouteResult::Fatal(anyhow::anyhow!("missing watershed engine"));
        };
        let (body, water_log) = match engine.terrain_bytes_timed(
            &mut self.world,
            self.seed,
            q.i1,
            q.j1,
            q.i2,
            q.j2,
        ) {
            Ok(res) => res,
            Err(err) => {
                let msg = err.to_string();
                eprintln!(
                    "worldgen: terrain request failed after {:.2}s: {msg}",
                    started.elapsed().as_secs_f64()
                );
                return RouteResult::Reply(json_reply(400, json!({"error": msg})));
            }
        };
        let line = TileRequestLog {
            req_id,
            endpoint: "/terrain",
            bounds: [q.i1, q.j1, q.i2, q.j2],
            scale: q.scale,
            pregen: q.pregen,
            warmup: q.warmup,
            rivers: true,
            source: "generated",
            wall: started.elapsed(),
            timings_delta: self.world.timings().since(&prev_timings),
            windows_delta: std::array::from_fn(|i| self.world.counts[i] - prev_counts[i]),
            cache_delta: self.world.cache_stats().since(&prev_cache),
            water: Some(water_log),
            payload_bytes: body.len(),
        }
        .format_line();
        eprintln!("{line}");
        if !valid_tile_size(body.len(), pixels, true, true) {
            return RouteResult::Reply(json_reply(
                400,
                json!({"error": format!("incomplete or oversize river terrain tile ({} bytes)", body.len())}),
            ));
        }
        if q.pregen {
            if let Some(cache) = &self.tile_cache
                && let Err(e) = cache.put_tile(q.i1, q.j1, q.i2, q.j2, &body)
            {
                return RouteResult::Reply(json_reply(400, json!({"error": e.to_string()})));
            }
            let mut out = b"written\n".to_vec();
            out.extend_from_slice(&body[expected..]);
            return RouteResult::Reply(
                Response::from_data(out)
                    .with_header(header("Content-Type", "application/octet-stream")),
            );
        }
        RouteResult::Reply(
            Response::from_data(body)
                .with_header(header("Content-Type", "application/octet-stream"))
                .with_header(header("X-Height", &h.to_string()))
                .with_header(header("X-Width", &w.to_string()))
                .with_header(header("X-VS-River-Bed", "paired-lakes")),
        )
    }

    fn compute_overview_logged(&mut self, q: &OverviewQuery) -> Result<(Value, &'static str)> {
        let req_id = next_req_id();
        let started = Instant::now();
        let prev_timings = self.world.timings();
        let prev_counts = self.world.counts;
        let prev_cache = self.world.cache_stats();
        let (val, source) = if let Some(engine) = &mut self.rivers {
            engine.overview_with_source(&mut self.world, self.seed, q.di, q.dj, &q.mode)?
        } else {
            let full = q.mode == "full";
            let cached = self.overviews.get_cached(q.di, q.dj, full, q.bpp, q.vmpb);
            if let Some(hit) = cached {
                (hit, "mem_cache")
            } else {
                let val = self.overviews.terrain_only(
                    &mut self.world,
                    self.seed,
                    q.di,
                    q.dj,
                    full,
                    q.bpp,
                    q.vmpb,
                )?;
                (val, if full { "latent_computed" } else { "coarse_only" })
            }
        };
        let bytes = val.to_string().len();
        let wall = started.elapsed();
        let line = OverviewRequestLog {
            req_id,
            di: q.di,
            dj: q.dj,
            mode: q.mode.clone(),
            source,
            wall,
            render: Duration::ZERO,
            encode_png: Duration::ZERO,
            timings_delta: self.world.timings().since(&prev_timings),
            windows_delta: std::array::from_fn(|i| self.world.counts[i] - prev_counts[i]),
            cache_delta: self.world.cache_stats().since(&prev_cache),
            payload_bytes: bytes,
        }
        .format_line();
        eprintln!("{line}");
        Ok((val, source))
    }
    fn has_rivers(&self) -> bool {
        self.rivers.is_some()
    }

    fn terrain(&mut self, q: &TerrainQuery) -> RouteResult {
        if self.rivers.is_some() {
            return self.terrain_with_rivers(q);
        }
        let (h, w) = q.shape();
        match self.encode_plain_terrain(q) {
            Ok(payload) => {
                if payload.len() != h * w * 18 {
                    return RouteResult::Fatal(anyhow::anyhow!("bad terrain payload size"));
                }
                RouteResult::Reply(
                    Response::from_data(payload)
                        .with_header(header("Content-Type", "application/octet-stream"))
                        .with_header(header("X-Height", &h.to_string()))
                        .with_header(header("X-Width", &w.to_string())),
                )
            }
            Err(e) => {
                let msg = e.to_string();
                if msg.contains("fixed seed") {
                    RouteResult::Reply(json_reply(400, json!({"error": msg})))
                } else {
                    RouteResult::Fatal(e)
                }
            }
        }
    }
}

type Reply = Response<Cursor<Vec<u8>>>;

fn header(name: &str, value: &str) -> Header {
    Header::from_bytes(name, value).expect("constant header name and ASCII value")
}

fn json_reply(code: u16, value: Value) -> Reply {
    Response::from_string(value.to_string())
        .with_status_code(code)
        .with_header(header("Content-Type", "application/json"))
}

#[cfg(test)]
fn route(handler: &mut impl HttpHandler, url: &str) -> RouteResult {
    let (path, raw) = url.split_once('?').unwrap_or((url, ""));
    match path {
        "/health" => RouteResult::Reply(json_reply(200, json!({"status": "ok"}))),
        "/terrain" => match TerrainQuery::parse(raw) {
            Ok(q) => handler.terrain(&q),
            Err(e) => RouteResult::Reply(json_reply(400, json!({"error": e.to_string()}))),
        },
        "/map/domains" => {
            let (bpp, vmpb) = parse_domains_scales(raw);
            handler.domains(bpp, vmpb)
        }
        "/map/overview" => match OverviewQuery::parse(raw, handler.has_rivers()) {
            Ok(q) => handler.overview(&q),
            Err(e) => RouteResult::Reply(json_reply(400, json!({"error": e.to_string()}))),
        },
        _ => RouteResult::Reply(json_reply(404, json!({"error": "not found"}))),
    }
}

fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_owned()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic".to_owned()
    }
}

enum WorkerJob {
    Terrain {
        q: TerrainQuery,
        reply: mpsc::SyncSender<Reply>,
    },
    Overview {
        q: OverviewQuery,
        reply: mpsc::SyncSender<Reply>,
    },
}

struct InflightGuard(Arc<AtomicUsize>);
impl Drop for InflightGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

fn handle_http_request(
    request: Request,
    job_tx: &mpsc::Sender<WorkerJob>,
    inflight: &Arc<AtomicUsize>,
    snapshot: &Arc<RwLock<MapSnapshot>>,
    has_rivers: bool,
) {
    let url = request.url().to_owned();
    let method = request.method().clone();
    let outcome = catch_unwind(AssertUnwindSafe(|| -> Reply {
        if method != Method::Get {
            return json_reply(405, json!({"error": "GET required"}));
        }
        let (path, raw) = url.split_once('?').unwrap_or((url.as_str(), ""));
        match path {
            "/" => {
                let info = snapshot.read().ok().map(|s| {
                    json!({
                        "name": "oxi-runner",
                        "version": env!("CARGO_PKG_VERSION"),
                        "status": "ok",
                        "seed": s.seed,
                        "noise": s.noise,
                        "plains_bias": s.plains_bias,
                        "rivers": has_rivers,
                        "blocks_per_pixel": s.bpp,
                        "vertical_mpb": s.vmpb,
                        "busy": s.busy,
                        "endpoints": ["/health", "/terrain", "/map/domains", "/map/overview"],
                    })
                });
                json_reply(
                    200,
                    info.unwrap_or_else(|| json!({"name": "oxi-runner", "status": "ok"})),
                )
            }
            "/health" => {
                let busy = snapshot.read().ok().and_then(|s| s.busy.clone());
                json_reply(200, json!({"status": "ok", "busy": busy}))
            }
            "/map/domains" => {
                let (bpp, vmpb) = parse_domains_scales(raw);
                match snapshot.write() {
                    Ok(mut snap) => json_reply(200, snap.domains_json(bpp, vmpb)),
                    Err(_) => json_reply(500, json!({"error": "map cache lock poisoned"})),
                }
            }
            "/map/overview" => {
                let q = match OverviewQuery::parse(raw, has_rivers) {
                    Ok(q) => q,
                    Err(e) => return json_reply(400, json!({"error": e.to_string()})),
                };
                let started = Instant::now();
                let req_id = next_req_id();
                // Fast path: serve from RAM/disk cache or ContinentPlan preview without
                // touching or blocking behind the single-threaded CUDA worker.
                match snapshot.write() {
                    Ok(mut snap) => match snap.try_cached_overview(q.di, q.dj, &q.mode) {
                        Ok(Some((val, source))) => {
                            let body_str = val.to_string();
                            let line = OverviewRequestLog {
                                req_id,
                                di: q.di,
                                dj: q.dj,
                                mode: q.mode.clone(),
                                source,
                                wall: started.elapsed(),
                                render: Duration::ZERO,
                                encode_png: Duration::ZERO,
                                timings_delta: Timings::default(),
                                windows_delta: [0; 3],
                                cache_delta: CacheStats::default(),
                                payload_bytes: body_str.len(),
                            }
                            .format_line();
                            eprintln!("{line}");
                            return Response::from_string(body_str)
                                .with_status_code(200)
                                .with_header(header("Content-Type", "application/json"));
                        }
                        Ok(None) => {}
                        Err(e) => return json_reply(400, json!({"error": e.to_string()})),
                    },
                    Err(_) => return json_reply(500, json!({"error": "map cache lock poisoned"})),
                }

                // Slow path: uncached unsurveyed domain (coarse) or explicit `mode=full`.
                // Never queue behind gameplay terrain generation.
                if inflight
                    .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
                    .is_err()
                {
                    let busy = snapshot
                        .read()
                        .ok()
                        .and_then(|s| s.busy.clone())
                        .unwrap_or_else(|| "terrain generation".into());
                    return json_reply(
                        503,
                        json!({
                            "error": format!(
                                "terrain worker busy ({busy}); cached domains and continents remain available"
                            )
                        }),
                    );
                }
                let _guard = InflightGuard(Arc::clone(inflight));
                let (reply_tx, reply_rx) = mpsc::sync_channel(1);
                if job_tx
                    .send(WorkerJob::Overview { q, reply: reply_tx })
                    .is_err()
                {
                    return json_reply(503, json!({"error": "terrain worker stopped"}));
                }
                match reply_rx.recv() {
                    Ok(reply) => reply,
                    Err(_) => json_reply(500, json!({"error": "terrain worker dropped reply"})),
                }
            }
            "/terrain" => {
                let q = match TerrainQuery::parse(raw) {
                    Ok(q) => q,
                    Err(e) => return json_reply(400, json!({"error": e.to_string()})),
                };
                inflight.fetch_add(1, Ordering::AcqRel);
                let _guard = InflightGuard(Arc::clone(inflight));
                let (reply_tx, reply_rx) = mpsc::sync_channel(1);
                if job_tx
                    .send(WorkerJob::Terrain { q, reply: reply_tx })
                    .is_err()
                {
                    return json_reply(503, json!({"error": "terrain worker stopped"}));
                }
                match reply_rx.recv() {
                    Ok(reply) => reply,
                    Err(_) => json_reply(500, json!({"error": "terrain worker dropped reply"})),
                }
            }
            _ => json_reply(404, json!({"error": "not found"})),
        }
    }));
    let response = match outcome {
        Ok(reply) => reply,
        Err(payload) => {
            let msg = panic_message(payload);
            eprintln!("worldgen: PANIC handling {url}: {msg}");
            json_reply(500, json!({"error": format!("terrain worker panic: {msg}")}))
        }
    };
    if let Err(e) = request.respond(response) {
        eprintln!("client disconnected: {e}");
    }
}

/// Keep `NativeServer` (and all Burn/CubeCL CUDA streams + VRAM pools) pinned to the
/// single OS thread that initialized the models, while serving cached map/health routes
/// concurrently on lightweight HTTP threads via `MapSnapshot`.
fn run_concurrent_http_loop(
    mut handler: NativeServer,
    snapshot: MapSnapshot,
    server: Server,
) -> Result<()> {
    const MAX_CONCURRENT: usize = 16;
    let has_rivers = handler.has_rivers();
    let snapshot = Arc::new(RwLock::new(snapshot));
    let inflight = Arc::new(AtomicUsize::new(0));
    let (job_tx, job_rx) = mpsc::channel::<WorkerJob>();

    let accept_snap = Arc::clone(&snapshot);
    let accept_inflight = Arc::clone(&inflight);
    let accept_tx = job_tx.clone();
    std::thread::Builder::new()
        .name("oxi-http-accept".into())
        .spawn(move || {
            let active = Arc::new(AtomicUsize::new(0));
            for request in server.incoming_requests() {
                let prev = active.fetch_add(1, Ordering::AcqRel);
                if prev >= MAX_CONCURRENT {
                    active.fetch_sub(1, Ordering::AcqRel);
                    let _ = request.respond(json_reply(
                        503,
                        json!({"error": "too many concurrent requests"}),
                    ));
                    continue;
                }
                let tx = accept_tx.clone();
                let inf = Arc::clone(&accept_inflight);
                let snap = Arc::clone(&accept_snap);
                let act = Arc::clone(&active);
                let spawn = std::thread::Builder::new()
                    .name("oxi-http-req".into())
                    .spawn(move || {
                        handle_http_request(request, &tx, &inf, &snap, has_rivers);
                        act.fetch_sub(1, Ordering::AcqRel);
                    });
                if let Err(e) = spawn {
                    active.fetch_sub(1, Ordering::AcqRel);
                    eprintln!("worldgen: failed to spawn HTTP handler thread: {e}");
                }
            }
        })
        .context("spawn HTTP acceptor thread")?;
    drop(job_tx);

    // Run every neural/CUDA job on the exact thread that loaded the models so CubeCL
    // reuses a single CUDA stream and VRAM memory pool for the entire process lifetime.
    while let Ok(job) = job_rx.recv() {
        match job {
            WorkerJob::Terrain { q, reply } => {
                if let Ok(mut snap) = snapshot.write() {
                    snap.busy = Some(format!("terrain ({},{})..({},{})", q.i1, q.j1, q.i2, q.j2));
                }
                let outcome = catch_unwind(AssertUnwindSafe(|| handler.terrain(&q)));
                let resident = handler.rivers.as_ref().map(|r| r.resident_plans());
                let seed_now = handler.seed;
                if let Ok(mut snap) = snapshot.write() {
                    snap.busy = None;
                    snap.reset_seed(seed_now);
                    if !q.warmup {
                        snap.record_tile([q.i1, q.j1, q.i2, q.j2]);
                    }
                    if let Some(plans) = resident {
                        snap.sync_resident_plans(plans);
                    }
                }
                let resp = match outcome {
                    Ok(RouteResult::Reply(r)) => r,
                    Ok(RouteResult::Fatal(err)) => {
                        eprintln!("worldgen: fatal terrain worker error: {err:#}");
                        json_reply(503, json!({"error": format!("terrain worker failed: {err}")}))
                    }
                    Err(payload) => {
                        let msg = panic_message(payload);
                        eprintln!(
                            "worldgen: PANIC in /terrain ({},{})..({},{}): {msg}",
                            q.i1, q.j1, q.i2, q.j2
                        );
                        json_reply(500, json!({"error": format!("terrain worker panic: {msg}")}))
                    }
                };
                let _ = reply.send(resp);
            }
            WorkerJob::Overview { q, reply } => {
                if let Ok(mut snap) = snapshot.write() {
                    snap.busy = Some(format!("overview ({},{}) mode={}", q.di, q.dj, q.mode));
                }
                let outcome = catch_unwind(AssertUnwindSafe(|| handler.compute_overview_logged(&q)));
                let resident = handler.rivers.as_ref().map(|r| r.resident_plans());
                let seed_now = handler.seed;
                let resp = match outcome {
                    Ok(computed) => {
                        if let Ok(mut snap) = snapshot.write() {
                            snap.busy = None;
                            snap.reset_seed(seed_now);
                            if let Some(plans) = resident {
                                snap.sync_resident_plans(plans);
                            }
                            if let Ok((ref val, _)) = computed
                                && q.mode != "continent"
                            {
                                snap.put_overview(q.di, q.dj, q.mode == "full", val.clone());
                            }
                        }
                        match computed {
                            Ok((v, _)) => json_reply(200, v),
                            Err(e) => json_reply(400, json!({"error": e.to_string()})),
                        }
                    }
                    Err(payload) => {
                        let msg = panic_message(payload);
                        if let Ok(mut snap) = snapshot.write() {
                            snap.busy = None;
                        }
                        eprintln!(
                            "worldgen: PANIC in /map/overview ({},{}) mode={}: {msg}",
                            q.di, q.dj, q.mode
                        );
                        json_reply(500, json!({"error": format!("terrain worker panic: {msg}")}))
                    }
                };
                let _ = reply.send(resp);
            }
        }
    }
    Ok(())
}

const AUTO_CACHE_MAX_MB: usize = 8192;

#[allow(clippy::too_many_arguments)]
fn build_world(
    decoder: Decoder,
    coarse: Coarse,
    base: BaseModel,
    backend: Backend,
    seed: u64,
    tectonic_bpp: Option<f64>,
    plains_bias: u8,
    latent_batch: usize,
    decoder_batch: usize,
    cache_mb: usize,
    cache_max_mb: Option<usize>,
) -> Result<World<BurnBase>> {
    ensure!(
        tectonic_bpp.is_none_or(|v| v.is_finite() && v > 0.0),
        "invalid tectonic scale"
    );
    let is_cuda = !matches!(backend, Backend::Cpu);
    let fixed_batch = is_cuda.then_some(latent_batch);
    let arch = base.arch().clone();
    let config = Settings {
        seed,
        tectonic_bpp,
        plains_bias,
        latent_batch,
        decoder_batch,
        cache_mb,
        cache_max_mb,
    };
    let cache_desc = match cache_max_mb {
        Some(max_mb) => format!("auto({cache_mb}..{max_mb} MiB)"),
        None => format!("{cache_mb} MiB"),
    };
    eprintln!(
        "worldgen: oxi-runner Rust/Burn 30m seed={seed} tectonic_bpp={tectonic_bpp:?} plains={plains_bias} \
         cache={cache_desc} Base=C{}L{:?} batch={} decoder batch={}",
        arch.model_channels,
        arch.layers_per_block,
        config.latent_batch,
        config.decoder_batch,
    );
    World::new(
        coarse,
        decoder,
        BurnBase::new(base, fixed_batch),
        Path::new(""),
        config,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn serve(
    opts: Options,
    decoder: Decoder,
    coarse: Coarse,
    base: BaseModel,
    decoder_path: &Path,
    coarse_path: &Path,
    base_path: &Path,
    backend: Backend,
    precision: Precision,
    edm_kernels: oxi_runner::EdmKernels,
) -> Result<()> {
    let is_cuda = !matches!(backend, Backend::Cpu);
    let device_str = if is_cuda { "cuda" } else { "cpu" };
    let dtype_str = match precision {
        Precision::Fp16 => "fp16",
        Precision::Fp32 => "fp32",
    };
    let (noise_str, tectonic_bpp) = opts.resolve_noise()?;
    let latent_batch = opts.latent_batch.unwrap_or(if is_cuda { 16 } else { 4 });
    let decoder_batch = opts.decoder_batch.unwrap_or(if is_cuda { 2 } else { 1 });
    let default_floor = if is_cuda { 512 } else { 256 };
    let (cache_mb, cache_max_mb) = match opts.cache_mb {
        Some(explicit) => (explicit.clamp(64, 32768), None),
        None => (default_floor, Some(AUTO_CACHE_MAX_MB)),
    };
    let mut world = build_world(
        decoder,
        coarse,
        base,
        backend,
        opts.seed,
        tectonic_bpp,
        opts.plains_bias,
        latent_batch,
        decoder_batch,
        cache_mb,
        cache_max_mb,
    )?;

    let bpp_val = tectonic_bpp.unwrap_or(opts.bpp);
    let vmpb_val = opts.vmpb;
    let has_rivers = opts.rivers;
    let fixed_seed = opts.cache_dir.is_some();

    let mut tile_cache = if let Some(cache_root) = &opts.cache_dir {
        let recipe_hash = weights_recipe(decoder_path, coarse_path, base_path)?;
        let planner_fingerprint = format!("{:x}", Sha256::digest(PLANNER_FINGERPRINT_TAG));
        let mut tc = TileCache::new(CacheSpec {
            edm_kernels,
            root: cache_root.clone(),
            seed: opts.seed,
            model: "standalone".to_owned(),
            scale: 1,
            bpp_str: bpp_val.to_string(),
            vmpb_str: vmpb_val.to_string(),
            device: device_str.to_owned(),
            dtype: dtype_str.to_owned(),
            noise: noise_str.to_owned(),
            plains_bias: opts.plains_bias,
            recipe_hash,
            planner_fingerprint,
            settings: collect_env_settings(),
        });
        if has_rivers {
            tc.ensure_manifest(false)?;
        }
        world.set_window_disk_dir(tc.windows_dir());
        if let Some(name) = tc.dir().file_name().and_then(|s| s.to_str()) {
            eprintln!("Terrain cache recipe: {name} ({})", tc.dir().display());
        }
        has_rivers.then_some(tc)
    } else {
        None
    };

    let plan_dir = tile_cache.as_ref().map(|c| c.plan_dir().to_path_buf());
    let overview_dir = tile_cache.as_ref().map(|c| c.overview_dir());
    let ws_settings = WatershedSettings::from_env(bpp_val, vmpb_val);
    let density = ws_settings.source_density;
    let rivers = has_rivers.then(|| WatershedEngine::new(ws_settings, plan_dir.clone()));

    let snapshot = MapSnapshot::new(
        opts.seed,
        has_rivers,
        noise_str.to_owned(),
        opts.plains_bias,
        bpp_val,
        vmpb_val,
        density,
        plan_dir,
        overview_dir,
    );
    let mut handler = NativeServer {
        world,
        seed: opts.seed,
        fixed_seed,
        overviews: OverviewCache::new(),
        rivers,
        tile_cache: None,
    };

    if opts.warmup {
        let size = if is_cuda { 256 } else { 32 };
        eprintln!("worldgen: {device_str} warm-up: {size}x{size}");
        let warm_q = TerrainQuery {
            i1: 0,
            j1: 0,
            i2: size,
            j2: size,
            scale: 1,
            seed: None,
            pregen: false,
            warmup: true,
        };
        let warm_bytes = handler.encode_plain_terrain(&warm_q)?;
        let warm_px = (size as usize) * (size as usize);
        ensure!(
            valid_tile_size(warm_bytes.len(), warm_px, false, false),
            "{device_str} warm-up returned an unexpected terrain tile size ({} bytes)",
            warm_bytes.len()
        );
    }

    if let Some(cache) = tile_cache.take() {
        handler.tile_cache = Some(cache);
    }

    let server =
        Server::http((opts.host.as_str(), opts.port)).map_err(|e| anyhow::anyhow!("{e}"))?;
    eprintln!(
        "listening on {} (Rust/Burn 30m: Coarse + Base + Decoder, noise={}, rivers={}, seed={})",
        server.server_addr(),
        noise_str,
        if has_rivers { "continental-v2" } else { "off" },
        opts.seed,
    );
    run_concurrent_http_loop(handler, snapshot, server)
}

fn env_usize(key: &str, default: usize, lo: usize, hi: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map_or(default, |v| v.clamp(lo, hi))
}

#[allow(clippy::too_many_arguments)]
pub fn managed(
    opts: ManagedOptions,
    decoder: Decoder,
    coarse: Coarse,
    base: BaseModel,
    decoder_path: &Path,
    coarse_path: &Path,
    base_path: &Path,
    backend: Backend,
    edm_kernels: oxi_runner::EdmKernels,
) -> Result<()> {
    let is_cuda = !matches!(backend, Backend::Cpu);
    let device_str = if is_cuda { "cuda" } else { "cpu" };
    let dtype_str = if is_cuda { "fp16" } else { "fp32" };
    let has_rivers = opts.rivers;

    let noise = std::env::var("VS_TERRAIN_DIFFUSION_NOISE").unwrap_or_else(|_| "tectonic".into());
    let bpp_env = opts
        .bpp
        .clone()
        .or_else(|| std::env::var("VS_TERRAIN_DIFFUSION_TECTONICS_BPP").ok());
    let tectonic_bpp = match noise.as_str() {
        "perlin" => None,
        "tectonic" => {
            let raw = bpp_env
                .as_deref()
                .context("VS_TERRAIN_DIFFUSION_TECTONICS_BPP or --bpp required for tectonic noise")?;
            let val: f64 = raw.parse().context("invalid tectonic scale")?;
            ensure!(val.is_finite() && val > 0.0, "invalid tectonic scale");
            Some(val)
        }
        other => bail!("unknown terrain noise {other:?}"),
    };
    let plains_bias: u8 = std::env::var("VS_TERRAIN_DIFFUSION_PLAINS_BIAS")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(0);
    let default_floor = if is_cuda { 512 } else { 256 };
    let explicit_cache = std::env::var("VS_TERRAIN_DIFFUSION_CACHE_SIZE")
        .ok()
        .map(|s| s.trim().trim_end_matches('M').parse::<usize>())
        .transpose()?;
    let (cache_mb, cache_max_mb) = match explicit_cache {
        Some(v) => (v.clamp(64, 32768), None),
        None => (default_floor, Some(AUTO_CACHE_MAX_MB)),
    };
    let latent_batch = opts.latent_batch.unwrap_or_else(|| {
        env_usize(
            "VS_TERRAIN_DIFFUSION_LATENT_BS",
            if is_cuda { 16 } else { 4 },
            1,
            32,
        )
    });
    let decoder_batch = opts.decoder_batch.unwrap_or_else(|| {
        env_usize(
            "VS_TERRAIN_DIFFUSION_DECODER_BS",
            if is_cuda { 2 } else { 1 },
            1,
            6,
        )
    });

    eprintln!(
        "worldgen: loading {} on {device_str}, seed={}, rivers={}",
        opts.model,
        opts.seed,
        if has_rivers { "continental-v2" } else { "off" },
    );

    let world = build_world(
        decoder,
        coarse,
        base,
        backend,
        opts.seed,
        tectonic_bpp,
        plains_bias,
        latent_batch,
        decoder_batch,
        cache_mb,
        cache_max_mb,
    )?;

    // Initialize disk tile cache when rivers + pregen cache root are configured.
    let bpp_str = bpp_env.unwrap_or_else(|| (30.0 / 11.0).to_string());
    let vmpb_str = opts.vmpb.clone().unwrap_or_else(|| "5.5".to_owned());
    let bpp_val: f64 = bpp_str.parse().context("invalid --bpp")?;
    let vmpb_val: f64 = vmpb_str.parse().context("invalid --vmpb")?;
    ensure!(
        bpp_val.is_finite() && bpp_val > 0.0 && vmpb_val.is_finite() && vmpb_val > 0.0,
        "invalid river scale"
    );

    let mut tile_cache = if has_rivers
        && let Some(cache_root) =
            std::env::var_os("VS_TERRAIN_DIFFUSION_PREGEN_CACHE").filter(|v| !v.is_empty())
    {
        let recipe_hash = weights_recipe(decoder_path, coarse_path, base_path)?;
        let planner_fingerprint = format!("{:x}", Sha256::digest(PLANNER_FINGERPRINT_TAG));
        Some(TileCache::new(CacheSpec {
            edm_kernels,
            root: PathBuf::from(cache_root),
            seed: opts.seed,
            model: opts.model.clone(),
            scale: opts.warmup_scale,
            bpp_str,
            vmpb_str,
            device: device_str.to_owned(),
            dtype: dtype_str.to_owned(),
            noise: noise.clone(),
            plains_bias,
            recipe_hash,
            planner_fingerprint,
            settings: collect_env_settings(),
        }))
    } else {
        None
    };

    let plan_dir = tile_cache.as_ref().map(|c| c.plan_dir().to_path_buf());
    let overview_dir = tile_cache.as_ref().map(|c| c.overview_dir());
    let ws_settings = WatershedSettings::from_env(bpp_val, vmpb_val);
    let density = ws_settings.source_density;
    let rivers = if has_rivers {
        Some(WatershedEngine::new(ws_settings, plan_dir.clone()))
    } else {
        None
    };

    let snapshot = MapSnapshot::new(
        opts.seed,
        has_rivers,
        noise.clone(),
        plains_bias,
        bpp_val,
        vmpb_val,
        density,
        plan_dir,
        overview_dir,
    );

    let mut handler = NativeServer {
        world,
        seed: opts.seed,
        fixed_seed: true,
        overviews: OverviewCache::new(),
        rivers,
        tile_cache: None,
    };

    // Warm up the neural pipeline directly in Rust before publishing the port.
    let size = if is_cuda {
        opts.warmup_extent
    } else {
        opts.warmup_extent.min(32)
    };
    eprintln!(
        "worldgen: {device_str} warm-up: {size}x{size} at ({}, {}), rivers=False",
        opts.warmup_i, opts.warmup_j
    );
    let warm_q = TerrainQuery {
        i1: opts.warmup_i,
        j1: opts.warmup_j,
        i2: opts.warmup_i + size,
        j2: opts.warmup_j + size,
        scale: opts.warmup_scale.max(1),
        seed: None,
        pregen: false,
        warmup: true,
    };
    let warm_bytes = handler.encode_plain_terrain(&warm_q)?;
    let warm_px = (size as usize) * (size as usize);
    ensure!(
        valid_tile_size(warm_bytes.len(), warm_px, false, false),
        "{device_str} warm-up returned an unexpected terrain tile size ({} bytes)",
        warm_bytes.len()
    );

    if let Some(cache) = &mut tile_cache {
        cache.ensure_manifest(false)?;
        handler.world.set_window_disk_dir(cache.windows_dir());
        if let Some(name) = cache.dir().file_name().and_then(|s| s.to_str()) {
            eprintln!(
                "Terrain tile cache recipe: {name} ({})",
                cache.dir().display()
            );
        }
    }
    handler.tile_cache = tile_cache;

    let server = Server::http(("127.0.0.1", 0)).map_err(|e| anyhow::anyhow!("{e}"))?;
    let port = server
        .server_addr()
        .to_ip()
        .context("missing bound TCP port")?
        .port();
    println!("{port}");
    std::io::stdout().flush()?;
    run_concurrent_http_loop(handler, snapshot, server)
}

#[cfg(test)]
include!("http_test.rs");
