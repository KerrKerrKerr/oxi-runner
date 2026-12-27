//! Pinned 30 m world. All coordinates are absolute and all fields are planar.
//! Coarse, Base, and Decoder all execute natively inside Burn.
mod conditioning;
mod plates;
mod reconstruct;
pub(crate) mod spill;
mod windows;

use crate::{Stage, coarse::Coarse, decoder::Decoder};
use anyhow::{Result, ensure};
use conditioning::{Conditioning, gaussian};
use rayon::prelude::*;
use spill::TileLru;
use std::{
    collections::{BTreeSet, HashMap},
    path::Path,
    sync::Arc,
    time::{Duration, Instant},
};
pub use windows::{CacheStats, LayerCacheStats};
use windows::{Cache, Key, Layer, Windows};

#[derive(Debug, Clone, Copy)]
pub struct Rect {
    pub i: i32,
    pub j: i32,
    pub h: usize,
    pub w: usize,
}

impl Rect {
    pub fn checked(i: i32, j: i32, end_i: i32, end_j: i32) -> Result<Self> {
        let h = end_i.abs_diff(i) as usize;
        let w = end_j.abs_diff(j) as usize;
        ensure!(
            end_i > i && end_j > j && h <= 4096 && w <= 4096 && h * w <= 4_194_304,
            "invalid field size"
        );
        // Keep room for the reconstruction apron and complete overlapping windows.
        ensure!(
            i > i32::MIN + 8192
                && j > i32::MIN + 8192
                && end_i < i32::MAX - 8192
                && end_j < i32::MAX - 8192,
            "field outside model coordinate range"
        );
        Ok(Self { i, j, h, w })
    }

    fn padded(self) -> Self {
        Self {
            i: self.i - 1,
            j: self.j - 1,
            h: self.h + 2,
            w: self.w + 2,
        }
    }

    fn grid(self, data: Vec<f32>) -> Grid {
        Grid {
            i: self.i,
            j: self.j,
            h: self.h,
            w: self.w,
            data,
        }
    }
}

pub struct Grid {
    pub i: i32,
    pub j: i32,
    pub h: usize,
    pub w: usize,
    pub data: Vec<f32>,
}

pub trait Base {
    /// x[B,5,64,64], noise angle in radians, condition[B,58] -> raw prediction.
    fn predict(&mut self, x: &[f32], angle: f32, condition: &[f32]) -> Result<Vec<f32>>;
}

/// Cumulative wall time in exclusive pipeline segments. Nested upstream
/// generation records its own leaf segments, so the fields do not double
/// count each other; cache lookup, IPC reply encoding and HTTP serialization
/// are outside the measured total.
#[derive(Debug, Default, Clone, Copy)]
pub struct Timings {
    pub coarse_conditioning: Duration,
    pub coarse_model: Duration,
    pub plains: Duration,
    pub latent_condition: Duration,
    pub latent_noise: Duration,
    pub latent_base: Duration,
    pub latent_math: Duration,
    pub decoder_noise: Duration,
    pub decoder_z: Duration,
    pub decoder_model: Duration,
    pub stitch: Duration,
    pub elevation: Duration,
    pub climate: Duration,
    pub resample: Duration,
}

impl Timings {
    pub fn since(&self, previous: &Self) -> Self {
        Self {
            coarse_conditioning: self.coarse_conditioning - previous.coarse_conditioning,
            coarse_model: self.coarse_model - previous.coarse_model,
            plains: self.plains - previous.plains,
            latent_condition: self.latent_condition - previous.latent_condition,
            latent_noise: self.latent_noise - previous.latent_noise,
            latent_base: self.latent_base - previous.latent_base,
            latent_math: self.latent_math - previous.latent_math,
            decoder_noise: self.decoder_noise - previous.decoder_noise,
            decoder_z: self.decoder_z - previous.decoder_z,
            decoder_model: self.decoder_model - previous.decoder_model,
            stitch: self.stitch - previous.stitch,
            elevation: self.elevation - previous.elevation,
            climate: self.climate - previous.climate,
            resample: self.resample - previous.resample,
        }
    }

    pub fn total(&self) -> Duration {
        self.coarse_conditioning
            + self.coarse_model
            + self.plains
            + self.latent_condition
            + self.latent_noise
            + self.latent_base
            + self.latent_math
            + self.decoder_noise
            + self.decoder_z
            + self.decoder_model
            + self.stitch
            + self.elevation
            + self.climate
            + self.resample
    }

    pub fn summary(&self, previous: &Self, counts: [u64; 3]) -> String {
        let d = self.since(previous);
        let ms = |v: Duration| v.as_secs_f64() * 1e3;
        format!(
            "coarse_cond={:.1}ms coarse={:.1}ms plains={:.1}ms latent_cond={:.1}ms \
             latent_noise={:.1}ms base={:.1}ms latent_math={:.1}ms decoder_noise={:.1}ms \
             decoder_z={:.1}ms decoder={:.1}ms stitch={:.1}ms elevation={:.1}ms \
             climate={:.1}ms resample={:.1}ms measured={:.1}ms \
             windows(coarse={},latent={},decoder={})",
            ms(d.coarse_conditioning),
            ms(d.coarse_model),
            ms(d.plains),
            ms(d.latent_condition),
            ms(d.latent_noise),
            ms(d.latent_base),
            ms(d.latent_math),
            ms(d.decoder_noise),
            ms(d.decoder_z),
            ms(d.decoder_model),
            ms(d.stitch),
            ms(d.elevation),
            ms(d.climate),
            ms(d.resample),
            ms(d.total()),
            counts[0],
            counts[1],
            counts[2],
        )
    }
}

pub struct Settings {
    pub seed: u64,
    pub tectonic_bpp: Option<f64>,
    pub plains_bias: u8,
    pub latent_batch: usize,
    pub decoder_batch: usize,
    pub cache_mb: usize,
    /// When `Some(max_mb)`, cache expands on demand up to `max_mb` based on host `MemAvailable`.
    pub cache_max_mb: Option<usize>,
}

pub struct World<B> {
    coarse: Coarse,
    decoder: Decoder,
    pub base: B,
    conditioning: Conditioning,
    config: Settings,
    cache: Cache,
    decoder_noise_tiles: TileLru,
    pub counts: [u64; 3],
    decoder_padding: u64,
    timings: Timings,
}

const LATENT_LEN: usize = 5 * 64 * 64;

impl<B: Base> World<B> {
    pub fn new(
        coarse: Coarse,
        decoder: Decoder,
        base: B,
        stats: &Path,
        config: Settings,
    ) -> Result<Self> {
        ensure!(
            (1..=32).contains(&config.latent_batch)
                && (1..=6).contains(&config.decoder_batch)
                && (64..=32768).contains(&config.cache_mb)
                && config
                    .cache_max_mb
                    .is_none_or(|m| m >= config.cache_mb && m <= 32768)
                && config.plains_bias <= 100,
            "invalid runner settings"
        );
        let conditioning = Conditioning::load(stats, config.tectonic_bpp)?;
        let cache = match config.cache_max_mb {
            Some(max_mb) => Cache::new_expandable(config.cache_mb << 20, max_mb << 20),
            None => Cache::new(config.cache_mb << 20),
        };
        Ok(Self {
            coarse,
            decoder,
            base,
            conditioning,
            config,
            cache,
            decoder_noise_tiles: TileLru::new(128, 512),
            counts: [0; 3],
            decoder_padding: 0,
            timings: Timings::default(),
        })
    }

    pub fn timings(&self) -> Timings {
        self.timings
    }

    pub fn cache_stats(&self) -> CacheStats {
        let (noise, noise_spill_bytes) = self.decoder_noise_tiles.stats();
        CacheStats {
            noise,
            noise_spill_bytes,
            decoder_padding: self.decoder_padding,
            ..self.cache.stats()
        }
    }

    pub(crate) fn spill_dir(&self) -> Option<&Path> {
        self.cache.disk_dir()
    }

    pub fn set_window_disk_dir(&mut self, dir: std::path::PathBuf) {
        self.cache.set_disk_dir(dir);
    }

    fn stitch(&mut self, windows: &Windows, rect: Rect) -> Grid {
        let started = Instant::now();
        let grid = windows.stitch(rect);
        self.timings.stitch += started.elapsed();
        grid
    }

    pub fn change_seed(&mut self, seed: u64) {
        if self.config.seed != seed {
            self.config.seed = seed;
            self.cache = match self.config.cache_max_mb {
                Some(max_mb) => Cache::new_expandable(self.config.cache_mb << 20, max_mb << 20),
                None => Cache::new(self.config.cache_mb << 20),
            };
            self.decoder_noise_tiles = TileLru::new(128, 512);
            self.decoder_padding = 0;
        }
    }

    fn windows(&mut self, layer: Layer, rects: &[Rect]) -> Result<Windows> {
        let keys = rects
            .iter()
            .flat_map(|&r| layer.keys(r))
            .collect::<BTreeSet<_>>();
        let mut pinned = Windows::new(layer);
        let mut missing = Vec::new();
        for key in keys {
            if let Some(window) = self.cache.get(layer, key)? {
                pinned.insert(key, window);
            } else {
                missing.push(key);
            }
        }
        // Pin only the current read, not whole upstream levels. In particular
        // eviction by a recursive latent lookup cannot invalidate a decoder hit.
        for group in missing.chunks(64) {
            let fields = match layer {
                Layer::Coarse => self.coarse_windows(group)?,
                Layer::Init | Layer::Latent => {
                    self.latent_windows(group, layer == Layer::Latent)?
                }
                Layer::Residual => self
                    .decoder_windows(group)
                    .inspect_err(|e| self.cache.fail_batch(e))?,
            };
            ensure!(fields.len() == group.len(), "incomplete window batch");
            for (&key, field) in group.iter().zip(fields) {
                ensure!(
                    field.len() == layer.len() && field.iter().all(|v| v.is_finite()),
                    "invalid {layer:?} field at {key:?}"
                );
                pinned.insert(key, self.cache.put(layer, key, field)?);
            }
        }
        Ok(pinned)
    }

    fn coarse_windows(&mut self, keys: &[Key]) -> Result<Vec<Vec<f32>>> {
        let mut result = Vec::with_capacity(keys.len());
        let batch_cap = if *self.coarse.device() == burn::tensor::Device::flex() {
            1
        } else {
            4
        };
        for batch in keys.chunks(batch_cap) {
            let started = Instant::now();
            let mut noise = Vec::with_capacity(batch.len() * crate::coarse::NOISE_LEN);
            let mut condition = Vec::with_capacity(batch.len() * crate::coarse::CONDITION_LEN);
            let mut labels = Vec::with_capacity(batch.len());
            for &(i, j) in batch {
                let (n, c, l) = self.conditioning.inputs(self.config.seed, i * 48, j * 48);
                noise.extend(n);
                condition.extend(c);
                labels.push(l);
            }
            self.timings.coarse_conditioning += started.elapsed();

            let started = Instant::now();
            let inputs = self.coarse.upload_batch(noise, condition, &labels)?;
            let mut output = self.coarse.forward(inputs)?.try_into_vec_as::<f32>()?;
            // Pinned WorldPipeline config, including the depth -> fifth percentile transform.
            for win in output.chunks_exact_mut(crate::coarse::NOISE_LEN) {
                for (c, plane) in win.as_chunks_mut::<4096>().0.iter_mut().enumerate() {
                    for v in plane {
                        *v = *v * conditioning::STDS[c] + conditioning::MEANS[c];
                    }
                }
                for p in 0..4096 {
                    win[4096 + p] = win[p] - win[4096 + p];
                }
                result.push(win.to_vec());
            }
            self.timings.coarse_model += started.elapsed();
            self.counts[0] += batch.len() as u64;
        }
        Ok(result)
    }

    fn coarse_fields(&mut self, rects: &[Rect]) -> Result<Vec<Grid>> {
        let bias = self.config.plains_bias;
        let needed: Vec<_> = rects
            .iter()
            .map(|&r| if bias == 0 { r } else { r.padded() })
            .collect();
        let windows = self.windows(Layer::Coarse, &needed)?;
        let mut out = Vec::with_capacity(rects.len());
        for (&r, padded) in rects.iter().zip(&needed) {
            let raw = self.stitch(&windows, *padded);
            if bias == 0 {
                out.push(raw);
            } else {
                let started = Instant::now();
                let data =
                    conditioning::plains(self.config.seed, bias, r.i, r.j, r.h, r.w, &raw.data);
                self.timings.plains += started.elapsed();
                out.push(r.grid(data));
            }
        }
        Ok(out)
    }

    pub fn coarse_field(&mut self, rect: Rect) -> Result<Grid> {
        Ok(self.coarse_fields(&[rect])?.remove(0))
    }

    fn latent_windows(&mut self, keys: &[Key], second: bool) -> Result<Vec<Vec<f32>>> {
        let rects: Vec<_> = keys
            .iter()
            .map(|&(i, j)| Rect {
                i: i * 32,
                j: j * 32,
                h: 64,
                w: 64,
            })
            .collect();
        let cond_rects: Vec<_> = keys
            .iter()
            .map(|&(i, j)| Rect {
                i: i - 1,
                j: j - 1,
                h: 4,
                w: 4,
            })
            .collect();
        let conds = self.coarse_fields(&cond_rects)?;
        let init = if second {
            Some(self.windows(Layer::Init, &rects)?)
        } else {
            None
        };
        let angle = if second {
            0.7_f32.atan()
        } else {
            160_f32.atan()
        };
        let (sin, cos) = angle.sin_cos();
        let seed = self
            .config
            .seed
            .wrapping_add(if second { 5820 } else { 5819 });
        let mut result = Vec::with_capacity(keys.len());
        for batch in rects.chunks(self.config.latent_batch) {
            let started = Instant::now();
            let mut labels = Vec::with_capacity(58 * batch.len());
            for grid in &conds[result.len()..result.len() + batch.len()] {
                labels.extend(latent_condition(&grid.data));
            }
            self.timings.latent_condition += started.elapsed();
            let mut x = vec![0.; batch.len() * LATENT_LEN];
            let started = Instant::now();
            x.par_chunks_mut(LATENT_LEN)
                .zip(batch)
                .for_each(|(dst, &r)| {
                    let noise = gaussian(seed, r.i, r.j, 64, 5);
                    let sample = init.as_ref().map(|w| w.stitch(r));
                    for (p, value) in dst.iter_mut().enumerate() {
                        *value =
                            cos * sample.as_ref().map_or(0., |grid| grid.data[p]) + sin * noise[p];
                    }
                });
            self.timings.latent_noise += started.elapsed();
            let started = Instant::now();
            let pred = self.base.predict(&x, angle, &labels)?;
            self.timings.latent_base += started.elapsed();
            ensure!(pred.len() == x.len(), "bad Base output size");
            let started = Instant::now();
            // Both the input and result are divided by sigma_data. The original
            // pipeline negates the network output before subtracting it.
            for (v, y) in x.iter_mut().zip(pred) {
                *v = cos * *v + sin * y;
            }
            result.extend(x.as_chunks::<LATENT_LEN>().0.iter().map(|a| a.to_vec()));
            self.timings.latent_math += started.elapsed();
            self.counts[1] += batch.len() as u64;
        }
        Ok(result)
    }

    fn decoder_windows(&mut self, keys: &[Key]) -> Result<Vec<Vec<f32>>> {
        let rects: Vec<_> = keys
            .iter()
            .map(|&(i, j)| Rect {
                i: i * 48,
                j: j * 48,
                h: 64,
                w: 64,
            })
            .collect();
        let latents = self.windows(Layer::Latent, &rects)?;
        let seed = self.config.seed.wrapping_add(5819);
        let mut result = Vec::with_capacity(keys.len());
        let n = self.config.decoder_batch;
        for batch in rects.chunks(n) {
            let mut z = Vec::with_capacity(n * 4 * 4096);
            let mut noise = vec![0.; batch.len() * 512 * 512];
            let started = Instant::now();
            // 384-stride decoder windows overlap up to four 512x512 Gaussian tiles;
            // pin hits for this batch in a local map before inserting misses so LRU
            // eviction during `put` can never evict a tile needed by an earlier window
            // in the same batch (which previously panicked on `get().unwrap()`).
            let mut batch_tiles: HashMap<(i64, i64), Arc<Vec<f32>>> = HashMap::new();
            let mut missing_tiles: BTreeSet<(i64, i64)> = BTreeSet::new();
            for r in batch {
                let (i, j) = (i64::from(r.i * 8), i64::from(r.j * 8));
                for y in i.div_euclid(512)..=(i + 511).div_euclid(512) {
                    for x in j.div_euclid(512)..=(j + 511).div_euclid(512) {
                        if batch_tiles.contains_key(&(y, x)) {
                            continue;
                        }
                        // Absolute native coordinates are i32; 512-pixel tile
                        // indices fit i32 even where the apron crosses zero.
                        if let Some(tile) = self
                            .decoder_noise_tiles
                            .lookup((y as i32, x as i32), self.cache.disk_dir())?
                        {
                            batch_tiles.insert((y, x), Arc::clone(tile));
                        } else {
                            missing_tiles.insert((y, x));
                        }
                    }
                }
            }
            if !missing_tiles.is_empty() {
                let keys_vec: Vec<(i64, i64)> = missing_tiles.into_iter().collect();
                let built: Vec<((i64, i64), Arc<Vec<f32>>)> = keys_vec
                    .into_par_iter()
                    .map(|(y, x)| ((y, x), Arc::new(conditioning::gaussian_tile(seed, y, x, 512))))
                    .collect();
                for (k, tile) in built {
                    self.decoder_noise_tiles.insert(
                        (k.0 as i32, k.1 as i32),
                        Arc::clone(&tile),
                        self.cache.disk_dir(),
                    )?;
                    batch_tiles.insert(k, tile);
                }
            }
            for (dst, r) in noise.chunks_exact_mut(512 * 512).zip(batch) {
                let (i, j) = (i64::from(r.i * 8), i64::from(r.j * 8));
                for y in i.div_euclid(512)..=(i + 511).div_euclid(512) {
                    let top = i.max(y * 512);
                    let bottom = (i + 512).min((y + 1) * 512);
                    for x in j.div_euclid(512)..=(j + 511).div_euclid(512) {
                        let left = j.max(x * 512);
                        let right = (j + 512).min((x + 1) * 512);
                        let width = (right - left) as usize;
                        let tile = &batch_tiles[&(y, x)];
                        for row in top..bottom {
                            let src = (row - y * 512) as usize * 512 + (left - x * 512) as usize;
                            let d = (row - i) as usize * 512 + (left - j) as usize;
                            dst[d..d + width].copy_from_slice(&tile[src..src + width]);
                        }
                    }
                }
            }
            self.timings.decoder_noise += started.elapsed();
            noise.reserve((n - batch.len()) * 512 * 512);
            let started = Instant::now();
            for &r in batch {
                z.extend_from_slice(&latents.stitch(r).data[..4 * 4096]);
            }
            // Preserve the convolution shape without copying a real window
            // into unused lanes. Decoder convolutions never mix batch items.
            z.resize(n * 4 * 4096, 0.0);
            noise.resize(n * 512 * 512, 0.0);
            self.timings.decoder_z += started.elapsed();
            let started = Instant::now();
            let y = Decoder::read(self.decoder.forward(self.decoder.upload(z, noise)?)?)?;
            result.extend(
                y.as_chunks::<{ 512 * 512 }>()
                    .0
                    .iter()
                    .take(batch.len())
                    .map(|window| window.to_vec()),
            );
            self.timings.decoder_model += started.elapsed();
            self.counts[2] += batch.len() as u64;
            self.decoder_padding += (n - batch.len()) as u64;
        }
        Ok(result)
    }

    pub fn prefetch(&mut self, decoded: bool, rects: &[Rect]) -> Result<()> {
        let (layer, rects) = if decoded {
            (
                Layer::Residual,
                rects
                    .iter()
                    .map(|&r| reconstruct::elev_bounds(r).0)
                    .collect::<Vec<_>>(),
            )
        } else {
            (Layer::Latent, rects.to_vec())
        };
        // The watershed survey can give us a sparse set of disconnected windows.
        for group in rects.chunks(8) {
            self.windows(layer, group)?;
        }
        Ok(())
    }

    pub fn latent_elevation(&mut self, rect: Rect) -> Result<Grid> {
        let windows = self.windows(Layer::Latent, &[rect])?;
        let mut grid = self.stitch(&windows, rect);
        grid.data.drain(..4 * rect.h * rect.w);
        for v in &mut grid.data {
            *v = *v * 38.6 - 31.4;
        }
        Ok(grid)
    }

    pub fn elevation(&mut self, rect: Rect) -> Result<Grid> {
        let (hr, lr) = reconstruct::elev_bounds(rect);
        let residual_windows = self.windows(Layer::Residual, &[hr])?;
        let residual = self.stitch(&residual_windows, hr);
        let latent_windows = self.windows(Layer::Latent, &[lr])?;
        let latents = self.stitch(&latent_windows, lr);
        let started = Instant::now();
        let grid = reconstruct::elevation(rect, &residual, &latents);
        self.timings.elevation += started.elapsed();
        Ok(grid)
    }

    pub fn climate(&mut self, rect: Rect, elev: &Grid) -> Result<Grid> {
        let coarse = self.coarse_field(reconstruct::climate_bounds(rect))?;
        let started = Instant::now();
        let grid = reconstruct::climate(elev, &coarse);
        self.timings.climate += started.elapsed();
        Ok(grid)
    }

    pub fn terrain(&mut self, rect: Rect, scale: u32) -> Result<(Grid, Grid)> {
        ensure!((1..=64).contains(&scale), "invalid scale");
        let native = if scale == 1 {
            rect
        } else {
            reconstruct::scale_bounds(rect, scale)
        };
        let elev = self.elevation(native)?;
        let climate = self.climate(native, &elev)?;
        if scale == 1 {
            Ok((elev, climate))
        } else {
            let started = Instant::now();
            let out = (
                reconstruct::resample(rect, scale, &elev),
                reconstruct::resample(rect, scale, &climate),
            );
            self.timings.resample += started.elapsed();
            Ok(out)
        }
    }
}

/// 16 means, 16 fifth percentiles, 4 climate averages, mask, zero histogram
/// and normalized noise level. Equal MP-concat weights per group.
fn latent_condition(field: &[f32]) -> [f32; 58] {
    let mean = [14.99, 11.65, 15.87, 619.26, 833.12, 69.40, 0.66];
    let std = [21.72, 21.78, 10.40, 452.29, 738.09, 34.59, 0.47];
    let scale = |len: f32| (58. / (6. * len)).sqrt();
    let norm = |c: usize, k: usize| (field[c * 16 + k] - mean[c]) / std[c];
    let mut out = [0.; 58];
    for (p, v) in out[..32].iter_mut().enumerate() {
        *v = norm(p / 16, p % 16) * scale(16.);
    }
    for c in 2..6 {
        out[30 + c] = [5, 6, 9, 10].map(|p| norm(c, p)).iter().sum::<f32>() * 0.25 * scale(4.);
    }
    out[36..52].fill((1. - mean[6]) / std[6] * scale(16.));
    out[57] = -3_f32.sqrt() * scale(1.);
    out
}

#[cfg(test)]
include!("mod_test.rs");
