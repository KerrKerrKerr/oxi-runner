//! Pinned 30 m world. All coordinates are absolute and all fields are planar.
//! Only the Base U-Net's forward pass crosses the Python boundary.
mod conditioning;
mod plates;
mod reconstruct;
mod windows;

use crate::{Stage, coarse::Coarse, decoder::Decoder};
use anyhow::{Result, ensure};
use conditioning::{Conditioning, gaussian};
use rayon::prelude::*;
use std::{collections::BTreeSet, path::Path};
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

pub struct Settings {
    pub seed: u64,
    pub tectonic_bpp: Option<f64>,
    pub plains_bias: u8,
    pub latent_batch: usize,
    pub decoder_batch: usize,
    pub cache_mb: usize,
}

pub struct World<B> {
    coarse: Coarse,
    decoder: Decoder,
    pub base: B,
    conditioning: Conditioning,
    config: Settings,
    cache: Cache,
    pub counts: [u64; 3],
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
                && (64..=4096).contains(&config.cache_mb)
                && config.plains_bias <= 100,
            "invalid runner settings"
        );
        let conditioning = Conditioning::load(stats, config.tectonic_bpp)?;
        let cache = Cache::new(config.cache_mb << 20);
        Ok(Self {
            coarse,
            decoder,
            base,
            conditioning,
            config,
            cache,
            counts: [0; 3],
        })
    }

    pub fn change_seed(&mut self, seed: u64) {
        if self.config.seed != seed {
            self.config.seed = seed;
            self.cache = Cache::new(self.config.cache_mb << 20);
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
            if let Some(window) = self.cache.get(layer, key) {
                pinned.insert(key, window);
            } else {
                missing.push(key);
            }
        }
        // Pin only the current read, not whole upstream levels. In particular
        // eviction by a recursive latent lookup cannot invalidate a decoder hit.
        for group in missing.chunks(64) {
            let fields = match layer {
                Layer::Coarse => group
                    .iter()
                    .map(|&key| self.coarse_window(key))
                    .collect::<Result<_>>()?,
                Layer::Init | Layer::Latent => {
                    self.latent_windows(group, layer == Layer::Latent)?
                }
                Layer::Residual => self.decoder_windows(group)?,
            };
            ensure!(fields.len() == group.len(), "incomplete window batch");
            for (&key, field) in group.iter().zip(fields) {
                ensure!(
                    field.len() == layer.len() && field.iter().all(|v| v.is_finite()),
                    "invalid {layer:?} field at {key:?}"
                );
                pinned.insert(key, self.cache.put(layer, key, field));
            }
        }
        Ok(pinned)
    }

    fn coarse_window(&mut self, (i, j): Key) -> Result<Vec<f32>> {
        let (noise, condition, labels) = self.conditioning.inputs(self.config.seed, i * 48, j * 48);
        let inputs = self.coarse.upload(noise, condition, labels)?;
        let mut output = self.coarse.forward(inputs)?.try_into_vec_as::<f32>()?;
        // Pinned WorldPipeline config, including the depth -> fifth percentile transform.
        for (c, plane) in output.as_chunks_mut::<4096>().0.iter_mut().enumerate() {
            for v in plane {
                *v = *v * conditioning::STDS[c] + conditioning::MEANS[c];
            }
        }
        for p in 0..4096 {
            output[4096 + p] = output[p] - output[4096 + p];
        }
        self.counts[0] += 1;
        Ok(output)
    }

    fn coarse_fields(&mut self, rects: &[Rect]) -> Result<Vec<Grid>> {
        let bias = self.config.plains_bias;
        let needed: Vec<_> = rects
            .iter()
            .map(|&r| if bias == 0 { r } else { r.padded() })
            .collect();
        let windows = self.windows(Layer::Coarse, &needed)?;
        Ok(rects
            .iter()
            .zip(needed)
            .map(|(&r, padded)| {
                let raw = windows.stitch(padded);
                if bias == 0 {
                    raw
                } else {
                    r.grid(conditioning::plains(
                        self.config.seed,
                        bias,
                        r.i,
                        r.j,
                        r.h,
                        r.w,
                        &raw.data,
                    ))
                }
            })
            .collect())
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
            let mut labels = Vec::with_capacity(58 * batch.len());
            for grid in &conds[result.len()..result.len() + batch.len()] {
                labels.extend(latent_condition(&grid.data));
            }
            let mut x = vec![0.; batch.len() * LATENT_LEN];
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
            let pred = self.base.predict(&x, angle, &labels)?;
            ensure!(pred.len() == x.len(), "bad Base output size");
            // Both the input and result are divided by sigma_data. The original
            // pipeline negates the network output before subtracting it.
            for (v, y) in x.iter_mut().zip(pred) {
                *v = cos * *v + sin * y;
            }
            result.extend(x.as_chunks::<LATENT_LEN>().0.iter().map(|a| a.to_vec()));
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
            noise
                .par_chunks_mut(512 * 512)
                .zip(batch)
                .for_each(|(dst, r)| {
                    conditioning::gaussian_into(seed, r.i * 8, r.j * 8, 512, dst);
                });
            noise.reserve((n - batch.len()) * 512 * 512);
            for &r in batch {
                z.extend_from_slice(&latents.stitch(r).data[..4 * 4096]);
            }
            // Preserve a fixed convolution shape even for partial batches.
            for _ in batch.len()..n {
                z.extend_from_within(..4 * 4096);
                noise.extend_from_within(..512 * 512);
            }
            let y = Decoder::read(self.decoder.forward(self.decoder.upload(z, noise)?)?)?;
            result.extend(
                y.as_chunks::<{ 512 * 512 }>()
                    .0
                    .iter()
                    .take(batch.len())
                    .map(|window| window.to_vec()),
            );
            self.counts[2] += batch.len() as u64;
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
        let mut grid = self.windows(Layer::Latent, &[rect])?.stitch(rect);
        grid.data.drain(..4 * rect.h * rect.w);
        for v in &mut grid.data {
            *v = *v * 38.6 - 31.4;
        }
        Ok(grid)
    }

    pub fn elevation(&mut self, rect: Rect) -> Result<Grid> {
        let (hr, lr) = reconstruct::elev_bounds(rect);
        let residual = self.windows(Layer::Residual, &[hr])?.stitch(hr);
        let latents = self.windows(Layer::Latent, &[lr])?.stitch(lr);
        Ok(reconstruct::elevation(rect, &residual, &latents))
    }

    pub fn climate(&mut self, rect: Rect, elev: &Grid) -> Result<Grid> {
        let coarse = self.coarse_field(reconstruct::climate_bounds(rect))?;
        Ok(reconstruct::climate(elev, &coarse))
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
            Ok((
                reconstruct::resample(rect, scale, &elev),
                reconstruct::resample(rect, scale, &climate),
            ))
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
