//! Host-side inputs for the pinned 30 m WorldPipeline. Arrays are planar CHW.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use fastnoise_lite::{FastNoiseLite, NoiseType};

// model-30m/config.json, rounded to the checkpoint's FP32 tensors.
pub(super) const MEANS: [f32; 6] = [
    -37.700_01,
    1.140_306_5,
    18.102_486,
    332.834_26,
    1_332.207_9,
    52.660_088,
];
pub(super) const STDS: [f32; 6] = [
    39.742,
    1.768_184_4,
    8.921_469,
    321.766_02,
    842.929_4,
    31.079_985,
];

fn tile_seed(seed: u64, row: i64, col: i64) -> u64 {
    const MIX: u64 = 0x9E37_79B9;
    seed.wrapping_mul(MIX)
        .wrapping_add(row as u32 as u64)
        .wrapping_mul(MIX)
        .wrapping_add(col as u32 as u64)
}

// portable_rng.py: PCG XSH-RR advances before emitting, then Marsaglia polar
// consumes pairs in f64. The stream spans channels, including odd plane sizes.
fn fill_gaussian(mut state: u64, out: &mut [f32]) {
    let mut draw = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = (((state >> 18) ^ state) >> 27) as u32;
        let value = bits.rotate_right((state >> 59) as u32);
        (f64::from(value) + 1.) / 2147483648. - 1.
    };
    for pair in out.chunks_mut(2) {
        loop {
            let x = draw();
            let y = draw();
            let r = x * x + y * y;
            if r > 0. && r < 1. {
                let scale = (-2. * r.ln() / r).sqrt();
                pair[0] = (x * scale) as f32;
                if pair.len() == 2 {
                    pair[1] = (y * scale) as f32;
                }
                break;
            }
        }
    }
}

/// Generate one full single-channel `side x side` Gaussian noise tile for caching.
pub(super) fn gaussian_tile(seed: u64, ty: i64, tx: i64, side: usize) -> Vec<f32> {
    let mut tile = vec![0.; side * side];
    fill_gaussian(tile_seed(seed, ty, tx), &mut tile);
    tile
}

/// Crop a square from the infinite field with `side`-pixel noise tiles.
pub fn gaussian(seed: u64, i: i32, j: i32, side: usize, channels: usize) -> Vec<f32> {
    let mut out = vec![0.; channels * side * side];
    gaussian_into(seed, i, j, side, &mut out);
    out
}

pub(super) fn gaussian_into(seed: u64, i: i32, j: i32, side: usize, out: &mut [f32]) {
    if out.is_empty() {
        return;
    }
    let channels = out.len() / (side * side);
    debug_assert_eq!(out.len(), channels * side * side);
    let edge = side as i64;
    let (i, j) = (i64::from(i), i64::from(j));
    let (ty, tx) = (i.div_euclid(edge), j.div_euclid(edge));
    if (i, j) == (ty * edge, tx * edge) {
        fill_gaussian(tile_seed(seed, ty, tx), out);
        return;
    }

    let mut tile = vec![0.; out.len()];
    for y in ty..=(i + edge - 1).div_euclid(edge) {
        let top = i.max(y * edge);
        let bottom = (i + edge).min((y + 1) * edge);
        for x in tx..=(j + edge - 1).div_euclid(edge) {
            let left = j.max(x * edge);
            let right = (j + edge).min((x + 1) * edge);
            let width = (right - left) as usize;
            // Stop the stream after the last requested row (large decoder tiles).
            let end = ((channels - 1) * side + (bottom - y * edge) as usize) * side;
            fill_gaussian(tile_seed(seed, y, x), &mut tile[..end]);
            for c in 0..channels {
                for row in top..bottom {
                    let src =
                        (c * side + (row - y * edge) as usize) * side + (left - x * edge) as usize;
                    let dst = (c * side + (row - i) as usize) * side + (left - j) as usize;
                    out[dst..dst + width].copy_from_slice(&tile[src..src + width]);
                }
            }
        }
    }
}

fn perlin(seed: i32, frequency: f32) -> FastNoiseLite {
    let mut noise = FastNoiseLite::with_seed(seed);
    noise.set_noise_type(Some(NoiseType::Perlin));
    noise.set_frequency(Some(frequency));
    noise
}

// FastNoiseLite's FBm increments an i32 seed without wrapping in debug builds.
// Construct individual octaves to support the entire 31-bit map seed range.
struct MapNoise {
    octaves: [FastNoiseLite; 4],
    count: usize,
}

impl MapNoise {
    fn new(seed: u64, channel: usize) -> Self {
        // Keep explicit seed 0 deterministic, too.
        let first = seed.wrapping_add(channel as u64 + 1) as i32 & i32::MAX;
        Self {
            octaves: std::array::from_fn(|k| {
                perlin(first.wrapping_add(k as i32), 0.05 * (1 << k) as f32)
            }),
            count: if channel == 1 { 2 } else { 4 },
        }
    }

    fn sample(&self, x: f32, z: f32) -> f32 {
        let mut amplitude = if self.count == 2 {
            1. / 1.5
        } else {
            1. / 1.875
        };
        let mut sum = 0.;
        for octave in &self.octaves[..self.count] {
            sum += octave.get_noise_2d(x, z) * amplitude;
            amplitude *= 0.5;
        }
        sum
    }
}

#[derive(serde::Deserialize)]
struct Stats {
    noise_quantile_tables: [Vec<f64>; 5],
    data_quantile_tables: [Vec<f64>; 5],
    a_temp_std: f32,
    b_temp_std: f32,
    temp_std_p1: f32,
    temp_std_p99: f32,
}

impl Stats {
    fn parse(bytes: &[u8]) -> Result<Self> {
        let stats: Self = serde_json::from_slice(bytes)?;
        for (c, x) in stats.noise_quantile_tables.iter().enumerate() {
            let y = &stats.data_quantile_tables[c];
            ensure!(
                x.len() >= 2 && x.len() == y.len() && x.windows(2).all(|p| p[0] < p[1]),
                "invalid synthetic map quantile tables for channel {c}"
            );
        }
        ensure!(
            stats.temp_std_p99 > stats.temp_std_p1,
            "invalid temperature percentiles"
        );
        Ok(stats)
    }

    // np.interp clips both tails and uses double precision before finalize().
    fn transform(&self, c: usize, noise: f32) -> f32 {
        let x = &self.noise_quantile_tables[c];
        let y = &self.data_quantile_tables[c];
        let v = f64::from(noise);
        let hi = x.partition_point(|&a| a <= v);
        if hi == 0 {
            return y[0] as f32;
        }
        let lo = hi - 1;
        if hi == x.len() {
            return y[lo] as f32;
        }
        let slope = (y[hi] - y[lo]) / (x[hi] - x[lo]);
        (y[lo] + slope * (v - x[lo])) as f32
    }

    fn finalize(&self, [elev, temp, temp_std, rain, rain_std]: [f32; 5]) -> [f32; 5] {
        let lapse = (-6.5 + 0.0015 * rain).clamp(-9.8, -4.) / 1000.;
        let mut temp = (temp + lapse * elev.max(0.)).clamp(-10., 40.);
        if temp <= 20. {
            temp = (temp - 20.) * 1.25 + 20.;
        }
        let (p1, p99) = (self.temp_std_p1, self.temp_std_p99);
        let t = (temp_std - p1) / (p99 - p1);
        let trend = self.a_temp_std * temp + self.b_temp_std;
        let baseline = p1.max(-trend);
        let temp_std = (t * (p99 - baseline) + baseline + trend).max(20.);
        let rain_std = rain_std * ((185. - 0.04111 * rain) / 185.).max(0.);
        [
            elev.abs().sqrt().copysign(elev),
            temp,
            temp_std,
            rain,
            rain_std,
        ]
    }
}

pub struct Conditioning {
    stats: Stats,
    tectonic_bpp: Option<f64>,
}

impl Conditioning {
    /// An empty path selects the bundled `data/global/synthetic_map_stats.json`.
    pub fn load(stats: &Path, tectonic_bpp: Option<f64>) -> Result<Self> {
        let stats = if stats.as_os_str().is_empty() {
            Stats::parse(include_bytes!("synthetic_map_stats.json"))?
        } else {
            let bytes =
                std::fs::read(stats).with_context(|| format!("reading {}", stats.display()))?;
            Stats::parse(&bytes).with_context(|| format!("parsing {}", stats.display()))?
        };
        Ok(Self {
            stats,
            tectonic_bpp,
        })
    }

    /// Coarse noise, geographic condition and log-noise labels at absolute (i,j).
    pub fn inputs(&self, seed: u64, i: i32, j: i32) -> (Vec<f32>, Vec<f32>, [f32; 5]) {
        const SIDE: usize = 64;
        const CHANNELS: [usize; 5] = [0, 2, 3, 4, 5];
        let maps: [MapNoise; 5] = std::array::from_fn(|c| MapNoise::new(seed, c));
        let mut condition = gaussian(seed, i, j, SIDE, 5);
        let mut snr = [0.5_f32; 5];
        if self.tectonic_bpp.is_some() {
            snr[0] = 0.1;
        }
        let angles = snr.map(f32::atan);
        let labels = angles.map(|a| (a.tan() / 8.).ln());
        let factors = angles.map(f32::sin_cos);
        for p in 0..SIDE * SIDE {
            let row = i + (p / SIDE) as i32;
            let col = j + (p % SIDE) as i32;
            let raw = std::array::from_fn(|c| match (c, self.tectonic_bpp) {
                // install() builds its coordinate array as [column, row].
                (0, Some(bpp)) => super::plates::elevation(seed, col, row, bpp),
                _ => self
                    .stats
                    .transform(c, maps[c].sample(col as f32, row as f32)),
            });
            let fields = self.stats.finalize(raw);
            for (c, k) in CHANNELS.into_iter().enumerate() {
                let value = (fields[c] - MEANS[k]) / STDS[k];
                let (sin, cos) = factors[c];
                let noise = &mut condition[c * SIDE * SIDE + p];
                *noise = cos * value + sin * *noise;
            }
        }
        let noise = gaussian(seed.wrapping_add(1), i, j, SIDE, 6);
        (noise, condition, labels)
    }
}

fn smoothstep(lo: f32, hi: f32, value: f32) -> f32 {
    let t = ((value - lo) / (hi - lo)).clamp(0., 1.);
    t * t * (3. - 2. * t)
}

/// Apply plains-v1 to the stitched, unweighted six channels and strip the
/// one-pixel halo. Mean and fifth percentile are still signed square roots.
pub fn plains(seed: u64, bias: u8, i: i32, j: i32, h: usize, w: usize, padded: &[f32]) -> Vec<f32> {
    let stride = w + 2;
    let plane = (h + 2) * stride;
    assert_eq!(padded.len(), 6 * plane);
    let mut out = Vec::with_capacity(6 * h * w);
    for layer in padded.chunks_exact(plane) {
        for row in 1..=h {
            let start = row * stride + 1;
            out.extend_from_slice(&layer[start..start + w]);
        }
    }
    if bias == 0 {
        return out;
    }
    // Python evaluates the two scalar thresholds in f64 before the first
    // NumPy array operation. Their separation is always 0.25.
    let bias = f64::from(bias) / 100.;
    let threshold = (0.35 - 0.55 * bias) as f32;
    let strength = bias as f32;
    let noise = perlin((seed as i32 ^ 0x4C41_4E44) & i32::MAX, 0.38);
    let metres = |x: f32| x * x.abs();
    for y in 0..h {
        for x in 0..w {
            let p = (y + 1) * stride + x + 1;
            let center = padded[p];
            let low = padded[plane + p];
            let relief = metres(center) - metres(low);
            let neighbors = [
                padded[p + stride],
                padded[p - stride],
                padded[p + 1],
                padded[p - 1],
            ];
            let [s, n, e, west] = neighbors.map(metres);
            let rise = (s - n).abs().max((e - west).abs());
            let rugged = smoothstep(600., 1500., relief).max(smoothstep(850., 2000., rise));
            let inland = smoothstep(20., 200., metres(low));
            // Unlike the synthetic map, plains uses meshgrid(indexing="ij").
            let region = noise.get_noise_2d((i + y as i32) as f32, (j + x as i32) as f32);
            let regions = smoothstep(0., 0.25, region - threshold);
            let mix = strength * regions * inland * (1. - rugged);
            if mix > 0. {
                let nearby = neighbors
                    .map(|v| if v > 0. { v } else { center })
                    .iter()
                    .sum::<f32>()
                    * 0.25;
                let mean = center + mix * (nearby - center).clamp(-6., 6.);
                let gap = (center - low).max(0.);
                let dst = y * w + x;
                out[dst] = mean;
                out[h * w + dst] = mean - (gap - mix * (gap - 0.22).max(0.));
            }
        }
    }
    out
}

#[cfg(test)]
include!("conditioning_test.rs");
