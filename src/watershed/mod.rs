//! Pure-Rust continental watershed & landmass river/lake planner (`continental-v2`).
//! Replaces the entire Python watershed stack (`watershed*`, `continental*`,
//! `inland*`, `morphology`, `diffusion_river_*`) with zero external dependencies
//! beyond `oxi-runner`'s existing crate set.
pub mod coast;
pub mod corridor;
pub mod decoded;
pub mod drainage;
pub mod hydrograph;
pub mod plan;
mod profile;

use std::collections::VecDeque;

pub const COARSE_PX: i32 = 256;
pub const LATENT_SCALE: i32 = 8;
pub const LATENT_CENTER: f64 = 3.5;
pub const STENCIL_PAD: i32 = 8;
pub const PLAN_SPAN: i32 = 16 * COARSE_PX; // 4096
pub const PLAN_ORIGIN: [i32; 2] = [4 * COARSE_PX, 12 * COARSE_PX]; // [1024, 3072]
pub const GRID: i32 = PLAN_SPAN / LATENT_SCALE; // 512
pub const CELL: i32 = COARSE_PX / LATENT_SCALE; // 32
pub const SIDE: i32 = PLAN_SPAN / COARSE_PX; // 16
pub const DECODE_PX: i32 = 384;
pub const STRIDE: i32 = DECODE_PX / LATENT_SCALE; // 48
pub const PATCH_PX: i32 = 64;
pub const DRAIN_SIDE: usize = (CELL as usize) / 2; // 16
pub const DRAIN_CELL_PX: i32 = (DRAIN_SIDE as i32) * LATENT_SCALE; // 128

pub const OFFSETS_8: [(i32, i32); 8] = [
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
];

pub const OFFSETS_8_LEN: [f64; 8] = [
    std::f64::consts::SQRT_2,
    1.0,
    std::f64::consts::SQRT_2,
    1.0,
    1.0,
    std::f64::consts::SQRT_2,
    1.0,
    std::f64::consts::SQRT_2,
];

pub const FACES_4: [(i32, i32); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];

/// Inclusive-exclusive 2D integer bounding box `[i0, j0, i1, j1]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Bounds {
    pub i0: i32,
    pub j0: i32,
    pub i1: i32,
    pub j1: i32,
}

impl Bounds {
    pub fn new(i0: i32, j0: i32, i1: i32, j1: i32) -> Self {
        Self { i0, j0, i1, j1 }
    }

    pub fn h(self) -> usize {
        (self.i1 - self.i0).max(0) as usize
    }

    pub fn w(self) -> usize {
        (self.j1 - self.j0).max(0) as usize
    }

    pub fn area(self) -> usize {
        self.h() * self.w()
    }

    pub fn intersect(self, other: Bounds) -> Option<Bounds> {
        let i0 = self.i0.max(other.i0);
        let j0 = self.j0.max(other.j0);
        let i1 = self.i1.min(other.i1);
        let j1 = self.j1.min(other.j1);
        (i0 < i1 && j0 < j1).then_some(Bounds { i0, j0, i1, j1 })
    }

    pub fn nearby(self, pad: i32) -> Bounds {
        Bounds {
            i0: self.i0 - pad,
            j0: self.j0 - pad,
            i1: self.i1 + pad,
            j1: self.j1 + pad,
        }
    }

    pub fn tile_bounds(key: (i32, i32), size: i32) -> Bounds {
        Bounds {
            i0: key.0 * size,
            j0: key.1 * size,
            i1: (key.0 + 1) * size,
            j1: (key.1 + 1) * size,
        }
    }

    pub fn tile_keys(self, size: i32) -> Vec<(i32, i32)> {
        if self.i0 >= self.i1 || self.j0 >= self.j1 {
            return Vec::new();
        }
        let ki0 = self.i0.div_euclid(size);
        let ki1 = (self.i1 - 1).div_euclid(size);
        let kj0 = self.j0.div_euclid(size);
        let kj1 = (self.j1 - 1).div_euclid(size);
        let mut out = Vec::with_capacity(((ki1 - ki0 + 1) * (kj1 - kj0 + 1)) as usize);
        for i in ki0..=ki1 {
            for j in kj0..=kj1 {
                out.push((i, j));
            }
        }
        out
    }

    pub fn to_array(self) -> [i32; 4] {
        [self.i0, self.j0, self.i1, self.j1]
    }
}

/// Non-fatal rejection of an individual river candidate or lake basin.
#[derive(Debug, Clone)]
pub struct Unsuitable {
    pub message: String,
    pub index: Option<usize>,
}

impl Unsuitable {
    pub fn new(msg: impl Into<String>) -> Self {
        Self {
            message: msg.into(),
            index: None,
        }
    }

    pub fn profile_mismatch(msg: impl Into<String>, index: usize) -> Self {
        Self {
            message: msg.into(),
            index: Some(index),
        }
    }
}

impl std::fmt::Display for Unsuitable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Unsuitable {}

/// Watershed planner tunables matching `WatershedRivers` / `ContinentalRivers`.
#[derive(Debug, Clone)]
pub struct Settings {
    pub blocks_per_pixel: f64,
    pub vertical_mpb: f64,
    pub width: f64,
    pub base_width: f64,
    pub river_sink: f64,
    pub river_depth: f64,
    pub smooth_channels: bool,
    pub max_slope: f64,
    pub max_cut: f64,
    pub max_drown: f64,
    pub bank_width: f64,
    pub bank_slope: f64,
    // Fixed continental-v2 watershed defaults
    pub source_density: f64,
    pub rain_weight: f64,
    pub salt: u32,
    pub sea_transition: bool,
    pub delta_spread: f64,
    pub straight_penalty: f64,
    pub bend_spacing: f64,
    pub min_length: f64,
    pub floodplain: f64,
    pub relief_width: f64,
    pub relief_fill: f64,
    pub regional_cut: f64,
    pub flow_width: f64,
    pub max_route: f64,
    pub lake_rise: f64,
    pub max_spills: usize,
    pub min_clearance: f64,
    pub min_edge: f64,
    pub min_source_height: f64,
    pub max_source_height: f64,
    pub min_relief: f64,
    pub start_spacing: f64,
}

impl Settings {
    pub fn from_env(blocks_per_pixel: f64, vertical_mpb: f64) -> Self {
        fn env_f64(key: &str, default: f64, lo: f64, hi: f64) -> f64 {
            std::env::var(key)
                .ok()
                .and_then(|v| v.trim().parse::<f64>().ok())
                .filter(|v| v.is_finite())
                .map_or(default, |v| v.clamp(lo, hi))
        }
        fn env_bool(key: &str, default: bool) -> bool {
            std::env::var(key)
                .ok()
                .and_then(|v| v.trim().parse::<i32>().ok())
                .map_or(default, |v| v != 0)
        }
        Self {
            blocks_per_pixel,
            vertical_mpb,
            width: env_f64("VS_TERRAIN_DIFFUSION_INLAND_WIDTH", 1.0, 0.5, 2.0),
            base_width: env_f64("VS_TERRAIN_DIFFUSION_INLAND_BASE_WIDTH", 1.0, 1.0, 6.0),
            river_sink: env_f64("VS_TERRAIN_DIFFUSION_INLAND_RIVER_SINK", 1.0, 0.0, 10.0),
            river_depth: env_f64("VS_TERRAIN_DIFFUSION_INLAND_RIVER_DEPTH", 1.0, 0.5, 3.0),
            smooth_channels: env_bool("VS_TERRAIN_DIFFUSION_INLAND_SMOOTH_CHANNELS", true),
            max_slope: env_f64("VS_TERRAIN_DIFFUSION_INLAND_MAX_SLOPE", 1.0, 0.2, 1.5),
            max_cut: env_f64("VS_TERRAIN_DIFFUSION_INLAND_MAX_CUT", 28.0, 6.0, 60.0),
            max_drown: env_f64("VS_TERRAIN_DIFFUSION_INLAND_MAX_DROWN", 12.0, 2.0, 25.0),
            bank_width: env_f64("VS_TERRAIN_DIFFUSION_INLAND_BANK_WIDTH", 32.0, 0.0, 80.0),
            bank_slope: env_f64("VS_TERRAIN_DIFFUSION_INLAND_BANK_SLOPE", 0.25, 0.1, 1.5),
            source_density: 0.5,
            rain_weight: 1.0,
            salt: 0,
            sea_transition: true,
            delta_spread: 1.0,
            straight_penalty: 1.0,
            bend_spacing: 110.0,
            min_length: 1200.0,
            floodplain: 1.0,
            relief_width: 160.0,
            relief_fill: 0.0,
            regional_cut: 4.0,
            flow_width: 11.0,
            max_route: 30_000.0,
            lake_rise: 16.0,
            max_spills: 4,
            min_clearance: 350.0,
            min_edge: 0.0,
            min_source_height: 24.0,
            max_source_height: 900.0,
            min_relief: 6.0,
            start_spacing: 450.0,
        }
    }

    pub fn step_cap(&self) -> i32 {
        (self.max_slope * self.blocks_per_pixel).ceil().max(1.0) as i32
    }
}

/// Fast deterministic SplitMix64-seeded PRNG for seeded drainage jitter, bends, and mouth fans.
#[derive(Clone)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn from_words(words: &[u64]) -> Self {
        let mut h = 0x9E37_79B9_7F4A_7C15_u64;
        for &w in words {
            h ^= w.wrapping_add(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(h << 6)
                .wrapping_add(h >> 2);
            h = splitmix64(h);
        }
        Self { state: h.max(1) }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        splitmix64(self.state)
    }

    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    pub fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }

    pub fn usize_below(&mut self, n: usize) -> usize {
        (self.next_u64() % (n as u64)) as usize
    }
}

fn splitmix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Exact linear-time `O(H*W)` 2D Euclidean Distance Transform (Felzenszwalb-Huttenlocher)
/// for `seed[idx] == true` cells, returning `(distance_px, nearest_flat_index)`.
/// Mirrors `scipy.ndimage.distance_transform_edt(~seed, return_indices=True)`.
pub fn edt_2d(seed: &[bool], h: usize, w: usize) -> (Vec<f32>, Vec<u32>) {
    debug_assert_eq!(seed.len(), h * w);
    const INF: f32 = 1e20;
    let n = h * w;
    let mut g = vec![INF; n];
    let mut nearest_y = vec![0u32; n];

    // Pass 1: exact 1D squared EDT down each column (tracking nearest row y).
    let mut v = vec![0usize; h.max(w).max(1)];
    let mut z = vec![0.0_f32; h.max(w) + 1];
    let mut f = vec![0.0_f32; h.max(w)];

    for x in 0..w {
        for y in 0..h {
            f[y] = if seed[y * w + x] { 0.0 } else { INF };
        }
        let k = edt_1d_parabolas(&f[..h], &mut v[..h], &mut z[..=h]);
        let mut cur = 0usize;
        for y in 0..h {
            while cur < k && z[cur + 1] < y as f32 {
                cur += 1;
            }
            let src_y = v[cur];
            let dy = y as f32 - src_y as f32;
            let d2 = dy * dy + f[src_y];
            g[y * w + x] = d2;
            nearest_y[y * w + x] = src_y as u32;
        }
    }

    // Pass 2: exact 1D squared EDT across each row (tracking nearest col x -> full flat idx).
    let mut dist = vec![0.0_f32; n];
    let mut nearest = vec![0u32; n];
    for y in 0..h {
        let row = y * w;
        f[..w].copy_from_slice(&g[row..row + w]);
        let k = edt_1d_parabolas(&f[..w], &mut v[..w], &mut z[..=w]);
        let mut cur = 0usize;
        for x in 0..w {
            while cur < k && z[cur + 1] < x as f32 {
                cur += 1;
            }
            let src_x = v[cur];
            let dx = x as f32 - src_x as f32;
            let d2 = dx * dx + f[src_x];
            if d2 >= INF * 0.5 {
                dist[row + x] = f32::INFINITY;
                nearest[row + x] = 0;
            } else {
                dist[row + x] = d2.sqrt();
                let src_y = nearest_y[row + src_x] as usize;
                nearest[row + x] = (src_y * w + src_x) as u32;
            }
        }
    }
    (dist, nearest)
}

fn edt_1d_parabolas(f: &[f32], v: &mut [usize], z: &mut [f32]) -> usize {
    let n = f.len();
    if n == 0 {
        return 0;
    }
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;
    for q in 1..n {
        if f[q] >= 1e19 {
            continue;
        }
        // If current v[0] is still INF, replace it directly.
        if k == 0 && f[v[0]] >= 1e19 {
            v[0] = q;
            z[0] = f32::NEG_INFINITY;
            z[1] = f32::INFINITY;
            continue;
        }
        let fq = f[q];
        let qf = q as f32;
        loop {
            let vk = v[k];
            let vkf = vk as f32;
            let s = ((fq + qf * qf) - (f[vk] + vkf * vkf)) / (2.0 * (qf - vkf));
            if s <= z[k] {
                if k == 0 {
                    v[0] = q;
                    z[0] = f32::NEG_INFINITY;
                    z[1] = f32::INFINITY;
                    break;
                }
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f32::INFINITY;
                break;
            }
        }
    }
    k
}

/// 1D Gaussian filter with reflect-nearest boundary matching `scipy.ndimage.gaussian_filter1d`.
pub fn gaussian_filter_1d(src: &[f64], sigma: f64) -> Vec<f64> {
    let n = src.len();
    if n <= 1 || sigma <= 0.0 {
        return src.to_vec();
    }
    let radius = (4.0 * sigma + 0.5).floor().max(1.0) as usize;
    let mut kernel = Vec::with_capacity(2 * radius + 1);
    let inv = -0.5 / (sigma * sigma);
    let mut sum = 0.0;
    for d in -(radius as isize)..=(radius as isize) {
        let w = ((d * d) as f64 * inv).exp();
        kernel.push(w);
        sum += w;
    }
    for w in &mut kernel {
        *w /= sum;
    }
    let r = radius as isize;
    let mut out = vec![0.0; n];
    for i in 0..n {
        let mut acc = 0.0;
        for (ki, &wt) in kernel.iter().enumerate() {
            let idx = reflect_index(i as isize + ki as isize - r, n);
            acc += src[idx] * wt;
        }
        out[i] = acc;
    }
    out
}

/// `scipy.ndimage` default `mode="reflect"` index mapping (`d c b a | a b c d | d c b a`).
#[inline]
fn reflect_index(mut idx: isize, n: usize) -> usize {
    let ni = n as isize;
    if ni <= 1 {
        return 0;
    }
    loop {
        if idx < 0 {
            idx = -idx - 1;
        } else if idx >= ni {
            idx = 2 * ni - idx - 1;
        } else {
            return idx as usize;
        }
    }
}

/// Separable 2D Gaussian filter with `mode="reflect"` (or `nearest`), exact match to SciPy.
pub fn gaussian_filter_2d(
    src: &[f32],
    h: usize,
    w: usize,
    sigma: f64,
    radius: usize,
    nearest: bool,
) -> Vec<f32> {
    let mut kernel = Vec::with_capacity(2 * radius + 1);
    let inv = -0.5 / (sigma * sigma);
    let mut sum = 0.0;
    for d in -(radius as isize)..=(radius as isize) {
        let wt = ((d * d) as f64 * inv).exp();
        kernel.push(wt);
        sum += wt;
    }
    let k: Vec<f32> = kernel.into_iter().map(|wt| (wt / sum) as f32).collect();
    let r = radius as isize;
    let mut tmp = vec![0.0_f32; h * w];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut acc = 0.0_f32;
            for (ki, &wt) in k.iter().enumerate() {
                let sx = if nearest {
                    (x as isize + ki as isize - r).clamp(0, (w - 1) as isize) as usize
                } else {
                    reflect_index(x as isize + ki as isize - r, w)
                };
                acc += src[row + sx] * wt;
            }
            tmp[row + x] = acc;
        }
    }
    let mut out = vec![0.0_f32; h * w];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0_f32;
            for (ki, &wt) in k.iter().enumerate() {
                let sy = if nearest {
                    (y as isize + ki as isize - r).clamp(0, (h - 1) as isize) as usize
                } else {
                    reflect_index(y as isize + ki as isize - r, h)
                };
                acc += tmp[sy * w + x] * wt;
            }
            out[y * w + x] = acc;
        }
    }
    out
}

/// Separable O(H*W) box mean filter (`mode="reflect"`, exact match to `ndimage.uniform_filter`).
pub fn uniform_filter_2d(src: &[f32], h: usize, w: usize, size: usize) -> Vec<f32> {
    if size <= 1 || h == 0 || w == 0 {
        return src.to_vec();
    }
    let r_lo = (size / 2) as isize;
    let r_hi = size as isize - 1 - r_lo;
    let inv = 1.0 / size as f32;
    let mut tmp = vec![0.0_f32; h * w];
    for y in 0..h {
        let row = y * w;
        let mut sum = 0.0_f64;
        for dx in -r_lo..=r_hi {
            sum += src[row + reflect_index(dx, w)] as f64;
        }
        tmp[row] = (sum as f32) * inv;
        for x in 1..w {
            let out_idx = reflect_index(x as isize - 1 - r_lo, w);
            let in_idx = reflect_index(x as isize + r_hi, w);
            sum += src[row + in_idx] as f64 - src[row + out_idx] as f64;
            tmp[row + x] = (sum as f32) * inv;
        }
    }
    let mut out = vec![0.0_f32; h * w];
    for x in 0..w {
        let mut sum = 0.0_f64;
        for dy in -r_lo..=r_hi {
            sum += tmp[reflect_index(dy, h) * w + x] as f64;
        }
        out[x] = (sum as f32) * inv;
        for y in 1..h {
            let out_idx = reflect_index(y as isize - 1 - r_lo, h);
            let in_idx = reflect_index(y as isize + r_hi, h);
            sum += tmp[in_idx * w + x] as f64 - tmp[out_idx * w + x] as f64;
            out[y * w + x] = (sum as f32) * inv;
        }
    }
    out
}

/// Separable O(H*W) sliding-window min or max filter (`size x size`).
/// When `cval` is `Some(v)` uses constant border padding; when `None` uses `reflect`.
pub fn minmax_filter_2d(
    src: &[f32],
    h: usize,
    w: usize,
    size: usize,
    is_max: bool,
    cval: Option<f32>,
) -> Vec<f32> {
    if size <= 1 || h == 0 || w == 0 {
        return src.to_vec();
    }
    let r = (size / 2) as isize;
    let mut tmp = vec![0.0_f32; h * w];
    let mut dq: VecDeque<(isize, f32)> = VecDeque::with_capacity(size + 1);
    let better = |a: f32, b: f32| if is_max { a >= b } else { a <= b };

    for y in 0..h {
        let row = y * w;
        dq.clear();
        let total = w as isize + 2 * r;
        for t in 0..total {
            let sx = t - r;
            let val = if sx < 0 || sx >= w as isize {
                cval.unwrap_or_else(|| src[row + reflect_index(sx, w)])
            } else {
                src[row + sx as usize]
            };
            while let Some(&(_, back)) = dq.back() {
                if better(val, back) {
                    dq.pop_back();
                } else {
                    break;
                }
            }
            dq.push_back((t, val));
            if t >= size as isize - 1 {
                let win_start = t - (size as isize - 1);
                while let Some(&(front_t, _)) = dq.front() {
                    if front_t < win_start {
                        dq.pop_front();
                    } else {
                        break;
                    }
                }
                let out_x = (t - 2 * r) as usize;
                if out_x < w {
                    tmp[row + out_x] = dq.front().unwrap().1;
                }
            }
        }
    }

    let mut out = vec![0.0_f32; h * w];
    for x in 0..w {
        dq.clear();
        let total = h as isize + 2 * r;
        for t in 0..total {
            let sy = t - r;
            let val = if sy < 0 || sy >= h as isize {
                cval.unwrap_or_else(|| tmp[reflect_index(sy, h) * w + x])
            } else {
                tmp[sy as usize * w + x]
            };
            while let Some(&(_, back)) = dq.back() {
                if better(val, back) {
                    dq.pop_back();
                } else {
                    break;
                }
            }
            dq.push_back((t, val));
            if t >= size as isize - 1 {
                let win_start = t - (size as isize - 1);
                while let Some(&(front_t, _)) = dq.front() {
                    if front_t < win_start {
                        dq.pop_front();
                    } else {
                        break;
                    }
                }
                let out_y = (t - 2 * r) as usize;
                if out_y < h {
                    out[out_y * w + x] = dq.front().unwrap().1;
                }
            }
        }
    }
    out
}

/// 4-connected `FACES` dilation (`ndimage.binary_dilation(mask, structure=FACES)`).
pub fn binary_dilation_faces(src: &[bool], h: usize, w: usize) -> Vec<bool> {
    let mut out = src.to_vec();
    for y in 0..h {
        for x in 0..w {
            if src[y * w + x] {
                if y > 0 {
                    out[(y - 1) * w + x] = true;
                }
                if y + 1 < h {
                    out[(y + 1) * w + x] = true;
                }
                if x > 0 {
                    out[y * w + x - 1] = true;
                }
                if x + 1 < w {
                    out[y * w + x + 1] = true;
                }
            }
        }
    }
    out
}

/// 8-connected box dilation (`ndimage.maximum_filter(mask, size=2*r+1)` for booleans).
pub fn binary_dilation_box(src: &[bool], h: usize, w: usize, radius: usize) -> Vec<bool> {
    if radius == 0 {
        return src.to_vec();
    }
    let f: Vec<f32> = src.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
    let m = minmax_filter_2d(&f, h, w, 2 * radius + 1, true, Some(0.0));
    m.into_iter().map(|v| v > 0.5).collect()
}

/// 4-connected BFS flood fill (`ndimage.binary_propagation(seed, structure=FACES, mask=mask)`).
pub fn binary_propagation_faces(seed: &[bool], mask: &[bool], h: usize, w: usize) -> Vec<bool> {
    let mut out = vec![false; h * w];
    let mut q = VecDeque::new();
    for i in 0..h * w {
        if seed[i] && mask[i] {
            out[i] = true;
            q.push_back(i);
        }
    }
    while let Some(idx) = q.pop_front() {
        let y = idx / w;
        let x = idx % w;
        if y > 0 {
            let n = idx - w;
            if mask[n] && !out[n] {
                out[n] = true;
                q.push_back(n);
            }
        }
        if y + 1 < h {
            let n = idx + w;
            if mask[n] && !out[n] {
                out[n] = true;
                q.push_back(n);
            }
        }
        if x > 0 {
            let n = idx - 1;
            if mask[n] && !out[n] {
                out[n] = true;
                q.push_back(n);
            }
        }
        if x + 1 < w {
            let n = idx + 1;
            if mask[n] && !out[n] {
                out[n] = true;
                q.push_back(n);
            }
        }
    }
    out
}

/// Bounded-iteration 4-connected dilation inside `mask` (`binary_dilation(seed, FACES, mask, iterations)`).
pub fn binary_dilation_faces_iters(
    seed: &[bool],
    mask: &[bool],
    h: usize,
    w: usize,
    iterations: usize,
) -> Vec<bool> {
    let mut out = vec![false; h * w];
    let mut frontier = Vec::new();
    for i in 0..h * w {
        if seed[i] && mask[i] {
            out[i] = true;
            frontier.push(i);
        }
    }
    let mut next = Vec::new();
    for _ in 0..iterations {
        if frontier.is_empty() {
            break;
        }
        next.clear();
        for &idx in &frontier {
            let y = idx / w;
            let x = idx % w;
            for n in [
                (y > 0).then(|| idx - w),
                (y + 1 < h).then(|| idx + w),
                (x > 0).then(|| idx - 1),
                (x + 1 < w).then(|| idx + 1),
            ]
            .into_iter()
            .flatten()
            {
                if mask[n] && !out[n] {
                    out[n] = true;
                    next.push(n);
                }
            }
        }
        std::mem::swap(&mut frontier, &mut next);
    }
    out
}

/// Exact match to `scipy.ndimage.binary_fill_holes(mask)` (4-connected exterior flood from border).
pub fn binary_fill_holes(mask: &[bool], h: usize, w: usize) -> Vec<bool> {
    let mut exterior = vec![false; h * w];
    let mut q = VecDeque::new();
    for y in 0..h {
        for x in 0..w {
            if (y == 0 || y + 1 == h || x == 0 || x + 1 == w) && !mask[y * w + x] {
                let idx = y * w + x;
                exterior[idx] = true;
                q.push_back(idx);
            }
        }
    }
    while let Some(idx) = q.pop_front() {
        let y = idx / w;
        let x = idx % w;
        for n in [
            (y > 0).then(|| idx - w),
            (y + 1 < h).then(|| idx + w),
            (x > 0).then(|| idx - 1),
            (x + 1 < w).then(|| idx + 1),
        ]
        .into_iter()
        .flatten()
        {
            if !mask[n] && !exterior[n] {
                exterior[n] = true;
                q.push_back(n);
            }
        }
    }
    exterior.into_iter().map(|ext| !ext).collect()
}

/// 4-connected component labeling (`ndimage.label(mask)`), returning `(labels, count)`.
pub fn label_components_4(mask: &[bool], h: usize, w: usize) -> (Vec<u32>, u32) {
    let mut labels = vec![0u32; h * w];
    let mut count = 0u32;
    let mut q = VecDeque::new();
    for start in 0..h * w {
        if !mask[start] || labels[start] != 0 {
            continue;
        }
        count += 1;
        labels[start] = count;
        q.push_back(start);
        while let Some(idx) = q.pop_front() {
            let y = idx / w;
            let x = idx % w;
            for n in [
                (y > 0).then(|| idx - w),
                (y + 1 < h).then(|| idx + w),
                (x > 0).then(|| idx - 1),
                (x + 1 < w).then(|| idx + 1),
            ]
            .into_iter()
            .flatten()
            {
                if mask[n] && labels[n] == 0 {
                    labels[n] = count;
                    q.push_back(n);
                }
            }
        }
    }
    (labels, count)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edt_2d_matches_bruteforce_exact() {
        let (h, w) = (17, 23);
        let mut seed = vec![false; h * w];
        for (y, x) in [(0, 0), (5, 11), (16, 22), (8, 3), (12, 19)] {
            seed[y * w + x] = true;
        }
        let (dist, nearest) = edt_2d(&seed, h, w);
        for y in 0..h {
            for x in 0..w {
                let mut best_d2 = u64::MAX;
                for sy in 0..h {
                    for sx in 0..w {
                        if seed[sy * w + sx] {
                            let d2 = (y as i64 - sy as i64).pow(2) + (x as i64 - sx as i64).pow(2);
                            if (d2 as u64) < best_d2 {
                                best_d2 = d2 as u64;
                            }
                        }
                    }
                }
                let got_d = dist[y * w + x];
                assert!((got_d - (best_d2 as f32).sqrt()).abs() < 1e-5);
                let n = nearest[y * w + x] as usize;
                assert!(seed[n]);
                let ny = n / w;
                let nx = n % w;
                let got_d2 = (y as i64 - ny as i64).pow(2) + (x as i64 - nx as i64).pow(2);
                assert_eq!(got_d2 as u64, best_d2);
            }
        }
    }

    #[test]
    fn minmax_and_uniform_filters_match_naive() {
        let (h, w) = (11, 13);
        let src: Vec<f32> = (0..h * w).map(|i| ((i * 37) % 19) as f32 - 5.0).collect();
        let got_max = minmax_filter_2d(&src, h, w, 5, true, None);
        let got_min = minmax_filter_2d(&src, h, w, 5, false, Some(f32::INFINITY));
        let got_avg = uniform_filter_2d(&src, h, w, 5);
        for y in 0..h {
            for x in 0..w {
                let mut mx = f32::NEG_INFINITY;
                let mut mn = f32::INFINITY;
                let mut sum = 0.0_f64;
                for dy in -2..=2isize {
                    for dx in -2..=2isize {
                        let ry = reflect_index(y as isize + dy, h);
                        let rx = reflect_index(x as isize + dx, w);
                        let v_ref = src[ry * w + rx];
                        mx = mx.max(v_ref);
                        sum += v_ref as f64;
                        let vy = y as isize + dy;
                        let vx = x as isize + dx;
                        let v_c = if vy < 0 || vy >= h as isize || vx < 0 || vx >= w as isize {
                            f32::INFINITY
                        } else {
                            src[vy as usize * w + vx as usize]
                        };
                        mn = mn.min(v_c);
                    }
                }
                assert!((got_max[y * w + x] - mx).abs() < 1e-5);
                assert!((got_min[y * w + x] - mn).abs() < 1e-5);
                assert!((got_avg[y * w + x] - (sum / 25.0) as f32).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn binary_fill_holes_fills_enclosed_interior_only() {
        let mut mask = vec![false; 25];
        for y in 1..=3 {
            for x in 1..=3 {
                mask[y * 5 + x] = true;
            }
        }
        mask[2 * 5 + 2] = false; // enclosed hole
        let filled = binary_fill_holes(&mask, 5, 5);
        assert!(filled[2 * 5 + 2]);
        assert!(!filled[0]);
    }
}
