//! Pure-Rust `/map/overview` generator (fast coarse, continent-preview slice, and
//! explicit full-latent), zero-dependency deflated PNG + Base64 encoder, and LRU cache.
use crate::pipeline::{Base, Rect, World};
use crate::watershed::PATCH_PX;
use crate::watershed::hydrograph::CompactPatch;
use anyhow::Result;
use lru::LruCache;
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::num::NonZeroUsize;

const COARSE_PX: i32 = 256;
const PLAN_SPAN: i32 = 16 * COARSE_PX; // 4096
const PLAN_ORIGIN: (i32, i32) = (4 * COARSE_PX, 12 * COARSE_PX); // (1024, 3072)
const LATENT_SCALE: i32 = 8;
const LATENT_CENTER: f64 = (LATENT_SCALE - 1) as f64 / 2.0; // 3.5
const STENCIL_PAD: i32 = 8;
const N: usize = (PLAN_SPAN / LATENT_SCALE) as usize; // 512
const WIDE: usize = N + (STENCIL_PAD as usize) * 2; // 528
const COARSE_DOMAIN: usize = (PLAN_SPAN / COARSE_PX) as usize; // 16
const COARSE_PAD: i32 = 2;
const COARSE_WIDE: usize = COARSE_DOMAIN + (COARSE_PAD as usize) * 2; // 20
pub const FAST_OVERVIEW_SIDE: usize = 256;
pub const FAST_OVERVIEW_STRIDE: usize = N / FAST_OVERVIEW_SIDE; // 2

const HEIGHT_STOPS: [f32; 10] = [
    -220., -80., -5., 0., 25., 75., 150., 260., 430., 750.,
];
const COLOR_STOPS: [[f32; 3]; 10] = [
    [18., 43., 68.],
    [26., 66., 99.],
    [54., 112., 138.],
    [72., 104., 70.],
    [84., 113., 67.],
    [113., 130., 79.],
    [140., 135., 99.],
    [151., 142., 128.],
    [191., 186., 176.],
    [237., 236., 226.],
];

type CacheKey = (i32, i32, bool, i64, i64);

pub struct OverviewCache {
    cache: LruCache<CacheKey, Value>,
}

impl Default for OverviewCache {
    fn default() -> Self {
        Self::new()
    }
}

impl OverviewCache {
    pub fn new() -> Self {
        Self {
            cache: LruCache::new(NonZeroUsize::new(32).unwrap()),
        }
    }

    pub fn clear(&mut self) {
        self.cache.clear();
    }

    pub fn get_cached(
        &mut self,
        di: i32,
        dj: i32,
        full: bool,
        bpp: f64,
        vmpb: f64,
    ) -> Option<Value> {
        let key = (
            di,
            dj,
            full,
            (bpp * 10_000.0).round() as i64,
            (vmpb * 10_000.0).round() as i64,
        );
        self.cache.get(&key).cloned()
    }

    pub fn terrain_only<B: Base>(
        &mut self,
        world: &mut World<B>,
        seed: u64,
        di: i32,
        dj: i32,
        full: bool,
        bpp: f64,
        vmpb: f64,
    ) -> Result<Value> {
        let key = (
            di,
            dj,
            full,
            (bpp * 10_000.0).round() as i64,
            (vmpb * 10_000.0).round() as i64,
        );
        if let Some(hit) = self.cache.get(&key) {
            return Ok(hit.clone());
        }
        let origin = [PLAN_ORIGIN.0 + di * PLAN_SPAN, PLAN_ORIGIN.1 + dj * PLAN_SPAN];
        let payload = if full {
            let i0 = origin[0].div_euclid(LATENT_SCALE) - STENCIL_PAD;
            let j0 = origin[1].div_euclid(LATENT_SCALE) - STENCIL_PAD;
            let grid = world.latent_elevation(Rect {
                i: i0,
                j: j0,
                h: WIDE,
                w: WIDE,
            })?;
            render_terrain_only(&grid.data, seed, di, dj, origin[0], origin[1], bpp, vmpb)
        } else {
            let (field, ocean) = coarse_planning_field(world, origin, vmpb)?;
            build_overview_payload(
                &field,
                &ocean,
                FAST_OVERVIEW_SIDE,
                FAST_OVERVIEW_STRIDE,
                seed,
                di,
                dj,
                origin,
                bpp,
                vmpb,
                "coarse",
                Value::Array(Vec::new()),
                &[],
                0,
                0,
                json!({
                    "candidates": 0,
                    "sketches": 0,
                    "retained": 0,
                    "lakes": 0,
                    "quota": 0,
                    "rejected": 0,
                    "outlets": 0,
                    "elapsed_s": 0.0,
                }),
            )
        };
        self.cache.put(key, payload.clone());
        Ok(payload)
    }
}

/// Pure-computation portion of terrain-only overview rendering on a `WIDE x WIDE` latent slice.
fn render_terrain_only(
    latent: &[f32],
    seed: u64,
    di: i32,
    dj: i32,
    origin_i: i32,
    origin_j: i32,
    bpp: f64,
    vmpb: f64,
) -> Value {
    debug_assert_eq!(latent.len(), WIDE * WIDE);
    let low = gaussian_blur_nearest(latent, WIDE, WIDE, 5.0, 5);

    let pad = STENCIL_PAD as usize;
    let vmpb_f32 = vmpb as f32;
    let mut field = vec![0.0_f32; N * N];
    let mut min_elev = f32::INFINITY;
    let mut max_elev = f32::NEG_INFINITY;
    for y in 0..N {
        let row = (y + pad) * WIDE + pad;
        let dst = y * N;
        for x in 0..N {
            let v = low[row + x];
            let h = v * v.abs() / vmpb_f32;
            field[dst + x] = h;
            if h < min_elev {
                min_elev = h;
            }
            if h > max_elev {
                max_elev = h;
            }
        }
    }

    // Bilinear sample at (idx + pad - LATENT_CENTER / LATENT_SCALE) matching map_coordinates(order=1).
    let shift = pad as f64 - LATENT_CENTER / LATENT_SCALE as f64;
    let mut submerged = vec![false; N * N];
    for y in 0..N {
        let fy = y as f64 + shift;
        let y0 = (fy.floor() as isize).clamp(0, (WIDE - 1) as isize) as usize;
        let y1 = (y0 + 1).min(WIDE - 1);
        let wy = (fy - y0 as f64) as f32;
        for x in 0..N {
            let fx = x as f64 + shift;
            let x0 = (fx.floor() as isize).clamp(0, (WIDE - 1) as isize) as usize;
            let x1 = (x0 + 1).min(WIDE - 1);
            let wx = (fx - x0 as f64) as f32;
            let v00 = low[y0 * WIDE + x0];
            let v01 = low[y0 * WIDE + x1];
            let v10 = low[y1 * WIDE + x0];
            let v11 = low[y1 * WIDE + x1];
            let v0 = v00 + (v01 - v00) * wx;
            let v1 = v10 + (v11 - v10) * wx;
            submerged[y * N + x] = (v0 + (v1 - v0) * wy) < 0.0;
        }
    }
    let ocean = connected_ocean(&submerged, N, N);
    let sea_visible = ocean.iter().any(|&v| v);

    let step = LATENT_SCALE as f64 * bpp;
    let rgb_transposed = render_terrain_colors(&field, &ocean, N, N, step);
    let png = encode_rgb_png(N as u32, N as u32, &rgb_transposed);
    let heights = heights_grid_json(&field, N, 4, 4);

    let x0 = (origin_i as f64 + LATENT_CENTER) * bpp;
    let z0 = (origin_j as f64 + LATENT_CENTER) * bpp;
    let span_blocks = (N - 1) as f64 * step;
    let round1 = |v: f64| (v * 10.0).round() / 10.0;

    json!({
        "domain": [di, dj],
        "seed": seed,
        "mode": "terrain_only",
        "origin_px": [origin_i, origin_j],
        "span_px": PLAN_SPAN,
        "latent_scale": LATENT_SCALE,
        "latent_center": LATENT_CENTER,
        "grid_size": N,
        "blocks_per_pixel": bpp,
        "vertical_mpb": vmpb,
        "world_bounds": [
            round1(x0),
            round1(z0),
            round1(x0 + span_blocks),
            round1(z0 + span_blocks),
        ],
        "sea_visible": sea_visible,
        "eligible": 0,
        "zones": 0,
        "elevation_range": [round1(min_elev as f64), round1(max_elev as f64)],
        "stats": {
            "candidates": 0,
            "sketches": 0,
            "retained": 0,
            "lakes": 0,
            "quota": 0,
            "rejected": 0,
            "outlets": 0,
            "elapsed_s": 0.0,
        },
        "backdrop_png": format!("data:image/png;base64,{}", encode_base64(&png)),
        "coarse_lakes_png": Value::Null,
        "water_png": Value::Null,
        "heights": heights,
        "basins": [],
        "candidates": [],
    })
}

/// Fast coarse-level backdrop for one 4096-px domain (`16x16` coarse cells upsampled
/// to `FAST_OVERVIEW_SIDE x FAST_OVERVIEW_SIDE` with `stride = 2`). Uses only
/// `world.coarse_field` (1-4 coarse windows max, zero Base/Decoder inference).
pub fn coarse_planning_field<B: Base>(
    world: &mut World<B>,
    origin: [i32; 2],
    vmpb: f64,
) -> Result<(Vec<f32>, Vec<bool>)> {
    let ci0 = origin[0].div_euclid(COARSE_PX) - COARSE_PAD;
    let cj0 = origin[1].div_euclid(COARSE_PX) - COARSE_PAD;
    let grid = world.coarse_field(Rect {
        i: ci0,
        j: cj0,
        h: COARSE_WIDE,
        w: COARSE_WIDE,
    })?;
    let plane = COARSE_WIDE * COARSE_WIDE;
    Ok(upsample_coarse_grid(&grid.data[..plane], vmpb as f32))
}

/// Smoothly bicubic-upsample a `COARSE_WIDE x COARSE_WIDE` sqrt-metres coarse elevation
/// slice into `(field_blocks, ocean)` at `FAST_OVERVIEW_SIDE x FAST_OVERVIEW_SIDE`.
pub fn upsample_coarse_grid(coarse_sqrt: &[f32], vmpb: f32) -> (Vec<f32>, Vec<bool>) {
    debug_assert_eq!(coarse_sqrt.len(), COARSE_WIDE * COARSE_WIDE);
    let side = FAST_OVERVIEW_SIDE;
    let step_px = (PLAN_SPAN as f64) / (side as f64); // 16 px per sample
    let pad = COARSE_PAD as f64;
    let mut field = vec![0.0_f32; side * side];
    let mut submerged = vec![false; side * side];
    for y in 0..side {
        let fy = pad + ((y as f64 + 0.5) * step_px) / (COARSE_PX as f64) - 0.5;
        let row = y * side;
        for x in 0..side {
            let fx = pad + ((x as f64 + 0.5) * step_px) / (COARSE_PX as f64) - 0.5;
            let s = bicubic_sample(coarse_sqrt, COARSE_WIDE, COARSE_WIDE, fy, fx);
            field[row + x] = s * s.abs() / vmpb;
            submerged[row + x] = s < 0.0;
        }
    }
    let ocean = connected_ocean(&submerged, side, side);
    (field, ocean)
}

fn catmull_rom(p0: f32, p1: f32, p2: f32, p3: f32, t: f32) -> f32 {
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * ((2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
}

fn bicubic_sample(src: &[f32], h: usize, w: usize, fy: f64, fx: f64) -> f32 {
    let y1 = fy.floor() as isize;
    let x1 = fx.floor() as isize;
    let ty = (fy - y1 as f64) as f32;
    let tx = (fx - x1 as f64) as f32;
    let at = |y: isize, x: isize| -> f32 {
        let cy = y.clamp(0, h as isize - 1) as usize;
        let cx = x.clamp(0, w as isize - 1) as usize;
        src[cy * w + cx]
    };
    let mut rows = [0.0_f32; 4];
    for (k, dy) in (-1..=2isize).enumerate() {
        rows[k] = catmull_rom(
            at(y1 + dy, x1 - 1),
            at(y1 + dy, x1),
            at(y1 + dy, x1 + 1),
            at(y1 + dy, x1 + 2),
            tx,
        );
    }
    catmull_rom(rows[0], rows[1], rows[2], rows[3], ty)
}

/// Preview metadata for slicing an already-surveyed continent's height preview
/// into a `FAST_OVERVIEW_SIDE x FAST_OVERVIEW_SIDE` domain grid without neural inference.
pub struct PreviewSlice<'a> {
    pub origin: [i32; 2],
    pub stride: usize,
    pub size: usize,
    pub preview: &'a [i16],
}

/// Slice a `(di, dj)` domain's height field directly from surveyed continent previews.
/// Returns `(field, ocean, covered_fraction)` at `FAST_OVERVIEW_SIDE x FAST_OVERVIEW_SIDE`.
/// Uncovered ocean margin cells default to `-80.0` blocks (matching continent survey ocean fill).
pub fn slice_continent_previews(
    slices: &[PreviewSlice<'_>],
    origin: [i32; 2],
) -> (Vec<f32>, Vec<bool>, f64) {
    let side = FAST_OVERVIEW_SIDE;
    let mut field = vec![f32::NAN; side * side];
    let mut covered = 0usize;
    for y in 0..side {
        let lat_i = origin[0].div_euclid(LATENT_SCALE) + (y * FAST_OVERVIEW_STRIDE) as i32;
        for x in 0..side {
            let lat_j = origin[1].div_euclid(LATENT_SCALE) + (x * FAST_OVERVIEW_STRIDE) as i32;
            let mut val: Option<f32> = None;
            for sl in slices {
                let pi_f =
                    (lat_i - sl.origin[0].div_euclid(LATENT_SCALE)) as f64 / (sl.stride as f64);
                let pj_f =
                    (lat_j - sl.origin[1].div_euclid(LATENT_SCALE)) as f64 / (sl.stride as f64);
                if pi_f < 0.0
                    || pj_f < 0.0
                    || pi_f > (sl.size.saturating_sub(1)) as f64
                    || pj_f > (sl.size.saturating_sub(1)) as f64
                {
                    continue;
                }
                let y0 = (pi_f.floor() as usize).min(sl.size - 1);
                let x0 = (pj_f.floor() as usize).min(sl.size - 1);
                let y1 = (y0 + 1).min(sl.size - 1);
                let x1 = (x0 + 1).min(sl.size - 1);
                let wy = (pi_f - y0 as f64) as f32;
                let wx = (pj_f - x0 as f64) as f32;
                let v00 = sl.preview[y0 * sl.size + x0] as f32;
                let v01 = sl.preview[y0 * sl.size + x1] as f32;
                let v10 = sl.preview[y1 * sl.size + x0] as f32;
                let v11 = sl.preview[y1 * sl.size + x1] as f32;
                let v0 = v00 + (v01 - v00) * wx;
                let v1 = v10 + (v11 - v10) * wx;
                let sample = v0 + (v1 - v0) * wy;
                val = Some(match val {
                    Some(prev) => prev.max(sample),
                    None => sample,
                });
            }
            if let Some(v) = val {
                field[y * side + x] = v;
                covered += 1;
            }
        }
    }
    for v in &mut field {
        if v.is_nan() {
            *v = -80.0;
        }
    }
    let submerged: Vec<bool> = field.iter().map(|&v| v < 0.0).collect();
    let ocean = connected_ocean(&submerged, side, side);
    (field, ocean, covered as f64 / (side * side) as f64)
}

/// Sample planning field + connected ocean mask for one 4096-px domain (`inland.planning_field`).
pub fn planning_field<B: Base>(
    world: &mut World<B>,
    origin: [i32; 2],
    vmpb: f64,
) -> Result<(Vec<f32>, Vec<bool>)> {
    let i0 = origin[0].div_euclid(LATENT_SCALE) - STENCIL_PAD;
    let j0 = origin[1].div_euclid(LATENT_SCALE) - STENCIL_PAD;
    let grid = world.latent_elevation(Rect {
        i: i0,
        j: j0,
        h: WIDE,
        w: WIDE,
    })?;
    let low = gaussian_blur_nearest(&grid.data, WIDE, WIDE, 5.0, 5);
    let pad = STENCIL_PAD as usize;
    let vmpb_f32 = vmpb as f32;
    let mut field = vec![0.0_f32; N * N];
    for y in 0..N {
        let row = (y + pad) * WIDE + pad;
        let dst = y * N;
        for x in 0..N {
            let v = low[row + x];
            field[dst + x] = v * v.abs() / vmpb_f32;
        }
    }
    let shift = pad as f64 - LATENT_CENTER / LATENT_SCALE as f64;
    let mut submerged = vec![false; N * N];
    for y in 0..N {
        let fy = y as f64 + shift;
        let y0 = (fy.floor() as isize).clamp(0, (WIDE - 1) as isize) as usize;
        let y1 = (y0 + 1).min(WIDE - 1);
        let wy = (fy - y0 as f64) as f32;
        for x in 0..N {
            let fx = x as f64 + shift;
            let x0 = (fx.floor() as isize).clamp(0, (WIDE - 1) as isize) as usize;
            let x1 = (x0 + 1).min(WIDE - 1);
            let wx = (fx - x0 as f64) as f32;
            let v00 = low[y0 * WIDE + x0];
            let v01 = low[y0 * WIDE + x1];
            let v10 = low[y1 * WIDE + x0];
            let v11 = low[y1 * WIDE + x1];
            let v0 = v00 + (v01 - v00) * wx;
            let v1 = v10 + (v11 - v10) * wx;
            submerged[y * N + x] = (v0 + (v1 - v0) * wy) < 0.0;
        }
    }
    let ocean = connected_ocean(&submerged, N, N);
    Ok((field, ocean))
}

/// Hypsometric elevation colors + hillshade transposed `(i -> X, j -> Y)` for PNG encoding.
pub fn render_terrain_colors(
    field: &[f32],
    ocean: &[bool],
    h: usize,
    w: usize,
    step_blocks: f64,
) -> Vec<u8> {
    let shade_gain = (0.12 / step_blocks.max(1e-3)) as f32;
    let mut rgb_transposed = vec![0u8; h * w * 3];
    for i in 0..h {
        let i_prev = i.saturating_sub(1);
        let i_next = (i + 1).min(h - 1);
        let di_div = if i == 0 || i + 1 == h { 1.0 } else { 2.0 };
        for j in 0..w {
            let j_prev = j.saturating_sub(1);
            let j_next = (j + 1).min(w - 1);
            let dj_div = if j == 0 || j + 1 == w { 1.0 } else { 2.0 };
            let idx = i * w + j;
            let elev = field[idx];
            let dx = if h > 1 {
                (field[i_next * w + j] - field[i_prev * w + j]) / di_div
            } else {
                0.0
            };
            let dz = if w > 1 {
                (field[i * w + j_next] - field[i * w + j_prev]) / dj_div
            } else {
                0.0
            };
            let shade = ((dx - dz) * shade_gain).clamp(-0.28, 0.35);
            let mut rgb = interp_color(elev);
            for ch in &mut rgb {
                *ch *= 1.0 + shade;
            }
            if ocean[idx] {
                rgb[0] = rgb[0] * 0.45 + 18.0;
                rgb[1] = rgb[1] * 0.45 + 56.0;
                rgb[2] = rgb[2] * 0.45 + 87.0;
            }
            let out = (j * h + i) * 3;
            rgb_transposed[out] = rgb[0].clamp(0.0, 255.0) as u8;
            rgb_transposed[out + 1] = rgb[1].clamp(0.0, 255.0) as u8;
            rgb_transposed[out + 2] = rgb[2].clamp(0.0, 255.0) as u8;
        }
    }
    rgb_transposed
}

/// Rasterize compact hydrograph water stages into a `size x size` RGBA PNG data URL.
pub fn raster_water_rgba(
    patches: &[&CompactPatch],
    origin: [i32; 2],
    span: i32,
    size: usize,
) -> Option<String> {
    if patches.is_empty() || span <= 0 || size == 0 {
        return None;
    }
    let mut stage = vec![0i32; size * size];
    let mut any_wet = false;
    let psize = PATCH_PX as usize;
    let span64 = i64::from(span);
    let size64 = size as i64;
    for patch in patches {
        let pi0 = patch.bounds.i0;
        let pj0 = patch.bounds.j0;
        for &(idx, lvl) in &patch.levels {
            if lvl <= 0 {
                continue;
            }
            let ni = i64::from(pi0 + (idx as usize / psize) as i32 - origin[0]);
            let nj = i64::from(pj0 + (idx as usize % psize) as i32 - origin[1]);
            if ni < 0 || ni >= span64 || nj < 0 || nj >= span64 {
                continue;
            }
            let bi = ((ni * size64) / span64) as usize;
            let bj = ((nj * size64) / span64) as usize;
            let slot = &mut stage[bi * size + bj];
            let lv = i32::from(lvl);
            if lv > *slot {
                *slot = lv;
            }
            any_wet = true;
        }
    }
    if !any_wet {
        return None;
    }
    // Transpose `(i -> X, j -> Y)` for PNG output.
    let mut rgba = vec![0u8; size * size * 4];
    for i in 0..size {
        for j in 0..size {
            let st = stage[i * size + j];
            if st > 0 {
                let s = st.min(254) as u8;
                let out = (j * size + i) * 4;
                rgba[out] = 24u8.saturating_add(s / 4);
                rgba[out + 1] = 152u8.saturating_add(s / 3);
                rgba[out + 2] = 250;
                rgba[out + 3] = 225;
            }
        }
    }
    let png = encode_rgba_png(size as u32, size as u32, &rgba);
    Some(format!("data:image/png;base64,{}", encode_base64(&png)))
}

pub fn heights_grid_json(field: &[f32], side: usize, sample_step: usize, reported_step: usize) -> Value {
    let sub_n = side.div_ceil(sample_step);
    let mut sub_bytes = Vec::with_capacity(sub_n * sub_n * 2);
    for i in (0..side).step_by(sample_step) {
        for j in (0..side).step_by(sample_step) {
            let v = field[i * side + j].clamp(-32767.0, 32767.0).round() as i16;
            sub_bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    json!({
        "size": sub_n,
        "step": reported_step,
        "data": encode_base64(&sub_bytes),
    })
}

/// Assemble a dashboard overview JSON payload (`inland.build_terrain_overview`).
#[allow(clippy::too_many_arguments)]
pub fn build_overview_payload(
    field: &[f32],
    ocean: &[bool],
    side: usize,
    stride: usize,
    seed: u64,
    di: i32,
    dj: i32,
    origin: [i32; 2],
    bpp: f64,
    vmpb: f64,
    mode: &str,
    candidates: Value,
    water_patches: &[&CompactPatch],
    eligible: usize,
    zones: usize,
    stats: Value,
) -> Value {
    let grid_size = side * stride;
    let span = (grid_size as i32) * LATENT_SCALE;
    let step = LATENT_SCALE as f64 * bpp;
    let rgb = render_terrain_colors(field, ocean, side, side, step * stride as f64);
    let backdrop = encode_rgb_png(side as u32, side as u32, &rgb);
    let water_png = raster_water_rgba(water_patches, origin, span, 1024);
    let heights = heights_grid_json(field, side, 4, 4 * stride);
    let (mut min_e, mut max_e) = (f32::INFINITY, f32::NEG_INFINITY);
    for &v in field {
        if v < min_e {
            min_e = v;
        }
        if v > max_e {
            max_e = v;
        }
    }
    if !min_e.is_finite() {
        min_e = 0.0;
        max_e = 0.0;
    }
    let x0 = (origin[0] as f64 + LATENT_CENTER) * bpp;
    let z0 = (origin[1] as f64 + LATENT_CENTER) * bpp;
    let span_blocks = (grid_size.saturating_sub(1)) as f64 * step;
    let round1 = |v: f64| (v * 10.0).round() / 10.0;

    json!({
        "domain": [di, dj],
        "seed": seed,
        "mode": mode,
        "origin_px": [origin[0], origin[1]],
        "span_px": span,
        "latent_scale": LATENT_SCALE,
        "latent_center": LATENT_CENTER,
        "grid_size": grid_size,
        "blocks_per_pixel": bpp,
        "vertical_mpb": vmpb,
        "world_bounds": [
            round1(x0),
            round1(z0),
            round1(x0 + span_blocks),
            round1(z0 + span_blocks),
        ],
        "sea_visible": ocean.iter().any(|&v| v),
        "eligible": eligible,
        "zones": zones,
        "elevation_range": [round1(min_e as f64), round1(max_e as f64)],
        "stats": stats,
        "backdrop_png": format!("data:image/png;base64,{}", encode_base64(&backdrop)),
        "coarse_lakes_png": Value::Null,
        "water_png": water_png,
        "heights": heights,
        "basins": [],
        "candidates": candidates,
    })
}

fn interp_color(h: f32) -> [f32; 3] {
    if h <= HEIGHT_STOPS[0] {
        return COLOR_STOPS[0];
    }
    let last = HEIGHT_STOPS.len() - 1;
    if h >= HEIGHT_STOPS[last] {
        return COLOR_STOPS[last];
    }
    for k in 0..last {
        if h <= HEIGHT_STOPS[k + 1] {
            let t = (h - HEIGHT_STOPS[k]) / (HEIGHT_STOPS[k + 1] - HEIGHT_STOPS[k]);
            return [
                COLOR_STOPS[k][0] + (COLOR_STOPS[k + 1][0] - COLOR_STOPS[k][0]) * t,
                COLOR_STOPS[k][1] + (COLOR_STOPS[k + 1][1] - COLOR_STOPS[k][1]) * t,
                COLOR_STOPS[k][2] + (COLOR_STOPS[k + 1][2] - COLOR_STOPS[k][2]) * t,
            ];
        }
    }
    COLOR_STOPS[last]
}

fn gaussian_kernel(sigma: f64, radius: usize) -> Vec<f32> {
    let mut k = Vec::with_capacity(2 * radius + 1);
    let inv = -0.5 / (sigma * sigma);
    let mut sum = 0.0_f64;
    for d in -(radius as isize)..=(radius as isize) {
        let w = ((d * d) as f64 * inv).exp();
        k.push(w);
        sum += w;
    }
    k.into_iter().map(|w| (w / sum) as f32).collect()
}

fn gaussian_blur_nearest(src: &[f32], h: usize, w: usize, sigma: f64, radius: usize) -> Vec<f32> {
    let k = gaussian_kernel(sigma, radius);
    let r = radius as isize;
    let mut tmp = vec![0.0_f32; h * w];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut acc = 0.0_f32;
            for (ki, &wt) in k.iter().enumerate() {
                let sx = (x as isize + ki as isize - r).clamp(0, (w - 1) as isize) as usize;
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
                let sy = (y as isize + ki as isize - r).clamp(0, (h - 1) as isize) as usize;
                acc += tmp[sy * w + x] * wt;
            }
            out[y * w + x] = acc;
        }
    }
    out
}

/// 4-connected flood fill from submerged border pixels (matches `ndimage.binary_propagation`).
fn connected_ocean(submerged: &[bool], h: usize, w: usize) -> Vec<bool> {
    let mut ocean = vec![false; h * w];
    let mut queue = VecDeque::new();
    for y in 0..h {
        for x in 0..w {
            if (y == 0 || y + 1 == h || x == 0 || x + 1 == w) && submerged[y * w + x] {
                let idx = y * w + x;
                ocean[idx] = true;
                queue.push_back((y, x));
            }
        }
    }
    while let Some((y, x)) = queue.pop_front() {
        for (ny, nx) in [
            (y.wrapping_sub(1), x),
            (y + 1, x),
            (y, x.wrapping_sub(1)),
            (y, x + 1),
        ] {
            if ny < h && nx < w {
                let nidx = ny * w + nx;
                if submerged[nidx] && !ocean[nidx] {
                    ocean[nidx] = true;
                    queue.push_back((ny, nx));
                }
            }
        }
    }
    ocean
}

/// Zero-dependency compressed RGB PNG encoder (Sub filter + RFC-1951 fixed-Huffman LZ77 deflate).
pub fn encode_rgb_png(w: u32, h: u32, rgb: &[u8]) -> Vec<u8> {
    encode_png(w, h, 3, 2, rgb)
}

/// Zero-dependency compressed RGBA PNG encoder (Sub filter + RFC-1951 fixed-Huffman LZ77 deflate).
pub fn encode_rgba_png(w: u32, h: u32, rgba: &[u8]) -> Vec<u8> {
    encode_png(w, h, 4, 6, rgba)
}

fn encode_png(w: u32, h: u32, channels: usize, color_type: u8, pixels: &[u8]) -> Vec<u8> {
    debug_assert_eq!(pixels.len(), (w * h) as usize * channels);
    let row_len = (w as usize) * channels;
    let mut raw = Vec::with_capacity((h as usize) * (row_len + 1));
    for y in 0..h as usize {
        // PNG filter type 1 (Sub): turns flat regions and gentle terrain gradients
        // into small repeated deltas that LZ77 compresses by 10-100x.
        raw.push(1);
        let row = &pixels[y * row_len..(y + 1) * row_len];
        for i in 0..row_len {
            let left = if i >= channels { row[i - channels] } else { 0 };
            raw.push(row[i].wrapping_sub(left));
        }
    }
    let zlib = zlib_deflate(&raw);
    let mut out = Vec::with_capacity(64 + zlib.len());
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&w.to_be_bytes());
    ihdr[4..8].copy_from_slice(&h.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = color_type;
    push_png_chunk(&mut out, *b"IHDR", &ihdr);
    push_png_chunk(&mut out, *b"IDAT", &zlib);
    push_png_chunk(&mut out, *b"IEND", &[]);
    out
}

fn push_png_chunk(out: &mut Vec<u8>, tag: [u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(&tag);
    out.extend_from_slice(data);
    let mut crc = crc32_update(0xFFFF_FFFF, &tag);
    crc = crc32_update(crc, data);
    out.extend_from_slice(&(!crc).to_be_bytes());
}

fn crc32_update(mut crc: u32, bytes: &[u8]) -> u32 {
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    crc
}

fn adler32(data: &[u8]) -> u32 {
    let (mut s1, mut s2) = (1u32, 0u32);
    for chunk in data.chunks(5552) {
        for &b in chunk {
            s1 += u32::from(b);
            s2 += s1;
        }
        s1 %= 65_521;
        s2 %= 65_521;
    }
    (s2 << 16) | s1
}

struct BitWriter {
    out: Vec<u8>,
    buf: u64,
    bits: u32,
}

impl BitWriter {
    fn new(cap: usize) -> Self {
        Self {
            out: Vec::with_capacity(cap),
            buf: 0,
            bits: 0,
        }
    }

    #[inline]
    fn write_lsb(&mut self, value: u32, count: u32) {
        self.buf |= u64::from(value) << self.bits;
        self.bits += count;
        while self.bits >= 8 {
            self.out.push((self.buf & 0xff) as u8);
            self.buf >>= 8;
            self.bits -= 8;
        }
    }

    #[inline]
    fn write_huff_msb(&mut self, code: u32, count: u32) {
        let rev = code.reverse_bits() >> (32 - count);
        self.write_lsb(rev, count);
    }

    #[inline]
    fn write_litlen(&mut self, sym: u32) {
        if sym <= 143 {
            self.write_huff_msb(0b0011_0000 + sym, 8);
        } else if sym <= 255 {
            self.write_huff_msb(0b1_1001_0000 + (sym - 144), 9);
        } else if sym <= 279 {
            self.write_huff_msb(sym - 256, 7);
        } else {
            self.write_huff_msb(0b1100_0000 + (sym - 280), 8);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.out.push((self.buf & 0xff) as u8);
        }
        self.out
    }
}

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

/// Fast RFC-1950 + RFC-1951 fixed-Huffman LZ77 deflate with automatic stored fallback.
fn zlib_deflate(data: &[u8]) -> Vec<u8> {
    if data.is_empty() {
        return zlib_store(data);
    }
    const HASH_BITS: usize = 15;
    const HASH_SIZE: usize = 1 << HASH_BITS;
    const HASH_MASK: usize = HASH_SIZE - 1;
    const MAX_WINDOW: usize = 32_768;
    const MAX_CHAIN: usize = 16;

    let hash3 = |pos: usize| -> usize {
        let v = (usize::from(data[pos]) << 16)
            | (usize::from(data[pos + 1]) << 8)
            | usize::from(data[pos + 2]);
        ((v.wrapping_mul(0x1E35_A7BD)) >> (32 - HASH_BITS)) & HASH_MASK
    };

    let mut head = vec![u32::MAX; HASH_SIZE];
    let mut prev = vec![u32::MAX; MAX_WINDOW];
    let mut bw = BitWriter::new((data.len() / 2).max(64));
    // Zlib header (CMF=0x78, FLG=0x01)
    bw.out.push(0x78);
    bw.out.push(0x01);
    // Deflate block header: BFINAL=1, BTYPE=01 (fixed Huffman)
    bw.write_lsb(1, 1);
    bw.write_lsb(1, 2);

    let n = data.len();
    let mut i = 0usize;
    while i < n {
        let mut best_len = 0usize;
        let mut best_dist = 0usize;
        let max_len = (n - i).min(258);
        if i > 0 && max_len >= 3 && data[i] == data[i - 1] {
            let b = data[i];
            let mut rlen = 1usize;
            while rlen < max_len && data[i + rlen] == b {
                rlen += 1;
            }
            if rlen >= 3 {
                best_len = rlen;
                best_dist = 1;
            }
        }
        if i + 3 <= n {
            let h = hash3(i);
            let mut cand = head[h];
            prev[i & (MAX_WINDOW - 1)] = cand;
            head[h] = i as u32;

            let mut steps = 0usize;
            while best_len < 64 && best_len < max_len && cand != u32::MAX && steps < MAX_CHAIN {
                let c = cand as usize;
                let dist = i - c;
                if dist == 0 || dist > MAX_WINDOW {
                    break;
                }
                if data[c + best_len] == data[i + best_len]
                    && data[c] == data[i]
                    && data[c + 1] == data[i + 1]
                    && data[c + 2] == data[i + 2]
                {
                    let mut mlen = 3usize;
                    while mlen < max_len && data[c + mlen] == data[i + mlen] {
                        mlen += 1;
                    }
                    if mlen > best_len {
                        best_len = mlen;
                        best_dist = dist;
                    }
                }
                let next = prev[c & (MAX_WINDOW - 1)];
                if next >= cand {
                    break;
                }
                cand = next;
                steps += 1;
            }
        }

        if best_len >= 3 {
            // Emit length symbol + extra bits
            let mut lcode = 28usize;
            for k in 0..29 {
                let next_base = if k + 1 < 29 { LEN_BASE[k + 1] as usize } else { 259 };
                if best_len < next_base {
                    lcode = k;
                    break;
                }
            }
            bw.write_litlen(257 + lcode as u32);
            if LEN_EXTRA[lcode] > 0 {
                bw.write_lsb((best_len - LEN_BASE[lcode] as usize) as u32, u32::from(LEN_EXTRA[lcode]));
            }
            // Emit distance code (5-bit MSB) + extra bits
            let mut dcode = 29usize;
            for k in 0..30 {
                let next_base = if k + 1 < 30 { DIST_BASE[k + 1] as usize } else { 32_769 };
                if best_dist < next_base {
                    dcode = k;
                    break;
                }
            }
            bw.write_huff_msb(dcode as u32, 5);
            if DIST_EXTRA[dcode] > 0 {
                bw.write_lsb((best_dist - DIST_BASE[dcode] as usize) as u32, u32::from(DIST_EXTRA[dcode]));
            }
            // Insert intermediate positions into hash chain (cap work for huge runs)
            let advance = best_len;
            if advance <= 32 {
                for j in (i + 1)..(i + advance).min(n.saturating_sub(2)) {
                    let h = hash3(j);
                    prev[j & (MAX_WINDOW - 1)] = head[h];
                    head[h] = j as u32;
                }
            }
            i += advance;
        } else {
            bw.write_litlen(u32::from(data[i]));
            i += 1;
        }
    }
    bw.write_litlen(256); // EOB
    let mut out = bw.finish();
    out.extend_from_slice(&adler32(data).to_be_bytes());
    let stored_len = 2 + data.len() + data.len().div_ceil(65_535) * 5 + 4;
    if out.len() > stored_len {
        zlib_store(data)
    } else {
        out
    }
}

fn zlib_store(data: &[u8]) -> Vec<u8> {
    const MAX_BLOCK: usize = 65_535;
    let blocks = data.len().div_ceil(MAX_BLOCK).max(1);
    let mut out = Vec::with_capacity(2 + data.len() + blocks * 5 + 4);
    out.push(0x78); // CMF: deflate, 32K window
    out.push(0x01); // FLG: no dict, check bits (0x7801 % 31 == 0)
    if data.is_empty() {
        out.push(0x01);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(!0u16).to_le_bytes());
    } else {
        for (idx, chunk) in data.chunks(MAX_BLOCK).enumerate() {
            let last = idx + 1 == blocks;
            out.push(u8::from(last));
            let len = chunk.len() as u16;
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&(!len).to_le_bytes());
            out.extend_from_slice(chunk);
        }
    }
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}

pub fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = if chunk.len() > 1 { u32::from(chunk[1]) } else { 0 };
        let b2 = if chunk.len() > 2 { u32::from(chunk[2]) } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((n >> 6) & 0x3f) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(n & 0x3f) as usize] as char
        } else {
            '='
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_matches_rfc4648_vectors() {
        assert_eq!(encode_base64(b""), "");
        assert_eq!(encode_base64(b"f"), "Zg==");
        assert_eq!(encode_base64(b"fo"), "Zm8=");
        assert_eq!(encode_base64(b"foo"), "Zm9v");
        assert_eq!(encode_base64(b"foobar"), "Zm9vYmFy");
    }

    #[test]
    fn png_signature_chunks_and_crc_are_valid() {
        let png = encode_rgb_png(2, 2, &[255, 0, 0, 0, 255, 0, 0, 0, 255, 10, 20, 30]);
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(&png[12..16], b"IHDR");
        assert_eq!(&png[png.len() - 8..png.len() - 4], b"IEND");
        // Verify CRC of every chunk.
        let mut pos = 8;
        while pos < png.len() {
            let len = u32::from_be_bytes(png[pos..pos + 4].try_into().unwrap()) as usize;
            let body = &png[pos + 4..pos + 8 + len];
            let want = u32::from_be_bytes(png[pos + 8 + len..pos + 12 + len].try_into().unwrap());
            let got = !crc32_update(0xFFFF_FFFF, body);
            assert_eq!(got, want);
            pos += 12 + len;
        }
        assert_eq!(pos, png.len());
    }

    #[test]
    fn connected_ocean_excludes_isolated_inland_basin() {
        // 5x5 grid: border submerged at (0,0), inland pit at (2,2) disconnected from border.
        let mut sub = vec![false; 25];
        sub[0] = true;
        sub[1] = true;
        sub[12] = true; // (2,2) isolated
        let ocean = connected_ocean(&sub, 5, 5);
        assert!(ocean[0] && ocean[1]);
        assert!(!ocean[12]);
    }

    fn inflate_zlib_for_test(z: &[u8]) -> Vec<u8> {
        assert!(z.len() >= 6);
        assert_eq!(z[0], 0x78);
        assert_eq!(z[1], 0x01);
        let adler_want = u32::from_be_bytes(z[z.len() - 4..].try_into().unwrap());
        let stream = &z[2..z.len() - 4];
        let mut bit_pos = 0usize;
        let read_bits = |pos: &mut usize, count: usize| -> u32 {
            let mut val = 0u32;
            for b in 0..count {
                let byte = stream[*pos >> 3];
                let bit = (byte >> (*pos & 7)) & 1;
                val |= u32::from(bit) << b;
                *pos += 1;
            }
            val
        };
        let read_huff_msb = |pos: &mut usize, count: usize| -> u32 {
            let mut val = 0u32;
            for _ in 0..count {
                let byte = stream[*pos >> 3];
                let bit = (byte >> (*pos & 7)) & 1;
                val = (val << 1) | u32::from(bit);
                *pos += 1;
            }
            val
        };
        let mut out = Vec::new();
        loop {
            let bfinal = read_bits(&mut bit_pos, 1);
            let btype = read_bits(&mut bit_pos, 2);
            if btype == 0 {
                if !bit_pos.is_multiple_of(8) {
                    bit_pos += 8 - (bit_pos % 8);
                }
                let p = bit_pos / 8;
                let len = u16::from_le_bytes([stream[p], stream[p + 1]]) as usize;
                let nlen = u16::from_le_bytes([stream[p + 2], stream[p + 3]]);
                assert_eq!(len as u16, !nlen);
                out.extend_from_slice(&stream[p + 4..p + 4 + len]);
                bit_pos = (p + 4 + len) * 8;
            } else {
                assert_eq!(btype, 1, "expected fixed Huffman block");
                loop {
                    let c7 = read_huff_msb(&mut bit_pos, 7);
                    let sym = if c7 <= 23 {
                        256 + c7
                    } else {
                        let c8 = (c7 << 1) | read_bits(&mut bit_pos, 1);
                        if (0b0011_0000..=0b1011_1111).contains(&c8) {
                            c8 - 0b0011_0000
                        } else if (0b1100_0000..=0b1100_0111).contains(&c8) {
                            280 + (c8 - 0b1100_0000)
                        } else {
                            let c9 = (c8 << 1) | read_bits(&mut bit_pos, 1);
                            assert!((0b1_1001_0000..=0b1_1111_1111).contains(&c9));
                            144 + (c9 - 0b1_1001_0000)
                        }
                    };
                    if sym < 256 {
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else {
                        let lcode = (sym - 257) as usize;
                        let length = LEN_BASE[lcode] as usize
                            + read_bits(&mut bit_pos, LEN_EXTRA[lcode] as usize) as usize;
                        let dcode = read_huff_msb(&mut bit_pos, 5) as usize;
                        let dist = DIST_BASE[dcode] as usize
                            + read_bits(&mut bit_pos, DIST_EXTRA[dcode] as usize) as usize;
                        assert!(dist >= 1 && dist <= out.len());
                        for _ in 0..length {
                            let b = out[out.len() - dist];
                            out.push(b);
                        }
                    }
                }
            }
            if bfinal == 1 {
                break;
            }
        }
        assert_eq!(adler32(&out), adler_want);
        out
    }

    fn decode_png_pixels_for_test(png: &[u8], w: usize, h: usize, bpp: usize) -> Vec<u8> {
        let mut idat = Vec::new();
        let mut pos = 8;
        while pos < png.len() {
            let len = u32::from_be_bytes(png[pos..pos + 4].try_into().unwrap()) as usize;
            let ty = &png[pos + 4..pos + 8];
            let data = &png[pos + 8..pos + 8 + len];
            if ty == b"IDAT" {
                idat.extend_from_slice(data);
            }
            pos += 12 + len;
        }
        let raw = inflate_zlib_for_test(&idat);
        let stride = w * bpp;
        assert_eq!(raw.len(), h * (1 + stride));
        let mut pixels = vec![0u8; h * stride];
        for y in 0..h {
            let filter = raw[y * (1 + stride)];
            let src = &raw[y * (1 + stride) + 1..y * (1 + stride) + 1 + stride];
            let dst = &mut pixels[y * stride..(y + 1) * stride];
            match filter {
                0 => dst.copy_from_slice(src),
                1 => {
                    for x in 0..stride {
                        let left = if x >= bpp { dst[x - bpp] } else { 0 };
                        dst[x] = src[x].wrapping_add(left);
                    }
                }
                other => panic!("unexpected PNG filter {other}"),
            }
        }
        pixels
    }

    #[test]
    fn deflated_png_compresses_ocean_and_sparse_water_strongly() {
        // 512x512 flat ocean RGB (~786 KB raw) should compress to < 8 KB and round-trip exact.
        let flat_rgb = vec![42u8; 512 * 512 * 3];
        let png_rgb = encode_rgb_png(512, 512, &flat_rgb);
        assert!(png_rgb.len() < 8_192, "expected < 8 KiB, got {}", png_rgb.len());
        assert_eq!(decode_png_pixels_for_test(&png_rgb, 512, 512, 3), flat_rgb);

        // 512x512 sparse RGBA water (~1 MB raw) with a 10px blue river line.
        let mut rgba = vec![0u8; 512 * 512 * 4];
        for y in 0..512 {
            for x in 200..210 {
                let p = (y * 512 + x) * 4;
                rgba[p..p + 4].copy_from_slice(&[30, 160, 250, 225]);
            }
        }
        let png_rgba = encode_rgba_png(512, 512, &rgba);
        assert!(
            png_rgba.len() < 16_384,
            "expected < 16 KiB, got {}",
            png_rgba.len()
        );
        assert_eq!(decode_png_pixels_for_test(&png_rgba, 512, 512, 4), rgba);

        // High-entropy gradient + pseudo-noise RGB round-trip (exercises literal + match + fallback).
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut noisy = vec![0u8; 64 * 64 * 3];
        for (idx, b) in noisy.iter_mut().enumerate() {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *b = ((state >> 33) as u8).wrapping_add((idx % 17) as u8);
        }
        let png_noisy = encode_rgb_png(64, 64, &noisy);
        assert_eq!(decode_png_pixels_for_test(&png_noisy, 64, 64, 3), noisy);
    }

    #[test]
    fn slice_continent_previews_maps_domain_coordinates() {
        let preview = vec![45i16; 512 * 512];
        let slice = PreviewSlice {
            origin: [PLAN_ORIGIN.0, PLAN_ORIGIN.1],
            stride: 1,
            size: 512,
            preview: &preview,
        };
        let (field, ocean, cov) =
            slice_continent_previews(&[slice], [PLAN_ORIGIN.0, PLAN_ORIGIN.1]);
        assert_eq!(field.len(), FAST_OVERVIEW_SIDE * FAST_OVERVIEW_SIDE);
        assert!((cov - 1.0).abs() < 1e-6);
        assert!(field.iter().all(|&v| (v - 45.0).abs() < 1e-3));
        assert!(ocean.iter().all(|&o| !o));
    }

    #[test]
    fn upsample_coarse_grid_handles_land_and_ocean() {
        let mut coarse = vec![-10.0_f32; COARSE_WIDE * COARSE_WIDE];
        for y in 6..14 {
            for x in 6..14 {
                coarse[y * COARSE_WIDE + x] = 20.0;
            }
        }
        let (field, ocean) = upsample_coarse_grid(&coarse, 5.5);
        assert_eq!(field.len(), FAST_OVERVIEW_SIDE * FAST_OVERVIEW_SIDE);
        assert!(ocean[0]);
        let center = (FAST_OVERVIEW_SIDE / 2) * FAST_OVERVIEW_SIDE + (FAST_OVERVIEW_SIDE / 2);
        assert!(!ocean[center]);
        assert!(field[center] > 50.0);
    }

    #[test]
    fn render_terrain_only_emits_expected_schema() {
        let latent = vec![10.0_f32; WIDE * WIDE];
        let payload = render_terrain_only(&latent, 42, 0, 0, 1024, 3072, 30.0 / 11.0, 5.5);
        assert_eq!(payload["mode"], "terrain_only");
        assert_eq!(payload["seed"], 42);
        assert_eq!(payload["grid_size"], 512);
        assert_eq!(payload["sea_visible"], false);
        assert!(
            payload["backdrop_png"]
                .as_str()
                .unwrap()
                .starts_with("data:image/png;base64,iVBORw0KGgo")
        );
        assert_eq!(payload["heights"]["size"], 128);
    }
}
