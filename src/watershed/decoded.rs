//! Decoded terrain tile cache, direct implicit-grid 2D Dijkstra route search,
//! face-connected path resolution, enclosed lake basin survey, and sea anchors.
//! Direct Rust port of `inland_decoded.py` + `diffusion_river_mouths.py::sea_anchor`.
use super::{
    Bounds, DECODE_PX, FACES_4, LATENT_CENTER, LATENT_SCALE, OFFSETS_8, Unsuitable,
    binary_dilation_faces, binary_propagation_faces, edt_2d,
    hydrograph::{MAX_LEVEL, Patch},
    minmax_filter_2d,
};
pub use super::profile::RouteProfile;
use crate::pipeline::{Base, LayerCacheStats, Rect, World, spill::TileLru};
use anyhow::Result;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::sync::Arc;

pub const DECODE_CACHE: usize = 96;
pub const DOMAIN_TILES: usize = 96;
pub const MAX_WINDOW_PIXELS: usize = 3_500_000;
pub const MAX_GRAPH_NODES: usize = 180_000;
pub const MAX_BASIN_SPAN: usize = 961;

#[cfg(test)]
include!("decoded_test.rs");

/// LRU cache of decoded `384x384` native elevation tiles in metres (`DECODE_PX^2`).
pub struct DecodedTileCache {
    failure: Option<String>,
    cache: TileLru,
    pub vertical_mpb: f32,
}

impl DecodedTileCache {
    pub fn new(vertical_mpb: f32) -> Self {
        Self {
            cache: TileLru::new(DECODE_CACHE, DECODE_PX as usize),
            failure: None,
            vertical_mpb,
        }
    }

    pub fn clear(&mut self) {
        *self = Self::new(self.vertical_mpb);
    }

    pub(super) fn stats(&self) -> (LayerCacheStats, u64) {
        self.cache.stats()
    }

    // TerrainSource uses Unsuitable for geometric rejections, some of which
    // are intentionally ignored. I/O errors must still abort the whole survey.
    pub(super) fn check(&self) -> Result<()> {
        if let Some(err) = &self.failure {
            anyhow::bail!("decoded terrain unavailable: {err}");
        }
        Ok(())
    }

    pub fn prefetch<B: Base>(&mut self, world: &mut World<B>, keys: &[(i32, i32)]) -> Result<()> {
        self.check()?;
        let mut missing = Vec::new();
        let mut seen = HashSet::new();
        for &k in keys {
            if seen.insert(k) && !self.cache.contains(k) {
                let b = Bounds::tile_bounds(k, DECODE_PX);
                missing.push(Rect {
                    i: b.i0,
                    j: b.j0,
                    h: b.h(),
                    w: b.w(),
                });
            }
        }
        if missing.len() > 1 {
            world
                .prefetch(true, &missing)
                .inspect_err(|err| self.failure = Some(format!("{err:#}")))?;
        }
        Ok(())
    }

    pub fn get_tile<B: Base>(&mut self, world: &mut World<B>, key: (i32, i32)) -> Result<&[f32]> {
        self.check()?;
        let result = (|| -> Result<()> {
            if self.cache.lookup(key, world.spill_dir())?.is_none() {
                let b = Bounds::tile_bounds(key, DECODE_PX);
                let grid = world.elevation(Rect {
                    i: b.i0,
                    j: b.j0,
                    h: b.h(),
                    w: b.w(),
                })?;
                self.cache
                    .insert(key, Arc::new(grid.data), world.spill_dir())?;
            }
            Ok(())
        })();
        result.inspect_err(|err| self.failure = Some(format!("{err:#}")))?;
        Ok(self.cache.peek(key))
    }

    /// Assemble an elevation rectangle in metres over any arbitrary native bounds.
    pub fn elevation<B: Base>(&mut self, world: &mut World<B>, bounds: Bounds) -> Result<Vec<f32>> {
        let keys = bounds.tile_keys(DECODE_PX);
        self.prefetch(world, &keys)?;
        let bw = bounds.w();
        let tw = DECODE_PX as usize;
        let mut out = vec![0.0_f32; bounds.area()];
        for key in keys {
            let tb = Bounds::tile_bounds(key, DECODE_PX);
            let Some(win) = bounds.intersect(tb) else {
                continue;
            };
            let tile = self.get_tile(world, key)?;
            let wh = win.h();
            let ww = win.w();
            let s_i0 = (win.i0 - tb.i0) as usize;
            let s_j0 = (win.j0 - tb.j0) as usize;
            let d_i0 = (win.i0 - bounds.i0) as usize;
            let d_j0 = (win.j0 - bounds.j0) as usize;
            for di in 0..wh {
                let srow = (s_i0 + di) * tw + s_j0;
                let drow = (d_i0 + di) * bw + d_j0;
                out[drow..drow + ww].copy_from_slice(&tile[srow..srow + ww]);
            }
        }
        Ok(out)
    }
}

/// Abstraction over `WatershedDomain` so corridor/lake algorithms can also be unit-tested
/// on synthetic in-memory terrains without loading neural weights.
pub trait TerrainSource {
    fn profile(&self) -> RouteProfile {
        RouteProfile::default()
    }
    fn origin(&self) -> [i32; 2];
    fn bounds(&self) -> Bounds;
    fn blocks_per_pixel(&self) -> f64;
    fn vertical_mpb(&self) -> f32;
    fn seed(&self) -> u64;
    fn latent_elevation_at(&self, point: [f64; 2]) -> f64;
    fn window(&mut self, bounds: Bounds) -> std::result::Result<Vec<f32>, Unsuitable>;
    fn block_height_at(&mut self, i: i32, j: i32) -> std::result::Result<f32, Unsuitable>;
}

/// Continent-scoped decoded window reader + latent elevation sampler (`WatershedDomain`).
pub struct WatershedDomain<'a, B: Base> {
    pub profile: RouteProfile,
    pub world: &'a mut World<B>,
    pub tiles: &'a mut DecodedTileCache,
    pub origin: [i32; 2],
    pub bounds: Bounds,
    pub blocks_per_pixel: f64,
    pub vertical_mpb: f32,
    pub seed: u64,
    pub latent: &'a [f32],
    pub latent_size: usize,
    pub used_keys: HashSet<(i32, i32)>,
}

impl<'a, B: Base> WatershedDomain<'a, B> {
    /// Bilinear interpolation into the surveyed latent height field (`WatershedDomain.elevations`).
    pub fn latent_elevation_at(&self, point: [f64; 2]) -> f64 {
        let n = self.latent_size;
        let fi = (point[0] - self.origin[0] as f64 - LATENT_CENTER) / LATENT_SCALE as f64;
        let fj = (point[1] - self.origin[1] as f64 - LATENT_CENTER) / LATENT_SCALE as f64;
        let fi = fi.clamp(0.0, (n - 1) as f64);
        let fj = fj.clamp(0.0, (n - 1) as f64);
        let i0 = (fi.floor() as usize).min(n - 1);
        let j0 = (fj.floor() as usize).min(n - 1);
        let i1 = (i0 + 1).min(n - 1);
        let j1 = (j0 + 1).min(n - 1);
        let wi = fi - i0 as f64;
        let wj = fj - j0 as f64;
        let v00 = self.latent[i0 * n + j0] as f64;
        let v01 = self.latent[i0 * n + j1] as f64;
        let v10 = self.latent[i1 * n + j0] as f64;
        let v11 = self.latent[i1 * n + j1] as f64;
        let v0 = v00 + (v01 - v00) * wj;
        let v1 = v10 + (v11 - v10) * wj;
        v0 + (v1 - v0) * wi
    }

    /// Read a decoded elevation window in block units (`/ vertical_mpb`).
    pub fn window(&mut self, bounds: Bounds) -> std::result::Result<Vec<f32>, Unsuitable> {
        let _scope = self.profile.scope("terrain", bounds.area());
        if bounds.intersect(self.bounds) != Some(bounds) {
            return Err(Unsuitable::new("decoded footprint reaches the domain inset"));
        }
        if bounds.area() > MAX_WINDOW_PIXELS {
            return Err(Unsuitable::new("decoded survey exceeds its pixel budget"));
        }
        let keys = bounds.tile_keys(DECODE_PX);
        if keys.len() > DOMAIN_TILES {
            return Err(Unsuitable::new("domain decoder tile budget"));
        }
        self.tiles
            .prefetch(self.world, &keys)
            .map_err(|e| Unsuitable::new(e.to_string()))?;
        let bw = bounds.w();
        let tw = DECODE_PX as usize;
        let inv_vmpb = 1.0 / self.vertical_mpb;
        let mut result = vec![f32::INFINITY; bounds.area()];
        for key in keys {
            self.used_keys.insert(key);
            let tb = Bounds::tile_bounds(key, DECODE_PX);
            let Some(win) = bounds.intersect(tb) else {
                continue;
            };
            let tile = self
                .tiles
                .get_tile(self.world, key)
                .map_err(|e| Unsuitable::new(e.to_string()))?;
            let wh = win.h();
            let ww = win.w();
            let s_i0 = (win.i0 - tb.i0) as usize;
            let s_j0 = (win.j0 - tb.j0) as usize;
            let d_i0 = (win.i0 - bounds.i0) as usize;
            let d_j0 = (win.j0 - bounds.j0) as usize;
            for di in 0..wh {
                let srow = (s_i0 + di) * tw + s_j0;
                let drow = (d_i0 + di) * bw + d_j0;
                for dj in 0..ww {
                    result[drow + dj] = tile[srow + dj] * inv_vmpb;
                }
            }
        }
        Ok(result)
    }

    pub fn block_height_at(&mut self, i: i32, j: i32) -> std::result::Result<f32, Unsuitable> {
        let _scope = self.profile.scope("point", 1);
        let key = (i.div_euclid(DECODE_PX), j.div_euclid(DECODE_PX));
        self.used_keys.insert(key);
        let tile = self
            .tiles
            .get_tile(self.world, key)
            .map_err(|e| Unsuitable::new(e.to_string()))?;
        let li = i.rem_euclid(DECODE_PX) as usize;
        let lj = j.rem_euclid(DECODE_PX) as usize;
        Ok(tile[li * DECODE_PX as usize + lj] / self.vertical_mpb)
    }
}

impl<'a, B: Base> TerrainSource for WatershedDomain<'a, B> {
    fn profile(&self) -> RouteProfile {
        self.profile.clone()
    }
    fn origin(&self) -> [i32; 2] {
        self.origin
    }
    fn bounds(&self) -> Bounds {
        self.bounds
    }
    fn blocks_per_pixel(&self) -> f64 {
        self.blocks_per_pixel
    }
    fn vertical_mpb(&self) -> f32 {
        self.vertical_mpb
    }
    fn seed(&self) -> u64 {
        self.seed
    }
    fn latent_elevation_at(&self, point: [f64; 2]) -> f64 {
        WatershedDomain::latent_elevation_at(self, point)
    }
    fn window(&mut self, bounds: Bounds) -> std::result::Result<Vec<f32>, Unsuitable> {
        WatershedDomain::window(self, bounds)
    }
    fn block_height_at(&mut self, i: i32, j: i32) -> std::result::Result<f32, Unsuitable> {
        WatershedDomain::block_height_at(self, i, j)
    }
}

pub fn path_bounds_f64(points: &[[f64; 2]], pad: i32) -> Bounds {
    let (mut min_i, mut min_j) = (f64::INFINITY, f64::INFINITY);
    let (mut max_i, mut max_j) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    for &[i, j] in points {
        min_i = min_i.min(i);
        min_j = min_j.min(j);
        max_i = max_i.max(i);
        max_j = max_j.max(j);
    }
    Bounds::new(
        min_i.floor() as i32 - pad,
        min_j.floor() as i32 - pad,
        max_i.ceil() as i32 + 1 + pad,
        max_j.ceil() as i32 + 1 + pad,
    )
}

pub fn path_bounds_i32(points: &[[i32; 2]], pad: i32) -> Bounds {
    let (mut min_i, mut min_j) = (i32::MAX, i32::MAX);
    let (mut max_i, mut max_j) = (i32::MIN, i32::MIN);
    for &[i, j] in points {
        min_i = min_i.min(i);
        min_j = min_j.min(j);
        max_i = max_i.max(i);
        max_j = max_j.max(j);
    }
    Bounds::new(min_i - pad, min_j - pad, max_i + 1 + pad, max_j + 1 + pad)
}

pub fn sample_polyline(guide: &[[f64; 2]], spacing: f64) -> Vec<[f64; 2]> {
    if guide.len() <= 1 {
        return guide.to_vec();
    }
    let mut dist = Vec::with_capacity(guide.len());
    dist.push(0.0_f64);
    for w in guide.windows(2) {
        let d = (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]);
        dist.push(*dist.last().unwrap() + d);
    }
    let total = *dist.last().unwrap();
    let count = ((total / spacing).ceil() as usize + 1).max(2);
    let mut out = Vec::with_capacity(count);
    let mut seg = 0usize;
    for k in 0..count {
        let t = if count <= 1 {
            0.0
        } else {
            total * (k as f64) / ((count - 1) as f64)
        };
        while seg + 1 < dist.len() - 1 && dist[seg + 1] < t {
            seg += 1;
        }
        let span = dist[seg + 1] - dist[seg];
        let frac = if span > 1e-12 {
            ((t - dist[seg]) / span).clamp(0.0, 1.0)
        } else {
            0.0
        };
        out.push([
            guide[seg][0] + (guide[seg + 1][0] - guide[seg][0]) * frac,
            guide[seg][1] + (guide[seg + 1][1] - guide[seg][1]) * frac,
        ]);
    }
    out
}

fn touches_edge(wet: &[bool], h: usize, w: usize) -> bool {
    for x in 0..w {
        if wet[x] || wet[(h - 1) * w + x] {
            return true;
        }
    }
    for y in 0..h {
        if wet[y * w] || wet[y * w + (w - 1)] {
            return true;
        }
    }
    false
}

/// Binary search for highest enclosed integer lake stage (`inland_decoded.enclosed_water`).
pub fn enclosed_water(
    ground: &[f32],
    h: usize,
    w: usize,
    root: usize,
    mut min_stage: i32,
    mut max_stage: i32,
    receivers: &[usize],
) -> Option<(i32, Vec<bool>)> {
    let mut seed = vec![false; h * w];
    seed[root] = true;
    let mut best = None;
    let mut mask = vec![false; h * w];
    while min_stage <= max_stage {
        let stage = (min_stage + max_stage) / 2;
        let thresh = stage as f32 - 0.52;
        for i in 0..h * w {
            mask[i] = ground[i] < thresh;
        }
        let wet = binary_propagation_faces(&seed, &mask, h, w);
        let escaped = touches_edge(&wet, h, w) || receivers.iter().any(|&r| wet[r]);
        if escaped {
            max_stage = stage - 1;
        } else {
            best = Some((stage, wet));
            min_stage = stage + 1;
        }
    }
    best
}

/// Rebuild a contained decoded lake basin (`inland_decoded.survey_lake`).
pub fn survey_lake<D: TerrainSource>(
    domain: &mut D,
    root: [f64; 2],
    stage_hint: f64,
    receiver: Option<[f64; 2]>,
) -> std::result::Result<Patch, Unsuitable> {
    let root_i = [root[0].round() as i32, root[1].round() as i32];
    let paddings = [46, 92, 184];
    let min_area_blocks = 300.0;
    let root_radius_sq = 24 * 24;
    let rise_cap = if receiver.is_some() { 26.0 } else { 8.0 };
    let mut hint_pts = vec![[root_i[0] as f64, root_i[1] as f64]];
    if let Some(rec) = receiver {
        hint_pts.push(rec);
    }

    let mut retained: Option<Patch> = None;
    for padding in paddings {
        let Some(bounds) = path_bounds_f64(&hint_pts, padding).intersect(domain.bounds()) else {
            if retained.is_some() {
                break;
            }
            return Err(Unsuitable::new("lake would exceed its decoded survey"));
        };
        if bounds.h().max(bounds.w()) > MAX_BASIN_SPAN {
            if retained.is_some() {
                break;
            }
            return Err(Unsuitable::new("lake would exceed its decoded survey"));
        }
        let ground = match domain.window(bounds) {
            Ok(g) => g,
            Err(e) => {
                if retained.is_some() {
                    break;
                }
                return Err(e);
            }
        };
        let h = bounds.h();
        let w = bounds.w();
        let li = root_i[0] - bounds.i0;
        let lj = root_i[1] - bounds.j0;
        let mut seed_idx = 0usize;
        let mut floor = f32::INFINITY;
        for y in 0..h {
            let dy = y as i32 - li;
            if dy * dy > root_radius_sq {
                continue;
            }
            for x in 0..w {
                let dx = x as i32 - lj;
                if dy * dy + dx * dx <= root_radius_sq {
                    let v = ground[y * w + x];
                    if v < floor {
                        floor = v;
                        seed_idx = y * w + x;
                    }
                }
            }
        }
        if !floor.is_finite() {
            return Err(Unsuitable::new("no decoded terrain at the basin seed"));
        }
        let min_stage = ((floor as f64 + 0.6).ceil() as i32).max(1);
        let mut max_stage = ((floor as f64 + rise_cap).floor() as i32).min(MAX_LEVEL);
        let allowance = if receiver.is_some() { 7.0 } else { 2.0 };
        max_stage = max_stage.min(((stage_hint + allowance).floor() as i32).max(min_stage + 1));

        let mut targets = Vec::new();
        if let Some(rec) = receiver {
            let ri = rec[0].round() as i32 - bounds.i0;
            let rj = rec[1].round() as i32 - bounds.j0;
            if ri >= 0 && rj >= 0 && ri < h as i32 && rj < w as i32 {
                let thresh = (stage_hint - 1.25) as f32;
                for y in (ri - 10).max(0) as usize..=((ri + 10).min(h as i32 - 1)) as usize {
                    let dy = y as i32 - ri;
                    for x in (rj - 10).max(0) as usize..=((rj + 10).min(w as i32 - 1)) as usize {
                        let dx = x as i32 - rj;
                        if dy * dy + dx * dx <= 100 && ground[y * w + x] < thresh {
                            targets.push(y * w + x);
                        }
                    }
                }
            }
        }

        let Some((level, wet)) =
            enclosed_water(&ground, h, w, seed_idx, min_stage, max_stage, &targets)
        else {
            continue;
        };
        let wet_cnt = wet.iter().filter(|&&b| b).count();
        let area = wet_cnt as f64 * domain.blocks_per_pixel() * domain.blocks_per_pixel();
        let sub_sea: Vec<bool> = (0..h * w)
            .map(|idx| ground[idx] < -0.05 && !wet[idx])
            .collect();
        let sub_sea_dil = binary_dilation_faces(&sub_sea, h, w);
        let above_sea_edge = (0..h * w).any(|idx| wet[idx] && sub_sea_dil[idx]);
        let mut min_bed = f32::INFINITY;
        let (mut wi0, mut wj0, mut wi1, mut wj1) = (h, w, 0usize, 0usize);
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                if wet[idx] {
                    min_bed = min_bed.min(ground[idx]);
                    wi0 = wi0.min(y);
                    wi1 = wi1.max(y + 1);
                    wj0 = wj0.min(x);
                    wj1 = wj1.max(x + 1);
                }
            }
        }
        if area < min_area_blocks || above_sea_edge || (level as f32 - min_bed) < 1.8 {
            continue;
        }
        let tight = Bounds::new(
            bounds.i0 + wi0 as i32,
            bounds.j0 + wj0 as i32,
            bounds.i0 + wi1 as i32,
            bounds.j0 + wj1 as i32,
        );
        let th = tight.h();
        let tw = tight.w();
        let mut levels = vec![0i16; th * tw];
        let mut beds = vec![f32::INFINITY; th * tw];
        for y in 0..th {
            for x in 0..tw {
                let sidx = (wi0 + y) * w + (wj0 + x);
                if wet[sidx] {
                    levels[y * tw + x] = level as i16;
                    beds[y * tw + x] = ground[sidx];
                }
            }
        }
        retained = Some(Patch {
            bounds: tight,
            levels,
            beds,
            fills: None,
        });
        if level == max_stage {
            break;
        }
        let next_mask: Vec<bool> = ground.iter().map(|&g| g < level as f32 + 0.48).collect();
        let next_wet = binary_propagation_faces(&wet, &next_mask, h, w);
        if !touches_edge(&next_wet, h, w) {
            break;
        }
    }
    retained.ok_or_else(|| Unsuitable::new("no contained decoded lake stage"))
}

/// Snap a polyline endpoint onto a surveyed lake's real wet shoreline (`inland_decoded.shore_guide`).
pub fn shore_guide(
    lake: &Patch,
    guide: &[[f64; 2]],
    outlet: bool,
) -> std::result::Result<Vec<[f64; 2]>, Unsuitable> {
    let mut directed: Vec<[f64; 2]> = if outlet {
        guide.iter().rev().copied().collect()
    } else {
        guide.to_vec()
    };
    let samples = sample_polyline(&directed, 0.8);
    let mut first_wet = None;
    for (idx, &p) in samples.iter().enumerate() {
        if lake.covers(p) {
            first_wet = Some(idx);
            break;
        }
    }
    if let Some(hit) = first_wet {
        if hit == 0 {
            return Err(Unsuitable::new(
                "decoded reach anchor is already inside the receiving basin",
            ));
        }
        directed = samples[..=hit].to_vec();
    } else {
        // Nearest lake shore pixel within 75 px.
        let h = lake.bounds.h();
        let w = lake.bounds.w();
        let anchor = *directed.last().unwrap();
        let mut best_pt = None;
        let mut best_d2 = 75.0 * 75.0;
        for y in 0..h {
            for x in 0..w {
                if lake.levels[y * w + x] <= 0 {
                    continue;
                }
                let is_shore = y == 0
                    || y + 1 == h
                    || x == 0
                    || x + 1 == w
                    || lake.levels[(y - 1) * w + x] <= 0
                    || lake.levels[(y + 1) * w + x] <= 0
                    || lake.levels[y * w + x - 1] <= 0
                    || lake.levels[y * w + x + 1] <= 0;
                if is_shore {
                    let gi = (lake.bounds.i0 + y as i32) as f64;
                    let gj = (lake.bounds.j0 + x as i32) as f64;
                    let d2 = (gi - anchor[0]).powi(2) + (gj - anchor[1]).powi(2);
                    if d2 <= best_d2 {
                        best_d2 = d2;
                        best_pt = Some([gi, gj]);
                    }
                }
            }
        }
        let Some(pt) = best_pt else {
            return Err(Unsuitable::new(
                "decoded lake shore is too far from its coarse attachment",
            ));
        };
        *directed.last_mut().unwrap() = pt;
    }
    if outlet {
        directed.reverse();
    }
    Ok(directed)
}

/// Find nearest border-connected decoded ocean interior pixel (`diffusion_river_mouths.sea_anchor`).
pub fn sea_anchor<D: TerrainSource>(
    domain: &mut D,
    anchor: [f64; 2],
) -> std::result::Result<[f64; 2], Unsuitable> {
    let bpp = domain.blocks_per_pixel();
    for radius in [55.0_f64, 145.0, 290.0] {
        let pad = (radius / bpp).ceil() as i32;
        let Some(bounds) = path_bounds_f64(&[anchor], pad).intersect(domain.bounds()) else {
            break;
        };
        let ground = domain.window(bounds)?;
        let h = bounds.h();
        let w = bounds.w();
        let wet: Vec<bool> = ground.iter().map(|&v| v < -0.05).collect();
        let mut edge = vec![false; h * w];
        for y in 0..h {
            for x in 0..w {
                if (y == 0 || y + 1 == h || x == 0 || x + 1 == w) && wet[y * w + x] {
                    edge[y * w + x] = true;
                }
            }
        }
        let connected = binary_propagation_faces(&edge, &wet, h, w);
        let max3 = minmax_filter_2d(&ground, h, w, 3, true, Some(f32::INFINITY));
        let mut best_pt = None;
        let mut best_d2 = f64::INFINITY;
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                if connected[idx] && max3[idx] < -0.85 {
                    let gi = (bounds.i0 + y as i32) as f64;
                    let gj = (bounds.j0 + x as i32) as f64;
                    let d2 = (gi - anchor[0]).powi(2) + (gj - anchor[1]).powi(2);
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_pt = Some([gi, gj]);
                    }
                }
            }
        }
        if let Some(pt) = best_pt {
            return Ok(pt);
        }
    }
    Err(Unsuitable::new("no connected decoded sea near the ocean anchor"))
}

#[derive(Copy, Clone)]
struct DijkState {
    cost: f64,
    node: usize,
}
impl PartialEq for DijkState {
    fn eq(&self, other: &Self) -> bool {
        self.cost.to_bits() == other.cost.to_bits() && self.node == other.node
    }
}
impl Eq for DijkState {}
impl PartialOrd for DijkState {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for DijkState {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .cost
            .total_cmp(&self.cost)
            .then_with(|| other.node.cmp(&self.node))
    }
}

/// Direct implicit-grid 2D Dijkstra shortest path (`inland_decoded.search`).
/// Zero CSR matrix allocation — runs directly over the walkable 8-neighbor grid.
pub fn search(
    ground: &[f32],
    h: usize,
    w: usize,
    guide: &[[f64; 2]],
    allowed: &[bool],
    radius: f64,
    blocks_per_pixel: f64,
    max_slope: f64,
) -> std::result::Result<Vec<[i32; 2]>, Unsuitable> {
    search_profiled(
        ground, h, w, guide, allowed, radius, blocks_per_pixel, max_slope,
        &RouteProfile::default(),
    )
}

pub(super) fn search_profiled(
    ground: &[f32],
    h: usize,
    w: usize,
    guide: &[[f64; 2]],
    allowed: &[bool],
    radius: f64,
    blocks_per_pixel: f64,
    max_slope: f64,
    profile: &RouteProfile,
) -> std::result::Result<Vec<[i32; 2]>, Unsuitable> {
    let stride = if h * w <= MAX_GRAPH_NODES { 1 } else { 2 };
    let sh = h.div_ceil(stride);
    let sw = w.div_ceil(stride);
    let sn = sh * sw;
    let mut heights = vec![0.0_f32; sn];
    let mut allow_s = vec![false; sn];
    for sy in 0..sh {
        for sx in 0..sw {
            let src = (sy * stride) * w + (sx * stride);
            heights[sy * sw + sx] = ground[src];
            allow_s[sy * sw + sx] = allowed[src];
        }
    }

    let sampled = sample_polyline(guide, stride as f64 * 0.5);
    let mut outline = vec![false; sn];
    let mut samp_s = Vec::with_capacity(sampled.len());
    for &[gi, gj] in &sampled {
        let sy = ((gi / stride as f64).round() as isize).clamp(0, sh as isize - 1) as usize;
        let sx = ((gj / stride as f64).round() as isize).clamp(0, sw as isize - 1) as usize;
        outline[sy * sw + sx] = true;
        samp_s.push((sy, sx));
    }
    let (dev_s, _) = edt_2d(&outline, sh, sw);
    let mut walkable = vec![false; sn];
    let rad_s = (radius / stride as f64) as f32;
    for i in 0..sn {
        walkable[i] = heights[i].is_finite() && dev_s[i] <= rad_s && allow_s[i];
    }
    let start_rc = samp_s[0];
    let finish_rc = *samp_s.last().unwrap();
    let start = start_rc.0 * sw + start_rc.1;
    let finish = finish_rc.0 * sw + finish_rc.1;
    walkable[start] = heights[start].is_finite();
    walkable[finish] = heights[finish].is_finite();
    let count = walkable.iter().filter(|&&b| b).count();
    if count > MAX_GRAPH_NODES || !walkable[start] || !walkable[finish] {
        return Err(Unsuitable::new("decoded route exceeds its graph budget"));
    }

    let floor = minmax_filter_2d(&heights, sh, sw, 9, false, Some(f32::INFINITY));
    let mut node_price = vec![0.0_f64; sn];
    let inv_rad = stride as f64 / radius;
    for i in 0..sn {
        if walkable[i] {
            let dev_term = 0.75 * (dev_s[i] as f64 * inv_rad).powi(2);
            let rel = (heights[i] - floor[i]) as f64;
            let bank_term = 0.18 * (rel / 5.0).powi(2);
            node_price[i] = 1.0 + dev_term + bank_term;
        }
    }

    let descent_limit = max_slope.max(0.30);
    let step_scale = stride as f64 * blocks_per_pixel;
    let mut dist_arr = vec![f64::INFINITY; sn];
    let mut prev = vec![u32::MAX; sn];
    let mut heap = BinaryHeap::new();
    dist_arr[start] = 0.0;
    heap.push(DijkState {
        cost: 0.0,
        node: start,
    });

    let dijkstra = profile.scope("dijkstra", count);
    while let Some(DijkState { cost, node }) = heap.pop() {
        if node == finish {
            break;
        }
        if cost > dist_arr[node] {
            continue;
        }
        let y = (node / sw) as i32;
        let x = (node % sw) as i32;
        let h1 = heights[node] as f64;
        for &(dy, dx) in &OFFSETS_8 {
            let ny = y + dy;
            let nx = x + dx;
            if ny < 0 || ny >= sh as i32 || nx < 0 || nx >= sw as i32 {
                continue;
            }
            let nb = ny as usize * sw + nx as usize;
            if !walkable[nb] {
                continue;
            }
            let edge_dist = if dy != 0 && dx != 0 {
                std::f64::consts::SQRT_2 * step_scale
            } else {
                step_scale
            };
            let rise = heights[nb] as f64 - h1;
            let uphill = (rise - 0.2).max(0.0);
            let descent = (-rise - edge_dist * descent_limit).max(0.0);
            let w_cost =
                edge_dist * node_price[nb] + 2.5 * uphill * uphill + 1.4 * descent * descent;
            let next_cost = cost + w_cost;
            if next_cost < dist_arr[nb] {
                dist_arr[nb] = next_cost;
                prev[nb] = node as u32;
                heap.push(DijkState {
                    cost: next_cost,
                    node: nb,
                });
            }
        }
    }

    drop(dijkstra);
    if !dist_arr[finish].is_finite() {
        return Err(Unsuitable::new("no decoded route between the anchors"));
    }
    let mut rev_nodes = Vec::new();
    let mut cur = finish;
    rev_nodes.push(cur);
    while cur != start {
        let p = prev[cur];
        if p == u32::MAX {
            return Err(Unsuitable::new("no decoded route between the anchors"));
        }
        cur = p as usize;
        rev_nodes.push(cur);
    }
    rev_nodes.reverse();

    let mut pts = Vec::with_capacity(rev_nodes.len() + 2);
    pts.push([guide[0][0].round() as i32, guide[0][1].round() as i32]);
    for nidx in rev_nodes {
        pts.push([(nidx / sw * stride) as i32, (nidx % sw * stride) as i32]);
    }
    let last_g = *guide.last().unwrap();
    pts.push([last_g[0].round() as i32, last_g[1].round() as i32]);
    Ok(pts)
}

/// Resolve diagonal steps to 4-connected face neighbors and remove loops (`inland_decoded.native_path`).
pub fn native_path(
    route: &[[f64; 2]],
    ground: &[f32],
    allowed: &[bool],
    h: usize,
    w: usize,
) -> std::result::Result<Vec<[i32; 2]>, Unsuitable> {
    let sampled = sample_polyline(route, 0.5);
    if sampled.is_empty() {
        return Err(Unsuitable::new("empty route"));
    }
    let first = [sampled[0][0].round() as i32, sampled[0][1].round() as i32];
    let mut chain = vec![first];
    let in_bounds = |p: [i32; 2]| p[0] >= 0 && p[1] >= 0 && p[0] < h as i32 && p[1] < w as i32;
    let score_side = |p: [i32; 2]| -> (bool, f32) {
        if !in_bounds(p) {
            return (true, f32::INFINITY);
        }
        let idx = p[0] as usize * w + p[1] as usize;
        (!allowed[idx], ground[idx])
    };
    for &[ri, rj] in &sampled[1..] {
        let pt = [ri.round() as i32, rj.round() as i32];
        let prev = *chain.last().unwrap();
        if pt == prev {
            continue;
        }
        if pt[0] != prev[0] && pt[1] != prev[1] {
            let a = [pt[0], prev[1]];
            let b = [prev[0], pt[1]];
            let sa = score_side(a);
            let sb = score_side(b);
            let choice = if sa.0 != sb.0 {
                if !sa.0 { a } else { b }
            } else if sa.1 <= sb.1 {
                a
            } else {
                b
            };
            chain.push(choice);
        }
        chain.push(pt);
    }

    // Erase loops cleanly.
    let mut unique: Vec<[i32; 2]> = Vec::with_capacity(chain.len());
    let mut positions: HashMap<[i32; 2], usize> = HashMap::with_capacity(chain.len());
    for pt in chain {
        if let Some(&pos) = positions.get(&pt) {
            for dropped in unique.drain(pos + 1..) {
                positions.remove(&dropped);
            }
        } else {
            positions.insert(pt, unique.len());
            unique.push(pt);
        }
    }
    if unique.len() < 2
        || unique.iter().any(|&p| {
            !in_bounds(p) || !ground[p[0] as usize * w + p[1] as usize].is_finite()
        })
    {
        return Err(Unsuitable::new(
            "decoded native route runs outside its terrain window",
        ));
    }
    let _ = FACES_4;
    Ok(unique)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dijkstra_search_follows_valley_floor() {
        // 32x32 grid: high hills (50) everywhere except a winding low valley (5) from (2,2) to (29,29).
        let (h, w) = (32, 32);
        let mut ground = vec![50.0_f32; h * w];
        for k in 2..30 {
            let j = if k < 16 { 2 + (k - 2) / 2 } else { 9 + (k - 16) * 20 / 13 };
            for dj in -1..=1isize {
                let jj = (j as isize + dj).clamp(0, w as isize - 1) as usize;
                ground[k * w + jj] = 5.0;
            }
        }
        let allowed = vec![true; h * w];
        let guide = vec![[2.0, 2.0], [29.0, 29.0]];
        let raw = search(&ground, h, w, &guide, &allowed, 24.0, 2.7, 1.0).unwrap();
        let raw_f: Vec<[f64; 2]> = raw.iter().map(|p| [p[0] as f64, p[1] as f64]).collect();
        let path = native_path(&raw_f, &ground, &allowed, h, w).unwrap();
        assert_eq!(path[0], [2, 2]);
        assert_eq!(*path.last().unwrap(), [29, 29]);
        // Every consecutive pair must be strictly 4-connected!
        for pair in path.windows(2) {
            assert_eq!((pair[1][0] - pair[0][0]).abs() + (pair[1][1] - pair[0][1]).abs(), 1);
        }
        // Almost all pixels should sit in the valley (height 5) rather than crossing the ridge (50).
        let avg_h: f32 = path
            .iter()
            .map(|p| ground[p[0] as usize * w + p[1] as usize])
            .sum::<f32>()
            / path.len() as f32;
        assert!(avg_h < 10.0, "avg_h={avg_h}");
    }
}
