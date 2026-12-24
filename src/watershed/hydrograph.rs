//! Connected water footprints, profile grading, bank bevels, and `Hydrograph`
//! 64×64 projection tile storage. Direct Rust port of `inland_profile.py`.
use super::{Bounds, PATCH_PX, Unsuitable, edt_2d};
use anyhow::{Result, bail};
use std::collections::HashMap;
use std::sync::Arc;

pub const MAX_LEVEL: i32 = i16::MAX as i32;
pub type LakeSurvey = [i32; 7]; // [i0, j0, i1, j1, seed_i, seed_j, stage]

#[derive(Clone)]
pub struct Patch {
    pub bounds: Bounds,
    pub levels: Vec<i16>,       // h * w, 0 = dry, >0 = water stage
    pub beds: Vec<f32>,         // h * w, +inf = untouched natural ground (in block offsets)
    pub fills: Option<Vec<f32>>, // optional h * w, -inf = untouched
}

impl Patch {
    pub fn empty(bounds: Bounds) -> Self {
        let n = bounds.area();
        Self {
            bounds,
            levels: vec![0; n],
            beds: vec![f32::INFINITY; n],
            fills: None,
        }
    }

    pub fn max_level(&self) -> i32 {
        self.levels.iter().copied().max().unwrap_or(0) as i32
    }

    pub fn covers(&self, point: [f64; 2]) -> bool {
        let li = point[0].round() as i32 - self.bounds.i0;
        let lj = point[1].round() as i32 - self.bounds.j0;
        let h = self.bounds.h() as i32;
        let w = self.bounds.w() as i32;
        li >= 0
            && lj >= 0
            && li < h
            && lj < w
            && self.levels[li as usize * self.bounds.w() + lj as usize] > 0
    }
}

/// Highest non-increasing, slope-limited integer profile under local bed ceilings
/// (exact port of `inland_profile.constrain_reach`).
#[allow(clippy::too_many_arguments)]
pub fn constrain_reach(
    ground: &[f64],
    ceiling: &[f64],
    distances_px: &[f64],
    upstream: Option<i32>,
    downstream: Option<i32>,
    blocks_per_pixel: f64,
    max_slope: f64,
    max_cut: f64,
    max_drown: f64,
    diagnostics: bool,
) -> Result<Vec<i32>, Unsuitable> {
    let n = ceiling.len();
    if n == 0 {
        return Err(Unsuitable::new("empty reach"));
    }
    let mut cap = ceiling.to_vec();
    if let Some(u) = upstream {
        cap[0] = u as f64;
    }
    if let Some(d) = downstream {
        cap[n - 1] = d as f64;
    }
    let slope = (max_slope * blocks_per_pixel).max(0.1);

    // Forward cumulative min (monotone non-increasing).
    let mut levels = vec![0.0_f64; n];
    let mut run = f64::INFINITY;
    for i in 0..n {
        run = run.min(cap[i]);
        levels[i] = run;
    }
    // Backward slope-limited cumulative min.
    let mut back = f64::INFINITY;
    for i in (0..n).rev() {
        let shifted = levels[i] + distances_px[i] * slope;
        back = back.min(shifted);
        levels[i] = (back - distances_px[i] * slope + 0.5).floor();
    }

    let out: Vec<i32> = levels.iter().map(|&v| v as i32).collect();
    if let Some(req) = upstream
        && out[0] != req
    {
        return Err(if diagnostics {
            Unsuitable::profile_mismatch("decoded grade cannot meet a fixed water level", 0)
        } else {
            Unsuitable::new("decoded grade cannot meet a fixed water level")
        });
    }
    if let Some(req) = downstream
        && out[n - 1] != req
    {
        return Err(if diagnostics {
            Unsuitable::profile_mismatch("decoded grade cannot meet a fixed water level", n - 1)
        } else {
            Unsuitable::new("decoded grade cannot meet a fixed water level")
        });
    }

    let cut_limit = (max_cut - 2.0).max(1.0);
    let drown_limit = max_drown.max(1.0);
    let mut worst_cut = (0usize, f64::NEG_INFINITY);
    let mut worst_drown = (0usize, f64::NEG_INFINITY);
    for i in 1..n.saturating_sub(1) {
        let delta = ground[i] - out[i] as f64;
        if delta > worst_cut.1 {
            worst_cut = (i, delta);
        }
        if -delta > worst_drown.1 {
            worst_drown = (i, -delta);
        }
    }
    if worst_cut.1 > cut_limit || worst_drown.1 > drown_limit {
        if diagnostics {
            if worst_cut.1 > cut_limit {
                return Err(Unsuitable::profile_mismatch(
                    "decoded reach requires a deep cut",
                    worst_cut.0,
                ));
            }
            return Err(Unsuitable::profile_mismatch(
                "decoded reach would drown a low crossing",
                worst_drown.0,
            ));
        }
        return Err(Unsuitable::new(
            "decoded reach would require a deep cut or drown a low crossing",
        ));
    }
    Ok(out)
}

/// Bevel steep excavated banks around wet channels (`inland_profile.grade_banks`).
#[allow(clippy::too_many_arguments)]
pub fn grade_banks(
    ground: &[f32],
    bed: &mut [f32],
    wet: &[bool],
    surface: &[i32],
    fixed: &[bool],
    h: usize,
    w: usize,
    blocks_per_pixel: f64,
    bank_width: f64,
    bank_slope: f64,
) {
    if bank_width <= 0.0 {
        return;
    }
    let n = h * w;
    let channel_wet: Vec<bool> = (0..n)
        .map(|i| wet[i] && !fixed[i] && surface[i] > 0)
        .collect();
    if !channel_wet.iter().any(|&v| v) {
        return;
    }
    let (dist_px, nearest) = edt_2d(&channel_wet, h, w);
    let has_fixed = fixed.iter().any(|&v| v);
    let lake_dist_px = has_fixed.then(|| edt_2d(fixed, h, w).0);

    let bpp = blocks_per_pixel as f32;
    let bw = bank_width as f32;
    let bs = bank_slope as f32;
    let bw_feather = (0.45 * bw).max(1e-6);

    for i in 0..n {
        let dist = dist_px[i] * bpp;
        if wet[i] || fixed[i] || !ground[i].is_finite() || dist <= 0.0 || dist > bw {
            continue;
        }
        let g = ground[i];
        let shore_stage = surface[nearest[i] as usize] as f32;
        let bevel = shore_stage + (0.55 + bs * dist).max(0.95);
        let t = ((dist - 0.55 * bw) / bw_feather).clamp(0.0, 1.0);
        let feather = 1.0 - t * t * (3.0 - 2.0 * t);
        let mut land_fade = ((g - 0.5) / 2.5).clamp(0.0, 1.0);
        if let Some(ld) = &lake_dist_px {
            land_fade *= (ld[i] * bpp / 12.0).clamp(0.0, 1.0);
        }
        let cut = g.min(bevel) - g;
        let graded = g + cut * feather * land_fade;
        if graded < g - 1e-3 {
            bed[i] = bed[i].min(graded);
        }
    }
}

/// Atomic 64×64 tile hydrograph (`inland_profile.Hydrograph`).
/// Uses `Arc<Patch>` so staging a candidate river only clones the few tiles it touches.
#[derive(Clone, Default)]
pub struct Hydrograph {
    pub patches: HashMap<(i32, i32), Arc<Patch>>,
    pub lakes: Vec<(LakeSurvey, Vec<bool>)>,
}

impl Hydrograph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn level_at(&self, i: i32, j: i32) -> i32 {
        let key = (i.div_euclid(PATCH_PX), j.div_euclid(PATCH_PX));
        let Some(patch) = self.patches.get(&key) else {
            return 0;
        };
        let li = i.rem_euclid(PATCH_PX) as usize;
        let lj = j.rem_euclid(PATCH_PX) as usize;
        patch.levels[li * PATCH_PX as usize + lj] as i32
    }

    pub fn find_confluence(
        &self,
        path: &[[i32; 2]],
        ignore_patch: Option<&Patch>,
    ) -> Option<(usize, i32)> {
        if self.patches.is_empty() || path.is_empty() {
            return None;
        }
        let ignored = |i: i32, j: i32| -> bool {
            let Some(p) = ignore_patch else {
                return false;
            };
            let li = i - p.bounds.i0;
            let lj = j - p.bounds.j0;
            li >= 0
                && lj >= 0
                && li < p.bounds.h() as i32
                && lj < p.bounds.w() as i32
                && p.levels[li as usize * p.bounds.w() + lj as usize] > 0
        };
        for (idx, &[i, j]) in path.iter().enumerate() {
            if ignored(i, j) {
                continue;
            }
            let here = self.level_at(i, j);
            if here > 0 {
                return Some((idx, here));
            }
            let mut min_nb = i32::MAX;
            for (di, dj) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                if !ignored(i + di, j + dj) {
                    let lvl = self.level_at(i + di, j + dj);
                    if lvl > 0 && lvl < min_nb {
                        min_nb = lvl;
                    }
                }
            }
            if min_nb < i32::MAX {
                return Some((idx, min_nb));
            }
        }
        None
    }

    /// Atomically stage and validate `patches` against all existing tiles + 8-neighbor `max_step`.
    pub fn admit(&mut self, patches: &[Patch], max_step: i32) -> Result<bool, Unsuitable> {
        let step = max_step.max(1);
        let psize = PATCH_PX as usize;
        let mut pending: HashMap<(i32, i32), Patch> = HashMap::new();
        let mut adds_water = false;

        for patch in patches {
            for key in patch.bounds.tile_keys(PATCH_PX) {
                let tbounds = Bounds::tile_bounds(key, PATCH_PX);
                let Some(win) = tbounds.intersect(patch.bounds) else {
                    continue;
                };
                let wh = win.h();
                let ww = win.w();
                let sw = patch.bounds.w();
                let s_i0 = (win.i0 - patch.bounds.i0) as usize;
                let s_j0 = (win.j0 - patch.bounds.j0) as usize;

                let mut has_any = false;
                'scan: for di in 0..wh {
                    let srow = (s_i0 + di) * sw + s_j0;
                    for dj in 0..ww {
                        if patch.levels[srow + dj] != 0
                            || patch.beds[srow + dj].is_finite()
                            || patch
                                .fills
                                .as_ref()
                                .is_some_and(|f| f[srow + dj].is_finite())
                        {
                            has_any = true;
                            break 'scan;
                        }
                    }
                }
                if !has_any {
                    continue;
                }

                let target = pending.entry(key).or_insert_with(|| {
                    self.patches
                        .get(&key)
                        .map(|p| (**p).clone())
                        .unwrap_or_else(|| Patch::empty(tbounds))
                });
                let d_i0 = (win.i0 - tbounds.i0) as usize;
                let d_j0 = (win.j0 - tbounds.j0) as usize;
                if patch.fills.is_some() && target.fills.is_none() {
                    target.fills = Some(vec![f32::NEG_INFINITY; psize * psize]);
                }

                for di in 0..wh {
                    let srow = (s_i0 + di) * sw + s_j0;
                    let drow = (d_i0 + di) * psize + d_j0;
                    for dj in 0..ww {
                        let sl = patch.levels[srow + dj];
                        let dl = target.levels[drow + dj];
                        if dl > 0 && sl > 0 && dl != sl {
                            return Err(Unsuitable::new(
                                "decoded water footprints overlap at different stages",
                            ));
                        }
                        if dl == 0 && sl > 0 {
                            adds_water = true;
                        }
                        if sl > dl {
                            target.levels[drow + dj] = sl;
                        }
                        let sb = patch.beds[srow + dj];
                        if sb < target.beds[drow + dj] {
                            target.beds[drow + dj] = sb;
                        }
                        if let (Some(sf), Some(df)) = (&patch.fills, &mut target.fills) {
                            let fv = sf[srow + dj];
                            if fv > df[drow + dj] {
                                df[drow + dj] = fv;
                            }
                        }
                    }
                }
            }
        }

        // Validate 8-neighbor stage step <= max_step across staged + existing tile boundaries.
        let side = psize + 2;
        let mut stage = vec![0i16; side * side];
        for (&key, patch) in &pending {
            stage.fill(0);
            let b = patch.bounds.nearby(1);
            for other_key in b.tile_keys(PATCH_PX) {
                let other: &Patch = if let Some(p) = pending.get(&other_key) {
                    p
                } else if let Some(p) = self.patches.get(&other_key) {
                    p
                } else {
                    continue;
                };
                let Some(win) = b.intersect(other.bounds) else {
                    continue;
                };
                let wh = win.h();
                let ww = win.w();
                let s_i0 = (win.i0 - other.bounds.i0) as usize;
                let s_j0 = (win.j0 - other.bounds.j0) as usize;
                let d_i0 = (win.i0 - b.i0) as usize;
                let d_j0 = (win.j0 - b.j0) as usize;
                for di in 0..wh {
                    let srow = (s_i0 + di) * psize + s_j0;
                    let drow = (d_i0 + di) * side + d_j0;
                    stage[drow..drow + ww].copy_from_slice(&other.levels[srow..srow + ww]);
                }
            }
            for y in 0..side {
                for x in 0..side {
                    let a = stage[y * side + x] as i32;
                    if a <= 0 {
                        continue;
                    }
                    for (dy, dx) in [(1isize, 0isize), (0, 1), (1, 1), (1, -1)] {
                        let ny = y as isize + dy;
                        let nx = x as isize + dx;
                        if ny >= 0 && ny < side as isize && nx >= 0 && nx < side as isize {
                            let c = stage[ny as usize * side + nx as usize] as i32;
                            if c > 0 && (a - c).abs() > step {
                                return Err(Unsuitable::new(format!(
                                    "decoded water wall at projection tile {key:?}"
                                )));
                            }
                        }
                    }
                }
            }
        }

        if adds_water {
            for (k, v) in pending {
                self.patches.insert(k, Arc::new(v));
            }
        }
        Ok(adds_water)
    }

    pub fn project(
        &self,
        bounds: Bounds,
        elevation: &mut [f32],
        water: &mut [i16],
        vertical_mpb: f32,
    ) {
        let bw = bounds.w();
        let psize = PATCH_PX as usize;
        for key in bounds.tile_keys(PATCH_PX) {
            let Some(patch) = self.patches.get(&key) else {
                continue;
            };
            let Some(win) = patch.bounds.intersect(bounds) else {
                continue;
            };
            let wh = win.h();
            let ww = win.w();
            let s_i0 = (win.i0 - patch.bounds.i0) as usize;
            let s_j0 = (win.j0 - patch.bounds.j0) as usize;
            let d_i0 = (win.i0 - bounds.i0) as usize;
            let d_j0 = (win.j0 - bounds.j0) as usize;
            for di in 0..wh {
                let srow = (s_i0 + di) * psize + s_j0;
                let drow = (d_i0 + di) * bw + d_j0;
                for dj in 0..ww {
                    let lvl = patch.levels[srow + dj];
                    if lvl != 0 {
                        water[drow + dj] = lvl;
                    }
                    if let Some(fills) = &patch.fills {
                        let fv = fills[srow + dj] * vertical_mpb;
                        if fv > elevation[drow + dj] {
                            elevation[drow + dj] = fv;
                        }
                    }
                    let bv = patch.beds[srow + dj] * vertical_mpb;
                    if bv < elevation[drow + dj] {
                        elevation[drow + dj] = bv;
                    }
                }
            }
        }
    }

    pub fn record_lakes(&mut self, accepted: &[Patch]) {
        let mut seen: HashMap<LakeSurvey, Vec<bool>> = HashMap::new();
        let mut order: Vec<LakeSurvey> = Vec::new();
        for lake in accepted {
            let (mut best_idx, mut best_bed) = (0usize, f32::INFINITY);
            for (idx, &b) in lake.beds.iter().enumerate() {
                if b < best_bed {
                    best_bed = b;
                    best_idx = idx;
                }
            }
            let w = lake.bounds.w();
            let si = lake.bounds.i0 + (best_idx / w) as i32;
            let sj = lake.bounds.j0 + (best_idx % w) as i32;
            let key: LakeSurvey = [
                lake.bounds.i0,
                lake.bounds.j0,
                lake.bounds.i1,
                lake.bounds.j1,
                si,
                sj,
                lake.max_level(),
            ];
            if let std::collections::hash_map::Entry::Vacant(e) = seen.entry(key) {
                e.insert(lake.levels.iter().map(|&v| v > 0).collect());
                order.push(key);
            }
        }
        self.lakes = order
            .into_iter()
            .map(|k| {
                let mask = seen.remove(&k).unwrap();
                (k, mask)
            })
            .collect();
    }

    pub fn project_lakes(&self, bounds: Bounds, water: &mut [i16], apron: i32) -> Vec<LakeSurvey> {
        let bw = bounds.w();
        let mut surveys = Vec::new();
        for (survey, mask) in &self.lakes {
            let lb = Bounds::new(survey[0], survey[1], survey[2], survey[3]);
            if bounds.intersect(lb.nearby(apron)).is_none() {
                continue;
            }
            surveys.push(*survey);
            if let Some(win) = bounds.intersect(lb) {
                let wh = win.h();
                let ww = win.w();
                let lw = lb.w();
                let s_i0 = (win.i0 - lb.i0) as usize;
                let s_j0 = (win.j0 - lb.j0) as usize;
                let d_i0 = (win.i0 - bounds.i0) as usize;
                let d_j0 = (win.j0 - bounds.j0) as usize;
                let neg_stage = -(survey[6] as i16);
                for di in 0..wh {
                    let srow = (s_i0 + di) * lw + s_j0;
                    let drow = (d_i0 + di) * bw + d_j0;
                    for dj in 0..ww {
                        if mask[srow + dj] {
                            water[drow + dj] = neg_stage;
                        }
                    }
                }
            }
        }
        surveys
    }

    pub fn memory_bytes(&self) -> usize {
        let patch_bytes: usize = self
            .patches
            .values()
            .map(|p| {
                p.levels.len() * 2
                    + p.beds.len() * 4
                    + p.fills.as_ref().map_or(0, |f| f.len() * 4)
            })
            .sum();
        let lake_bytes: usize = self.lakes.iter().map(|(_, m)| m.len()).sum();
        patch_bytes + lake_bytes
    }

    pub fn freeze(&self) -> FrozenHydrograph {
        let patches = self
            .patches
            .iter()
            .map(|(&k, p)| (k, CompactPatch::from_patch(p)))
            .collect();
        FrozenHydrograph {
            patches,
            lakes: self.lakes.clone(),
        }
    }
}

/// Sparse compact representation of a finalized 64×64 `Patch` for long-lived RAM caching,
/// fast `/terrain` projection, and compact zero-dep `.plan` disk persistence.
#[derive(Clone)]
pub struct CompactPatch {
    pub bounds: Bounds,
    pub levels: Vec<(u16, i16)>,
    pub beds: Vec<(u16, f32)>,
    pub fills: Vec<(u16, f32)>,
}

impl CompactPatch {
    pub fn from_patch(patch: &Patch) -> Self {
        let mut levels = Vec::new();
        for (i, &l) in patch.levels.iter().enumerate() {
            if l != 0 {
                levels.push((i as u16, l));
            }
        }
        let mut beds = Vec::new();
        for (i, &b) in patch.beds.iter().enumerate() {
            if b.is_finite() {
                beds.push((i as u16, b));
            }
        }
        let mut fills = Vec::new();
        if let Some(fs) = &patch.fills {
            for (i, &f) in fs.iter().enumerate() {
                if f.is_finite() {
                    fills.push((i as u16, f));
                }
            }
        }
        Self {
            bounds: patch.bounds,
            levels,
            beds,
            fills,
        }
    }

    pub fn memory_bytes(&self) -> usize {
        self.levels.len() * 4 + self.beds.len() * 6 + self.fills.len() * 6 + 32
    }

    pub fn write_to(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&(self.levels.len() as u16).to_le_bytes());
        out.extend_from_slice(&(self.beds.len() as u16).to_le_bytes());
        out.extend_from_slice(&(self.fills.len() as u16).to_le_bytes());
        for &(idx, lvl) in &self.levels {
            out.extend_from_slice(&idx.to_le_bytes());
            out.extend_from_slice(&lvl.to_le_bytes());
        }
        for &(idx, b) in &self.beds {
            out.extend_from_slice(&idx.to_le_bytes());
            out.extend_from_slice(&b.to_le_bytes());
        }
        for &(idx, f) in &self.fills {
            out.extend_from_slice(&idx.to_le_bytes());
            out.extend_from_slice(&f.to_le_bytes());
        }
    }

    pub fn read_from(key: (i32, i32), cur: &mut &[u8]) -> Result<Self> {
        let nl = read_u16(cur)? as usize;
        let nb = read_u16(cur)? as usize;
        let nf = read_u16(cur)? as usize;
        let cap = (PATCH_PX * PATCH_PX) as usize;
        if nl > cap || nb > cap || nf > cap {
            bail!("corrupt compact patch counts");
        }
        let mut levels = Vec::with_capacity(nl);
        for _ in 0..nl {
            let idx = read_u16(cur)?;
            let lvl = read_i16(cur)?;
            if (idx as usize) >= cap {
                bail!("corrupt patch level index");
            }
            levels.push((idx, lvl));
        }
        let mut beds = Vec::with_capacity(nb);
        for _ in 0..nb {
            let idx = read_u16(cur)?;
            let b = read_f32(cur)?;
            if (idx as usize) >= cap {
                bail!("corrupt patch bed index");
            }
            beds.push((idx, b));
        }
        let mut fills = Vec::with_capacity(nf);
        for _ in 0..nf {
            let idx = read_u16(cur)?;
            let f = read_f32(cur)?;
            if (idx as usize) >= cap {
                bail!("corrupt patch fill index");
            }
            fills.push((idx, f));
        }
        Ok(Self {
            bounds: Bounds::tile_bounds(key, PATCH_PX),
            levels,
            beds,
            fills,
        })
    }
}

/// Finalized continent hydrograph stored in compact sparse form.
#[derive(Clone, Default)]
pub struct FrozenHydrograph {
    pub patches: HashMap<(i32, i32), CompactPatch>,
    pub lakes: Vec<(LakeSurvey, Vec<bool>)>,
}

impl FrozenHydrograph {
    pub fn project(
        &self,
        bounds: Bounds,
        elevation: &mut [f32],
        water: &mut [i16],
        vertical_mpb: f32,
    ) {
        let bw = bounds.w();
        let psize = PATCH_PX as usize;
        for key in bounds.tile_keys(PATCH_PX) {
            let Some(patch) = self.patches.get(&key) else {
                continue;
            };
            let pi0 = patch.bounds.i0;
            let pj0 = patch.bounds.j0;
            for &(idx, lvl) in &patch.levels {
                let gi = pi0 + (idx as usize / psize) as i32;
                let gj = pj0 + (idx as usize % psize) as i32;
                if gi >= bounds.i0 && gi < bounds.i1 && gj >= bounds.j0 && gj < bounds.j1 {
                    let di = (gi - bounds.i0) as usize;
                    let dj = (gj - bounds.j0) as usize;
                    water[di * bw + dj] = lvl;
                }
            }
            for &(idx, fv) in &patch.fills {
                let gi = pi0 + (idx as usize / psize) as i32;
                let gj = pj0 + (idx as usize % psize) as i32;
                if gi >= bounds.i0 && gi < bounds.i1 && gj >= bounds.j0 && gj < bounds.j1 {
                    let di = (gi - bounds.i0) as usize;
                    let dj = (gj - bounds.j0) as usize;
                    let val = fv * vertical_mpb;
                    if val > elevation[di * bw + dj] {
                        elevation[di * bw + dj] = val;
                    }
                }
            }
            for &(idx, bv) in &patch.beds {
                let gi = pi0 + (idx as usize / psize) as i32;
                let gj = pj0 + (idx as usize % psize) as i32;
                if gi >= bounds.i0 && gi < bounds.i1 && gj >= bounds.j0 && gj < bounds.j1 {
                    let di = (gi - bounds.i0) as usize;
                    let dj = (gj - bounds.j0) as usize;
                    let val = bv * vertical_mpb;
                    if val < elevation[di * bw + dj] {
                        elevation[di * bw + dj] = val;
                    }
                }
            }
        }
    }

    pub fn project_lakes(&self, bounds: Bounds, water: &mut [i16], apron: i32) -> Vec<LakeSurvey> {
        let bw = bounds.w();
        let mut surveys = Vec::new();
        for (survey, mask) in &self.lakes {
            let lb = Bounds::new(survey[0], survey[1], survey[2], survey[3]);
            if bounds.intersect(lb.nearby(apron)).is_none() {
                continue;
            }
            surveys.push(*survey);
            if let Some(win) = bounds.intersect(lb) {
                let wh = win.h();
                let ww = win.w();
                let lw = lb.w();
                let s_i0 = (win.i0 - lb.i0) as usize;
                let s_j0 = (win.j0 - lb.j0) as usize;
                let d_i0 = (win.i0 - bounds.i0) as usize;
                let d_j0 = (win.j0 - bounds.j0) as usize;
                let neg_stage = -(survey[6] as i16);
                for di in 0..wh {
                    let srow = (s_i0 + di) * lw + s_j0;
                    let drow = (d_i0 + di) * bw + d_j0;
                    for dj in 0..ww {
                        if mask[srow + dj] {
                            water[drow + dj] = neg_stage;
                        }
                    }
                }
            }
        }
        surveys
    }

    pub fn memory_bytes(&self) -> usize {
        let patch_bytes: usize = self.patches.values().map(CompactPatch::memory_bytes).sum();
        let lake_bytes: usize = self.lakes.iter().map(|(_, m)| m.len()).sum();
        patch_bytes + lake_bytes
    }

    pub fn write_to(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&(self.patches.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.lakes.len() as u32).to_le_bytes());
        let mut keys: Vec<(i32, i32)> = self.patches.keys().copied().collect();
        keys.sort_unstable();
        for key in keys {
            out.extend_from_slice(&key.0.to_le_bytes());
            out.extend_from_slice(&key.1.to_le_bytes());
            self.patches[&key].write_to(out);
        }
        for (survey, mask) in &self.lakes {
            for &v in survey {
                out.extend_from_slice(&v.to_le_bytes());
            }
            let nbytes = mask.len().div_ceil(8);
            let start = out.len();
            out.resize(start + nbytes, 0);
            for (idx, &bit) in mask.iter().enumerate() {
                if bit {
                    out[start + idx / 8] |= 1u8 << (idx % 8);
                }
            }
        }
    }

    pub fn read_from(cur: &mut &[u8]) -> Result<Self> {
        let np = read_u32(cur)? as usize;
        let nl = read_u32(cur)? as usize;
        if np > 2_000_000 || nl > 100_000 {
            bail!("corrupt hydrograph counts");
        }
        let mut patches = HashMap::with_capacity(np);
        for _ in 0..np {
            let ki = read_i32(cur)?;
            let kj = read_i32(cur)?;
            patches.insert((ki, kj), CompactPatch::read_from((ki, kj), cur)?);
        }
        let mut lakes = Vec::with_capacity(nl);
        for _ in 0..nl {
            let mut survey = [0i32; 7];
            for slot in &mut survey {
                *slot = read_i32(cur)?;
            }
            let h = survey[2] - survey[0];
            let w = survey[3] - survey[1];
            if h <= 0 || w <= 0 || (h as i64) * (w as i64) > (128 << 20) {
                bail!("invalid lake survey bounds");
            }
            let area = (h * w) as usize;
            let nbytes = area.div_ceil(8);
            if cur.len() < nbytes {
                bail!("truncated lake mask");
            }
            let bytes = &cur[..nbytes];
            *cur = &cur[nbytes..];
            let mut mask = vec![false; area];
            for (idx, slot) in mask.iter_mut().enumerate() {
                *slot = (bytes[idx / 8] & (1u8 << (idx % 8))) != 0;
            }
            lakes.push((survey, mask));
        }
        Ok(Self { patches, lakes })
    }
}

fn read_u16(cur: &mut &[u8]) -> Result<u16> {
    if cur.len() < 2 {
        bail!("unexpected EOF");
    }
    let v = u16::from_le_bytes(cur[..2].try_into().unwrap());
    *cur = &cur[2..];
    Ok(v)
}

fn read_i16(cur: &mut &[u8]) -> Result<i16> {
    if cur.len() < 2 {
        bail!("unexpected EOF");
    }
    let v = i16::from_le_bytes(cur[..2].try_into().unwrap());
    *cur = &cur[2..];
    Ok(v)
}

fn read_u32(cur: &mut &[u8]) -> Result<u32> {
    if cur.len() < 4 {
        bail!("unexpected EOF");
    }
    let v = u32::from_le_bytes(cur[..4].try_into().unwrap());
    *cur = &cur[4..];
    Ok(v)
}

fn read_i32(cur: &mut &[u8]) -> Result<i32> {
    if cur.len() < 4 {
        bail!("unexpected EOF");
    }
    let v = i32::from_le_bytes(cur[..4].try_into().unwrap());
    *cur = &cur[4..];
    Ok(v)
}

fn read_f32(cur: &mut &[u8]) -> Result<f32> {
    if cur.len() < 4 {
        bail!("unexpected EOF");
    }
    let v = f32::from_le_bytes(cur[..4].try_into().unwrap());
    *cur = &cur[4..];
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hydrograph_admit_rejects_wall_across_tile_seam() {
        let mut g = Hydrograph::new();
        let p1 = Patch {
            bounds: Bounds::new(63, 10, 64, 11),
            levels: vec![10],
            beds: vec![8.0],
            fills: None,
        };
        assert!(g.admit(&[p1], 1).unwrap());
        let p2 = Patch {
            bounds: Bounds::new(64, 10, 65, 11),
            levels: vec![14], // jump of 4 > max_step=1 across 64-tile boundary!
            beds: vec![12.0],
            fills: None,
        };
        assert!(g.admit(&[p2], 1).is_err());
        let p3 = Patch {
            bounds: Bounds::new(64, 10, 65, 11),
            levels: vec![11], // jump of 1 <= max_step=1
            beds: vec![9.0],
            fills: None,
        };
        assert!(g.admit(&[p3], 1).unwrap());
    }
}
