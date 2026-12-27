//! Physical river corridor tracing, profile grading, morphology classification,
//! meanders, dry-valley terracing, distributary mouths, and multi-leg refinement.
//! Direct Rust port of `diffusion_river_corridor.py`, `morphology.py`,
//! `diffusion_river_bends.py`, `diffusion_river_mouths.py::fan/carve`, and
//! `diffusion_river_network.py::_legs/_refine` (for `continental-v2`).
use super::{
    Bounds, COARSE_PX, DECODE_PX, LATENT_SCALE, PATCH_PX, Rng, Settings, Unsuitable,
    binary_dilation_box, binary_dilation_faces_iters, binary_propagation_faces,
    decoded::{
        TerrainSource, native_path, path_bounds_f64, path_bounds_i32, sample_polyline, sea_anchor,
        search_profiled, shore_guide, survey_lake,
    },
    drainage::{Drainage, Route, RouteEnd},
    edt_2d, gaussian_filter_1d,
    hydrograph::{Hydrograph, Patch, constrain_reach, grade_banks},
    label_components_4, minmax_filter_2d, uniform_filter_2d,
};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Morphology {
    Mountain,
    Foothill,
    Lowland,
    Estuary,
}

impl Morphology {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Mountain => "mountain",
            Self::Foothill => "foothill",
            Self::Lowland => "lowland",
            Self::Estuary => "estuary",
        }
    }
}

#[derive(Clone)]
pub struct Channel {
    pub path: Vec<[i32; 2]>,
    pub along: Vec<f64>,
    pub flow: Vec<f64>,
    pub stages: Vec<i32>,
    pub width: Vec<f64>,
    pub depth: Vec<f64>,
    pub ground: Vec<f64>,
    pub correction: Vec<f64>,
    pub sea: bool,
    pub joined: bool,
    pub morphology: Vec<Morphology>,
    pub valley_width: Vec<f64>,
    pub floodplain_width: Vec<f64>,
}

pub struct RefinedRoute {
    pub staged: Hydrograph,
    pub channels: Vec<Channel>,
    pub lakes: Vec<Patch>,
    pub patches: Vec<Patch>,
    pub incomplete: Option<String>,
    pub length: f64,
    pub drop: f64,
    pub sea_outlet: bool,
    pub lake_area: f64,
    pub cut_mean: f64,
    pub fill_mean: f64,
}

impl RefinedRoute {
    /// Diagnostic fitness formula (`diffusion_river_fitness.DEFAULT_FORMULA`).
    pub fn fitness(&self, sea_distance: f64) -> Option<f64> {
        let sea_out = if self.sea_outlet { 1.0 } else { 0.0 };
        let val = (self.length / 12.0).min(65.0)
            + (self.drop / 2.0).min(12.0)
            + 8.0 * sea_out
            + 5.0 / (1.0 + sea_distance / 1000.0)
            + (self.lakes.len().min(2) as f64) * 10.0
            + (self.lake_area.sqrt() / 10.0).min(15.0)
            - 3.0 * self.cut_mean
            - 5.0 * self.fill_mean;
        val.is_finite().then_some(val)
    }
}

pub fn chainage_f64(path: &[[f64; 2]], bpp: f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(path.len());
    if path.is_empty() {
        return out;
    }
    out.push(0.0);
    for w in path.windows(2) {
        let d = (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]) * bpp;
        out.push(*out.last().unwrap() + d);
    }
    out
}

pub fn chainage_i32(path: &[[i32; 2]], bpp: f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(path.len());
    if path.is_empty() {
        return out;
    }
    out.push(0.0);
    for w in path.windows(2) {
        let di = (w[1][0] - w[0][0]) as f64;
        let dj = (w[1][1] - w[0][1]) as f64;
        out.push(*out.last().unwrap() + di.hypot(dj) * bpp);
    }
    out
}

/// Clamped 1D linear interpolation (`numpy.interp(xs, xp, fp)`).
pub fn interp_1d(xs: &[f64], xp: &[f64], fp: &[f64]) -> Vec<f64> {
    debug_assert_eq!(xp.len(), fp.len());
    let m = xp.len();
    if m == 0 {
        return vec![0.0; xs.len()];
    }
    if m == 1 {
        return vec![fp[0]; xs.len()];
    }
    let mut out = Vec::with_capacity(xs.len());
    for &x in xs {
        if x <= xp[0] {
            out.push(fp[0]);
        } else if x >= xp[m - 1] {
            out.push(fp[m - 1]);
        } else {
            let hi = xp.partition_point(|&v| v < x).clamp(1, m - 1);
            let lo = hi - 1;
            let span = xp[hi] - xp[lo];
            let t = if span > 0.0 { (x - xp[lo]) / span } else { 0.0 };
            out.push(fp[lo] + (fp[hi] - fp[lo]) * t);
        }
    }
    out
}

/// Central differences on interior, one-sided on endpoints (`numpy.gradient`).
fn gradient_1d(vals: &[f64]) -> Vec<f64> {
    let n = vals.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![0.0];
    }
    let mut out = vec![0.0; n];
    out[0] = vals[1] - vals[0];
    for i in 1..n - 1 {
        out[i] = 0.5 * (vals[i + 1] - vals[i - 1]);
    }
    out[n - 1] = vals[n - 1] - vals[n - 2];
    out
}

/// Width and center depth in blocks for dimensionless rain-weighted area (`hydraulics`).
pub fn hydraulics(
    flow: &[f64],
    settings: &Settings,
    relief: Option<&[f64]>,
) -> (Vec<f64>, Vec<f64>) {
    let n = flow.len();
    let mut width = Vec::with_capacity(n);
    let mut depth = Vec::with_capacity(n);
    for i in 0..n {
        let q = flow[i].max(0.01);
        let conf = relief.map_or(0.0, |r| (r[i] / 18.0).clamp(0.0, 1.0));
        let w = ((settings.base_width + settings.flow_width * q.sqrt())
            * settings.width
            * (1.0 - 0.42 * conf))
            .clamp(1.0, 120.0);
        let d = (settings.river_depth * (1.0 + 1.15 * q.powf(0.35)) * (1.0 + 0.2 * conf))
            .clamp(1.0, 18.0);
        width.push(w);
        depth.push(d);
    }
    (width, depth)
}

/// Cross-section DP on surveyed latents (`diffusion_river_corridor.valley_guide`).
pub fn valley_guide<D: TerrainSource>(
    domain: &D,
    route: &Route,
    settings: &Settings,
) -> Result<(Vec<[f64; 2]>, Vec<f64>, Vec<f64>), Unsuitable> {
    let bpp = domain.blocks_per_pixel();
    let axis = sample_polyline(&route.points, 110.0 / bpp);
    let along = chainage_f64(&axis, bpp);
    if route.points.len() < 2 || *along.last().unwrap_or(&0.0) < settings.min_length {
        return Err(Unsuitable::new("short regional route"));
    }
    let m = axis.len();
    let ax_i: Vec<f64> = axis.iter().map(|p| p[0]).collect();
    let ax_j: Vec<f64> = axis.iter().map(|p| p[1]).collect();
    let sm_i = gaussian_filter_1d(&ax_i, 1.4);
    let sm_j = gaussian_filter_1d(&ax_j, 1.4);
    let ti = gradient_1d(&sm_i);
    let tj = gradient_1d(&sm_j);

    const K: usize = 29;
    let offsets: [f64; K] = std::array::from_fn(|o| (o as i32 - 14) as f64 * LATENT_SCALE as f64);
    let max_off = offsets[K - 1];
    let origin = domain.origin();
    let dom_b = domain.bounds();
    let oi0 = origin[0] as f64;
    let oj0 = origin[1] as f64;
    let oi1 = dom_b.i1 as f64;
    let oj1 = dom_b.j1 as f64;

    let mut points = vec![[[0.0_f64; 2]; K]; m];
    let mut heights = vec![[f64::INFINITY; K]; m];
    for k in 0..m {
        let mut ni = -tj[k];
        let mut nj = ti[k];
        let norm = ni.hypot(nj).max(1e-8);
        ni /= norm;
        nj /= norm;
        let mut any_valid = false;
        for o in 0..K {
            let pi = axis[k][0] + offsets[o] * ni;
            let pj = axis[k][1] + offsets[o] * nj;
            points[k][o] = [pi, pj];
            if pi >= oi0 && pi < oi1 && pj >= oj0 && pj < oj1 {
                let h = domain.latent_elevation_at([pi, pj]);
                if h.is_finite() {
                    heights[k][o] = h;
                    any_valid = true;
                }
            }
        }
        if !any_valid {
            return Err(Unsuitable::new("regional guide leaves study"));
        }
    }

    let route_along = chainage_f64(&route.points, bpp);
    let mut q = interp_1d(&along, &route_along, &route.flow);
    let (widths, _) = hydraulics(&q, settings, None);

    let mut cost = vec![[0.0_f64; K]; m];
    for k in 0..m {
        let row_min = heights[k]
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        for o in 0..K {
            let h = heights[k][o];
            let s_lo = if o == 0 { heights[k][0] } else { heights[k][o - 1] };
            let s_hi = if o + 1 == K {
                heights[k][K - 1]
            } else {
                heights[k][o + 1]
            };
            let side = s_lo.max(h).max(s_hi);
            let wide_term = if widths[k] > 15.0 {
                0.22 * (side - row_min)
            } else {
                0.0
            };
            let off_term = 2.0 * (offsets[o] / max_off).powi(2);
            cost[k][o] = (h - row_min) + wide_term + off_term;
        }
    }

    let mut back = vec![[0usize; K]; m];
    let mut total = cost[0];
    for k in 1..m {
        let mut next_total = [f64::INFINITY; K];
        for o in 0..K {
            let hk = heights[k][o].min(1e5);
            let pk = points[k][o];
            let mut best_p = 0usize;
            let mut best_price = f64::INFINITY;
            for p in 0..K {
                let hp = heights[k - 1][p].min(1e5);
                let pp = points[k - 1][p];
                let mv = (pk[0] - pp[0]).hypot(pk[1] - pp[1]) * bpp;
                let rise = (hk - hp).max(0.0);
                let price = total[p] + 0.00008 * mv * mv + 0.12 * rise * rise;
                if price < best_price {
                    best_price = price;
                    best_p = p;
                }
            }
            next_total[o] = cost[k][o] + best_price;
            back[k][o] = best_p;
        }
        total = next_total;
    }

    let (mut cur, best_final) = total
        .iter()
        .copied()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap();
    if !best_final.is_finite() {
        return Err(Unsuitable::new("regional guide blocked"));
    }
    let mut indices = vec![0usize; m];
    indices[m - 1] = cur;
    for k in (1..m).rev() {
        cur = back[k][cur];
        indices[k - 1] = cur;
    }

    let mut result: Vec<[f64; 2]> = (0..m).map(|k| points[k][indices[k]]).collect();
    let mut floor: Vec<f64> = (0..m).map(|k| heights[k][indices[k]]).collect();

    if route.end == RouteEnd::Ocean
        && let Some(wet_first) = floor.iter().position(|&h| h < -1.0)
    {
        let end = (wet_first + 2).max(2).min(result.len());
        result.truncate(end);
        q.truncate(end);
        floor.truncate(end);
    }
    Ok((result, q, floor))
}

fn sections(guide: &[[f64; 2]], bpp: f64) -> Vec<(usize, usize)> {
    let distances = chainage_f64(guide, bpp);
    let total = *distances.last().unwrap_or(&0.0);
    let pieces = ((total / 1200.0).ceil() as usize).max(1);
    let mut cuts = Vec::with_capacity(pieces + 1);
    for k in 0..=pieces {
        let target = total * (k as f64) / (pieces as f64);
        let idx = distances.partition_point(|&v| v < target).min(guide.len() - 1);
        if cuts.last() != Some(&idx) {
            cuts.push(idx);
        }
    }
    cuts.windows(2).map(|w| (w[0], w[1] + 1)).collect()
}

fn bridge_distances(route: &[[i32; 2]], path: &[[i32; 2]], bpp: f64) -> Vec<f64> {
    let before = chainage_i32(route, bpp);
    let m = route.len();
    let n = path.len();
    if n <= 1 || m <= 1 {
        return vec![0.0; n];
    }
    let mut ids = Vec::with_capacity(m);
    for &[ri, rj] in route {
        let mut best_idx = 0usize;
        let mut best_d2 = i64::MAX;
        for (idx, &[pi, pj]) in path.iter().enumerate() {
            let d2 = i64::from(ri - pi).pow(2) + i64::from(rj - pj).pow(2);
            if d2 < best_d2 {
                best_d2 = d2;
                best_idx = idx;
            }
        }
        ids.push(best_idx);
    }
    ids[0] = 0;
    ids[m - 1] = n - 1;
    let mut run = 0usize;
    for id in &mut ids {
        run = run.max(*id);
        *id = run;
    }
    let mut xp = Vec::with_capacity(m);
    let mut fp = Vec::with_capacity(m);
    for i in 0..m {
        let keep = if i == 0 || i == m - 1 {
            true
        } else {
            ids[i] > ids[i - 1] && ids[i] < n - 1
        };
        if keep {
            xp.push(ids[i] as f64);
            fp.push(before[i]);
        }
    }
    let xs: Vec<f64> = (0..n).map(|k| k as f64).collect();
    interp_1d(&xs, &xp, &fp)
}

/// Prefer a roomy valley over a slightly deeper slot through a ridge (`morphology.valley_cost`).
fn valley_cost(ground: &[f32], h: usize, w: usize, max_width: f64, bpp: f64) -> Vec<f32> {
    let radius = ((18.0 + max_width).min(48.0) / bpp).round().max(1.0) as usize;
    let shoulders = uniform_filter_2d(ground, h, w, 2 * radius + 1);
    ground
        .iter()
        .zip(&shoulders)
        .map(|(&g, &s)| ((s - g) * 0.28).clamp(0.0, 3.0))
        .collect()
}

/// Broad lateral meanders where both banks have room (`diffusion_river_bends.bend_path`).
#[allow(clippy::too_many_arguments)]
fn bend_path(
    path: &[[i32; 2]],
    ground: &[f32],
    allowed: &[bool],
    h: usize,
    w: usize,
    bpp: f64,
    widths: &[f64],
    seed_words: &[u64],
    strength: f64,
    spacing: f64,
) -> Vec<[i32; 2]> {
    let along = chainage_i32(path, bpp);
    let total_len = *along.last().unwrap_or(&0.0);
    if strength <= 0.0 || total_len < spacing + 48.0 || path.len() < 4 {
        return path.to_vec();
    }
    let mut rng = Rng::from_words(seed_words);
    let n = path.len();
    let pi_f: Vec<f64> = path.iter().map(|p| p[0] as f64).collect();
    let pj_f: Vec<f64> = path.iter().map(|p| p[1] as f64).collect();
    let sigma = (10.0 / bpp).max(1.0);
    let ax_i = gaussian_filter_1d(&pi_f, sigma);
    let ax_j = gaussian_filter_1d(&pj_f, sigma);
    let ti = gradient_1d(&ax_i);
    let tj = gradient_1d(&ax_j);
    let mut normal = Vec::with_capacity(n);
    for k in 0..n {
        let norm = ti[k].hypot(tj[k]).max(1e-6);
        normal.push([-tj[k] / norm, ti[k] / norm]);
    }

    let sample = |pt: [f64; 2]| -> f64 {
        let yi = pt[0].round() as isize;
        let xi = pt[1].round() as isize;
        if yi < 0 || xi < 0 || yi >= h as isize || xi >= w as isize {
            return f64::INFINITY;
        }
        let idx = yi as usize * w + xi as usize;
        if !allowed[idx] {
            f64::INFINITY
        } else {
            ground[idx] as f64
        }
    };

    let center: Vec<f64> = path
        .iter()
        .map(|p| ground[p[0] as usize * w + p[1] as usize] as f64)
        .collect();
    let mut shifted: Vec<[f64; 2]> = path.iter().map(|p| [p[0] as f64, p[1] as f64]).collect();
    let mut left = 24.0;
    let mut side = if rng.next_u64() & 1 == 0 { -1.0_f64 } else { 1.0_f64 };
    let mut any_changed = false;

    while left < total_len - 24.0 {
        let start = along.partition_point(|&v| v < left);
        if start >= n - 1 {
            break;
        }
        let span = (spacing * rng.uniform(0.78, 1.35)).max(6.0 * widths[start]);
        let right = (left + span).min(total_len - 24.0);
        if right - left < 0.7 * span {
            break;
        }
        let end = along.partition_point(|&v| v < right).min(n);
        let origin = left;
        left = right;
        if end <= start + 1 {
            continue;
        }
        let p0 = [path[start][0] as f64, path[start][1] as f64];
        let p1 = [path[end - 1][0] as f64, path[end - 1][1] as f64];
        let chord = [p1[0] - p0[0], p1[1] - p0[1]];
        let distance = chord[0].hypot(chord[1]);
        if distance < 1.0 {
            continue;
        }
        let across = [-chord[1] / distance, chord[0] / distance];
        let mut deviation = 0.0_f64;
        for k in start..end {
            let d = ((path[k][0] as f64 - p0[0]) * across[0]
                + (path[k][1] as f64 - p0[1]) * across[1])
                .abs();
            deviation = deviation.max(d);
        }
        deviation *= bpp;
        let straight = (1.0 - deviation / (0.12 * span)).clamp(0.0, 1.0);
        if straight == 0.0 {
            continue;
        }

        let mut relief = 0.0_f64;
        let mut f_min = f64::INFINITY;
        let mut f_max = f64::NEG_INFINITY;
        for k in start..end {
            let fl = center[k];
            f_min = f_min.min(fl);
            f_max = f_max.max(fl);
            let reach = (widths[k] * 0.5 + 12.0).max(18.0);
            let nrm = [normal[k][0] / bpp, normal[k][1] / bpp];
            for t in [-1.0_f64, -0.5, 0.5, 1.0] {
                let pt = [
                    path[k][0] as f64 + nrm[0] * (reach * t),
                    path[k][1] as f64 + nrm[1] * (reach * t),
                ];
                let d = (sample(pt) - fl).abs();
                if d > relief {
                    relief = d;
                }
            }
        }
        let ptp = f_max - f_min;
        let flat = (1.0 - (relief / 5.0).max(ptp / (0.10 * (right - origin)))).clamp(0.0, 1.0);
        if flat == 0.0 {
            continue;
        }

        let amplitude = (distance * bpp * rng.uniform(0.115, 0.18)).min(19.0);
        let penalty = strength * flat * straight;
        let mut best = penalty;
        let mut choice = 0.0_f64;
        let mut best_trial: Vec<[f64; 2]> = Vec::new();
        let mut trial = Vec::with_capacity(end - start);

        for fraction in [side, -side, 0.55 * side, -0.55 * side] {
            trial.clear();
            let mut max_delta = 0.0_f64;
            let mut sum_delta = 0.0_f64;
            let mut bend = 0.0_f64;
            for k in start..end {
                let phase = (along[k] - origin) / (right - origin);
                let env = (std::f64::consts::PI * phase).sin().powi(2);
                let nrm = [normal[k][0] / bpp, normal[k][1] / bpp];
                let pk = [path[k][0] as f64, path[k][1] as f64];
                let tk = [
                    pk[0] + (ax_i[k] - pk[0] + nrm[0] * amplitude * fraction) * env,
                    pk[1] + (ax_j[k] - pk[1] + nrm[1] * amplitude * fraction) * env,
                ];
                let d = (sample(tk) - center[k]).abs();
                max_delta = max_delta.max(d);
                sum_delta += d;
                let dev = ((tk[0] - p0[0]) * across[0] + (tk[1] - p0[1]) * across[1]).abs();
                bend = bend.max(dev);
                trial.push(tk);
            }
            if max_delta > 2.5 || !max_delta.is_finite() {
                continue;
            }
            bend *= bpp;
            let gain = ((bend - deviation) / amplitude).clamp(0.0, 1.0);
            let mean_delta = sum_delta / (end - start) as f64;
            let cost = penalty * (1.0 - gain).powi(2)
                + 0.18 * fraction * fraction
                + 0.45 * mean_delta
                + if fraction * side < 0.0 { 0.08 } else { 0.0 };
            if cost < best {
                best = cost;
                choice = fraction;
                best_trial.clear();
                best_trial.extend_from_slice(&trial);
            }
        }
        if choice != 0.0 {
            shifted[start..end].copy_from_slice(&best_trial);
            any_changed = true;
            side = -choice.signum();
        }
    }

    if !any_changed {
        return path.to_vec();
    }
    let unchanged = shifted
        .iter()
        .zip(path)
        .all(|(s, p)| s[0].round() as i32 == p[0] && s[1].round() as i32 == p[1]);
    if unchanged {
        return path.to_vec();
    }
    match native_path(&shifted, ground, allowed, h, w) {
        Ok(routed)
            if routed.len() as f64 >= 0.95 * path.len() as f64
                && routed
                    .iter()
                    .all(|p| allowed[p[0] as usize * w + p[1] as usize]) =>
        {
            routed
        }
        _ => path.to_vec(),
    }
}

fn search_piece<D: TerrainSource>(
    domain: &mut D,
    guide: &[[f64; 2]],
    flow: &[f64],
    settings: &Settings,
    index: usize,
) -> Result<(Vec<[i32; 2]>, Vec<f64>), Unsuitable> {
    let bpp = domain.blocks_per_pixel();
    let (width, _) = hydraulics(flow, settings, None);
    let max_width = width.iter().copied().fold(1.0_f64, f64::max);
    let radius = ((110.0 / bpp).ceil() as i32).max(14);
    let Some(bounds) = path_bounds_f64(guide, radius + 6).intersect(domain.bounds()) else {
        return Err(Unsuitable::new("region edge"));
    };
    let ground = domain.window(bounds)?;
    let h = bounds.h();
    let w = bounds.w();
    let mut local: Vec<[f64; 2]> = guide
        .iter()
        .map(|p| [p[0] - bounds.i0 as f64, p[1] - bounds.j0 as f64])
        .collect();
    let last = guide.len() - 1;
    local[0] = [
        guide[0][0].round() - bounds.i0 as f64,
        guide[0][1].round() - bounds.j0 as f64,
    ];
    local[last] = [
        guide[last][0].round() - bounds.i0 as f64,
        guide[last][1].round() - bounds.j0 as f64,
    ];
    let allowed: Vec<bool> = ground.iter().map(|v| v.is_finite()).collect();

    let bank = ((max_width * 0.45 / bpp).ceil() as usize).max(1);
    let shoulders_timer = domain.profile().scope("shoulders", h * w);
    let shoulders = uniform_filter_2d(&ground, h, w, 2 * bank + 1);
    let vcost = valley_cost(&ground, h, w, max_width, bpp);
    let terrain: Vec<f32> = (0..h * w)
        .map(|i| ground[i] + 0.5 * (shoulders[i] - ground[i]).max(0.0) + vcost[i])
        .collect();

    drop(shoulders_timer);
    let search_timer = domain.profile().scope("search_grid", h * w);
    let raw = search_profiled(
        &terrain,
        h,
        w,
        &local,
        &allowed,
        radius as f64,
        bpp,
        settings.max_slope,
        &domain.profile(),
    )?;
    drop(search_timer);
    let _bends = domain.profile().scope("path_and_bends", 0);
    let raw_f: Vec<[f64; 2]> = raw.iter().map(|p| [p[0] as f64, p[1] as f64]).collect();
    let mut path = native_path(&raw_f, &ground, &allowed, h, w)?;
    let mut arc = bridge_distances(&raw, &path, bpp);

    if settings.straight_penalty > 0.0 {
        let seed_words = [
            domain.seed(),
            (guide[0][0] as i64) as u32 as u64,
            (guide[0][1] as i64) as u32 as u64,
            index as u64,
        ];
        let arc_end = *arc.last().unwrap_or(&0.0);
        let wp: Vec<f64> = if width.len() <= 1 {
            vec![0.0]
        } else {
            (0..width.len())
                .map(|k| arc_end * (k as f64) / ((width.len() - 1) as f64))
                .collect()
        };
        let widths = interp_1d(&arc, &wp, &width);
        let moved = bend_path(
            &path,
            &ground,
            &allowed,
            h,
            w,
            bpp,
            &widths,
            &seed_words,
            settings.straight_penalty,
            settings.bend_spacing,
        );
        if moved != path {
            let mi: Vec<f64> = moved.iter().map(|p| p[0] as f64).collect();
            let mj: Vec<f64> = moved.iter().map(|p| p[1] as f64).collect();
            let mut sm_i = gaussian_filter_1d(&mi, 1.5);
            let mut sm_j = gaussian_filter_1d(&mj, 1.5);
            let ml = moved.len() - 1;
            sm_i[0] = mi[0];
            sm_j[0] = mj[0];
            sm_i[ml] = mi[ml];
            sm_j[ml] = mj[ml];
            let axis: Vec<[f64; 2]> = sm_i.into_iter().zip(sm_j).map(|(a, b)| [a, b]).collect();
            arc = chainage_f64(&axis, bpp);
            path = moved;
        }
    }

    for p in &mut path {
        p[0] += bounds.i0;
        p[1] += bounds.j0;
    }
    Ok((path, arc))
}

fn erase_join_loops(
    path: Vec<[i32; 2]>,
    along: Vec<f64>,
    flow: Vec<f64>,
) -> (Vec<[i32; 2]>, Vec<f64>, Vec<f64>) {
    let mut last: HashMap<[i32; 2], usize> = HashMap::with_capacity(path.len());
    for (i, &p) in path.iter().enumerate() {
        last.insert(p, i);
    }
    if last.len() == path.len() {
        return (path, along, flow);
    }
    let mut keep = Vec::with_capacity(last.len());
    let mut i = 0usize;
    while i < path.len() {
        keep.push(i);
        i = last[&path[i]] + 1;
    }
    let mut out_path = Vec::with_capacity(keep.len());
    let mut out_along = Vec::with_capacity(keep.len());
    let mut out_flow = Vec::with_capacity(keep.len());
    out_path.push(path[keep[0]]);
    out_along.push(0.0);
    out_flow.push(flow[keep[0]]);
    for &idx in &keep[1..] {
        let step = along[idx] - along[idx - 1];
        out_path.push(path[idx]);
        out_along.push(*out_along.last().unwrap() + step);
        out_flow.push(flow[idx]);
    }
    if let Some(slot) = out_flow.last_mut() {
        *slot = *flow.last().unwrap();
    }
    (out_path, out_along, out_flow)
}

/// Classify morphology and compute valley/floodplain widths (`morphology.classify`).
fn classify(channel: &mut Channel, bpp: f64, settings: &Settings, relief_raw: &[f64]) {
    let n = channel.along.len();
    let s = &channel.along;
    let st_f: Vec<f64> = channel.stages.iter().map(|&v| v as f64).collect();
    let s_last = s[n - 1];
    let left: Vec<f64> = s.iter().map(|&v| (v - 60.0).max(0.0)).collect();
    let right: Vec<f64> = s.iter().map(|&v| (v + 60.0).min(s_last)).collect();
    let st_l = interp_1d(&left, s, &st_f);
    let st_r = interp_1d(&right, s, &st_f);

    let sigma = (24.0 / bpp).max(1.0);
    let relief = gaussian_filter_1d(relief_raw, sigma);

    let shore = if channel.sea {
        // First index where stage <= 0 (matching searchsorted(-stage, 0.0)).
        let pos = channel.stages.iter().position(|&v| v <= 0).unwrap_or(n - 1);
        s[pos]
    } else {
        f64::INFINITY
    };

    let mut kind = Vec::with_capacity(n);
    let mut size_vec = Vec::with_capacity(n);
    let mut openness = Vec::with_capacity(n);
    for i in 0..n {
        let denom = (right[i] - left[i]).max(1e-6);
        let slope = (st_l[i] - st_r[i]) / denom;
        let flow = channel.flow[i].max(0.01).sqrt();
        let size = flow / (flow + 2.0);
        size_vec.push(size);
        let conf = (slope / 0.115).max(relief[i] / 24.0) / (0.85 + 0.45 * size);
        let mut m = if conf >= 1.0 {
            Morphology::Mountain
        } else if conf >= 0.36 {
            Morphology::Foothill
        } else {
            Morphology::Lowland
        };
        if channel.sea
            && channel.stages[i] <= 4
            && s[i] >= shore - 100.0 - 220.0 * size
            && conf < 1.0
        {
            m = Morphology::Estuary;
        }
        let mut op = 1.0 / (1.0 + (conf / 0.55).powi(2));
        if m == Morphology::Estuary {
            op += 0.32;
        }
        kind.push(m);
        openness.push(op);
    }

    let openness = gaussian_filter_1d(&openness, sigma);
    let mut valley_width = Vec::with_capacity(n);
    let mut floodplain_width = Vec::with_capacity(n);
    for i in 0..n {
        let half = 0.5 * channel.width[i];
        let size = size_vec[i];
        let op = openness[i].max(0.0);
        let valley = (half + 14.0 + (62.0 + 70.0 * size) * op)
            .min(settings.relief_width)
            .max(half);
        let plain = half + settings.floodplain * (2.0 + (14.0 + 33.0 * size) * op.powf(1.5));
        valley_width.push(2.0 * valley);
        floodplain_width.push(2.0 * plain.min(half + 0.6 * (valley - half)));
    }
    channel.morphology = kind;
    channel.valley_width = valley_width;
    channel.floodplain_width = floodplain_width;
}

#[allow(clippy::too_many_arguments)]
fn grade_profile(
    raw: &[f64],
    depth: &[f64],
    along: &[f64],
    base: Option<i32>,
    target: i32,
    bpp: f64,
    sea: bool,
    settings: &Settings,
    bank_floor: &[f64],
) -> Result<(Vec<i32>, Vec<f64>), Unsuitable> {
    let n = raw.len();
    let scale = settings.relief_width;
    let smooth = gaussian_filter_1d(raw, (scale / (3.0 * bpp)).max(1.0));
    let a_last = along[n - 1];
    let mut correction = Vec::with_capacity(n);
    let mut corrected = Vec::with_capacity(n);
    let mut pre_ceil = Vec::with_capacity(n);
    let mut bank_pre = Vec::with_capacity(n);
    let floor_min = target.max(1) as f64;
    for i in 0..n {
        let mut corr = (smooth[i] - raw[i]).clamp(-settings.regional_cut, settings.relief_fill);
        corr *= (along[i].min(a_last - along[i]) / scale).clamp(0.0, 1.0);
        corr *= ((raw[i] - 1.0) / 4.0).clamp(0.0, 1.0);
        let c = raw[i] + corr;
        let sink = settings.river_sink * ((c - target as f64 - 1.5) / 4.0).clamp(0.0, 1.0);
        correction.push(corr);
        corrected.push(c);
        pre_ceil.push(c - sink);
        bank_pre.push((bank_floor[i] - (0.5 * sink).min(0.75)).max(floor_min));
    }
    let ceil_s = gaussian_filter_1d(&pre_ceil, 2.0);
    let bank_s = gaussian_filter_1d(&bank_pre, 2.0);
    let mut ceiling: Vec<f64> = (0..n)
        .map(|i| ceil_s[i].max(target as f64).min(bank_s[i]).max(floor_min))
        .collect();

    let mut offshore = vec![false; n];
    if sea {
        if raw[n - 1] >= -0.05 {
            return Err(Unsuitable::new("decoded ocean endpoint is not submerged"));
        }
        for i in (0..n).rev() {
            if raw[i] < -0.05 {
                offshore[i] = true;
            } else {
                break;
            }
        }
        for i in 0..n {
            if offshore[i] {
                corrected[i] = 0.0;
                ceiling[i] = 0.0;
            }
        }
        let first_wet = raw.iter().position(|&v| v < -0.05).unwrap();
        let max_tail = raw[first_wet..]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        if settings.sea_transition && a_last - along[first_wet] <= 460.0 && max_tail <= 4.5 {
            for c in &mut ceiling[first_wet..] {
                *c = 0.0;
            }
        } else if let Some(last_dry) = raw.iter().rposition(|&v| v >= -0.05) {
            for c in &mut ceiling[..=last_dry] {
                *c = c.max(1.0);
            }
        }
    }

    let dist_px: Vec<f64> = along.iter().map(|&v| v / bpp).collect();
    let stages = constrain_reach(
        &corrected,
        &ceiling,
        &dist_px,
        base,
        Some(target),
        bpp,
        settings.max_slope,
        settings.max_cut,
        settings.max_drown,
        true,
    )?;

    if sea {
        let any_pos = stages.iter().any(|&s| s > 0);
        let bad_sea = stages
            .iter()
            .zip(raw)
            .any(|(&s, &r)| s == 0 && r > 4.5);
        if !any_pos || bad_sea {
            return Err(Unsuitable::new(
                "decoded reach has an unsupported sea transition",
            ));
        }
    }

    let mut last_bad = None;
    for i in 0..n {
        let flooding = (stages[i] as f64 - raw[i] > settings.max_drown) && !(sea && offshore[i]);
        let deep_cut = raw[i] - stages[i] as f64 + depth[i] > settings.max_cut;
        if deep_cut || flooding {
            last_bad = Some(i);
        }
    }
    if let Some(idx) = last_bad {
        return Err(Unsuitable::profile_mismatch(
            "regional profile exceeds cut or drown limit",
            idx,
        ));
    }
    Ok((stages, correction))
}

/// Trace, join, grade, and classify one continuous river leg (`trace_channel`).
#[allow(clippy::too_many_arguments)]
pub fn trace_channel<D: TerrainSource>(
    domain: &mut D,
    guide: &[[f64; 2]],
    flow: &[f64],
    graph: &Hydrograph,
    settings: &Settings,
    upstream: Option<&Patch>,
    downstream: Option<&Patch>,
    mut sea: bool,
    allow_lower_head: bool,
) -> Result<Channel, Unsuitable> {
    let bpp = domain.blocks_per_pixel();
    let mut path_all: Vec<[i32; 2]> = Vec::new();
    let mut along_all: Vec<f64> = Vec::new();
    let mut flow_all: Vec<f64> = Vec::new();
    let mut offset = 0.0_f64;

    for (sec_idx, (a, b)) in sections(guide, bpp).into_iter().enumerate() {
        let (piece_path, piece_arc) =
            search_piece(domain, &guide[a..b], &flow[a..b], settings, sec_idx)?;
        if !path_all.is_empty() && *path_all.last().unwrap() != piece_path[0] {
            return Err(Unsuitable::new("regional section gap"));
        }
        let arc_end = *piece_arc.last().unwrap_or(&0.0);
        if arc_end <= 0.0 {
            return Err(Unsuitable::new("collapsed section"));
        }
        let first = usize::from(!path_all.is_empty());
        let positions = chainage_f64(&guide[a..b], bpp);
        let pos_end = (*positions.last().unwrap_or(&1.0)).max(1e-9);
        let scaled_pos: Vec<f64> = positions.iter().map(|&v| v * arc_end / pos_end).collect();
        let piece_flow = interp_1d(&piece_arc[first..], &scaled_pos, &flow[a..b]);

        path_all.extend_from_slice(&piece_path[first..]);
        along_all.extend(piece_arc[first..].iter().map(|&v| v + offset));
        flow_all.extend(piece_flow);
        offset += arc_end;
    }
    if path_all.is_empty() {
        return Err(Unsuitable::new("empty regional path"));
    }

    let mut joined = false;
    let mut target = downstream
        .map(Patch::max_level)
        .or_else(|| sea.then_some(0));
    if let Some((k, stage)) = graph.find_confluence(&path_all, upstream) {
        path_all.truncate(k + 1);
        along_all.truncate(k + 1);
        flow_all.truncate(k + 1);
        let end = *path_all.last().unwrap();
        let on_submerged_shelf = sea
            && graph.level_at(end[0], end[1]) == 0
            && domain.block_height_at(end[0], end[1])? < -0.05;
        if !on_submerged_shelf {
            joined = true;
            sea = false;
            target = Some(stage);
        }
    }

    let (path, along, q) = erase_join_loops(path_all, along_all, flow_all);
    if path.len() < 3 || *along.last().unwrap_or(&0.0) < 15.0 {
        return Err(Unsuitable::new("tributary too short before confluence"));
    }
    let Some(target) = target else {
        return Err(Unsuitable::new("missing decoded confluence"));
    };

    let n = path.len();
    let mut raw = vec![0.0_f64; n];
    let mut relief = vec![0.0_f64; n];
    let mut valley_relief = vec![0.0_f64; n];
    let mut bank_floor = vec![0.0_f64; n];
    let shoulder = ((40.0 / bpp).ceil() as i32).max(6);

    for first in (0..n).step_by(256) {
        let end = (first + 256).min(n);
        let Some(bounds) = path_bounds_i32(&path[first..end], shoulder).intersect(domain.bounds())
        else {
            return Err(Unsuitable::new("decoded footprint reaches the domain inset"));
        };
        let ground = domain.window(bounds)?;
        let gh = bounds.h();
        let gw = bounds.w();
        let _relief = domain.profile().scope("relief", gh * gw);
        let max11 = minmax_filter_2d(&ground, gh, gw, 11, true, None);
        let max_sh = minmax_filter_2d(&ground, gh, gw, (2 * shoulder + 1) as usize, true, None);
        let min7 = minmax_filter_2d(&ground, gh, gw, 7, false, None);
        for k in first..end {
            let li = (path[k][0] - bounds.i0) as usize;
            let lj = (path[k][1] - bounds.j0) as usize;
            let idx = li * gw + lj;
            let g = ground[idx] as f64;
            raw[k] = g;
            relief[k] = max11[idx] as f64 - g;
            valley_relief[k] = max_sh[idx] as f64 - g;
            bank_floor[k] = min7[idx] as f64;
        }
    }

    let sm_relief = gaussian_filter_1d(&relief, 5.0);
    let (mut width, mut depth) = hydraulics(&q, settings, Some(&sm_relief));
    if settings.smooth_channels {
        width = gaussian_filter_1d(&width, 10.0);
    }
    depth = gaussian_filter_1d(&depth, 10.0);

    let base = upstream.map(Patch::max_level);
    let mut start = 0usize;
    let (stages, correction, distance) = loop {
        let dist: Vec<f64> = along[start..].iter().map(|&v| v - along[start]).collect();
        match grade_profile(
            &raw[start..],
            &depth[start..],
            &dist,
            base,
            target,
            bpp,
            sea,
            settings,
            &bank_floor[start..],
        ) {
            Ok((st, corr)) => break (st, corr, dist),
            Err(exc) => {
                if !allow_lower_head || base.is_some() || exc.index.is_none() {
                    return Err(exc);
                }
                let advance = exc
                    .index
                    .unwrap()
                    .max(dist.partition_point(|&v| v < 110.0));
                start += advance;
                if start >= n.saturating_sub(2)
                    || along[n - 1] - along[start] < settings.min_length
                {
                    return Err(exc);
                }
            }
        }
    };

    let mut channel = Channel {
        path: path[start..].to_vec(),
        along: distance,
        flow: q[start..].to_vec(),
        stages,
        width: width[start..].to_vec(),
        depth: depth[start..].to_vec(),
        ground: raw[start..].to_vec(),
        correction,
        sea,
        joined,
        morphology: Vec::new(),
        valley_width: Vec::new(),
        floodplain_width: Vec::new(),
    };
    classify(&mut channel, bpp, settings, &valley_relief[start..]);
    Ok(channel)
}

/// 4-neighbor + self minimum filter with constant border `f32::INFINITY`.
fn faces_min_f32(src: &[f32], h: usize, w: usize) -> Vec<f32> {
    let mut out = vec![f32::INFINITY; h * w];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut v = src[row + x];
            if y > 0 {
                v = v.min(src[(y - 1) * w + x]);
            }
            if y + 1 < h {
                v = v.min(src[(y + 1) * w + x]);
            }
            if x > 0 {
                v = v.min(src[row + x - 1]);
            }
            if x + 1 < w {
                v = v.min(src[row + x + 1]);
            }
            out[row + x] = v;
        }
    }
    out
}

/// 4-neighbor + self maximum filter for i32.
fn faces_max_i32(src: &[i32], h: usize, w: usize) -> Vec<i32> {
    let mut out = vec![0i32; h * w];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut v = src[row + x];
            if y > 0 {
                v = v.max(src[(y - 1) * w + x]);
            }
            if y + 1 < h {
                v = v.max(src[(y + 1) * w + x]);
            }
            if x > 0 {
                v = v.max(src[row + x - 1]);
            }
            if x + 1 < w {
                v = v.max(src[row + x + 1]);
            }
            out[row + x] = v;
        }
    }
    out
}

/// Lower exposed edges and inside bends before cutting beds (`_bank_stages`).
fn bank_stages(
    level: &[i32],
    wet: &[bool],
    existing: &[i16],
    ground: &[f32],
    h: usize,
    w: usize,
    step: i32,
    profile: &super::profile::RouteProfile,
) -> Result<Vec<i32>, Unsuitable> {
    let n = h * w;
    let dry_in: Vec<f32> = (0..n)
        .map(|i| {
            if wet[i] || existing[i] > 0 {
                f32::INFINITY
            } else {
                ground[i]
            }
        })
        .collect();
    let dry = faces_min_f32(&dry_in, h, w);
    let mut stage: Vec<f32> = (0..n)
        .map(|i| {
            if wet[i] {
                let cap = (dry[i] + 0.5).floor().max(1.0);
                (level[i] as f32).min(cap)
            } else if existing[i] > 0 {
                existing[i] as f32
            } else {
                f32::INFINITY
            }
        })
        .collect();

    let step_f = step as f32;
    for _ in 0..12 {
        let _pass = profile.scope("bank_relax", n);
        let lower = minmax_filter_2d(&stage, h, w, 3, false, None);
        let mut changed = false;
        for i in 0..n {
            if wet[i] {
                let lim = lower[i] + step_f;
                if stage[i] > lim {
                    stage[i] = lim;
                    changed = true;
                }
            }
        }
        if !changed {
            return Ok((0..n)
                .map(|i| if wet[i] { stage[i] as i32 } else { level[i] })
                .collect());
        }
    }
    Err(Unsuitable::new(
        "decoded reach folds against another stage",
    ))
}

/// Carve dry terraces preserving natural hills and bank bevels (`morphology.dry_valley`).
#[allow(clippy::too_many_arguments)]
fn dry_valley(
    channel: &Channel,
    index: &[usize],
    distance: &[f32],
    radius: &[f32],
    ground: &[f32],
    level: &[i32],
    wet: &[bool],
    fixed: &[bool],
    bed: &mut [f32],
    h: usize,
    w: usize,
) {
    let n = h * w;
    let any = (0..n).any(|p| {
        !wet[p] && !fixed[p] && level[p] > 0 && ground[p] > level[p] as f32 + 1.0 && distance[p] < radius[p]
    });
    if !any {
        return;
    }
    let wet_lvl: Vec<f32> = (0..n)
        .map(|p| if wet[p] { level[p] as f32 } else { 0.0 })
        .collect();
    let neighbour = minmax_filter_2d(&wet_lvl, h, w, 3, true, None);
    for p in 0..n {
        if wet[p] || fixed[p] || level[p] <= 0 || ground[p] <= level[p] as f32 + 1.0 || distance[p] >= radius[p] {
            continue;
        }
        let ci = index[p];
        let half = (0.5 * channel.width[ci]) as f32;
        let outside = (distance[p] - half).max(0.0);
        let valley = (radius[p] - half).max(0.01);
        let plain = ((0.5 * channel.floodplain_width[ci]) as f32 - half).max(0.01);
        let broad = (1.0 - (outside / valley).powi(2)).max(0.0).powi(2);
        let apron = (1.0 - (outside / plain).powi(2)).max(0.0).powi(2);
        let floor = (level[p] as f32).max(neighbour[p]) + 1.0 + 0.025 * outside;
        let rise = (ground[p] - floor).max(0.0);
        let cut = rise * (0.36 * broad + 0.48 * apron) / (1.0 + (rise / 14.0).powi(2));
        if cut > 0.001 {
            bed[p] = bed[p].min(ground[p] - cut);
        }
    }
}

fn project_channel<D: TerrainSource>(
    domain: &mut D,
    channel: &Channel,
    graph: &Hydrograph,
    lakes: &[&Patch],
    settings: &Settings,
    ceilings: &mut [i32],
) -> Result<Vec<Patch>, Unsuitable> {
    let bpp = domain.blocks_per_pixel();
    let bpp_f = bpp as f32;
    let max_w = channel.width.iter().copied().fold(1.0_f64, f64::max);
    let max_vw = channel.valley_width.iter().copied().fold(1.0_f64, f64::max);
    let half_max = 0.5 * max_w;
    let fringe_max = half_max + (0.3 * half_max + 2.0).min(12.0) * settings.floodplain;
    let flood_steps = ((1.5 * fringe_max / bpp).ceil() as usize).max(1);
    let radius = (half_max + 8.0 + settings.bank_width)
        .max(settings.relief_width)
        .max(0.5 * max_vw)
        .max(fringe_max + flood_steps as f64 * bpp + settings.bank_width);
    let halo = (radius / bpp).ceil() as i32 + 3;
    let step = settings.step_cap();

    let mut key_set: HashSet<(i32, i32)> = HashSet::new();
    for chunk in channel.path.chunks(64) {
        for k in path_bounds_i32(chunk, halo).tile_keys(DECODE_PX) {
            key_set.insert(k);
        }
    }
    let mut keys: Vec<(i32, i32)> = key_set.into_iter().collect();
    keys.sort_unstable();

    let mut patches = Vec::new();
    for key in keys {
        let Some(owner) = Bounds::tile_bounds(key, DECODE_PX).intersect(domain.bounds()) else {
            continue;
        };
        let Some(wide) = owner.nearby(halo).intersect(domain.bounds()) else {
            continue;
        };
        let ids: Vec<usize> = channel
            .path
            .iter()
            .enumerate()
            .filter_map(|(i, &[pi, pj])| {
                (pi >= wide.i0 && pi < wide.i1 && pj >= wide.j0 && pj < wide.j1).then_some(i)
            })
            .collect();
        if ids.is_empty() {
            continue;
        }
        let sub_pts: Vec<[i32; 2]> = ids.iter().map(|&i| channel.path[i]).collect();
        let Some(bounds) = wide.intersect(path_bounds_i32(&sub_pts, halo)) else {
            continue;
        };
        let Some(owned) = bounds.intersect(owner) else {
            continue;
        };

        let ground = domain.window(bounds)?;
        let h = bounds.h();
        let w = bounds.w();
        let n = h * w;

        let axis_timer = domain.profile().scope("axis_distance", n);
        let mut axis = vec![-1_i32; n];
        let mut seed = vec![false; n];
        for &id in &ids {
            let li = (channel.path[id][0] - bounds.i0) as usize;
            let lj = (channel.path[id][1] - bounds.j0) as usize;
            let idx = li * w + lj;
            axis[idx] = id as i32;
            seed[idx] = true;
        }
        let (mut distance, nearest) = edt_2d(&seed, h, w);
        let mut index = vec![0usize; n];
        for p in 0..n {
            distance[p] *= bpp_f;
            index[p] = axis[nearest[p] as usize] as usize;
        }

        drop(axis_timer);
        let wet_timer = domain.profile().scope("wet_extent", n);
        let mut bank = ground.clone();
        let mut existing = vec![0i16; n];
        graph.project(bounds, &mut bank, &mut existing, 1.0);
        for lake in lakes {
            if let Some(ov) = bounds.intersect(lake.bounds) {
                let oh = ov.h();
                let ow = ov.w();
                let lw = lake.bounds.w();
                let si0 = (ov.i0 - lake.bounds.i0) as usize;
                let sj0 = (ov.j0 - lake.bounds.j0) as usize;
                let di0 = (ov.i0 - bounds.i0) as usize;
                let dj0 = (ov.j0 - bounds.j0) as usize;
                for di in 0..oh {
                    let srow = (si0 + di) * lw + sj0;
                    let drow = (di0 + di) * w + dj0;
                    for dj in 0..ow {
                        let lvl = lake.levels[srow + dj];
                        if lvl > existing[drow + dj] {
                            existing[drow + dj] = lvl;
                        }
                    }
                }
            }
        }
        let fixed: Vec<bool> = existing.iter().map(|&e| e > 0).collect();

        let mut level = vec![0i32; n];
        let mut taper = vec![0.0_f32; n];
        let mut correction = vec![0.0_f32; n];
        let mut shaped = vec![0.0_f32; n];
        let mut across = vec![0.0_f32; n];
        let mut depth = vec![0.0_f32; n];
        let mut allowed = vec![false; n];
        let max_cut_f = settings.max_cut as f32;
        let max_drown_f = settings.max_drown as f32;
        let fp_f = settings.floodplain as f32;

        for p in 0..n {
            let ci = index[p];
            let lvl = channel.stages[ci];
            level[p] = lvl;
            let tp = (0.5 * channel.valley_width[ci]) as f32;
            taper[p] = tp;
            let g = ground[p];
            let corr = if fixed[p] || g <= 0.0 {
                0.0
            } else {
                let d_ratio = distance[p] / tp.max(1e-6);
                (channel.correction[ci] as f32) * (1.0 - d_ratio * d_ratio).max(0.0).powi(2)
            };
            correction[p] = corr;
            let sh = g + corr;
            shaped[p] = sh;

            let half = (0.5 * channel.width[ci]) as f32;
            let ac = distance[p] / half.max(1e-6);
            across[p] = ac;
            let dp = (channel.depth[ci] as f32) * (1.0 - ac * ac).max(0.0);
            depth[p] = dp;
            let allowance = (max_cut_f * (1.0 - ac * ac).max(0.0)).max(2.0);
            let lvl_f = lvl as f32;
            let core =
                ac <= 1.0 && (sh - lvl_f + dp <= allowance) && (lvl_f - g <= max_drown_f);
            let fringe = half + (0.3 * half + 2.0).min(12.0) * fp_f;
            let low = distance[p] < fringe && sh < lvl_f - 0.55 && (lvl_f - sh <= max_drown_f);
            allowed[p] =
                (seed[p] || core || low) && lvl > 0 && !fixed[p] && (seed[p] || g >= -0.05);
        }

        let seed_allowed: Vec<bool> = (0..n).map(|p| seed[p] && allowed[p]).collect();
        let wet = binary_dilation_faces_iters(&seed_allowed, &allowed, h, w, flood_steps);
        let bank_min: Vec<f32> = (0..n).map(|p| bank[p].min(shaped[p])).collect();
        drop(wet_timer);
        let stage_timer = domain.profile().scope("bank_stages", n);
        let level = bank_stages(&level, &wet, &existing, &bank_min, h, w, step, &domain.profile())?;
        drop(stage_timer);

        // Check tile's own centreline constraints before committing any patch.
        let oi0 = (owned.i0 - bounds.i0) as usize;
        let oj0 = (owned.j0 - bounds.j0) as usize;
        let oh = owned.h();
        let ow = owned.w();
        let mut lowered = false;
        for di in 0..oh {
            let row = (oi0 + di) * w + oj0;
            for dj in 0..ow {
                let p = row + dj;
                if seed[p] && wet[p] {
                    let ix = axis[p] as usize;
                    if level[p] < ceilings[ix] {
                        ceilings[ix] = level[p];
                    }
                    if ceilings[ix] < channel.stages[ix] {
                        lowered = true;
                    }
                }
            }
        }
        if lowered {
            continue;
        }

        let mut bed = vec![f32::INFINITY; n];
        for p in 0..n {
            if wet[p] {
                let bottom = level[p] as f32 - depth[p].max(1.0);
                bed[p] = shaped[p].min(bottom);
            }
        }
        let grade_timer = domain.profile().scope("grade_banks", n);
        grade_banks(
            &shaped,
            &mut bed,
            &wet,
            &level,
            &fixed,
            h,
            w,
            bpp,
            settings.bank_width,
            settings.bank_slope,
        );
        drop(grade_timer);
        let valley_timer = domain.profile().scope("dry_valley", n);
        dry_valley(
            channel,
            &index,
            &distance,
            &taper,
            &ground,
            &level,
            &wet,
            &fixed,
            &mut bed,
            h,
            w,
        );

        drop(valley_timer);
        let mut fill = vec![f32::NEG_INFINITY; n];
        for p in 0..n {
            if correction[p] < 0.0 {
                bed[p] = bed[p].min(shaped[p]);
            } else if correction[p] > 0.0 {
                fill[p] = shaped[p];
            }
        }

        // Guard dry bends before the outlet cut.
        let wet_lvl: Vec<i32> = (0..n).map(|p| if wet[p] { level[p] } else { 0 }).collect();
        let edge = faces_max_i32(&wet_lvl, h, w);
        for p in 0..n {
            if !wet[p] && edge[p] > 0 {
                bed[p] = bed[p].max(edge[p] as f32);
            }
        }

        // Bed-only, stage-zero sea suffix.
        let has_zero_seed = (0..n).any(|p| seed[p] && level[p] == 0);
        if channel.sea && settings.sea_transition && has_zero_seed {
            let cut_cap = 9.0_f32.min(max_cut_f);
            for p in 0..n {
                if level[p] == 0 && (across[p] < 1.0 || seed[p]) && !fixed[p] {
                    let bottom = -depth[p].max(1.0);
                    let cut = (ground[p] - cut_cap).max(bottom);
                    if cut < ground[p] {
                        bed[p] = bed[p].min(cut);
                    }
                }
            }
        }

        // Clamp cuts and protect rims of already-admitted fixed water.
        let fixed_rim = binary_dilation_box(&fixed, h, w, 1);
        for p in 0..n {
            bed[p] = bed[p].max(ground[p] - max_cut_f);
            if fixed_rim[p] && !wet[p] && !fixed[p] {
                bed[p] = f32::INFINITY;
            }
        }

        // Crop to `owned`.
        let mut out_lvl = vec![0i16; oh * ow];
        let mut out_bed = vec![f32::INFINITY; oh * ow];
        let mut out_fill = vec![f32::NEG_INFINITY; oh * ow];
        let mut any_lvl = false;
        let mut any_bed = false;
        let mut any_fill = false;
        for di in 0..oh {
            let srow = (oi0 + di) * w + oj0;
            let drow = di * ow;
            for dj in 0..ow {
                let p = srow + dj;
                if wet[p] && level[p] != 0 {
                    out_lvl[drow + dj] = level[p] as i16;
                    any_lvl = true;
                }
                if bed[p].is_finite() {
                    out_bed[drow + dj] = bed[p];
                    any_bed = true;
                }
                if fill[p].is_finite() {
                    out_fill[drow + dj] = fill[p];
                    any_fill = true;
                }
            }
        }
        if any_lvl || any_bed || any_fill {
            patches.push(Patch {
                bounds: owned,
                levels: out_lvl,
                beds: out_bed,
                fills: any_fill.then_some(out_fill),
            });
        }
    }
    Ok(patches)
}

/// Feathered distributary bed cut (`diffusion_river_mouths.carve`).
#[allow(clippy::too_many_arguments)]
fn carve_arm(
    ground: &[f32],
    h: usize,
    w: usize,
    line: &[[i32; 2]],
    bpp: f64,
    radius: f64,
    depth: f64,
    limit: f64,
    protected: &[bool],
) -> Option<Vec<f32>> {
    if line.is_empty() {
        return None;
    }
    let n = h * w;
    let mut axis = vec![false; n];
    let mut fraction = vec![0.0_f32; n];
    let denom = (line.len().saturating_sub(1)).max(1) as f32;
    for (idx, &[yi, xi]) in line.iter().enumerate() {
        if yi < 0 || xi < 0 || yi >= h as i32 || xi >= w as i32 {
            return None;
        }
        let p = yi as usize * w + xi as usize;
        if protected[p] {
            return None;
        }
        axis[p] = true;
        fraction[p] = idx as f32 / denom;
    }
    if label_components_4(&axis, h, w).1 != 1 {
        return None;
    }
    let (dist, nearest) = edt_2d(&axis, h, w);
    let bpp_f = bpp as f32;
    let rad_f = radius as f32;
    let depth_f = depth as f32;
    let lim_f = limit as f32;
    let mut bed = vec![f32::INFINITY; n];
    let mut valid = vec![false; n];
    for p in 0..n {
        let t = fraction[nearest[p] as usize];
        let w_loc = (bpp_f * 0.75).max(rad_f * (0.78 + 0.45 * t));
        let mut prof = (1.0 - (dist[p] * bpp_f / w_loc).powi(2)).max(0.0);
        prof *= 1.0 - 0.9 * t * t;
        let b = -depth_f * prof;
        bed[p] = b;
        valid[p] = prof > 0.0 && !protected[p] && ground[p].is_finite() && (ground[p] - b <= lim_f);
    }
    if line
        .iter()
        .any(|&[yi, xi]| !valid[yi as usize * w + xi as usize])
    {
        return None;
    }
    let connected = binary_propagation_faces(&axis, &valid, h, w);
    let mut out = vec![f32::INFINITY; n];
    for p in 0..n {
        if connected[p] && bed[p] < ground[p] {
            out[p] = bed[p];
        }
    }
    Some(out)
}

/// Estuary / delta distributary arms (`diffusion_river_corridor._mouth` + `diffusion_river_mouths.fan`).
fn mouth_patch<D: TerrainSource>(
    domain: &mut D,
    channel: &Channel,
    graph: &Hydrograph,
    settings: &Settings,
) -> Result<Option<Patch>, Unsuitable> {
    let Some(start) = channel.stages.iter().position(|&s| s == 0) else {
        return Ok(None);
    };
    let path = &channel.path;
    let bpp = domain.blocks_per_pixel();
    let pad = (135.0 / bpp).ceil() as i32;
    let slice_lo = start.saturating_sub(34);
    let slice_hi = (start + 18).min(path.len());
    let Some(bounds) = path_bounds_i32(&path[slice_lo..slice_hi], pad).intersect(domain.bounds())
    else {
        return Ok(None);
    };
    let ground = domain.window(bounds)?;
    let h = bounds.h();
    let w = bounds.w();
    let n = h * w;
    let mut main = vec![f32::INFINITY; n];
    let mut stages = vec![0i16; n];
    graph.project(bounds, &mut main, &mut stages, 1.0);
    let protected: Vec<bool> = stages.iter().map(|&s| s > 1).collect();
    let allowed: Vec<bool> = protected.iter().map(|&p| !p).collect();

    let local: Vec<[i32; 2]> = path
        .iter()
        .map(|&[pi, pj]| [pi - bounds.i0, pj - bounds.j0])
        .collect();
    let mut end = start;
    while end + 1 < path.len() {
        let nxt = local[end + 1];
        if nxt[0] >= 0 && nxt[1] >= 0 && nxt[0] < h as i32 && nxt[1] < w as i32 {
            end += 1;
        } else {
            break;
        }
    }
    let width = channel.width[start];
    let depth = channel.depth[start].min(5.0);
    let limit = settings.max_cut.min(9.0);
    let split_base = start.saturating_sub(((75.0 / bpp).round() as usize).min(34));

    // Connected sea mask seeded from segment end.
    let mut sea_seed = vec![false; n];
    let last_pt = local[end];
    if last_pt[0] < 0 || last_pt[1] < 0 || last_pt[0] >= h as i32 || last_pt[1] >= w as i32 {
        return Ok(None);
    }
    sea_seed[last_pt[0] as usize * w + last_pt[1] as usize] = true;
    let sea_mask: Vec<bool> = ground.iter().map(|&g| g < -0.05).collect();
    let sea = binary_propagation_faces(&sea_seed, &sea_mask, h, w);

    let origin = local[start];
    let back_idx = start.saturating_sub(((32.0 / bpp).round() as usize).max(4));
    let heading = [
        (origin[0] - local[back_idx][0]) as f64,
        (origin[1] - local[back_idx][1]) as f64,
    ];
    let norm = heading[0].hypot(heading[1]);
    if norm == 0.0 {
        return Ok(None);
    }
    let forward = [heading[0] / norm, heading[1] / norm];
    let across = [-forward[1], forward[0]];
    let mut rng = Rng::from_words(&[
        path[start][0] as u32 as u64,
        path[start][1] as u32 as u64,
    ]);
    let margin = ((0.7 * width / bpp).ceil() as usize).max(2);
    if h <= 2 * margin || w <= 2 * margin {
        return Ok(None);
    }

    let mut cells: Vec<([i32; 2], f64, f64)> = Vec::new();
    for y in margin..(h - margin) {
        for x in margin..(w - margin) {
            if sea[y * w + x] {
                let di = (y as i32 - origin[0]) as f64;
                let dj = (x as i32 - origin[1]) as f64;
                let adv = (di * forward[0] + dj * forward[1]) * bpp;
                let lat = (di * across[0] + dj * across[1]) * bpp;
                cells.push(([y as i32, x as i32], adv, lat));
            }
        }
    }
    if cells.is_empty() {
        return Ok(None);
    }

    let mut sides = vec![0i32];
    if width >= 5.0 && settings.delta_spread > 0.0 {
        if rng.next_u64() & 1 == 0 {
            sides.extend_from_slice(&[-1, 1]);
        } else {
            sides.extend_from_slice(&[1, -1]);
        }
    }

    let mut arms = vec![f32::INFINITY; n];
    let mut any_arm = false;
    for side in sides {
        let split_px = (((32.0 + 2.0 * width).min(75.0) * rng.uniform(0.72, 1.15)) / bpp)
            .round() as usize;
        let root = if side != 0 {
            local[start.saturating_sub(split_px).max(split_base)]
        } else {
            origin
        };
        if side != 0 && root == origin {
            continue;
        }
        let reach = (32.0 + 2.0 * width).min(90.0);
        let spread = (24.0 + 1.5 * width).min(85.0)
            * settings.delta_spread
            * rng.uniform(0.72, 1.3);
        let adv_target = reach * if side != 0 { 0.32 } else { 1.0 };
        let lat_target = (side as f64) * spread;
        let mut best_end = None;
        let mut best_score = f64::INFINITY;
        for &(cell, adv, lat) in &cells {
            if adv <= 6.0 || adv >= reach * 1.4 {
                continue;
            }
            let ok = if side != 0 {
                let sl = (side as f64) * lat;
                sl > (width * 0.65).max(8.0) && sl < spread * 1.55
            } else {
                lat.abs() < reach * 0.55
            };
            if ok {
                let sc = (adv - adv_target).powi(2) + (lat - lat_target).powi(2);
                if sc < best_score {
                    best_score = sc;
                    best_end = Some(cell);
                }
            }
        }
        let Some(end_cell) = best_end else {
            continue;
        };

        let delta = [(end_cell[0] - root[0]) as f64, (end_cell[1] - root[1]) as f64];
        let d_across = delta[0] * across[0] + delta[1] * across[1];
        let d_norm = delta[0].hypot(delta[1]);
        let lat_gain = rng.uniform(0.18, 0.38);
        let control = [
            root[0] as f64 + delta[0] * 0.38 + across[0] * d_across * lat_gain,
            root[1] as f64 + delta[1] * 0.38 + across[1] * d_across * lat_gain,
        ];
        let exit_pull = (14.0 / bpp).min(0.35 * d_norm);
        let exit_control = [
            end_cell[0] as f64 - forward[0] * exit_pull,
            end_cell[1] as f64 - forward[1] * exit_pull,
        ];
        let steps = (4.0 * d_norm).ceil() as usize + 2;
        let mut curve = Vec::with_capacity(steps);
        let mut oob = false;
        for k in 0..steps {
            let t = k as f64 / (steps - 1) as f64;
            let u = 1.0 - t;
            let ci = u.powi(3) * root[0] as f64
                + 3.0 * u * u * t * control[0]
                + 3.0 * u * t * t * exit_control[0]
                + t.powi(3) * end_cell[0] as f64;
            let cj = u.powi(3) * root[1] as f64
                + 3.0 * u * u * t * control[1]
                + 3.0 * u * t * t * exit_control[1]
                + t.powi(3) * end_cell[1] as f64;
            let ri = ci.round();
            let rj = cj.round();
            if ri < 0.0 || rj < 0.0 || ri >= h as f64 || rj >= w as f64 {
                oob = true;
                break;
            }
            curve.push([ri, rj]);
        }
        if oob {
            continue;
        }
        let Ok(line) = native_path(&curve, &ground, &allowed, h, w) else {
            continue;
        };
        let max_prof = line
            .iter()
            .map(|&[yi, xi]| ground[yi as usize * w + xi as usize])
            .fold(f32::NEG_INFINITY, f32::max);
        if side != 0 {
            let mut land_cnt = 0usize;
            let mut first_sea = None;
            let mut land_after_sea = false;
            for (k, &[yi, xi]) in line.iter().enumerate() {
                let p = yi as usize * w + xi as usize;
                let is_land = ground[p] >= 0.0 && !main[p].is_finite() && stages[p] == 0;
                if is_land {
                    land_cnt += 1;
                    if first_sea.is_some() {
                        land_after_sea = true;
                    }
                }
                if first_sea.is_none() && sea[p] {
                    first_sea = Some(k);
                }
            }
            if max_prof > 1.65
                || (land_cnt as f64) * bpp < (width * 0.55).max(7.0)
                || land_after_sea
            {
                continue;
            }
        } else if max_prof > 0.4 {
            continue;
        }

        if let Some(bed) = carve_arm(
            &ground,
            h,
            w,
            &line,
            bpp,
            width * if side != 0 { 0.27 } else { 0.56 },
            depth * if side != 0 { 0.65 } else { 1.0 },
            limit,
            &protected,
        ) {
            for p in 0..n {
                if bed[p] < arms[p] {
                    arms[p] = bed[p];
                    any_arm = true;
                }
            }
            if side != 0 && width < 11.0 {
                break;
            }
        }
    }

    if any_arm {
        Ok(Some(Patch {
            bounds,
            levels: vec![0; n],
            beds: arms,
            fills: None,
        }))
    } else {
        Ok(None)
    }
}

/// Project a channel into bounded patches with up to 4 bank-regrading passes (`channel_patches`).
pub fn channel_patches<D: TerrainSource>(
    domain: &mut D,
    channel: &mut Channel,
    graph: &Hydrograph,
    lakes: &[&Patch],
    settings: &Settings,
) -> Result<Vec<Patch>, Unsuitable> {
    let bpp = domain.blocks_per_pixel();
    let mut final_patches = None;
    for _ in 0..4 {
        let _pass = domain.profile().scope("projection", 0);
        let mut ceilings = channel.stages.clone();
        let patches = project_channel(domain, channel, graph, lakes, settings, &mut ceilings)?;
        if ceilings == channel.stages {
            final_patches = Some(patches);
            break;
        }
        let target = *channel.stages.last().unwrap();
        let p0 = [channel.path[0][0] as f64, channel.path[0][1] as f64];
        let base = lakes.iter().any(|l| l.covers(p0)).then_some(channel.stages[0]);
        let ground: Vec<f64> = channel.ground.iter().map(|&g| g.max(0.0)).collect();
        let ceil_f: Vec<f64> = ceilings.iter().map(|&c| c.max(target) as f64).collect();
        let dist_px: Vec<f64> = channel.along.iter().map(|&a| a / bpp).collect();
        let revised = constrain_reach(
            &ground,
            &ceil_f,
            &dist_px,
            base,
            Some(target),
            bpp,
            settings.max_slope,
            settings.max_cut,
            settings.max_drown,
            false,
        )?;
        if revised == channel.stages {
            return Err(Unsuitable::new("fixed water overtops a dry bank"));
        }
        if ground
            .iter()
            .zip(&revised)
            .zip(&channel.depth)
            .any(|((&g, &r), &d)| g - r as f64 + d > settings.max_cut)
        {
            return Err(Unsuitable::new("bank grade requires a deep cut"));
        }
        channel.stages = revised;
    }
    let Some(mut patches) = final_patches else {
        return Err(Unsuitable::new("bank grade did not settle"));
    };
    if channel.sea && settings.sea_transition {
        let _mouth = domain.profile().scope("mouth", 0);
        let mut projected = graph.clone();
        projected.admit(&patches, settings.step_cap())?;
        if let Some(mp) = mouth_patch(domain, channel, &projected, settings)? {
            patches.push(mp);
        }
    }
    Ok(patches)
}

/// Verify face connectivity, exact water stages, and sea transition bed across tiles (`verify_channel`).
pub fn verify_channel<D: TerrainSource>(
    graph: &Hydrograph,
    channel: &Channel,
    domain: &mut D,
) -> Result<(), Unsuitable> {
    for w in channel.path.windows(2) {
        if (w[1][0] - w[0][0]).abs() + (w[1][1] - w[0][1]).abs() != 1 {
            return Err(Unsuitable::new("regional section gap"));
        }
    }
    for (&[x, z], &expected) in channel.path.iter().zip(&channel.stages) {
        let key = (x.div_euclid(PATCH_PX), z.div_euclid(PATCH_PX));
        let li = x.rem_euclid(PATCH_PX) as usize;
        let lj = z.rem_euclid(PATCH_PX) as usize;
        let patch = graph.patches.get(&key);
        let actual = patch
            .map(|p| p.levels[li * PATCH_PX as usize + lj] as i32)
            .unwrap_or(0);
        if actual != expected {
            return Err(Unsuitable::new("regional stage mismatch"));
        }
        if expected == 0 {
            let h = domain.block_height_at(x, z)?;
            let bed = patch
                .map(|p| p.beds[li * PATCH_PX as usize + lj])
                .unwrap_or(f32::INFINITY);
            if h.min(bed) >= 0.0 {
                return Err(Unsuitable::new(
                    "decoded reach has an unsupported sea transition",
                ));
            }
        }
    }
    Ok(())
}

struct Leg {
    section: Vec<[f64; 2]>,
    flow: Vec<f64>,
    upstream: Option<Patch>,
    downstream: Option<Patch>,
}

fn build_legs<D: TerrainSource>(
    domain: &mut D,
    network: &Drainage,
    route: &Route,
    guide: &[[f64; 2]],
    q: &[f64],
    floor: &[f64],
    settings: &Settings,
) -> Result<Vec<Leg>, Unsuitable> {
    let bpp = domain.blocks_per_pixel();
    let n = network.n;
    let rises: Vec<f64> = route
        .cells
        .iter()
        .map(|&[ci, cj]| {
            let idx = ci as usize * n + cj as usize;
            network.spill[idx] - network.floor[idx] as f64
        })
        .collect();
    let max_sites = settings.max_spills.min(4);
    let mut sites: Vec<(usize, Option<Patch>)> = Vec::new();

    for k in 1..route.cells.len().saturating_sub(1) {
        if sites.len() >= max_sites {
            break;
        }
        if rises[k] < 2.0 || rises[k] < rises[k - 1].max(rises[k + 1]) {
            continue;
        }
        let rp = route.points[k];
        let (near, best_d) = guide
            .iter()
            .enumerate()
            .map(|(i, p)| (i, (p[0] - rp[0]).hypot(p[1] - rp[1])))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        if near < 3
            || near >= guide.len().saturating_sub(4)
            || sites.last().is_some_and(|&(prev, _)| near < prev + 4)
            || best_d > COARSE_PX as f64
        {
            continue;
        }
        let c = route.cells[k];
        let surface = network.spill[c[0] as usize * n + c[1] as usize];
        if let Ok(lake) = survey_lake(domain, guide[near], surface, Some(guide[near + 3])) {
            sites.push((near, Some(lake)));
        }
    }

    let last_lake = if route.end == RouteEnd::Lake {
        let stage = *floor.last().unwrap() + settings.lake_rise.min(8.0);
        Some(survey_lake(domain, *guide.last().unwrap(), stage, None)?)
    } else {
        None
    };
    sites.push((guide.len() - 1, last_lake));

    let mut legs = Vec::with_capacity(sites.len());
    let mut start = 0usize;
    let mut previous: Option<Patch> = None;
    for (k, lake) in sites {
        let raw_sec = &guide[start..=k];
        let mut section = raw_sec.to_vec();
        if let Some(up) = &previous {
            section = shore_guide(up, &section, true)?;
        }
        if let Some(dn) = &lake {
            section = shore_guide(dn, &section, false)?;
        }
        let leg_flow = interp_1d(
            &chainage_f64(&section, bpp),
            &chainage_f64(raw_sec, bpp),
            &q[start..=k],
        );
        legs.push(Leg {
            section,
            flow: leg_flow,
            upstream: previous,
            downstream: lake.clone(),
        });
        start = k;
        previous = lake;
    }
    Ok(legs)
}

/// Refine a watershed route end-to-end (`diffusion_river_network._refine`, `budgeted=false`).
pub fn refine_route<D: TerrainSource>(
    domain: &mut D,
    network: &Drainage,
    route: &Route,
    parent: Option<&[[i32; 2]]>,
    graph: &Hydrograph,
    settings: &Settings,
) -> Result<RefinedRoute, Unsuitable> {
    let bpp = domain.blocks_per_pixel();
    let step_cap = settings.step_cap();
    let profile = domain.profile();
    let guide_timer = profile.scope("guide", 0);
    let (mut guide, q, floor) = valley_guide(domain, route, settings)?;
    drop(guide_timer);

    if let Some(parent_pts) = parent {
        if parent_pts.is_empty() {
            return Err(Unsuitable::new("missing decoded confluence"));
        }
        let end = *guide.last().unwrap();
        let mut k = parent_pts
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                let da = (a[0] as f64 - end[0]).powi(2) + (a[1] as f64 - end[1]).powi(2);
                let db = (b[0] as f64 - end[0]).powi(2) + (b[1] as f64 - end[1]).powi(2);
                da.total_cmp(&db)
            })
            .unwrap()
            .0;
        let min_fl = floor[..floor.len() - 1]
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let limit = (min_fl + 0.5).floor() as i32;
        while k + 1 < parent_pts.len()
            && graph.level_at(parent_pts[k][0], parent_pts[k][1]) > limit
        {
            k += 1;
        }
        let pk = [parent_pts[k][0] as f64, parent_pts[k][1] as f64];
        if (pk[0] - end[0]).hypot(pk[1] - end[1]) > 1.5 * COARSE_PX as f64 {
            return Err(Unsuitable::new("missing decoded confluence"));
        }
        *guide.last_mut().unwrap() = pk;
    }
    if route.end == RouteEnd::Ocean {
        let _anchor = profile.scope("sea_anchor", 0);
        let anchor = sea_anchor(domain, *guide.last().unwrap())?;
        *guide.last_mut().unwrap() = anchor;
    }

    let mut channels: Vec<Channel> = Vec::new();
    let mut patches: Vec<Patch> = Vec::new();
    let mut lakes: Vec<Patch> = Vec::new();
    let mut incomplete = None;

    let leg_res = (|| -> Result<(), Unsuitable> {
        let leg_timer = profile.scope("lake_legs", 0);
        let legs = build_legs(domain, network, route, &guide, &q, &floor, settings)?;
        drop(leg_timer);
        for leg in legs {
            let sea = leg.downstream.is_none() && route.end == RouteEnd::Ocean;
            let trace_timer = profile.scope("trace", 0);
            let mut channel = trace_channel(
                domain,
                &leg.section,
                &leg.flow,
                graph,
                settings,
                leg.upstream.as_ref(),
                leg.downstream.as_ref(),
                sea,
                leg.upstream.is_none(),
            )?;
            drop(trace_timer);
            let mut pending: Vec<&Patch> = Vec::new();
            if let Some(up) = &leg.upstream {
                pending.push(up);
            }
            if let Some(dn) = &leg.downstream {
                pending.push(dn);
            }
            let fragments = channel_patches(domain, &mut channel, graph, &pending, settings)?;
            let joined = channel.joined;
            channels.push(channel);
            patches.extend(fragments);
            if joined {
                break;
            }
            if let Some(dn) = leg.downstream {
                patches.push(dn.clone());
                lakes.push(dn);
            }
        }
        Ok(())
    })();
    if let Err(exc) = leg_res {
        if lakes.is_empty() {
            return Err(exc);
        }
        incomplete = Some(exc.message);
    }

    let total_len: f64 = channels
        .iter()
        .map(|c| *c.along.last().unwrap_or(&0.0))
        .sum();
    if total_len < settings.min_length {
        return Err(Unsuitable::new(
            "decoded chain below minimum exposed length",
        ));
    }

    let admission = profile.scope("admission", 0);
    let mut staged = graph.clone();
    if !staged.admit(&patches, step_cap)? {
        return Err(Unsuitable::new("decoded basin already retained"));
    }
    for ch in &channels {
        verify_channel(&staged, ch, domain)?;
    }

    // Measure diagnostic fitness on this candidate's own isolated Hydrograph.
    drop(admission);
    let _fitness = profile.scope("fitness", 0);
    let mut solo = Hydrograph::new();
    let _ = solo.admit(&patches, step_cap)?;
    let sea_outlet = channels.last().is_some_and(|c| c.sea);
    let mut wet_px = 0.0_f64;
    let mut cut_sum = 0.0_f64;
    let mut fill_sum = 0.0_f64;
    let psize = PATCH_PX as usize;
    for patch in solo.patches.values() {
        wet_px += patch.levels.iter().filter(|&&l| l != 0).count() as f64;
        if let Ok(ground) = domain.window(patch.bounds) {
            for idx in 0..psize * psize {
                let g = ground[idx];
                let mut ed = g;
                if let Some(fs) = &patch.fills {
                    ed = ed.max(fs[idx]);
                }
                ed = ed.min(patch.beds[idx]);
                if sea_outlet && patch.levels[idx] == 0 && g >= 0.0 && ed < 0.0 {
                    wet_px += 1.0;
                }
                let delta = (ed - g) as f64;
                if delta < 0.0 {
                    cut_sum += -delta;
                } else if delta > 0.0 {
                    fill_sum += delta;
                }
            }
        }
    }

    let mut drop = 0.0_f64;
    for ch in &channels {
        if let (Some(&first), Some(&last)) = (ch.stages.first(), ch.stages.last()) {
            drop += ((first - last) as f64).max(0.0);
        }
    }
    let pixel_area = bpp * bpp;
    let lake_area: f64 = lakes
        .iter()
        .map(|l| l.levels.iter().filter(|&&v| v != 0).count() as f64 * pixel_area)
        .sum();
    let solo_patches: Vec<Patch> = solo.patches.into_values().map(|p| (*p).clone()).collect();

    Ok(RefinedRoute {
        staged,
        channels,
        lakes,
        patches: solo_patches,
        incomplete,
        length: total_len,
        drop,
        sea_outlet,
        lake_area,
        cut_mean: cut_sum / wet_px.max(1.0),
        fill_mean: fill_sum / wet_px.max(1.0),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct SyntheticSlopedValley {
        bounds: Bounds,
        bpp: f64,
    }

    impl SyntheticSlopedValley {
        fn height_at(&self, i: f64, j: f64) -> f64 {
            // Slopes down from i=0 (~100 blocks) to i=900 (~-10 blocks ocean after i=820),
            // with a gentle V-valley centered at j=256.
            let along = 95.0 - 0.12 * i;
            let across = ((j - 256.0).abs() * 0.15).min(30.0);
            if i > 820.0 {
                -5.0 - 0.05 * (i - 820.0)
            } else {
                along + across
            }
        }
    }

    impl TerrainSource for SyntheticSlopedValley {
        fn origin(&self) -> [i32; 2] {
            [self.bounds.i0, self.bounds.j0]
        }
        fn bounds(&self) -> Bounds {
            self.bounds
        }
        fn blocks_per_pixel(&self) -> f64 {
            self.bpp
        }
        fn vertical_mpb(&self) -> f32 {
            5.5
        }
        fn seed(&self) -> u64 {
            77
        }
        fn latent_elevation_at(&self, point: [f64; 2]) -> f64 {
            self.height_at(point[0], point[1])
        }
        fn window(&mut self, bounds: Bounds) -> Result<Vec<f32>, Unsuitable> {
            let h = bounds.h();
            let w = bounds.w();
            let mut out = Vec::with_capacity(h * w);
            for y in 0..h {
                for x in 0..w {
                    out.push(
                        self.height_at((bounds.i0 + y as i32) as f64, (bounds.j0 + x as i32) as f64)
                            as f32,
                    );
                }
            }
            Ok(out)
        }
        fn block_height_at(&mut self, i: i32, j: i32) -> Result<f32, Unsuitable> {
            Ok(self.height_at(i as f64, j as f64) as f32)
        }
    }

    #[test]
    fn trace_and_project_channel_down_sloped_valley_to_sea() {
        let mut dom = SyntheticSlopedValley {
            bounds: Bounds::new(0, 0, 1024, 512),
            bpp: 30.0 / 11.0,
        };
        let settings = Settings::from_env(dom.bpp, 5.5);
        let route = Route {
            cells: vec![[1, 2], [2, 2], [3, 2], [4, 2], [5, 2], [6, 2]],
            points: vec![
                [128.0, 260.0],
                [256.0, 250.0],
                [384.0, 262.0],
                [512.0, 252.0],
                [640.0, 258.0],
                [860.0, 256.0],
            ],
            flow: vec![0.2, 0.5, 1.0, 1.8, 3.0, 4.5],
            end: RouteEnd::Ocean,
            distance: 2000.0,
            key: "77/128/260".into(),
            parent: None,
        };
        let (mut guide, q, _) = valley_guide(&dom, &route, &settings).unwrap();
        let sea_pt = sea_anchor(&mut dom, *guide.last().unwrap()).unwrap();
        *guide.last_mut().unwrap() = sea_pt;

        let graph = Hydrograph::new();
        let mut channel = trace_channel(
            &mut dom, &guide, &q, &graph, &settings, None, None, true, true,
        )
        .unwrap();
        assert!(channel.sea);
        assert!(channel.stages[0] > 0);
        assert_eq!(*channel.stages.last().unwrap(), 0);
        assert_eq!(channel.morphology.len(), channel.path.len());

        let patches = channel_patches(&mut dom, &mut channel, &graph, &[], &settings).unwrap();
        assert!(!patches.is_empty());
        let mut staged = Hydrograph::new();
        assert!(staged.admit(&patches, settings.step_cap()).unwrap());
        verify_channel(&staged, &channel, &mut dom).unwrap();
    }
}
