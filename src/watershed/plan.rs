//! Continental watershed planning, disk persistence, and pure-Rust `WatershedEngine`.
//! Direct Rust port of `watershed.py`, `watershed_maps.py`, and `continental.py`
//! (`continental-v2` planner only — zero legacy v1/coastal/inland paths).
use super::{
    Bounds, COARSE_PX, DRAIN_CELL_PX, DRAIN_SIDE, GRID, LATENT_CENTER, LATENT_SCALE,
    PATCH_PX, PLAN_ORIGIN, PLAN_SPAN, Rng, SIDE, STENCIL_PAD, STRIDE, Settings, Unsuitable,
    binary_dilation_box,
    coast::{
        CoarseTile, climate_on_land, connected_ocean, continent_cell, discover, land_key,
        latent_terrain, tile_key, tile_start, work_counts,
    },
    corridor::{Channel, refine_route},
    decoded::{DecodedTileCache, TerrainSource, WatershedDomain, survey_lake},
    drainage::{Catchment, Drainage, Route, RouteEnd, aggregate, drainage, routes},
    hydrograph::{CompactPatch, FrozenHydrograph, Hydrograph, Patch},
    minmax_filter_2d,
};
use crate::overview::{
    FAST_OVERVIEW_SIDE, FAST_OVERVIEW_STRIDE, PreviewSlice, build_overview_payload,
    coarse_planning_field, planning_field, slice_continent_previews,
};
use crate::pipeline::{Base, CacheStats, Grid, Rect, Timings, World};
use crate::tile_log::{SurveyDeltaLog, WaterSimTimings};
use anyhow::{Context, Result, ensure};
use lru::LruCache;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

const DOMAIN_CACHE: usize = 32;
const OVERVIEW_CACHE: usize = 64;
const EXPLORED_TILES_CAP: usize = 512;
const PROJECTION_BYTES: usize = 128 << 20;
const PLAN_MAGIC: &[u8; 4] = b"OXWP";
const PLAN_VERSION: u32 = 1;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct SurveyProgress {
    cell: (i32, i32),
    started: Instant,
    last: Instant,
    before_counts: [u64; 3],
    last_counts: [u64; 3],
    last_timings: Timings,
    last_cache: CacheStats,
    stage: String,
    detail: String,
}

impl SurveyProgress {
    fn new<B: Base>(cell: (i32, i32), world: &World<B>) -> Self {
        let now = Instant::now();
        Self {
            cell,
            started: now,
            last: now,
            before_counts: world.counts,
            last_counts: world.counts,
            last_timings: world.timings(),
            last_cache: world.cache_stats(),
            stage: String::new(),
            detail: String::new(),
        }
    }

    fn phase<B: Base>(&mut self, stage: &str, detail: &str, world: &World<B>) {
        let changed = self.stage != stage;
        self.stage.clear();
        self.stage.push_str(stage);
        self.detail.clear();
        self.detail.push_str(detail);
        self.tick(world, changed);
    }

    fn tick<B: Base>(&mut self, world: &World<B>, force: bool) {
        let now = Instant::now();
        if !force && now.duration_since(self.last) < SurveyDeltaLog::DEFAULT_INTERVAL {
            return;
        }
        self.last = now;
        let counts = world.counts;
        let timings = world.timings();
        let cache = world.cache_stats();
        let line = SurveyDeltaLog {
            cell: self.cell,
            elapsed: now.duration_since(self.started),
            stage: self.stage.clone(),
            detail: self.detail.clone(),
            windows_delta: std::array::from_fn(|i| counts[i].saturating_sub(self.before_counts[i])),
            timings_delta: timings.since(&self.last_timings),
            cache_delta: cache.since(&self.last_cache),
        }
        .format_line();
        self.last_counts = counts;
        self.last_timings = timings;
        self.last_cache = cache;
        eprintln!("{line}");
    }
}

struct RouteRecord {
    route: Route,
    channels: Vec<Channel>,
    lakes: Vec<Patch>,
    reason: Option<String>,
    order: i32,
    fitness: Option<f64>,
}

fn record_owner(
    owners: &mut HashMap<(i32, i32), Vec<(String, Vec<u8>)>>,
    key: &str,
    patches: &[Patch],
) {
    let psize = PATCH_PX as usize;
    let nbytes = (psize * psize).div_ceil(8);
    for patch in patches {
        if !patch.levels.iter().any(|&l| l > 0) {
            continue;
        }
        let tile = (
            patch.bounds.i0.div_euclid(PATCH_PX),
            patch.bounds.j0.div_euclid(PATCH_PX),
        );
        let mut mask = vec![0u8; nbytes];
        for (idx, &lvl) in patch.levels.iter().enumerate() {
            if lvl > 0 {
                mask[idx / 8] |= 1u8 << (idx % 8);
            }
        }
        owners.entry(tile).or_default().push((key.to_owned(), mask));
    }
}

fn find_receiver(
    graph: &Hydrograph,
    owners: &HashMap<(i32, i32), Vec<(String, Vec<u8>)>>,
    channel: &Channel,
    upstream: Option<&Patch>,
) -> std::result::Result<(String, [i32; 2]), Unsuitable> {
    let &[x, z] = channel.path.last().unwrap();
    let stage = *channel.stages.last().unwrap();
    let psize = PATCH_PX as usize;
    for (i, j) in [(x, z), (x - 1, z), (x + 1, z), (x, z - 1), (x, z + 1)] {
        if graph.level_at(i, j) != stage {
            continue;
        }
        if let Some(up) = upstream {
            let li = i - up.bounds.i0;
            let lj = j - up.bounds.j0;
            if li >= 0
                && lj >= 0
                && li < up.bounds.h() as i32
                && lj < up.bounds.w() as i32
                && up.levels[li as usize * up.bounds.w() + lj as usize] > 0
            {
                continue;
            }
        }
        let tile = (i.div_euclid(PATCH_PX), j.div_euclid(PATCH_PX));
        let bit_idx = (i.rem_euclid(PATCH_PX) as usize) * psize + (j.rem_euclid(PATCH_PX) as usize);
        let byte = bit_idx / 8;
        let bit = 1u8 << (bit_idx % 8);
        if let Some(list) = owners.get(&tile) {
            for (owner_key, mask) in list {
                if (mask[byte] & bit) != 0 {
                    return Ok((owner_key.clone(), [i, j]));
                }
            }
        }
    }
    Err(Unsuitable::new("missing decoded confluence owner"))
}

fn extend_to_water(
    route: &Route,
    region: &Catchment,
    network: &Drainage,
    stems: &HashMap<usize, String>,
    limit: f64,
) -> std::result::Result<Route, Unsuitable> {
    if route.parent.is_none() {
        return Ok(route.clone());
    }
    let n = network.n;
    let last_cell = *route.cells.last().unwrap();
    let mut chain = vec![last_cell[0] as usize * n + last_cell[1] as usize];
    let mut distance = route.distance;
    let mut parent: Option<String>;
    loop {
        let p = *chain.last().unwrap();
        parent = stems.get(&p).cloned();
        if parent.is_some() {
            break;
        }
        let rec = network.receiver[p];
        if rec < 0 {
            break;
        }
        let ru = rec as usize;
        let diff = p.abs_diff(ru);
        let diag = diff == n - 1 || diff == n + 1;
        distance += DRAIN_CELL_PX as f64
            * region.blocks_per_pixel
            * if diag { std::f64::consts::SQRT_2 } else { 1.0 };
        if distance > limit {
            return Err(Unsuitable::new("no decoded receiver within route limit"));
        }
        chain.push(ru);
    }
    if chain.len() == 1 && parent.is_some() {
        let mut r = route.clone();
        r.parent = parent;
        return Ok(r);
    }
    let mut cells = route.cells[..route.cells.len() - 1].to_vec();
    let mut flow = route.flow[..route.flow.len() - 1].to_vec();
    for &idx in &chain {
        cells.push([(idx / n) as i32, (idx % n) as i32]);
        flow.push(network.runoff[idx]);
    }
    if parent.is_some() && flow.len() >= 2 {
        let len = flow.len();
        flow[len - 1] = flow[len - 2];
    }
    let p_last = *chain.last().unwrap();
    let end = if parent.is_some() {
        RouteEnd::Tributary
    } else if network.ocean[p_last] {
        RouteEnd::Ocean
    } else {
        RouteEnd::Lake
    };
    let points: Vec<[f64; 2]> = cells.iter().map(|&c| region.native(c)).collect();
    Ok(Route {
        cells,
        points,
        flow,
        end,
        distance,
        key: route.key.clone(),
        parent,
    })
}

fn compute_orders(records: &mut [RouteRecord], contacts: &HashMap<String, usize>) {
    let mut incoming: HashMap<String, BTreeMap<usize, Vec<i32>>> = HashMap::new();
    for item in records.iter_mut().rev() {
        if item.channels.is_empty() {
            continue;
        }
        let mut order = 1i32;
        if let Some(joins) = incoming.remove(&item.route.key) {
            for (_pos, mut branches) in joins {
                branches.push(order);
                let highest = branches.iter().copied().max().unwrap();
                let count = branches.iter().filter(|&&v| v == highest).count();
                order = highest + i32::from(count >= 2);
            }
        }
        item.order = order;
        if let Some(parent) = &item.route.parent
            && let Some(&pos) = contacts.get(&item.route.key)
        {
            incoming
                .entry(parent.clone())
                .or_default()
                .entry(pos)
                .or_default()
                .push(order);
        }
    }
}

/// Shortlist enclosed inland bowls between drainage paths (`watershed._closed_lakes`).
fn closed_lakes<D: TerrainSource>(
    field: &[f32],
    land: &[bool],
    fsize: usize,
    origin: [i32; 2],
    domain: &mut D,
    graph: &mut Hydrograph,
    quota: usize,
    step_cap: i32,
) -> Vec<Patch> {
    if quota == 0 || fsize < 22 {
        return Vec::new();
    }
    let cells_per_row = fsize / DRAIN_SIDE;
    let strip_rows = DRAIN_SIDE * 8;
    let mut lows: Vec<(usize, usize, f32)> = Vec::new();

    for start in (0..fsize).step_by(strip_rows) {
        let end = (start + strip_rows).min(fsize);
        let lo = start.saturating_sub(8);
        let hi = (end + 8).min(fsize);
        let sh = hi - lo;
        let low_strip = minmax_filter_2d(&field[lo * fsize..hi * fsize], sh, fsize, 17, false, None);
        let tile_rows = (end - start) / DRAIN_SIDE;
        for tr in 0..tile_rows {
            for tc in 0..cells_per_row {
                let mut best_h = f32::INFINITY;
                let mut bi = 0usize;
                let mut bj = 0usize;
                for di in 0..DRAIN_SIDE {
                    let gi = start + tr * DRAIN_SIDE + di;
                    let row = gi * fsize + tc * DRAIN_SIDE;
                    for dj in 0..DRAIN_SIDE {
                        let v = field[row + dj];
                        if v < best_h {
                            best_h = v;
                            bi = gi;
                            bj = tc * DRAIN_SIDE + dj;
                        }
                    }
                }
                if bi >= 10
                    && bj >= 10
                    && bi < fsize - 10
                    && bj < fsize - 10
                    && land[bi * fsize + bj]
                    && best_h > 1.0
                    && best_h == low_strip[(bi - lo) * fsize + bj]
                {
                    lows.push((bi, bj, best_h));
                }
            }
        }
    }

    let mut ranked: Vec<(f64, usize, usize, f64)> = Vec::with_capacity(lows.len());
    for (bi, bj, h) in lows {
        let hf = h as f64;
        let mut crest = f64::INFINITY;
        for &(di, dj) in &[(1isize, 0isize), (0, 1), (1, 1), (1, -1)] {
            for sign in [-1isize, 1] {
                let mut high = hf;
                for step in [3isize, 6, 10] {
                    let yi = (bi as isize + di * sign * step) as usize;
                    let xj = (bj as isize + dj * sign * step) as usize;
                    high = high.max(field[yi * fsize + xj] as f64);
                }
                crest = crest.min(high);
            }
        }
        ranked.push((hf - crest, bi, bj, crest));
    }
    ranked.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut out = Vec::new();
    for &(_diff, bi, bj, crest) in ranked.iter().take(quota) {
        let h = field[bi * fsize + bj] as f64;
        if crest < h + 1.0 {
            break;
        }
        let point = [
            origin[0] as f64 + (bi as f64) * LATENT_SCALE as f64 + LATENT_CENTER,
            origin[1] as f64 + (bj as f64) * LATENT_SCALE as f64 + LATENT_CENTER,
        ];
        let Ok(lake) = survey_lake(domain, point, crest, None) else {
            continue;
        };
        let bounds = lake.bounds.nearby(1);
        let rh = bounds.h();
        let rw = bounds.w();
        let mut padded_wet = vec![false; rh * rw];
        let lw = lake.bounds.w();
        for y in 0..lake.bounds.h() {
            for x in 0..lw {
                if lake.levels[y * lw + x] > 0 {
                    padded_wet[(y + 1) * rw + (x + 1)] = true;
                }
            }
        }
        let rim = binary_dilation_box(&padded_wet, rh, rw, 1);
        let mut bed = vec![f32::INFINITY; rh * rw];
        let mut levels = vec![0i16; rh * rw];
        graph.project(bounds, &mut bed, &mut levels, 1.0);
        let conflict = (0..rh * rw).any(|p| rim[p] && (bed[p].is_finite() || levels[p] > 0));
        if !conflict && graph.admit(&[lake.clone()], step_cap).unwrap_or(false) {
            out.push(lake);
        }
    }
    out
}

fn round_n(v: f64, digits: i32) -> f64 {
    let scale = 10_f64.powi(digits);
    (v * scale).round() / scale
}

fn simplify_points(points: &[[f64; 2]], max_pts: usize) -> Vec<[f64; 2]> {
    if points.is_empty() {
        return Vec::new();
    }
    if points.len() <= max_pts {
        return points
            .iter()
            .map(|p| [round_n(p[0], 2), round_n(p[1], 2)])
            .collect();
    }
    let last = points.len() - 1;
    let mut out = Vec::with_capacity(max_pts);
    let mut prev = usize::MAX;
    for k in 0..max_pts {
        let idx = ((last as f64) * (k as f64) / ((max_pts - 1) as f64)).round() as usize;
        if idx != prev {
            out.push([round_n(points[idx][0], 2), round_n(points[idx][1], 2)]);
            prev = idx;
        }
    }
    out
}

fn channel_samples(channels: &[Channel], origin: [i32; 2], limit: usize) -> (Vec<Value>, Vec<f64>) {
    let mut distance = 0.0_f64;
    let mut samples = Vec::new();
    let mut ground = Vec::new();
    let total_len: usize = channels.iter().map(|c| c.path.len()).sum();
    if total_len == 0 {
        return (samples, ground);
    }
    for c in channels {
        let clen = c.path.len();
        let count = clen.min(((limit * clen) as f64 / total_len as f64).round().max(2.0) as usize);
        for k in 0..count {
            let idx = if count <= 1 {
                0
            } else {
                ((clen - 1) * k) / (count - 1)
            };
            let x = (c.path[idx][0] as f64 - origin[0] as f64 - LATENT_CENTER) / LATENT_SCALE as f64;
            let z = (c.path[idx][1] as f64 - origin[1] as f64 - LATENT_CENTER) / LATENT_SCALE as f64;
            ground.push(round_n(c.ground[idx], 2));
            samples.push(json!([
                round_n(x, 3),
                round_n(z, 3),
                round_n(distance + c.along[idx], 1),
                c.stages[idx],
                round_n(c.flow[idx], 3),
                round_n(c.width[idx], 2),
                round_n(c.depth[idx], 2),
                c.morphology[idx].as_str(),
                round_n(c.valley_width[idx], 1),
                round_n(c.floodplain_width[idx], 1),
            ]));
        }
        distance += *c.along.last().unwrap_or(&0.0);
    }
    (samples, ground)
}

fn crossing_sample(graph: &Hydrograph, land: &[bool], fsize: usize, origin: [i32; 2], bpp: f64) -> Vec<usize> {
    let span = (8000.0 / bpp).round().max(1.0) as i32;
    let width = ((span as f64) / LATENT_SCALE as f64).ceil() as usize;
    if width > fsize {
        return Vec::new();
    }
    let mut rng = Rng::from_words(&[42]);
    let mut counts = Vec::new();
    for axis in 0..2 {
        let mut taken = 0usize;
        for _ in 0..4096 {
            let i = rng.usize_below(fsize);
            let j = rng.usize_below(fsize - width + 1);
            let all_land = if axis == 0 {
                (0..width).all(|k| land[i * fsize + j + k])
            } else {
                (0..width).all(|k| land[(j + k) * fsize + i])
            };
            if !all_land {
                continue;
            }
            let (pi, pj) = if axis == 0 { (i, j) } else { (j, i) };
            let si = origin[0] + (pi as i32) * LATENT_SCALE;
            let sj = origin[1] + (pj as i32) * LATENT_SCALE;
            let bounds = if axis == 0 {
                Bounds::new(si, sj, si + 1, sj + span)
            } else {
                Bounds::new(si, sj, si + span, sj + 1)
            };
            let mut line = vec![0i16; span as usize];
            let psize = PATCH_PX as usize;
            for key in bounds.tile_keys(PATCH_PX) {
                let Some(patch) = graph.patches.get(&key) else {
                    continue;
                };
                let Some(win) = bounds.intersect(patch.bounds) else {
                    continue;
                };
                for gi in win.i0..win.i1 {
                    for gj in win.j0..win.j1 {
                        let li = (gi - patch.bounds.i0) as usize;
                        let lj = (gj - patch.bounds.j0) as usize;
                        let idx = if axis == 0 {
                            (gj - sj) as usize
                        } else {
                            (gi - si) as usize
                        };
                        line[idx] = patch.levels[li * psize + lj];
                    }
                }
            }
            graph.project_lakes(bounds, &mut line, 0);
            let mut crossings = usize::from(line[0] > 0);
            for w in line.windows(2) {
                if w[1] > 0 && w[0] <= 0 {
                    crossings += 1;
                }
            }
            counts.push(crossings);
            taken += 1;
            if taken == 64 {
                break;
            }
        }
    }
    counts
}

/// Complete finalized continental watershed plan (compact hydrograph + map overlays + preview).
#[derive(Clone)]
pub struct ContinentPlan {
    pub index: Value,
    pub preview: Vec<i16>,
    pub overlays: HashMap<(i32, i32), Vec<u8>>,
    pub hydrograph: FrozenHydrograph,
}

impl ContinentPlan {
    pub fn owner(&self) -> Option<(i32, i32)> {
        let arr = self.index.get("owner")?.as_array()?;
        if arr.len() != 2 {
            return None;
        }
        Some((arr[0].as_i64()? as i32, arr[1].as_i64()? as i32))
    }

    pub fn land_key(&self) -> Option<&str> {
        self.index.get("landKey")?.as_str()
    }

    pub fn memory_bytes(&self) -> usize {
        self.hydrograph.memory_bytes()
            + self.preview.len() * 2
            + self.overlays.values().map(Vec::len).sum::<usize>()
    }

    /// Atomically publish finalized plan to disk with SHA-256 integrity footer.
    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut buf = Vec::with_capacity(self.memory_bytes() + 4096);
        buf.extend_from_slice(PLAN_MAGIC);
        buf.extend_from_slice(&PLAN_VERSION.to_le_bytes());
        let idx_bytes = serde_json::to_vec(&self.index)?;
        buf.extend_from_slice(&(idx_bytes.len() as u32).to_le_bytes());
        buf.extend_from_slice(&idx_bytes);
        buf.extend_from_slice(&(self.preview.len() as u32).to_le_bytes());
        for &v in &self.preview {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        let mut keys: Vec<(i32, i32)> = self.overlays.keys().copied().collect();
        keys.sort_unstable();
        buf.extend_from_slice(&(keys.len() as u32).to_le_bytes());
        for key in keys {
            let data = &self.overlays[&key];
            buf.extend_from_slice(&key.0.to_le_bytes());
            buf.extend_from_slice(&key.1.to_le_bytes());
            buf.extend_from_slice(&(data.len() as u32).to_le_bytes());
            buf.extend_from_slice(data);
        }
        self.hydrograph.write_to(&mut buf);
        let digest = Sha256::digest(&buf);
        buf.extend_from_slice(&digest);

        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = path.with_file_name(format!(".tmp.{}.{seq}.plan", std::process::id()));
        if let Err(e) = std::fs::write(&tmp, &buf) {
            let _ = std::fs::remove_file(&tmp);
            return Err(e.into());
        }
        if let Err(e) = std::fs::rename(&tmp, path) {
            let _ = std::fs::remove_file(&tmp);
            return Err(e.into());
        }
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        ensure!(bytes.len() >= 44, "truncated watershed plan");
        let (body, foot) = bytes.split_at(bytes.len() - 32);
        let expected = Sha256::digest(body);
        ensure!(expected.as_slice() == foot, "watershed plan checksum mismatch");

        let mut cur = body;
        ensure!(&cur[..4] == PLAN_MAGIC, "bad watershed plan magic");
        cur = &cur[4..];
        let ver = read_u32(&mut cur)?;
        ensure!(ver == PLAN_VERSION, "unsupported watershed plan version {ver}");

        let idx_len = read_u32(&mut cur)? as usize;
        ensure!(idx_len <= cur.len(), "truncated plan index");
        let index: Value = serde_json::from_slice(&cur[..idx_len])?;
        validate_index(&index)?;
        cur = &cur[idx_len..];

        let prev_len = read_u32(&mut cur)? as usize;
        ensure!(prev_len * 2 <= cur.len(), "truncated preview");
        let mut preview = Vec::with_capacity(prev_len);
        for chunk in cur[..prev_len * 2].chunks_exact(2) {
            preview.push(i16::from_le_bytes([chunk[0], chunk[1]]));
        }
        cur = &cur[prev_len * 2..];

        let ov_cnt = read_u32(&mut cur)? as usize;
        let mut overlays = HashMap::with_capacity(ov_cnt);
        for _ in 0..ov_cnt {
            let di = read_i32(&mut cur)?;
            let dj = read_i32(&mut cur)?;
            let len = read_u32(&mut cur)? as usize;
            ensure!(len <= cur.len(), "truncated overlay");
            overlays.insert((di, dj), cur[..len].to_vec());
            cur = &cur[len..];
        }
        let hydrograph = FrozenHydrograph::read_from(&mut cur)?;
        ensure!(cur.is_empty(), "trailing bytes in watershed plan");
        Ok(Self {
            index,
            preview,
            overlays,
            hydrograph,
        })
    }

    /// Fast index-only reader for `/map/domains` listing without decoding patches.
    pub fn load_index(path: &Path) -> Result<Value> {
        use std::io::Read;
        let mut f = std::fs::File::open(path)?;
        let mut hdr = [0u8; 12];
        f.read_exact(&mut hdr)?;
        ensure!(&hdr[..4] == PLAN_MAGIC, "bad plan magic");
        let ver = u32::from_le_bytes(hdr[4..8].try_into().unwrap());
        ensure!(ver == PLAN_VERSION, "bad plan version");
        let idx_len = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
        ensure!(idx_len <= (1 << 20), "oversized plan index");
        let mut buf = vec![0u8; idx_len];
        f.read_exact(&mut buf)?;
        let index: Value = serde_json::from_slice(&buf)?;
        validate_index(&index)?;
        Ok(index)
    }
}

fn validate_index(index: &Value) -> Result<()> {
    let obj = index.as_object().context("plan index not an object")?;
    let owner = obj
        .get("owner")
        .and_then(Value::as_array)
        .context("missing owner")?;
    ensure!(
        owner.len() == 2 && owner.iter().all(|v| v.as_i64().is_some()),
        "invalid owner"
    );
    let domains = obj
        .get("domains")
        .and_then(Value::as_array)
        .context("missing domains")?;
    for row in domains {
        let a = row.as_array().context("bad domain row")?;
        ensure!(
            a.len() == 4 && a.iter().all(|v| v.as_i64().is_some()),
            "invalid domain row"
        );
    }
    let stats = obj
        .get("stats")
        .and_then(Value::as_object)
        .context("missing stats")?;
    ensure!(
        stats.contains_key("landArea") && stats.contains_key("retained"),
        "incomplete stats"
    );
    Ok(())
}

fn read_u32(cur: &mut &[u8]) -> Result<u32> {
    ensure!(cur.len() >= 4, "unexpected EOF");
    let v = u32::from_le_bytes(cur[..4].try_into().unwrap());
    *cur = &cur[4..];
    Ok(v)
}

fn read_i32(cur: &mut &[u8]) -> Result<i32> {
    ensure!(cur.len() >= 4, "unexpected EOF");
    let v = i32::from_le_bytes(cur[..4].try_into().unwrap());
    *cur = &cur[4..];
    Ok(v)
}

// A single digest covers an unsplit coarse component. For a split, index by
// the same sorted world cells used to name the file. Zero means unsurveyed.
type PlanKey = [u8; 32];

fn read_alias(path: &Path, cells: usize) -> Option<Vec<PlanKey>> {
    let data = std::fs::read(path).ok()?;
    if data.len() != 64 && data.len() != (cells + 1) * 32 {
        return None;
    }
    let (keys, checksum) = data.split_at(data.len() - 32);
    let name = path.file_name()?.to_str()?;
    let mut h = Sha256::new();
    h.update(name.as_bytes());
    h.update(keys);
    if h.finalize().as_slice() != checksum {
        return None;
    }
    let (keys, _) = keys.as_chunks::<32>();
    Some(if keys.len() == 1 { vec![keys[0]; cells] } else { keys.to_vec() })
}

fn save_alias(path: &Path, keys: &[PlanKey]) -> Result<()> {
    ensure!(!keys.is_empty(), "empty alias");
    let raw = if keys.iter().all(|key| *key == keys[0]) {
        &keys[0][..]
    } else {
        keys.as_flattened()
    };
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .context("bad alias filename")?;
    let mut h = Sha256::new();
    h.update(name.as_bytes());
    h.update(raw);
    let mut out = Vec::with_capacity(raw.len() + 32);
    out.extend_from_slice(raw);
    out.extend_from_slice(&h.finalize());
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, out)?;
    Ok(())
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn hex_decode(hex: &str) -> Result<Vec<u8>> {
    ensure!(hex.len().is_multiple_of(2), "odd hex length");
    let mut out = Vec::with_capacity(hex.len() / 2);
    for i in (0..hex.len()).step_by(2) {
        let b = u8::from_str_radix(&hex[i..i + 2], 16)?;
        out.push(b);
    }
    Ok(out)
}

fn shift_samples(item: &mut Value, ox: i32, oz: i32) {
    if let Some(samples) = item.get_mut("samples").and_then(Value::as_array_mut) {
        for sample in samples {
            if let Some(arr) = sample.as_array_mut()
                && arr.len() >= 2
                && let (Some(x), Some(z)) = (arr[0].as_f64(), arr[1].as_f64())
            {
                arr[0] = json!(round_n(x + ox as f64, 3));
                arr[1] = json!(round_n(z + oz as f64, 3));
            }
        }
    }
}

fn shift_pt(pt: &mut Value, ox: i32, oz: i32) {
    if let Some(arr) = pt.as_array_mut()
        && arr.len() == 2
        && let (Some(x), Some(z)) = (arr[0].as_f64(), arr[1].as_f64())
    {
        arr[0] = json!(round_n(x + ox as f64, 2));
        arr[1] = json!(round_n(z + oz as f64, 2));
    }
}

fn shift_path_list(list: &mut Value, ox: i32, oz: i32) {
    if let Some(paths) = list.as_array_mut() {
        for path in paths {
            if let Some(pts) = path.as_array_mut() {
                for pt in pts {
                    shift_pt(pt, ox, oz);
                }
            }
        }
    }
}

/// Complete pure-Rust continental watershed engine (`continental-v2`).
pub struct WatershedEngine {
    pub settings: Settings,
    pub plan_dir: Option<PathBuf>,
    pub overview_dir: Option<PathBuf>,
    coarse_cache: LruCache<(i32, i32), CoarseTile>,
    decoded: DecodedTileCache,
    plans: LruCache<(i32, i32), CachedPlan>,
    owners: HashMap<(i32, i32), (i32, i32)>,
    overviews: LruCache<(i32, i32, bool), Value>,
    saved_maps: Option<HashMap<(i32, i32), (PathBuf, Value)>>,
    explored_domains: BTreeSet<(i32, i32)>,
    explored_tiles: VecDeque<[i32; 4]>,
    explored_tile_set: HashSet<[i32; 4]>,
    cache_bytes: usize,
    active_seed: Option<u64>,
}

struct CachedPlan {
    plan: Arc<ContinentPlan>,
    cells: Vec<(i32, i32)>,
    bytes: usize,
}

impl WatershedEngine {
    pub fn new(settings: Settings, plan_dir: Option<PathBuf>) -> Self {
        let vmpb = settings.vertical_mpb as f32;
        let overview_dir = plan_dir
            .as_ref()
            .and_then(|d| d.parent().map(|p| p.join("overviews")));
        Self {
            settings,
            plan_dir,
            overview_dir,
            coarse_cache: LruCache::new(NonZeroUsize::new(256).unwrap()),
            decoded: DecodedTileCache::new(vmpb),
            plans: LruCache::new(NonZeroUsize::new(DOMAIN_CACHE).unwrap()),
            owners: HashMap::new(),
            overviews: LruCache::new(NonZeroUsize::new(OVERVIEW_CACHE).unwrap()),
            saved_maps: None,
            explored_domains: BTreeSet::new(),
            explored_tiles: VecDeque::new(),
            explored_tile_set: HashSet::new(),
            cache_bytes: 0,
            active_seed: None,
        }
    }

    /// Record a requested/generated terrain tile for dashboard visibility.
    pub fn record_explored_tile(&mut self, bounds: [i32; 4]) {
        for dk in domains_for_rect(bounds) {
            self.explored_domains.insert(dk);
        }
        if self.explored_tile_set.insert(bounds) {
            if self.explored_tiles.len() >= EXPLORED_TILES_CAP {
                if let Some(old) = self.explored_tiles.pop_front() {
                    self.explored_tile_set.remove(&old);
                }
            }
            self.explored_tiles.push_back(bounds);
        }
    }

    pub fn resident_plans(&self) -> Vec<((i32, i32), Arc<ContinentPlan>)> {
        self.plans
            .iter()
            .map(|(&owner, cached)| (owner, Arc::clone(&cached.plan)))
            .collect()
    }

    fn reset_for_seed(&mut self, seed: u64) {
        if self.active_seed != Some(seed) {
            self.owners.clear();
            self.plans.clear();
            self.overviews.clear();
            self.saved_maps = None;
            self.coarse_cache.clear();
            self.decoded.clear();
            self.explored_domains.clear();
            self.explored_tiles.clear();
            self.explored_tile_set.clear();
            self.cache_bytes = 0;
            self.active_seed = Some(seed);
        }
    }

    fn invalidate_plan_domains(&mut self, index: &Value) {
        if let Some(arr) = index.get("domains").and_then(Value::as_array) {
            for row in arr {
                if let Some(r) = row.as_array()
                    && r.len() >= 2
                    && let (Some(di), Some(dj)) = (r[0].as_i64(), r[1].as_i64())
                {
                    let (di, dj) = (di as i32, dj as i32);
                    self.overviews.pop(&(di, dj, false));
                    self.overviews.pop(&(di, dj, true));
                    if let Some(dir) = &self.overview_dir {
                        for tier in ["fast", "full"] {
                            let _ = std::fs::remove_file(dir.join(format!("{di}_{dj}_{tier}.json")));
                        }
                    }
                }
            }
        }
    }

    // Beach checks sample adjacent cells; borrow the cached planes for point reads.
    fn coarse_tile<B: Base>(&mut self, world: &mut World<B>, key: (i32, i32)) -> Result<&CoarseTile> {
        self.coarse_cache
            .try_get_or_insert(key, || Self::load_coarse_tile(world, key))
    }

    fn load_coarse_tile<B: Base>(world: &mut World<B>, key: (i32, i32)) -> Result<CoarseTile> {
        let (sx, sz) = tile_start(key);
        let side = SIDE as usize;
        let grid = world.coarse_field(Rect {
            i: sx,
            j: sz,
            h: side,
            w: side,
        })?;
        let plane = side * side;
        ensure!(grid.data.len() >= 5 * plane, "bad coarse field size");
        let field = grid.data[0..plane].to_vec();
        let temperature = grid.data[2 * plane..3 * plane].to_vec();
        let rain = grid.data[4 * plane..5 * plane].to_vec();
        ensure!(
            field
                .iter()
                .chain(&temperature)
                .chain(&rain)
                .all(|v| v.is_finite()),
            "non-finite continental terrain or climate"
        );
        Ok(CoarseTile {
            field,
            temperature,
            rain,
        })
    }

    fn lookup_cached_plan<B: Base>(
        &mut self,
        digest: &str,
        found: &HashMap<(i32, i32), Arc<ContinentPlan>>,
        progress: &mut SurveyProgress,
        world: &World<B>,
    ) -> Option<Arc<ContinentPlan>> {
        for (_, cached) in self.plans.iter() {
            if cached.plan.land_key() == Some(digest) {
                return Some(Arc::clone(&cached.plan));
            }
        }
        for plan in found.values() {
            if plan.land_key() == Some(digest) {
                return Some(Arc::clone(plan));
            }
        }
        if let Some(dir) = &self.plan_dir {
            let path = dir.join(format!("{digest}.plan"));
            if path.exists() {
                match ContinentPlan::load(&path) {
                    Ok(plan) if plan.land_key() == Some(digest) => {
                        let owner = plan.owner().unwrap_or((0, 0));
                        progress.phase("reused saved plan", &format!("owner={owner:?}"), world);
                        return Some(Arc::new(plan));
                    }
                    Ok(_) => {
                        self.saved_maps = None;
                        eprintln!("worldgen: rebuilding mismatched continent {digest}");
                    }
                    Err(exc) => {
                        self.saved_maps = None;
                        eprintln!("worldgen: rebuilding unreadable continent {digest}: {exc}");
                    }
                }
            }
        }
        None
    }

    fn build_continent<B: Base>(
        &mut self,
        world: &mut World<B>,
        seed: u64,
        coast: &mut super::coast::Coast,
        found: &HashMap<(i32, i32), Arc<ContinentPlan>>,
        missed_digest: Option<&str>,
        progress: &mut SurveyProgress,
        water_log: &mut WaterSimTimings,
    ) -> Result<Arc<ContinentPlan>> {
        let vmpb = self.settings.vertical_mpb as f32;
        let bpp = self.settings.blocks_per_pixel;
        let wide = (STRIDE + 2 * STENCIL_PAD) as usize;

        let t_lat = Instant::now();
        let (field, land, fsize, _latent_keys) = latent_terrain(coast, vmpb, |batch| {
            progress.tick(world, false);
            let rects: Vec<Rect> = batch
                .iter()
                .map(|&(ki, kj)| Rect {
                    i: ki * STRIDE - STENCIL_PAD,
                    j: kj * STRIDE - STENCIL_PAD,
                    h: wide,
                    w: wide,
                })
                .collect();
            world.prefetch(false, &rects)?;
            let mut out = Vec::with_capacity(batch.len());
            for &r in &rects {
                out.push(world.latent_elevation(r)?.data);
            }
            progress.tick(world, false);
            Ok(out)
        })?;
        water_log.latent_survey += t_lat.elapsed();
        let origin = [coast.base.0 * COARSE_PX, coast.base.1 * COARSE_PX];
        let digest = land_key(origin, &land, fsize);
        if let Some(ref dig) = digest
            && missed_digest != Some(dig.as_str())
            && let Some(plan) = self.lookup_cached_plan(dig, found, progress, world)
        {
            return Ok(plan);
        }

        let t_clim = Instant::now();
        let (_temp, coarse_rain) =
            climate_on_land(coast, &land, fsize, |k| self.coarse_tile(world, k).cloned())?;
        water_log.climate_land += t_clim.elapsed();

        let land_px = land.iter().filter(|&&b| b).count();
        let area = (land_px as f64) * (LATENT_SCALE as f64 * bpp).powi(2);
        let quota = (area * self.settings.source_density / 1e6 + 0.5).floor() as usize;
        progress.phase(
            "draining catchments",
            &format!("{} dry blocks²", area.round() as u64),
            world,
        );

        let t_drain = Instant::now();
        let region = aggregate(
            seed,
            origin,
            bpp,
            self.settings.vertical_mpb,
            &field,
            &land,
            fsize,
            Some((&coarse_rain, coast.size)),
            self.settings.rain_weight,
        );
        let network = drainage(&region, self.settings.lake_rise);
        let (sketches, eligible, coast_dist) = routes(&region, &network, &self.settings, quota);
        water_log.drainage += t_drain.elapsed();

        let dom_span = (fsize as i32) * LATENT_SCALE;
        let dom_bounds = Bounds::new(origin[0], origin[1], origin[0] + dom_span, origin[1] + dom_span);
        let settings = self.settings.clone();
        let step_cap = settings.step_cap();

        let mut domain = WatershedDomain {
            profile: Default::default(),
            world,
            tiles: &mut self.decoded,
            origin,
            bounds: dom_bounds,
            blocks_per_pixel: bpp,
            vertical_mpb: vmpb,
            seed,
            latent: &field,
            latent_size: fsize,
            used_keys: HashSet::new(),
        };

        let mut graph = Hydrograph::new();
        let mut retained: HashMap<String, Vec<[i32; 2]>> = HashMap::new();
        let mut records: Vec<RouteRecord> = Vec::with_capacity(sketches.len());
        let mut owners: HashMap<(i32, i32), Vec<(String, Vec<u8>)>> = HashMap::new();
        let mut contacts: HashMap<String, usize> = HashMap::new();
        let mut stems: HashMap<usize, String> = HashMap::new();
        let mut outlets: HashMap<(i32, i32), Vec<(usize, usize)>> = HashMap::new();
        let psize = PATCH_PX as usize;

        let before_routes = domain.world.cache_stats();
        let before_tiles = domain.tiles.stats();
        let before_counts = domain.world.counts;
        let before_time = domain.world.timings();
        let t_routes = Instant::now();
        let mut rejected = 0;
        let mut rejected_wall = std::time::Duration::ZERO;
        for (idx, sketch) in sketches.iter().enumerate() {
            let started = Instant::now();
            progress.phase(
                "decoding routes",
                &format!("{}/{}", idx + 1, sketches.len()),
                domain.world,
            );
            let mut rec = RouteRecord {
                route: sketch.clone(),
                channels: Vec::new(),
                lakes: Vec::new(),
                reason: None,
                order: 1,
                fitness: None,
            };

            let attempt = (|| -> std::result::Result<(super::corridor::RefinedRoute, Route, Option<usize>), Unsuitable> {
                let mut route = extend_to_water(sketch, &region, &network, &stems, settings.max_route)?;
                let parent_pts = route
                    .parent
                    .as_deref()
                    .and_then(|pk| retained.get(pk))
                    .map(Vec::as_slice);
                let refined = refine_route(&mut domain, &network, &route, parent_pts, &graph, &settings)?;

                // Protect previously accepted bed-only sea outlets.
                for patch in &refined.patches {
                    let tile = (
                        patch.bounds.i0.div_euclid(PATCH_PX),
                        patch.bounds.j0.div_euclid(PATCH_PX),
                    );
                    if let Some(pts) = outlets.get(&tile)
                        && pts.iter().any(|&(lx, lz)| patch.levels[lx * psize + lz] != 0)
                    {
                        return Err(Unsuitable::new("river crosses an existing sea outlet"));
                    }
                }

                let last = refined.channels.last().unwrap();
                let mut receiver = None;
                let mut contact_pos = None;
                if last.joined {
                    let upstream = if refined.channels.len() > 1 {
                        refined.lakes.last()
                    } else {
                        None
                    };
                    let (recv_key, pt) = find_receiver(&graph, &owners, last, upstream)?;
                    if let Some(rpts) = retained.get(&recv_key) {
                        let best = rpts
                            .iter()
                            .enumerate()
                            .min_by_key(|&(_, &[ri, rj])| {
                                i64::from(ri - pt[0]).pow(2) + i64::from(rj - pt[1]).pow(2)
                            })
                            .map(|(k, _)| k);
                        contact_pos = best;
                    }
                    receiver = Some(recv_key);
                }
                route.end = if last.joined {
                    RouteEnd::Tributary
                } else if last.sea {
                    RouteEnd::Ocean
                } else {
                    RouteEnd::Lake
                };
                route.parent = receiver;
                Ok((refined, route, contact_pos))
            })();

            domain.tiles.check()?;
            match attempt {
                Ok((refined, route, contact_pos)) => {
                    let c0 = route.cells[0];
                    let sea_d = coast_dist[c0[0] as usize * network.n + c0[1] as usize] as f64;
                    let fit = refined.fitness(sea_d);
                    if let Some(pos) = contact_pos {
                        contacts.insert(route.key.clone(), pos);
                    }
                    graph = refined.staged;
                    record_owner(&mut owners, &route.key, &refined.patches);
                    let wet_pts: Vec<[i32; 2]> = refined
                        .channels
                        .iter()
                        .flat_map(|c| {
                            c.path
                                .iter()
                                .zip(&c.stages)
                                .filter_map(|(&p, &s)| (s > 0).then_some(p))
                        })
                        .collect();
                    if let Some(last) = refined.channels.last() {
                        for (&[x, z], &st) in last.path.iter().zip(&last.stages) {
                            if st == 0 {
                                outlets
                                    .entry((x.div_euclid(PATCH_PX), z.div_euclid(PATCH_PX)))
                                    .or_default()
                                    .push((
                                        x.rem_euclid(PATCH_PX) as usize,
                                        z.rem_euclid(PATCH_PX) as usize,
                                    ));
                            }
                        }
                    }
                    for &[x, z] in &wet_pts {
                        let ci = (x - region.origin[0]).div_euclid(DRAIN_CELL_PX);
                        let cj = (z - region.origin[1]).div_euclid(DRAIN_CELL_PX);
                        if ci >= 0 && cj >= 0 && (ci as usize) < network.n && (cj as usize) < network.n {
                            let flat = ci as usize * network.n + cj as usize;
                            stems.entry(flat).or_insert_with(|| route.key.clone());
                        }
                    }
                    retained.insert(route.key.clone(), wet_pts);
                    rec.route = route;
                    rec.channels = refined.channels;
                    rec.lakes = refined.lakes;
                    rec.fitness = fit;
                    rec.reason = refined.incomplete;
                }
                Err(exc) => {
                    rec.reason = Some(exc.message);
                    rejected += 1;
                    rejected_wall += started.elapsed();
                }
            }
            records.push(rec);
        }

        let route_wall = t_routes.elapsed();
        water_log.route_decode += route_wall;
        eprintln!(
            "worldgen: routes {} rejected={}/{} ({:.1}ms inclusive)",
            domain.profile.summary(route_wall), rejected, records.len(), rejected_wall.as_secs_f64() * 1e3,
        );
        let counts = std::array::from_fn(|i| domain.world.counts[i] - before_counts[i]);
        let cache = domain.world.cache_stats().since(&before_routes);
        let (tiles, bytes) = domain.tiles.stats();
        let tiles = tiles.since(&before_tiles.0);
        eprintln!(
            "worldgen: route pipeline {} {} elevation_tiles(new={},ram={},disk={},evict={},spill={:.1}MiB)",
            domain.world.timings().summary(&before_time, counts),
            cache.decoder_summary(counts[2]),
            tiles.misses, tiles.hits - tiles.disk_hits, tiles.disk_hits, tiles.evictions,
            (bytes - before_tiles.1) as f64 / 1048576.0,
        );
        compute_orders(&mut records, &contacts);
        progress.phase("surveying closed basins", "", domain.world);
        let t_closed = Instant::now();
        let mut all_lakes: Vec<Patch> = records
            .iter()
            .flat_map(|r| r.lakes.iter().cloned())
            .collect();
        let closed = closed_lakes(
            &field,
            &land,
            fsize,
            origin,
            &mut domain,
            &mut graph,
            quota / 4,
            step_cap,
        );
        domain.tiles.check()?;
        all_lakes.extend(closed);
        graph.record_lakes(&all_lakes);
        water_log.closed_lakes += t_closed.elapsed();

        let used_vec: Vec<(i32, i32)> = domain.used_keys.iter().copied().collect();
        let (dec_win, lat_s2, lat_s1) = work_counts(&used_vec);

        progress.phase(
            "recording watershed paths",
            &format!("{} candidates", records.len()),
            domain.world,
        );

        let t_asm = Instant::now();
        let mut plan = assemble_plan(
            &graph,
            coast,
            &field,
            &land,
            fsize,
            origin,
            bpp,
            &settings,
            &records,
            area.round() as u64,
            quota,
            eligible,
            used_vec.len(),
            (dec_win, lat_s2, lat_s1),
            progress.started.elapsed().as_secs_f64(),
        );
        water_log.plan_assemble += t_asm.elapsed();
        if let Some(dig) = digest {
            plan.index["landKey"] = Value::String(dig);
        }
        let retained_cnt = records.iter().filter(|r| !r.channels.is_empty()).count();
        progress.phase(
            "planned",
            &format!(
                "{retained_cnt}/{} watershed routes, {} lakes, {dec_win} unique decoder windows",
                records.len(),
                plan.hydrograph.lakes.len()
            ),
            domain.world,
        );
        water_log.continents_surveyed += 1;
        Ok(Arc::new(plan))
    }

    fn component<B: Base>(
        &mut self,
        world: &mut World<B>,
        seed: u64,
        cell: (i32, i32),
        found: &HashMap<(i32, i32), Arc<ContinentPlan>>,
        water_log: &mut WaterSimTimings,
    ) -> Result<((i32, i32), Arc<ContinentPlan>)> {
        if let Some(&owner) = self.owners.get(&cell)
            && let Some(cached) = self.plans.get(&owner)
        {
            return Ok((owner, Arc::clone(&cached.plan)));
        }

        let key = tile_key(cell.0, cell.1);
        let (dsx, dsz) = tile_start(key);
        let anchor = (cell.0 - dsx, cell.1 - dsz);
        let mut progress = SurveyProgress::new(cell, world);
        progress.phase("tracing coastline", "", world);

        let t_coast = Instant::now();
        let vmpb = self.settings.vertical_mpb as f32;
        let mut coast = discover(|k| self.coarse_tile(world, k).cloned(), key, anchor, vmpb)?;
        water_log.coast_discover += t_coast.elapsed();
        let mut cells = Vec::new();
        for x in 0..coast.size {
            for z in 0..coast.size {
                if coast.land[x * coast.size + z] {
                    cells.push((coast.base.0 + x as i32, coast.base.1 + z as i32));
                }
            }
        }
        ensure!(!cells.is_empty(), "empty discovered coast");
        let anchor_idx = cells.binary_search(&cell).map_err(|_| anyhow::anyhow!("missing anchor"))?;

        let mut coarse_hasher = Sha256::new();
        for &(cx, cz) in &cells {
            coarse_hasher.update(cx.to_le_bytes());
            coarse_hasher.update(cz.to_le_bytes());
        }
        let coarse_hex = format!("{:x}", coarse_hasher.finalize());
        let alias_path = self.plan_dir.as_ref().map(|d| d.join(format!("{coarse_hex}.ref")));
        let mut aliases = alias_path.as_deref()
            .and_then(|path| read_alias(path, cells.len()))
            .unwrap_or_else(|| vec![[0; 32]; cells.len()]);
        let anchor_key = aliases[anchor_idx];
        let alias_digest = (anchor_key != [0; 32]).then(|| hex_encode(&anchor_key));

        let cached = alias_digest.as_deref()
            .and_then(|dig| self.lookup_cached_plan(dig, found, &mut progress, world));
        let mut plan_arc = if let Some(plan) = cached {
            plan
        } else {
            progress.phase(
                "generating heights",
                &format!("{} coarse land cells, anchor={cell:?}", cells.len()),
                world,
            );
            let plan = self.build_continent(
                world,
                seed,
                &mut coast,
                found,
                alias_digest.as_deref(),
                &mut progress,
                water_log,
            )?;
            // The common latent survey may have split this coarse component.
            // Only cache cells belonging to the requested piece.
            let home = plan.land_key().unwrap_or(&coarse_hex);
            let digest: PlanKey = hex_decode(home)?.try_into()
                .map_err(|_| anyhow::anyhow!("bad plan key length"))?;
            for (&(x, z), key) in cells.iter().zip(&mut aliases) {
                let i = (x - coast.base.0) as usize * coast.size + (z - coast.base.1) as usize;
                if coast.land[i] {
                    *key = digest;
                }
            }
            plan
        };
        let selected = aliases[anchor_idx];
        ensure!(selected != [0; 32], "survey lost its anchor");
        let mut keys = aliases.iter();
        cells.retain(|_| keys.next() == Some(&selected));
        let fallback_owner = cells[0];
        let fresh = plan_arc.owner().is_none();
        if fresh {
            let plan_mut = Arc::make_mut(&mut plan_arc);
            plan_mut.index["owner"] = json!([fallback_owner.0, fallback_owner.1]);
            if plan_mut.land_key().is_none() {
                plan_mut.index["landKey"] = Value::String(coarse_hex.clone());
            }
        }
        let owner = plan_arc.owner().unwrap_or(fallback_owner);

        if let Some(dir) = &self.plan_dir {
            let t_save = Instant::now();
            let home = plan_arc.land_key().unwrap_or(&coarse_hex).to_owned();
            let path = dir.join(format!("{home}.plan"));
            if fresh {
                if let Err(exc) = plan_arc.save(&path) {
                    eprintln!("worldgen: could not cache continent {owner:?}: {exc}");
                } else if let Some(saved) = &mut self.saved_maps {
                    saved.insert(owner, (path, plan_arc.index.clone()));
                }
            }
            if let Some(ref ap) = alias_path
                && alias_digest.as_deref() != Some(home.as_str())
                && let Err(exc) = save_alias(ap, &aliases)
            {
                eprintln!("worldgen: could not save alias for {owner:?}: {exc}");
            }
            water_log.plan_save += t_save.elapsed();
        }

        if let Some(existing) = self.plans.get_mut(&owner) {
            existing.cells.extend_from_slice(&cells);
            let cloned = Arc::clone(&existing.plan);
            for c in cells {
                self.owners.insert(c, owner);
            }
            return Ok((owner, cloned));
        }

        let size = plan_arc.memory_bytes();
        while !self.plans.is_empty()
            && (self.plans.len() >= DOMAIN_CACHE || self.cache_bytes + size > PROJECTION_BYTES)
        {
            if let Some((_, evicted)) = self.plans.pop_lru() {
                for c in evicted.cells {
                    self.owners.remove(&c);
                }
                self.cache_bytes = self.cache_bytes.saturating_sub(evicted.bytes);
            }
        }
        for &c in &cells {
            self.owners.insert(c, owner);
        }
        self.cache_bytes += size;
        self.invalidate_plan_domains(&plan_arc.index);
        self.plans.put(
            owner,
            CachedPlan {
                plan: Arc::clone(&plan_arc),
                cells,
                bytes: size,
            },
        );
        progress.phase(
            "ready",
            &format!("owner={owner:?}, {:.2} MiB projection", size as f64 / (1 << 20) as f64),
            world,
        );
        Ok((owner, plan_arc))
    }

    fn plans_for<B: Base>(
        &mut self,
        world: &mut World<B>,
        seed: u64,
        bounds: Bounds,
        water_log: &mut WaterSimTimings,
    ) -> Result<Vec<Arc<ContinentPlan>>> {
        let halo = 3 * COARSE_PX + (322.0 / self.settings.blocks_per_pixel).ceil() as i32 + 1;
        let mut found: HashMap<(i32, i32), Arc<ContinentPlan>> = HashMap::new();
        let vmpb = self.settings.vertical_mpb as f32;
        for cell in bounds.nearby(halo).tile_keys(COARSE_PX) {
            if self
                .owners
                .get(&cell)
                .is_some_and(|o| found.contains_key(o))
            {
                continue;
            }
            if continent_cell(cell.0, cell.1, vmpb, |x, z| {
                let key = tile_key(x, z);
                let (sx, sz) = tile_start(key);
                let tile = self.coarse_tile(world, key)?;
                Ok(tile.field[((x - sx) * SIDE + z - sz) as usize])
            })? {
                let (owner, plan) = self.component(world, seed, cell, &found, water_log)?;
                found.insert(owner, plan);
            }
        }
        let mut keys: Vec<(i32, i32)> = found.keys().copied().collect();
        keys.sort_unstable();
        Ok(keys.into_iter().map(|k| found.remove(&k).unwrap()).collect())
    }

    /// Generate river- and lake-projected terrain bytes (`elev_i16 + climate_f32x4 + water_i16 + lakes_json`).
    pub fn terrain_bytes<B: Base>(
        &mut self,
        world: &mut World<B>,
        seed: u64,
        i1: i32,
        j1: i32,
        i2: i32,
        j2: i32,
    ) -> Result<Vec<u8>> {
        let (bytes, _) = self.terrain_bytes_timed(world, seed, i1, j1, i2, j2)?;
        Ok(bytes)
    }

    /// Same as `terrain_bytes` while collecting fine-grained water-simulation timings.
    pub fn terrain_bytes_timed<B: Base>(
        &mut self,
        world: &mut World<B>,
        seed: u64,
        i1: i32,
        j1: i32,
        i2: i32,
        j2: i32,
    ) -> Result<(Vec<u8>, WaterSimTimings)> {
        let rect = Rect::checked(i1, j1, i2, j2)?;
        let bounds = Bounds::new(i1, j1, i2, j2);
        let mut water_log = WaterSimTimings::default();
        self.reset_for_seed(seed);
        let (prev_tiles, prev_bytes) = self.decoded.stats();

        let t_plans = Instant::now();
        let plans = self.plans_for(world, seed, bounds, &mut water_log)?;
        water_log.plans_for = t_plans.elapsed();
        water_log.continents_touched = plans.len();

        let t_dec = Instant::now();
        let mut elev_data = self.decoded.elevation(world, bounds)?;
        let (tiles, bytes) = self.decoded.stats();
        water_log.tiles = tiles.since(&prev_tiles);
        water_log.tile_spill_bytes = bytes - prev_bytes;
        water_log.decoded_elev = t_dec.elapsed();

        let pixels = rect.h * rect.w;
        let mut water = vec![0i16; pixels];
        let vmpb = self.settings.vertical_mpb as f32;

        let t_rproj = Instant::now();
        for plan in &plans {
            plan.hydrograph.project(bounds, &mut elev_data, &mut water, vmpb);
        }
        water_log.river_project = t_rproj.elapsed();

        let t_lproj = Instant::now();
        let apron = (32.0 / self.settings.blocks_per_pixel).ceil() as i32 + 1;
        let mut surveys = Vec::new();
        for plan in &plans {
            surveys.extend(plan.hydrograph.project_lakes(bounds, &mut water, apron));
        }
        water_log.lake_project = t_lproj.elapsed();
        water_log.lakes_projected = surveys.len();

        let elev_grid = Grid {
            i: rect.i,
            j: rect.j,
            h: rect.h,
            w: rect.w,
            data: elev_data,
        };
        let t_clim = Instant::now();
        let climate = world.climate(rect, &elev_grid)?;
        water_log.climate = t_clim.elapsed();
        ensure!(
            elev_grid.data.iter().chain(&climate.data).all(|v| v.is_finite()),
            "invalid terrain"
        );

        let t_enc = Instant::now();
        let lakes_json = serde_json::to_vec(&surveys)?;
        let mut out = Vec::with_capacity(pixels * 20 + lakes_json.len());
        for &v in &elev_grid.data {
            let clamped = v.floor().clamp(-32768.0, 32767.0) as i16;
            out.extend_from_slice(&clamped.to_le_bytes());
        }
        for p in 0..pixels {
            for c in 0..4 {
                out.extend_from_slice(&climate.data[c * pixels + p].to_le_bytes());
            }
        }
        for &w in &water {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out.extend_from_slice(&lakes_json);
        water_log.encode = t_enc.elapsed();
        self.record_explored_tile([i1, j1, i2, j2]);
        Ok((out, water_log))
    }

    fn map_index(&mut self) -> HashMap<(i32, i32), Value> {
        if self.saved_maps.is_none() {
            let mut saved = HashMap::new();
            if let Some(dir) = &self.plan_dir
                && let Ok(entries) = std::fs::read_dir(dir)
            {
                let mut files: Vec<(std::time::SystemTime, PathBuf)> = entries
                    .flatten()
                    .filter_map(|e| {
                        let p = e.path();
                        (p.extension().and_then(|s| s.to_str()) == Some("plan")).then(|| {
                            let mt = e
                                .metadata()
                                .and_then(|m| m.modified())
                                .unwrap_or(std::time::UNIX_EPOCH);
                            (mt, p)
                        })
                    })
                    .collect();
                files.sort_by_key(|(mt, _)| *mt);
                for (_, path) in files {
                    if let Ok(index) = ContinentPlan::load_index(&path)
                        && let Some(arr) = index.get("owner").and_then(Value::as_array)
                        && arr.len() == 2
                        && let (Some(ox), Some(oz)) = (arr[0].as_i64(), arr[1].as_i64())
                    {
                        saved.insert((ox as i32, oz as i32), (path, index));
                    }
                }
            }
            self.saved_maps = Some(saved);
        }
        let mut indexes: HashMap<(i32, i32), Value> = self
            .saved_maps
            .as_ref()
            .unwrap()
            .iter()
            .map(|(&k, (_, idx))| (k, idx.clone()))
            .collect();
        for (&owner, cached) in self.plans.iter() {
            indexes.insert(owner, cached.plan.index.clone());
        }
        indexes
    }

    fn load_plan_by_owner(&mut self, owner: (i32, i32)) -> Result<Arc<ContinentPlan>> {
        if let Some(cached) = self.plans.peek(&owner) {
            return Ok(Arc::clone(&cached.plan));
        }
        let path = self
            .saved_maps
            .as_ref()
            .and_then(|m| m.get(&owner))
            .map(|(p, _)| p.clone())
            .context("unknown continent; refresh the list of plans")?;
        Ok(Arc::new(ContinentPlan::load(&path)?))
    }

    pub fn domains_info(&mut self, seed: u64) -> Value {
        let indexes = self.map_index();
        build_domains_json(
            &indexes,
            &self.explored_domains,
            &self.explored_tiles,
            seed,
            self.settings.blocks_per_pixel,
            self.settings.vertical_mpb,
            self.settings.source_density,
        )
    }

    pub fn overview<B: Base>(
        &mut self,
        world: &mut World<B>,
        seed: u64,
        di: i32,
        dj: i32,
        mode: &str,
    ) -> Result<Value> {
        let (val, _) = self.overview_with_source(world, seed, di, dj, mode)?;
        Ok(val)
    }

    /// Cache-first domain/continent overview returning `(payload, source_tag)`.
    /// `mode=auto` and `mode=coarse` never run Base diffusion passes: they serve
    /// from RAM/disk cache, slice an already-surveyed continent's `plan.preview`,
    /// or fall back to a fast coarse-grid backdrop (`1-4` coarse windows).
    /// Only explicit `mode=full` runs the full `528x528` Base `planning_field`.
    pub fn overview_with_source<B: Base>(
        &mut self,
        world: &mut World<B>,
        seed: u64,
        di: i32,
        dj: i32,
        mode: &str,
    ) -> Result<(Value, &'static str)> {
        if mode == "continent" {
            return Ok((self.continent_overview(seed, (di, dj))?, "continent_plan"));
        }
        let want_full = mode == "full";
        if !want_full {
            if let Some(hit) = self.overviews.get(&(di, dj, true)) {
                return Ok((hit.clone(), "mem_cache"));
            }
            if let Some(hit) = self.overviews.get(&(di, dj, false)) {
                return Ok((hit.clone(), "mem_cache"));
            }
            if let Some(dir) = &self.overview_dir {
                for (tier, is_full) in [("full", true), ("fast", false)] {
                    if let Some(hit) = load_disk_overview(dir, di, dj, tier) {
                        self.overviews.put((di, dj, is_full), hit.clone());
                        return Ok((hit, "disk_cache"));
                    }
                }
            }
        } else {
            if let Some(hit) = self.overviews.get(&(di, dj, true)) {
                return Ok((hit.clone(), "mem_cache"));
            }
            if let Some(dir) = &self.overview_dir
                && let Some(hit) = load_disk_overview(dir, di, dj, "full")
            {
                self.overviews.put((di, dj, true), hit.clone());
                return Ok((hit, "disk_cache"));
            }
        }

        let origin = [
            PLAN_ORIGIN[0] + di * PLAN_SPAN,
            PLAN_ORIGIN[1] + dj * PLAN_SPAN,
        ];
        let indexes = self.map_index();
        let mut owners: Vec<(i32, i32)> = indexes.keys().copied().collect();
        owners.sort_unstable();

        let mut matching_plans: Vec<((i32, i32), Arc<ContinentPlan>, bool)> = Vec::new();
        for owner in owners {
            let idx = &indexes[&owner];
            let has_domain = idx
                .get("domains")
                .and_then(Value::as_array)
                .is_some_and(|rows| {
                    rows.iter().any(|r| {
                        r.as_array().is_some_and(|a| {
                            a.len() >= 2
                                && a[0].as_i64() == Some(di as i64)
                                && a[1].as_i64() == Some(dj as i64)
                        })
                    })
                });
            if !has_domain {
                continue;
            }
            let live = self.plans.contains(&owner);
            let plan = self.load_plan_by_owner(owner)?;
            matching_plans.push((owner, plan, live));
        }

        let (payload, source) = if !want_full && !matching_plans.is_empty() {
            let val = render_domain_from_previews(
                seed,
                di,
                dj,
                origin,
                self.settings.blocks_per_pixel,
                self.settings.vertical_mpb,
                &matching_plans,
                &self.explored_tiles,
            );
            (val, "preview_slice")
        } else if !want_full {
            let (field, ocean) = coarse_planning_field(world, origin, self.settings.vertical_mpb)?;
            let val = render_domain_with_field(
                &field,
                &ocean,
                FAST_OVERVIEW_SIDE,
                FAST_OVERVIEW_STRIDE,
                seed,
                di,
                dj,
                origin,
                self.settings.blocks_per_pixel,
                self.settings.vertical_mpb,
                "coarse",
                &matching_plans,
                &self.explored_tiles,
            );
            (val, "coarse_only")
        } else {
            let (field, ocean) = planning_field(world, origin, self.settings.vertical_mpb)?;
            let ov_mode = if matching_plans.is_empty() {
                "full"
            } else {
                "continental"
            };
            let val = render_domain_with_field(
                &field,
                &ocean,
                GRID as usize,
                1,
                seed,
                di,
                dj,
                origin,
                self.settings.blocks_per_pixel,
                self.settings.vertical_mpb,
                ov_mode,
                &matching_plans,
                &self.explored_tiles,
            );
            (val, "latent_computed")
        };

        self.overviews.put((di, dj, want_full), payload.clone());
        if let Some(dir) = &self.overview_dir {
            let tier = if want_full { "full" } else { "fast" };
            let _ = save_disk_overview(dir, di, dj, tier, &payload);
        }
        Ok((payload, source))
    }

    fn continent_overview(&mut self, seed: u64, owner: (i32, i32)) -> Result<Value> {
        let indexes = self.map_index();
        let index = indexes
            .get(&owner)
            .context("unknown continent; refresh the list of plans")?
            .clone();
        let live = self.plans.contains(&owner);
        let plan = self.load_plan_by_owner(owner)?;
        render_continent_overview(
            seed,
            owner,
            &index,
            &plan,
            live,
            self.settings.blocks_per_pixel,
            self.settings.vertical_mpb,
        )
    }
}

pub fn domains_for_rect(bounds: [i32; 4]) -> Vec<(i32, i32)> {
    let di0 = (bounds[0] - PLAN_ORIGIN[0]).div_euclid(PLAN_SPAN);
    let di1 = (bounds[2].saturating_sub(1) - PLAN_ORIGIN[0]).div_euclid(PLAN_SPAN);
    let dj0 = (bounds[1] - PLAN_ORIGIN[1]).div_euclid(PLAN_SPAN);
    let dj1 = (bounds[3].saturating_sub(1) - PLAN_ORIGIN[1]).div_euclid(PLAN_SPAN);
    let mut out = Vec::new();
    for di in di0..=di1 {
        for dj in dj0..=dj1 {
            out.push((di, dj));
        }
    }
    out
}

fn load_disk_overview(dir: &Path, di: i32, dj: i32, tier: &str) -> Option<Value> {
    let bytes = std::fs::read(dir.join(format!("{di}_{dj}_{tier}.json"))).ok()?;
    serde_json::from_slice(&bytes).ok()
}

fn save_disk_overview(dir: &Path, di: i32, dj: i32, tier: &str, value: &Value) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let path = dir.join(format!("{di}_{dj}_{tier}.json"));
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = dir.join(format!(".tmp.{}.{seq}.json", std::process::id()));
    let bytes = serde_json::to_vec(value)?;
    if let Err(e) = std::fs::write(&tmp, &bytes) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e.into());
    }
    if let Err(e) = std::fs::rename(&tmp, &path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e.into());
    }
    Ok(())
}

fn scan_saved_plans(plan_dir: Option<&Path>) -> HashMap<(i32, i32), (PathBuf, Value)> {
    let mut saved = HashMap::new();
    if let Some(dir) = plan_dir
        && let Ok(entries) = std::fs::read_dir(dir)
    {
        let mut files: Vec<(std::time::SystemTime, PathBuf)> = entries
            .flatten()
            .filter_map(|e| {
                let p = e.path();
                (p.extension().and_then(|s| s.to_str()) == Some("plan")).then(|| {
                    let mt = e
                        .metadata()
                        .and_then(|m| m.modified())
                        .unwrap_or(std::time::UNIX_EPOCH);
                    (mt, p)
                })
            })
            .collect();
        files.sort_by_key(|(mt, _)| *mt);
        for (_, path) in files {
            if let Ok(index) = ContinentPlan::load_index(&path)
                && let Some(arr) = index.get("owner").and_then(Value::as_array)
                && arr.len() == 2
                && let (Some(ox), Some(oz)) = (arr[0].as_i64(), arr[1].as_i64())
            {
                saved.insert((ox as i32, oz as i32), (path, index));
            }
        }
    }
    saved
}

fn build_domains_json(
    indexes: &HashMap<(i32, i32), Value>,
    explored_domains: &BTreeSet<(i32, i32)>,
    explored_tiles: &VecDeque<[i32; 4]>,
    seed: u64,
    bpp: f64,
    vmpb: f64,
    density: f64,
) -> Value {
    let mut domains: BTreeMap<(i32, i32), (&'static str, i64, i64)> = BTreeMap::new();
    for index in indexes.values() {
        if let Some(arr) = index.get("domains").and_then(Value::as_array) {
            for row in arr {
                if let Some(r) = row.as_array()
                    && r.len() == 4
                    && let (Some(i), Some(j), Some(cnt), Some(ret)) =
                        (r[0].as_i64(), r[1].as_i64(), r[2].as_i64(), r[3].as_i64())
                {
                    let entry = domains
                        .entry((i as i32, j as i32))
                        .or_insert(("continental", 0, 0));
                    entry.0 = "continental";
                    entry.1 += cnt;
                    entry.2 += ret;
                }
            }
        }
    }
    for &(di, dj) in explored_domains {
        domains.entry((di, dj)).or_insert(("explored", 0, 0));
    }
    let domain_rows: Vec<Value> = domains
        .into_iter()
        .map(|((di, dj), (mode, candidates, retained))| {
            json!({
                "di": di,
                "dj": dj,
                "mode": mode,
                "candidates": candidates,
                "retained": retained,
            })
        })
        .collect();
    let mut owners: Vec<(i32, i32)> = indexes.keys().copied().collect();
    owners.sort_unstable();
    let summary_keys = [
        "landArea",
        "retained",
        "generator",
        "trunks",
        "tributaries",
        "maxOrder",
        "stages",
    ];
    let continents: Vec<Value> = owners
        .into_iter()
        .map(|owner| {
            let mut map = serde_json::Map::new();
            map.insert("owner".into(), json!([owner.0, owner.1]));
            if let Some(st) = indexes[&owner].get("stats").and_then(Value::as_object) {
                for k in summary_keys {
                    if let Some(v) = st.get(k) {
                        map.insert(k.into(), v.clone());
                    }
                }
            }
            Value::Object(map)
        })
        .collect();
    let explored_list: Vec<[i32; 2]> = explored_domains.iter().map(|&(i, j)| [i, j]).collect();
    let tiles_list: Vec<[i32; 4]> = explored_tiles.iter().copied().collect();

    json!({
        "planner": "continental-v2",
        "seed": seed,
        "plan_origin": PLAN_ORIGIN,
        "plan_span": PLAN_SPAN,
        "latent_scale": LATENT_SCALE,
        "latent_center": LATENT_CENTER,
        "blocks_per_pixel": bpp,
        "vertical_mpb": vmpb,
        "domains": domain_rows,
        "explored_domains": explored_list,
        "explored_tiles": tiles_list,
        "density": density,
        "continents": continents,
    })
}

fn render_domain_from_previews(
    seed: u64,
    di: i32,
    dj: i32,
    origin: [i32; 2],
    bpp: f64,
    vmpb: f64,
    matching_plans: &[((i32, i32), Arc<ContinentPlan>, bool)],
    explored_tiles: &VecDeque<[i32; 4]>,
) -> Value {
    let mut slices = Vec::with_capacity(matching_plans.len());
    for (_, plan, _) in matching_plans {
        let Some(origin_arr) = plan.index.get("origin").and_then(Value::as_array) else {
            continue;
        };
        let p_origin = [
            origin_arr[0].as_i64().unwrap_or(0) as i32,
            origin_arr[1].as_i64().unwrap_or(0) as i32,
        ];
        let stride = plan.index.get("stride").and_then(Value::as_u64).unwrap_or(1) as usize;
        let size = plan.index.get("size").and_then(Value::as_u64).unwrap_or(0) as usize;
        if size > 0 && plan.preview.len() == size * size {
            slices.push(PreviewSlice {
                origin: p_origin,
                stride,
                size,
                preview: &plan.preview,
            });
        }
    }
    let (field, ocean, _) = slice_continent_previews(&slices, origin);
    render_domain_with_field(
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
        "continental",
        matching_plans,
        explored_tiles,
    )
}

#[allow(clippy::too_many_arguments)]
fn render_domain_with_field(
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
    ov_mode: &str,
    matching_plans: &[((i32, i32), Arc<ContinentPlan>, bool)],
    explored_tiles: &VecDeque<[i32; 4]>,
) -> Value {
    let key = (di, dj);
    let bounds = Bounds::new(origin[0], origin[1], origin[0] + PLAN_SPAN, origin[1] + PLAN_SPAN);
    let mut candidates: Vec<Value> = Vec::new();
    let mut basins: Vec<Value> = Vec::new();
    let mut crossings: Vec<Value> = Vec::new();
    let mut continents: Vec<Value> = Vec::new();
    let mut patch_storage: Vec<CompactPatch> = Vec::new();
    let mut lakes = 0usize;

    for &(owner, ref plan, live) in matching_plans {
        if let Some(raw) = plan.overlays.get(&key)
            && let Ok(layer) = serde_json::from_slice::<Value>(raw)
        {
            if let Some(arr) = layer.get("candidates").and_then(Value::as_array) {
                candidates.extend(arr.iter().cloned());
            }
            if let Some(arr) = layer.get("basins").and_then(Value::as_array) {
                basins.extend(arr.iter().cloned());
            }
            if let Some(arr) = layer.get("crossings").and_then(Value::as_array) {
                crossings.extend(arr.iter().cloned());
            }
        }
        let mut c_stat = plan
            .index
            .get("stats")
            .cloned()
            .unwrap_or_else(|| json!({}));
        if let Some(obj) = c_stat.as_object_mut() {
            obj.insert("owner".into(), json!([owner.0, owner.1]));
            obj.insert("resident".into(), Value::Bool(live));
        }
        continents.push(c_stat);
        for pk in bounds.tile_keys(PATCH_PX) {
            if let Some(p) = plan.hydrograph.patches.get(&pk) {
                patch_storage.push(p.clone());
            }
        }
        for (survey, _) in &plan.hydrograph.lakes {
            let lb = Bounds::new(survey[0], survey[1], survey[2], survey[3]);
            if bounds.intersect(lb).is_some() {
                lakes += 1;
            }
        }
    }

    let mut retained = 0usize;
    let mut rejected = 0usize;
    let mut standalone = 0usize;
    for (i, item) in candidates.iter_mut().enumerate() {
        if let Some(obj) = item.as_object_mut() {
            obj.insert("index".into(), json!(i));
            match obj.get("status").and_then(Value::as_str) {
                Some("retained") => retained += 1,
                Some("rejected") => rejected += 1,
                Some("lake") => standalone += 1,
                _ => {}
            }
        }
    }
    let patch_refs: Vec<&CompactPatch> = patch_storage.iter().collect();
    let stats = json!({
        "candidates": candidates.len(),
        "retained": retained,
        "lakes": lakes,
        "rejected": rejected,
        "standalone": standalone,
    });
    let mut payload = build_overview_payload(
        field,
        ocean,
        side,
        stride,
        seed,
        di,
        dj,
        origin,
        bpp,
        vmpb,
        ov_mode,
        Value::Array(candidates),
        &patch_refs,
        0,
        0,
        stats,
    );
    let tiles_in_domain: Vec<[i32; 4]> = explored_tiles
        .iter()
        .copied()
        .filter(|t| {
            Bounds::new(t[0], t[1], t[2], t[3])
                .intersect(bounds)
                .is_some()
        })
        .collect();
    if let Some(obj) = payload.as_object_mut() {
        obj.insert("basins".into(), Value::Array(basins));
        obj.insert("crossings".into(), Value::Array(crossings));
        obj.insert("continents".into(), Value::Array(continents));
        obj.insert("explored_tiles".into(), json!(tiles_in_domain));
    }
    payload
}

fn render_continent_overview(
    seed: u64,
    owner: (i32, i32),
    index: &Value,
    plan: &ContinentPlan,
    live: bool,
    bpp: f64,
    vmpb: f64,
) -> Result<Value> {
    let origin_arr = index
        .get("origin")
        .and_then(Value::as_array)
        .context("missing origin")?;
    let origin = [
        origin_arr[0].as_i64().unwrap_or(0) as i32,
        origin_arr[1].as_i64().unwrap_or(0) as i32,
    ];
    let stride = index.get("stride").and_then(Value::as_u64).unwrap_or(1) as usize;
    let size = index.get("size").and_then(Value::as_u64).unwrap_or(0) as usize;
    ensure!(
        size > 0 && plan.preview.len() == size * size,
        "invalid continent preview"
    );
    let field: Vec<f32> = plan.preview.iter().map(|&v| v as f32).collect();
    let ocean = connected_ocean(&field, size, size);

    let mut candidates: Vec<Value> = Vec::new();
    let mut basins: Vec<Value> = Vec::new();
    for (&(di, dj), raw) in &plan.overlays {
        let Ok(layer) = serde_json::from_slice::<Value>(raw) else {
            continue;
        };
        let ox = (PLAN_ORIGIN[0] - origin[0]).div_euclid(LATENT_SCALE) + di * GRID;
        let oz = (PLAN_ORIGIN[1] - origin[1]).div_euclid(LATENT_SCALE) + dj * GRID;
        if let Some(arr) = layer.get("candidates").and_then(Value::as_array) {
            for item in arr {
                let mut it = item.clone();
                if let Some(st) = it.get_mut("start") {
                    shift_pt(st, ox, oz);
                }
                shift_samples(&mut it, ox, oz);
                if let Some(segs) = it.get_mut("segments") {
                    shift_path_list(segs, ox, oz);
                }
                if let Some(dec) = it.get_mut("decoded_paths") {
                    shift_path_list(dec, ox, oz);
                }
                candidates.push(it);
            }
        }
        if let Some(arr) = layer.get("basins").and_then(Value::as_array) {
            for b in arr {
                let mut bn = b.clone();
                if let Some(rt) = bn.get_mut("root") {
                    shift_pt(rt, ox, oz);
                }
                basins.push(bn);
            }
        }
    }
    candidates.sort_by_key(|c| c.get("index").and_then(Value::as_i64).unwrap_or(0));

    let summary = index.get("stats").cloned().unwrap_or_else(|| json!({}));
    let eligible = summary.get("eligible").and_then(Value::as_u64).unwrap_or(0) as usize;
    let zones = summary.get("zones").and_then(Value::as_u64).unwrap_or(0) as usize;
    let mut stats = summary.clone();
    if let Some(obj) = stats.as_object_mut() {
        let srcs = obj.get("sources").cloned().unwrap_or_else(|| json!(0));
        obj.insert("candidates".into(), srcs);
    }
    let patch_refs: Vec<&CompactPatch> = plan.hydrograph.patches.values().collect();
    let mut payload = build_overview_payload(
        &field,
        &ocean,
        size,
        stride,
        seed,
        owner.0,
        owner.1,
        origin,
        bpp,
        vmpb,
        "continent",
        Value::Array(candidates),
        &patch_refs,
        eligible,
        zones,
        stats,
    );
    let mut c_entry = summary;
    if let Some(obj) = c_entry.as_object_mut() {
        obj.insert("owner".into(), json!([owner.0, owner.1]));
        obj.insert("resident".into(), Value::Bool(live));
    }
    if let Some(obj) = payload.as_object_mut() {
        obj.insert("basins".into(), Value::Array(basins));
        obj.insert("continents".into(), json!([c_entry]));
    }
    Ok(payload)
}

/// Thread-safe, lock-decoupled map/overview cache shared between concurrent HTTP
/// readers (`/map/domains`, cached `/map/overview`, `mode=continent`) and the
/// serialized inference worker (`/terrain`). Never holds neural weights or blocks
/// behind active tile generation / continent surveys.
pub struct MapSnapshot {
    pub seed: u64,
    pub has_rivers: bool,
    pub noise: String,
    pub plains_bias: u8,
    pub bpp: f64,
    pub vmpb: f64,
    pub density: f64,
    pub plan_dir: Option<PathBuf>,
    pub overview_dir: Option<PathBuf>,
    resident_plans: HashMap<(i32, i32), Arc<ContinentPlan>>,
    saved_maps: Option<HashMap<(i32, i32), (PathBuf, Value)>>,
    explored_domains: BTreeSet<(i32, i32)>,
    explored_tiles: VecDeque<[i32; 4]>,
    explored_tile_set: HashSet<[i32; 4]>,
    domain_overviews: LruCache<(i32, i32, bool), Value>,
    continent_overviews: LruCache<(i32, i32), Value>,
    pub busy: Option<String>,
}

impl MapSnapshot {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        seed: u64,
        has_rivers: bool,
        noise: String,
        plains_bias: u8,
        bpp: f64,
        vmpb: f64,
        density: f64,
        plan_dir: Option<PathBuf>,
        overview_dir: Option<PathBuf>,
    ) -> Self {
        Self {
            seed,
            has_rivers,
            noise,
            plains_bias,
            bpp,
            vmpb,
            density,
            plan_dir,
            overview_dir,
            resident_plans: HashMap::new(),
            saved_maps: None,
            explored_domains: BTreeSet::new(),
            explored_tiles: VecDeque::new(),
            explored_tile_set: HashSet::new(),
            domain_overviews: LruCache::new(NonZeroUsize::new(OVERVIEW_CACHE).unwrap()),
            continent_overviews: LruCache::new(NonZeroUsize::new(16).unwrap()),
            busy: None,
        }
    }

    pub fn reset_seed(&mut self, seed: u64) {
        if self.seed != seed {
            self.seed = seed;
            self.resident_plans.clear();
            self.saved_maps = None;
            self.explored_domains.clear();
            self.explored_tiles.clear();
            self.explored_tile_set.clear();
            self.domain_overviews.clear();
            self.continent_overviews.clear();
        }
    }

    pub fn record_tile(&mut self, bounds: [i32; 4]) {
        for dk in domains_for_rect(bounds) {
            self.explored_domains.insert(dk);
        }
        if self.explored_tile_set.insert(bounds) {
            if self.explored_tiles.len() >= EXPLORED_TILES_CAP {
                if let Some(old) = self.explored_tiles.pop_front() {
                    self.explored_tile_set.remove(&old);
                }
            }
            self.explored_tiles.push_back(bounds);
        }
    }

    pub fn sync_resident_plans(&mut self, plans: Vec<((i32, i32), Arc<ContinentPlan>)>) {
        let mut invalidated: Vec<(i32, i32)> = Vec::new();
        for (owner, plan) in plans {
            let is_new = !self.resident_plans.contains_key(&owner);
            if is_new {
                if let Some(arr) = plan.index.get("domains").and_then(Value::as_array) {
                    for row in arr {
                        if let Some(r) = row.as_array()
                            && r.len() >= 2
                            && let (Some(di), Some(dj)) = (r[0].as_i64(), r[1].as_i64())
                        {
                            invalidated.push((di as i32, dj as i32));
                        }
                    }
                }
                self.continent_overviews.pop(&owner);
            }
            self.resident_plans.insert(owner, plan);
        }
        for (di, dj) in invalidated {
            self.domain_overviews.pop(&(di, dj, false));
            self.domain_overviews.pop(&(di, dj, true));
            if let Some(dir) = &self.overview_dir {
                for tier in ["fast", "full"] {
                    let _ = std::fs::remove_file(dir.join(format!("{di}_{dj}_{tier}.json")));
                }
            }
        }
        if !self.resident_plans.is_empty() {
            // Re-scan saved plans next time in case a fresh .plan file was written.
            self.saved_maps = None;
        }
    }

    pub fn put_overview(&mut self, di: i32, dj: i32, full: bool, value: Value) {
        self.domain_overviews.put((di, dj, full), value.clone());
        if let Some(dir) = &self.overview_dir {
            let tier = if full { "full" } else { "fast" };
            let _ = save_disk_overview(dir, di, dj, tier, &value);
        }
    }

    fn indexes(&mut self) -> HashMap<(i32, i32), Value> {
        if self.saved_maps.is_none() {
            self.saved_maps = Some(scan_saved_plans(self.plan_dir.as_deref()));
        }
        let mut out: HashMap<(i32, i32), Value> = self
            .saved_maps
            .as_ref()
            .unwrap()
            .iter()
            .map(|(&k, (_, idx))| (k, idx.clone()))
            .collect();
        for (&owner, plan) in &self.resident_plans {
            out.insert(owner, plan.index.clone());
        }
        out
    }

    fn load_plan(&self, owner: (i32, i32)) -> Result<Arc<ContinentPlan>> {
        if let Some(plan) = self.resident_plans.get(&owner) {
            return Ok(Arc::clone(plan));
        }
        let path = self
            .saved_maps
            .as_ref()
            .and_then(|m| m.get(&owner))
            .map(|(p, _)| p.clone())
            .context("unknown continent; refresh the list of plans")?;
        Ok(Arc::new(ContinentPlan::load(&path)?))
    }

    pub fn domains_json(&mut self, req_bpp: f64, req_vmpb: f64) -> Value {
        if !self.has_rivers {
            let explored_list: Vec<[i32; 2]> =
                self.explored_domains.iter().map(|&(i, j)| [i, j]).collect();
            let tiles_list: Vec<[i32; 4]> = self.explored_tiles.iter().copied().collect();
            let domain_rows: Vec<Value> = self
                .explored_domains
                .iter()
                .map(|&(di, dj)| {
                    json!({
                        "di": di,
                        "dj": dj,
                        "mode": "explored",
                        "candidates": 0,
                        "retained": 0,
                    })
                })
                .collect();
            return json!({
                "planner": "none",
                "seed": self.seed,
                "plan_origin": PLAN_ORIGIN,
                "plan_span": PLAN_SPAN,
                "latent_scale": LATENT_SCALE,
                "latent_center": LATENT_CENTER,
                "blocks_per_pixel": req_bpp,
                "vertical_mpb": req_vmpb,
                "noise": self.noise,
                "plains_bias": self.plains_bias,
                "domains": domain_rows,
                "explored_domains": explored_list,
                "explored_tiles": tiles_list,
                "busy": self.busy,
            });
        }
        let indexes = self.indexes();
        let mut v = build_domains_json(
            &indexes,
            &self.explored_domains,
            &self.explored_tiles,
            self.seed,
            self.bpp,
            self.vmpb,
            self.density,
        );
        if let Some(obj) = v.as_object_mut() {
            obj.insert("noise".into(), Value::String(self.noise.clone()));
            obj.insert("plains_bias".into(), json!(self.plains_bias));
            obj.insert("busy".into(), json!(self.busy));
        }
        v
    }

    /// Try to satisfy `/map/overview` purely from RAM/disk caches or surveyed
    /// `ContinentPlan` previews without locking `World` / neural inference.
    pub fn try_cached_overview(
        &mut self,
        di: i32,
        dj: i32,
        mode: &str,
    ) -> Result<Option<(Value, &'static str)>> {
        if mode == "continent" {
            if let Some(hit) = self.continent_overviews.get(&(di, dj)) {
                return Ok(Some((hit.clone(), "mem_cache")));
            }
            let indexes = self.indexes();
            let index = indexes
                .get(&(di, dj))
                .context("unknown continent; refresh the list of plans")?
                .clone();
            let live = self.resident_plans.contains_key(&(di, dj));
            let plan = self.load_plan((di, dj))?;
            let val = render_continent_overview(
                self.seed,
                (di, dj),
                &index,
                &plan,
                live,
                self.bpp,
                self.vmpb,
            )?;
            self.continent_overviews.put((di, dj), val.clone());
            return Ok(Some((val, "continent_plan")));
        }

        let want_full = mode == "full";
        if !want_full {
            if let Some(hit) = self.domain_overviews.get(&(di, dj, true)).cloned() {
                return Ok(Some((self.attach_explored(di, dj, hit), "mem_cache")));
            }
            if let Some(hit) = self.domain_overviews.get(&(di, dj, false)).cloned() {
                return Ok(Some((self.attach_explored(di, dj, hit), "mem_cache")));
            }
            if let Some(dir) = &self.overview_dir {
                for (tier, is_full) in [("full", true), ("fast", false)] {
                    if let Some(hit) = load_disk_overview(dir, di, dj, tier) {
                        self.domain_overviews.put((di, dj, is_full), hit.clone());
                        return Ok(Some((self.attach_explored(di, dj, hit), "disk_cache")));
                    }
                }
            }
        } else {
            if let Some(hit) = self.domain_overviews.get(&(di, dj, true)).cloned() {
                return Ok(Some((self.attach_explored(di, dj, hit), "mem_cache")));
            }
            if let Some(dir) = &self.overview_dir
                && let Some(hit) = load_disk_overview(dir, di, dj, "full")
            {
                self.domain_overviews.put((di, dj, true), hit.clone());
                return Ok(Some((self.attach_explored(di, dj, hit), "disk_cache")));
            }
        }

        if !want_full && self.has_rivers {
            let indexes = self.indexes();
            let mut owners: Vec<(i32, i32)> = indexes.keys().copied().collect();
            owners.sort_unstable();
            let mut matching: Vec<((i32, i32), Arc<ContinentPlan>, bool)> = Vec::new();
            for owner in owners {
                let idx = &indexes[&owner];
                let has_domain = idx
                    .get("domains")
                    .and_then(Value::as_array)
                    .is_some_and(|rows| {
                        rows.iter().any(|r| {
                            r.as_array().is_some_and(|a| {
                                a.len() >= 2
                                    && a[0].as_i64() == Some(di as i64)
                                    && a[1].as_i64() == Some(dj as i64)
                            })
                        })
                    });
                if !has_domain {
                    continue;
                }
                let live = self.resident_plans.contains_key(&owner);
                let plan = self.load_plan(owner)?;
                matching.push((owner, plan, live));
            }
            if !matching.is_empty() {
                let origin = [
                    PLAN_ORIGIN[0] + di * PLAN_SPAN,
                    PLAN_ORIGIN[1] + dj * PLAN_SPAN,
                ];
                let val = render_domain_from_previews(
                    self.seed,
                    di,
                    dj,
                    origin,
                    self.bpp,
                    self.vmpb,
                    &matching,
                    &self.explored_tiles,
                );
                self.put_overview(di, dj, false, val.clone());
                return Ok(Some((val, "preview_slice")));
            }
        }

        Ok(None)
    }

    fn attach_explored(&self, di: i32, dj: i32, mut payload: Value) -> Value {
        let origin = [
            PLAN_ORIGIN[0] + di * PLAN_SPAN,
            PLAN_ORIGIN[1] + dj * PLAN_SPAN,
        ];
        let bounds = Bounds::new(origin[0], origin[1], origin[0] + PLAN_SPAN, origin[1] + PLAN_SPAN);
        let tiles_in_domain: Vec<[i32; 4]> = self
            .explored_tiles
            .iter()
            .copied()
            .filter(|t| {
                Bounds::new(t[0], t[1], t[2], t[3])
                    .intersect(bounds)
                    .is_some()
            })
            .collect();
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("explored_tiles".into(), json!(tiles_in_domain));
        }
        payload
    }
}

#[allow(clippy::too_many_arguments)]
fn assemble_plan(
    graph: &Hydrograph,
    coast: &super::coast::Coast,
    field: &[f32],
    land: &[bool],
    fsize: usize,
    origin: [i32; 2],
    bpp: f64,
    settings: &Settings,
    records: &[RouteRecord],
    land_area: u64,
    quota: usize,
    eligible: usize,
    decoded_tiles: usize,
    (dec_win, lat_s2, lat_s1): (usize, usize, usize),
    elapsed_s: f64,
) -> ContinentPlan {
    let base_i = (origin[0] - PLAN_ORIGIN[0]).div_euclid(LATENT_SCALE);
    let base_j = (origin[1] - PLAN_ORIGIN[1]).div_euclid(LATENT_SCALE);

    #[derive(Default)]
    struct LayerData {
        candidates: Vec<Value>,
        basins: Vec<Value>,
        crossings: Vec<Value>,
    }
    let mut layers: BTreeMap<(i32, i32), LayerData> = BTreeMap::new();

    for x in 0..coast.size {
        for z in 0..coast.size {
            if coast.land[x * coast.size + z] {
                let k = tile_key(coast.base.0 + x as i32, coast.base.1 + z as i32);
                layers.entry(k).or_default();
            }
        }
    }
    for patch in graph.patches.values() {
        let k = tile_key(
            patch.bounds.i0.div_euclid(COARSE_PX),
            patch.bounds.j0.div_euclid(COARSE_PX),
        );
        layers.entry(k).or_default();
    }

    let domain_of = |pt: [f64; 2]| -> (i32, i32) {
        (
            ((base_i as f64 + pt[0]).floor() as i32).div_euclid(GRID),
            ((base_j as f64 + pt[1]).floor() as i32).div_euclid(GRID),
        )
    };

    for (survey, _) in &graph.lakes {
        let li = (survey[4] as f64 - origin[0] as f64 - LATENT_CENTER) / LATENT_SCALE as f64;
        let lj = (survey[5] as f64 - origin[1] as f64 - LATENT_CENTER) / LATENT_SCALE as f64;
        let dk = domain_of([li, lj]);
        layers.entry(dk).or_default().basins.push(json!({
            "root": [
                round_n(base_i as f64 + li - (dk.0 * GRID) as f64, 2),
                round_n(base_j as f64 + lj - (dk.1 * GRID) as f64, 2),
            ],
            "stage": survey[6] as f64,
        }));
    }

    let retained = records.iter().filter(|r| !r.channels.is_empty()).count();
    let sample_limit = (200_000 / retained.max(1)).clamp(8, 128);
    let mut stages_hist: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut reasons: HashMap<String, usize> = HashMap::new();
    let mut total_length = 0.0_f64;
    let mut longest = 0.0_f64;
    let mut max_order = 0i32;
    let mut tributaries = 0usize;
    let mut mouths = 0usize;
    let mut measured = 0usize;

    for (index, row) in records.iter().enumerate() {
        let route = &row.route;
        if row.fitness.is_some() {
            measured += 1;
        }
        let seg_pts: Vec<[f64; 2]> = route
            .points
            .iter()
            .map(|p| {
                [
                    (p[0] - origin[0] as f64 - LATENT_CENTER) / LATENT_SCALE as f64,
                    (p[1] - origin[1] as f64 - LATENT_CENTER) / LATENT_SCALE as f64,
                ]
            })
            .collect();
        let start = seg_pts[0];
        let ci = (start[0].round() as isize).clamp(0, fsize as isize - 1) as usize;
        let cj = (start[1].round() as isize).clamp(0, fsize as isize - 1) as usize;
        let start_h = round_n(field[ci * fsize + cj] as f64, 1);

        let lake_keys: Vec<String> = row
            .lakes
            .iter()
            .map(|l| {
                let (mut bi, mut best) = (0usize, f32::INFINITY);
                for (i, &b) in l.beds.iter().enumerate() {
                    if b < best {
                        best = b;
                        bi = i;
                    }
                }
                let lw = l.bounds.w();
                format!("{}/{}", l.bounds.i0 + (bi / lw) as i32, l.bounds.j0 + (bi % lw) as i32)
            })
            .collect();

        let (samples, ground) = channel_samples(&row.channels, origin, sample_limit);
        for c in &row.channels {
            for &m in &c.morphology {
                *stages_hist.entry(m.as_str()).or_insert(0) += 1;
            }
        }
        let is_retained = !row.channels.is_empty();
        let status = if is_retained { "retained" } else { "rejected" };
        if !is_retained {
            *reasons
                .entry(row.reason.clone().unwrap_or_else(|| "rejected".into()))
                .or_insert(0) += 1;
        }
        let ret_len = if is_retained {
            let l: f64 = row
                .channels
                .iter()
                .map(|c| *c.along.last().unwrap_or(&0.0))
                .sum();
            total_length += l;
            if l > longest {
                longest = l;
            }
            if row.order > max_order {
                max_order = row.order;
            }
            if route.end == RouteEnd::Tributary {
                tributaries += 1;
            }
            if route.end == RouteEnd::Ocean {
                mouths += 1;
            }
            round_n(l, 1)
        } else {
            round_n(route.distance, 1)
        };

        let dk = domain_of(start);
        let ox = base_i - dk.0 * GRID;
        let oz = base_j - dk.1 * GRID;
        let shifted_seg: Vec<[f64; 2]> = simplify_points(&seg_pts, 48)
            .into_iter()
            .map(|p| [round_n(p[0] + ox as f64, 2), round_n(p[1] + oz as f64, 2)])
            .collect();

        let mut decoded_paths: Vec<Value> = Vec::new();
        if is_retained {
            for c in &row.channels {
                let lat_pts: Vec<[f64; 2]> = c
                    .path
                    .iter()
                    .map(|p| {
                        [
                            (p[0] as f64 - origin[0] as f64 - LATENT_CENTER) / LATENT_SCALE as f64,
                            (p[1] as f64 - origin[1] as f64 - LATENT_CENTER) / LATENT_SCALE as f64,
                        ]
                    })
                    .collect();
                let simp = simplify_points(&lat_pts, 96);
                let in_owner: Vec<[f64; 2]> = simp
                    .iter()
                    .map(|p| [round_n(p[0] + ox as f64, 2), round_n(p[1] + oz as f64, 2)])
                    .collect();
                decoded_paths.push(json!(in_owner));

                let mut others: HashSet<(i32, i32)> = HashSet::new();
                for p in &simp {
                    let ok = domain_of(*p);
                    if ok != dk {
                        others.insert(ok);
                    }
                }
                for ok in others {
                    let oox = base_i - ok.0 * GRID;
                    let ooz = base_j - ok.1 * GRID;
                    let cross: Vec<[f64; 2]> = simp
                        .iter()
                        .map(|p| [round_n(p[0] + oox as f64, 2), round_n(p[1] + ooz as f64, 2)])
                        .collect();
                    layers.entry(ok).or_default().crossings.push(json!(cross));
                }
            }
        }

        let end_flow = row
            .channels
            .last()
            .and_then(|c| c.flow.last().copied())
            .or_else(|| route.flow.last().copied())
            .unwrap_or(0.0);
        let mut item = json!({
            "index": index,
            "rank": index + 1,
            "routeId": route.key,
            "parentId": route.parent,
            "order": row.order,
            "flow": round_n(end_flow, 3),
            "start": [round_n(start[0] + ox as f64, 2), round_n(start[1] + oz as f64, 2)],
            "start_height": start_h,
            "length": ret_len,
            "end": route.end.as_str(),
            "status": status,
            "reason": row.reason,
            "fitness": row.fitness,
            "lakes": lake_keys,
            "segments": [shifted_seg],
            "decoded_paths": decoded_paths,
            "samples": samples,
            "ground": ground,
        });
        shift_samples(&mut item, ox, oz);
        layers.entry(dk).or_default().candidates.push(item);
    }

    let mut top_reasons: Vec<(String, usize)> = reasons.into_iter().collect();
    top_reasons.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    top_reasons.truncate(5);
    let crossings8k = crossing_sample(graph, land, fsize, origin, bpp);

    let summary = json!({
        "generator": "diffusion-v2",
        "retained": retained,
        "trunks": retained.saturating_sub(tributaries),
        "tributaries": tributaries,
        "stages": stages_hist,
        "longest": round_n(longest, 1),
        "maxOrder": max_order,
        "mouths": mouths,
        "measured": measured,
        "landArea": land_area,
        "density": settings.source_density,
        "sourceQuota": quota,
        "sources": records.len(),
        "eligible": eligible,
        "zones": 0,
        "sketches": records.len(),
        "lakes": graph.lakes.len(),
        "rejected": records.len().saturating_sub(retained),
        "reasons": top_reasons,
        "totalLength": total_length.round() as u64,
        "decodedTiles": decoded_tiles,
        "decoderWindows": dec_win,
        "latentStep2": lat_s2,
        "latentStep1": lat_s1,
        "elapsed_s": round_n(elapsed_s, 1),
        "crossings8k": crossings8k,
    });

    let mut stride = 1usize;
    while fsize > 1024 * stride {
        stride *= 2;
    }
    let p_side = fsize.div_ceil(stride);
    let mut preview = Vec::with_capacity(p_side * p_side);
    for i in (0..fsize).step_by(stride) {
        for j in (0..fsize).step_by(stride) {
            preview.push(field[i * fsize + j].clamp(-32767.0, 32767.0).floor() as i16);
        }
    }

    let mut domain_rows: Vec<[i32; 4]> = Vec::with_capacity(layers.len());
    let mut overlays: HashMap<(i32, i32), Vec<u8>> = HashMap::with_capacity(layers.len());
    for (k, layer) in layers {
        let ret_cnt = layer
            .candidates
            .iter()
            .filter(|c| c.get("status").and_then(Value::as_str) == Some("retained"))
            .count();
        domain_rows.push([k.0, k.1, layer.candidates.len() as i32, ret_cnt as i32]);
        let bytes = serde_json::to_vec(&json!({
            "candidates": layer.candidates,
            "basins": layer.basins,
            "crossings": layer.crossings,
        }))
        .unwrap_or_default();
        overlays.insert(k, bytes);
    }

    let index = json!({
        "stats": summary,
        "domains": domain_rows,
        "origin": origin,
        "stride": stride,
        "size": p_side,
    });

    ContinentPlan {
        index,
        preview,
        overlays,
        hydrograph: graph.freeze(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn plan_binary_and_alias_round_trip() {
        let mut g = Hydrograph::new();
        let p = Patch {
            bounds: Bounds::new(0, 0, 2, 2),
            levels: vec![5, 5, 0, 0],
            beds: vec![3.0, 3.5, f32::INFINITY, 4.0],
            fills: None,
        };
        assert!(g.admit(&[p], 1).unwrap());
        let lake = Patch {
            bounds: Bounds::new(10, 10, 12, 12),
            levels: vec![8, 8, 8, 8],
            beds: vec![5.0, 4.0, 6.0, 6.0],
            fills: None,
        };
        g.record_lakes(&[lake]);

        let mut overlays = HashMap::new();
        overlays.insert((0, 0), br#"{"candidates":[],"basins":[],"crossings":[]}"#.to_vec());
        let plan = ContinentPlan {
            index: json!({
                "owner": [10, 20],
                "landKey": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
                "origin": [0, 0],
                "stride": 1,
                "size": 2,
                "domains": [[0, 0, 1, 1]],
                "stats": {"landArea": 1000, "retained": 1},
            }),
            preview: vec![10, 20, -5, 30],
            overlays,
            hydrograph: g.freeze(),
        };

        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("oxi-plan-test-{stamp}"));
        let plan_path = dir.join("test.plan");
        plan.save(&plan_path).unwrap();

        let idx = ContinentPlan::load_index(&plan_path).unwrap();
        assert_eq!(idx["owner"], json!([10, 20]));

        let loaded = ContinentPlan::load(&plan_path).unwrap();
        assert_eq!(loaded.preview, plan.preview);
        assert_eq!(loaded.hydrograph.patches.len(), 1);
        assert_eq!(loaded.hydrograph.lakes.len(), 1);

        let mut elev = vec![20.0_f32; 4];
        let mut water = vec![0i16; 4];
        loaded
            .hydrograph
            .project(Bounds::new(0, 0, 2, 2), &mut elev, &mut water, 5.5);
        assert_eq!(water, vec![5, 5, 0, 0]);
        assert!((elev[0] - 16.5).abs() < 1e-4);

        let alias = dir.join("coarse.ref");
        let digest = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let key: PlanKey = hex_decode(digest).unwrap().try_into().unwrap();
        save_alias(&alias, &[key; 3]).unwrap();
        assert_eq!(read_alias(&alias, 3).unwrap(), [key; 3]);
        let split = [key, [0; 32], [7; 32]];
        save_alias(&alias, &split).unwrap();
        assert_eq!(read_alias(&alias, 3).unwrap(), split);
        assert!(read_alias(&alias, 2).is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
