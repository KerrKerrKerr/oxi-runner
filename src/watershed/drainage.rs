//! Priority-flood catchment drainage & trunk-first route selection.
//! Direct Rust port of `watershed.py::_aggregate` + `tools/diffusion_river_drainage.py`.
use super::{
    CELL, DRAIN_CELL_PX, DRAIN_SIDE, OFFSETS_8, OFFSETS_8_LEN, Rng, Settings, binary_dilation_box,
    binary_fill_holes, edt_2d, minmax_filter_2d,
};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

pub struct Catchment {
    pub seed: u64,
    pub origin: [i32; 2],
    pub n: usize,
    pub blocks_per_pixel: f64,
    pub vertical_mpb: f64,
    pub field: Vec<f32>,        // n * n mean
    pub low: Vec<f32>,          // n * n 5th percentile
    pub fraction: Vec<f32>,     // n * n land fraction
    pub ocean: Vec<bool>,       // n * n
    pub rain: Option<Vec<f32>>, // n * n
}

impl Catchment {
    pub fn span(&self) -> i32 {
        (self.n as i32) * DRAIN_CELL_PX
    }

    pub fn native(&self, cell: [i32; 2]) -> [f64; 2] {
        [
            self.origin[0] as f64 + (cell[0] as f64 + 0.5) * DRAIN_CELL_PX as f64 - 0.5,
            self.origin[1] as f64 + (cell[1] as f64 + 0.5) * DRAIN_CELL_PX as f64 - 0.5,
        ]
    }
}

/// Aggregate latent elevation (`fsize x fsize`) into `DRAIN_SIDE x DRAIN_SIDE` (16×16)
/// catchment cells with mean, 5th percentile, land fraction, ocean mask, and rain.
pub fn aggregate(
    seed: u64,
    origin: [i32; 2],
    blocks_per_pixel: f64,
    vertical_mpb: f64,
    field: &[f32],
    land: &[bool],
    fsize: usize,
    coarse_rain: Option<(&[f32], usize)>,
    rain_weight: f64,
) -> Catchment {
    let n = fsize / DRAIN_SIDE;
    let mut mean = vec![0.0_f32; n * n];
    let mut low = vec![0.0_f32; n * n];
    let mut fraction = vec![0.0_f32; n * n];
    let mut ocean = vec![false; n * n];
    let mut scratch = Vec::with_capacity(DRAIN_SIDE * DRAIN_SIDE);
    let inv_area = 1.0 / (DRAIN_SIDE * DRAIN_SIDE) as f32;

    for ci in 0..n {
        for cj in 0..n {
            scratch.clear();
            let mut sum = 0.0_f64;
            let mut land_cnt = 0u32;
            for di in 0..DRAIN_SIDE {
                let row = (ci * DRAIN_SIDE + di) * fsize + cj * DRAIN_SIDE;
                for dj in 0..DRAIN_SIDE {
                    let v = field[row + dj];
                    scratch.push(v);
                    sum += v as f64;
                    if land[row + dj] {
                        land_cnt += 1;
                    }
                }
            }
            let idx = ci * n + cj;
            let m = (sum / (DRAIN_SIDE * DRAIN_SIDE) as f64) as f32;
            mean[idx] = m;
            low[idx] = percentile_linear(&mut scratch, 0.05);
            let frac = land_cnt as f32 * inv_area;
            fraction[idx] = frac;
            ocean[idx] = frac == 0.0 && m < 0.0;
        }
    }

    let rain = if let Some((crain, csize)) = coarse_rain
        && rain_weight != 0.0
    {
        let repeat = n / csize;
        let mut out = vec![0.0_f32; n * n];
        for ci in 0..csize {
            for cj in 0..csize {
                let mut r = crain[ci * csize + cj];
                if (rain_weight - 1.0).abs() > 1e-12 {
                    r = 1000.0 * (r / 1000.0).clamp(0.0, 6.0).powf(rain_weight as f32);
                }
                for di in 0..repeat {
                    let row = (ci * repeat + di) * n + cj * repeat;
                    for dj in 0..repeat {
                        out[row + dj] = r;
                    }
                }
            }
        }
        Some(out)
    } else {
        None
    };

    let _ = CELL;
    Catchment {
        seed,
        origin,
        n,
        blocks_per_pixel,
        vertical_mpb,
        field: mean,
        low,
        fraction,
        ocean,
        rain,
    }
}

/// Exact linear-interpolation percentile matching `numpy.percentile(a, p*100)`.
fn percentile_linear(vals: &mut [f32], q: f64) -> f32 {
    vals.sort_by(f32::total_cmp);
    let pos = q * (vals.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(vals.len() - 1);
    let frac = (pos - lo as f64) as f32;
    vals[lo] + (vals[hi] - vals[lo]) * frac
}

pub struct Drainage {
    pub n: usize,
    pub ocean: Vec<bool>,
    pub floor: Vec<f32>,
    pub spill: Vec<f64>,
    pub receiver: Vec<i32>,
    pub runoff: Vec<f64>,
    pub order: Vec<usize>,
}

#[derive(Copy, Clone)]
struct FloodNode {
    crest: f64,
    steps: u32,
    idx: usize,
}

impl PartialEq for FloodNode {
    fn eq(&self, other: &Self) -> bool {
        self.crest.to_bits() == other.crest.to_bits()
            && self.steps == other.steps
            && self.idx == other.idx
    }
}
impl Eq for FloodNode {}
impl PartialOrd for FloodNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for FloodNode {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap order (reversed for BinaryHeap).
        other
            .crest
            .total_cmp(&self.crest)
            .then_with(|| other.steps.cmp(&self.steps))
            .then_with(|| other.idx.cmp(&self.idx))
    }
}

/// Priority-flood drainage with steepest-descent acyclic receiver refinement and
/// upstream rainfall-weighted runoff accumulation.
pub fn drainage(region: &Catchment, rise: f64) -> Drainage {
    let n = region.n;
    let total = n * n;
    let mut floor = vec![0.0_f32; total];
    let mut h = vec![0.0_f64; total];
    for p in 0..total {
        let v = if region.ocean[p] {
            region.field[p]
        } else {
            0.35 * region.field[p] + 0.65 * region.low[p]
        };
        floor[p] = v;
        h[p] = v as f64;
    }

    let mut parent = vec![-2_i32; total];
    let mut spill = vec![f64::INFINITY; total];

    let has_land: Vec<bool> = region.fraction.iter().map(|&f| f > 0.0).collect();
    let active = binary_fill_holes(&has_land, n, n);
    let active_dilated = binary_dilation_box(&active, n, n, 1);

    let mut queue = BinaryHeap::new();
    for p in 0..total {
        if !active[p] {
            parent[p] = -1;
            spill[p] = 0.0;
        }
        if region.ocean[p] && active_dilated[p] {
            parent[p] = -1;
            spill[p] = 0.0;
            queue.push(FloodNode {
                crest: 0.0,
                steps: 0,
                idx: p,
            });
        }
    }

    let mut order = Vec::with_capacity(total);
    let mut rank = vec![total; total];
    while let Some(node) = queue.pop() {
        let p = node.idx;
        let i = (p / n) as i32;
        let j = (p % n) as i32;
        rank[p] = order.len();
        order.push(p);
        for &(di, dj) in &OFFSETS_8 {
            let a = i + di;
            let b = j + dj;
            if a >= 0 && a < n as i32 && b >= 0 && b < n as i32 {
                let k = a as usize * n + b as usize;
                if parent[k] == -2 {
                    parent[k] = p as i32;
                    spill[k] = node.crest.max(h[k]);
                    queue.push(FloodNode {
                        crest: spill[k],
                        steps: node.steps + 1,
                        idx: k,
                    });
                }
            }
        }
    }

    // Refine to steepest descending neighbour with strictly smaller flood rank.
    for &p in &order {
        if parent[p] < 0 {
            continue;
        }
        let mut best = 0.0_f64;
        let i = (p / n) as i32;
        let j = (p % n) as i32;
        for (&(di, dj), &dist) in OFFSETS_8.iter().zip(&OFFSETS_8_LEN) {
            let a = i + di;
            let b = j + dj;
            if a >= 0 && a < n as i32 && b >= 0 && b < n as i32 {
                let k = a as usize * n + b as usize;
                if rank[k] < rank[p] {
                    let grade = (h[p] - h[k]) / dist;
                    if grade > best {
                        best = grade;
                        parent[p] = k as i32;
                    }
                }
            }
        }
        if best == 0.0 && spill[p] - h[p] > rise {
            parent[p] = -1;
        }
    }

    // Rainfall-weighted runoff in millions of block² at 1000 mm/yr.
    let cell_scale = (DRAIN_CELL_PX as f64 * region.blocks_per_pixel / 1000.0).powi(2);
    let mut q = vec![0.0_f64; total];
    for p in 0..total {
        if region.ocean[p] {
            continue;
        }
        let rain = region
            .rain
            .as_ref()
            .map_or(1.0, |r| (r[p] as f64 / 1000.0).clamp(0.0, 6.0));
        let relief = (region.field[p] - region.low[p]).max(0.0) as f64;
        let coeff = 0.55 + 0.35 * (relief / 70.0).clamp(0.0, 1.0);
        q[p] = rain * coeff * cell_scale * region.fraction[p] as f64;
    }
    for &p in order.iter().rev() {
        let rec = parent[p];
        if rec >= 0 {
            q[rec as usize] += q[p];
        }
    }

    Drainage {
        n,
        ocean: region.ocean.clone(),
        floor,
        spill,
        receiver: parent,
        runoff: q,
        order,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouteEnd {
    Ocean,
    Lake,
    Tributary,
}

impl RouteEnd {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ocean => "ocean",
            Self::Lake => "lake",
            Self::Tributary => "tributary",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Route {
    pub cells: Vec<[i32; 2]>,
    pub points: Vec<[f64; 2]>,
    pub flow: Vec<f64>,
    pub end: RouteEnd,
    pub distance: f64,
    pub key: String,
    pub parent: Option<String>,
}

#[derive(Copy, Clone)]
struct TrunkCand {
    weight: f64,
    idx: usize,
    jitter: f64,
}

impl PartialEq for TrunkCand {
    fn eq(&self, other: &Self) -> bool {
        self.weight.to_bits() == other.weight.to_bits() && self.idx == other.idx
    }
}
impl Eq for TrunkCand {}
impl PartialOrd for TrunkCand {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for TrunkCand {
    fn cmp(&self, other: &Self) -> Ordering {
        // Max-heap by weight, breaking ties by smallest cell index.
        self.weight
            .total_cmp(&other.weight)
            .then_with(|| other.idx.cmp(&self.idx))
    }
}

/// Select trunk-first river sketches from the drainage network (`diffusion_river_drainage.routes`).
pub fn routes(
    region: &Catchment,
    graph: &Drainage,
    settings: &Settings,
    quota: usize,
) -> (Vec<Route>, usize, Vec<f32>) {
    let n = graph.n;
    let total = n * n;
    let step = DRAIN_CELL_PX as f64 * region.blocks_per_pixel;

    let coast: Vec<f32> = if graph.ocean.iter().any(|&v| v) {
        let (d, _) = edt_2d(&graph.ocean, n, n);
        d.into_iter().map(|v| v * step as f32).collect()
    } else {
        vec![f32::INFINITY; total]
    };

    let max3 = minmax_filter_2d(&region.field, n, n, 3, true, None);
    let mut eligible = vec![false; total];
    let mut eligible_count = 0usize;
    for i in 0..n {
        let edge_i = (i.min(n - 1 - i) as f64 + 0.5) * step;
        for j in 0..n {
            let edge_j = (j.min(n - 1 - j) as f64 + 0.5) * step;
            let p = i * n + j;
            let h = region.field[p] as f64;
            let ok = (coast[p] as f64) >= settings.min_clearance
                && h >= settings.min_source_height
                && h <= settings.max_source_height
                && graph.runoff[p] > 0.0
                && edge_i.min(edge_j) >= settings.min_edge
                && (max3[p] - region.low[p]) as f64 >= settings.min_relief
                && region.fraction[p] >= 0.5
                && !graph.ocean[p];
            eligible[p] = ok;
            if ok {
                eligible_count += 1;
            }
        }
    }

    let mut dist = vec![0.0_f64; total];
    let mut root: Vec<usize> = (0..total).collect();
    for &p in &graph.order {
        let k = graph.receiver[p];
        if k >= 0 {
            let ku = k as usize;
            root[p] = root[ku];
            let diff = p.abs_diff(ku);
            let diag = diff == n - 1 || diff == n + 1;
            dist[p] = dist[ku] + step * if diag { std::f64::consts::SQRT_2 } else { 1.0 };
        }
    }

    let mut rng = Rng::from_words(&[
        region.seed,
        region.origin[0] as u32 as u64,
        region.origin[1] as u32 as u64,
        settings.salt as u64,
    ]);
    let mut heap = BinaryHeap::new();
    for p in 0..total {
        if eligible[p] && dist[p] >= settings.min_length {
            let jitter = rng.uniform(0.97, 1.03);
            let weight = (graph.runoff[root[p]].sqrt() + 0.5) * dist[p].sqrt() * jitter;
            heap.push(TrunkCand {
                weight,
                idx: p,
                jitter,
            });
        }
    }

    let spacing = settings.start_spacing / region.blocks_per_pixel;
    let spacing_sq = spacing * spacing;
    let bin_size = spacing.max(1.0);
    let mut taken: HashMap<usize, String> = HashMap::new();
    let mut heads: HashMap<(i32, i32), Vec<[f64; 2]>> = HashMap::new();
    let mut result = Vec::new();

    while let Some(cand) = heap.pop() {
        if result.len() >= quota {
            break;
        }
        let p = cand.idx;
        if taken.contains_key(&p) {
            continue;
        }
        // Re-price if a downstream junction has been claimed since enqueueing.
        let mut end = p;
        while graph.receiver[end] >= 0 && !taken.contains_key(&(graph.receiver[end] as usize)) {
            end = graph.receiver[end] as usize;
        }
        let junction = graph.receiver[end];
        if junction >= 0 {
            let exposed = (dist[p] - dist[junction as usize]).max(0.0);
            let size = 0.5 * (graph.runoff[end].sqrt() + graph.runoff[root[p]].sqrt());
            let new_w = (size + 0.5) * exposed.sqrt() * cand.jitter;
            if let Some(top) = heap.peek()
                && new_w < top.weight
            {
                heap.push(TrunkCand {
                    weight: new_w,
                    idx: p,
                    jitter: cand.jitter,
                });
                continue;
            }
        }

        let mut chain = vec![p];
        while !taken.contains_key(chain.last().unwrap()) {
            let r = graph.receiver[*chain.last().unwrap()];
            if r < 0 {
                break;
            }
            chain.push(r as usize);
        }
        if chain.len() < 3 {
            continue;
        }
        let mut cells: Vec<[i32; 2]> = chain
            .iter()
            .map(|&idx| [(idx / n) as i32, (idx % n) as i32])
            .collect();
        let mut points: Vec<[f64; 2]> = cells.iter().map(|&c| region.native(c)).collect();
        let mut along = Vec::with_capacity(points.len());
        along.push(0.0_f64);
        for w in points.windows(2) {
            let d = (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]) * region.blocks_per_pixel;
            along.push(*along.last().unwrap() + d);
        }
        if *along.last().unwrap() > settings.max_route {
            let target = *along.last().unwrap() - settings.max_route;
            let cut = along.partition_point(|&v| v < target);
            chain.drain(..cut);
            cells.drain(..cut);
            points.drain(..cut);
            let base_d = along[cut];
            along.drain(..cut);
            for v in &mut along {
                *v -= base_d;
            }
        }
        if chain.len() < 3 || *along.last().unwrap() < settings.min_length || !eligible[chain[0]] {
            continue;
        }
        let head = points[0];
        let bx = (head[0] / bin_size).floor() as i32;
        let bz = (head[1] / bin_size).floor() as i32;
        let mut too_close = false;
        'near: for dx in -1..=1 {
            for dz in -1..=1 {
                if let Some(list) = heads.get(&(bx + dx, bz + dz)) {
                    for other in list {
                        let d2 = (head[0] - other[0]).powi(2) + (head[1] - other[1]).powi(2);
                        if d2 < spacing_sq {
                            too_close = true;
                            break 'near;
                        }
                    }
                }
            }
        }
        if too_close {
            continue;
        }
        heads.entry((bx, bz)).or_default().push(head);

        let last = *chain.last().unwrap();
        let parent = taken.get(&last).cloned();
        let end = if parent.is_some() {
            RouteEnd::Tributary
        } else if graph.ocean[last] {
            RouteEnd::Ocean
        } else {
            RouteEnd::Lake
        };
        let key = format!("{}/{}/{}", region.seed, head[0] as i64, head[1] as i64);
        let mut flow: Vec<f64> = chain.iter().map(|&idx| graph.runoff[idx]).collect();
        if parent.is_some() && flow.len() > 1 {
            let len = flow.len();
            flow[len - 1] = flow[len - 2];
        }
        for &k in &chain[..chain.len() - 1] {
            taken.entry(k).or_insert_with(|| key.clone());
        }
        if end == RouteEnd::Lake {
            taken.insert(last, key.clone());
        }
        result.push(Route {
            cells,
            points,
            flow,
            end,
            distance: *along.last().unwrap(),
            key,
            parent,
        });
    }

    (result, eligible_count, coast)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drainage_routes_sloped_island_to_ocean() {
        // 16x16 catchment: ocean border, sloped land peaking at center (8, 8).
        let n = 16usize;
        let mut field = vec![-20.0_f32; n * n];
        let mut low = vec![-20.0_f32; n * n];
        let mut fraction = vec![0.0_f32; n * n];
        let mut ocean = vec![true; n * n];
        for i in 2..n - 2 {
            for j in 2..n - 2 {
                let d = ((i as f32 - 8.0).powi(2) + (j as f32 - 8.0).powi(2)).sqrt();
                let h = (200.0 - 25.0 * d).max(5.0);
                field[i * n + j] = h;
                low[i * n + j] = h - 10.0;
                fraction[i * n + j] = 1.0;
                ocean[i * n + j] = false;
            }
        }
        let reg = Catchment {
            seed: 42,
            origin: [0, 0],
            n,
            blocks_per_pixel: 30.0 / 11.0,
            vertical_mpb: 5.5,
            field,
            low,
            fraction,
            ocean,
            rain: None,
        };
        let net = drainage(&reg, 16.0);
        // Peak cell (8, 8) must drain monotonically all the way to an ocean cell!
        let mut cur = 8 * n + 8;
        let mut steps = 0;
        while net.receiver[cur] >= 0 {
            cur = net.receiver[cur] as usize;
            steps += 1;
            assert!(steps < n * n);
        }
        assert!(net.ocean[cur]);
        assert!(net.runoff[cur] > 0.0);
    }
}
