//! Landmass perimeter discovery, coarse-to-latent survey, and climate extraction.
//! Direct Rust port of `tools/diffusion_river_coast.py` + `continental_maps.py`.
use super::{
    Bounds, CELL, COARSE_PX, DECODE_PX, LATENT_SCALE, PLAN_ORIGIN, SIDE, STENCIL_PAD, STRIDE,
    binary_dilation_box, binary_propagation_faces, gaussian_filter_2d, label_components_4,
};
use anyhow::{Result, bail, ensure};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet, VecDeque};

pub const MAX_SIDE: usize = 10_240;
pub const MAX_COARSE_TILES: usize = 1024;
pub const BASE: [i32; 2] = [PLAN_ORIGIN[0] / COARSE_PX, PLAN_ORIGIN[1] / COARSE_PX]; // [4, 12]

// Only coastal connectivity uses this datum. Keep low inland plains and valleys
// connected, even if an entire island is below the river source threshold.
const BEACH_HEIGHT: f32 = 24.0;

/// Coarse elevation is signed sqrt(metres), unlike the latent survey in blocks.
pub fn continent_cell(
    x: i32,
    z: i32,
    vertical_mpb: f32,
    mut sample: impl FnMut(i32, i32) -> Result<f32>,
) -> Result<bool> {
    let s = sample(x, z)?;
    if s < 0.0 {
        return Ok(false);
    }
    if s * s >= BEACH_HEIGHT * vertical_mpb {
        return Ok(true);
    }
    for (dx, dz) in super::OFFSETS_8 {
        if sample(x + dx, z + dz)? < 0.0 {
            return Ok(false);
        }
    }
    Ok(true)
}

pub fn tile_key(x: i32, z: i32) -> (i32, i32) {
    ((x - BASE[0]).div_euclid(SIDE), (z - BASE[1]).div_euclid(SIDE))
}

pub fn tile_start(key: (i32, i32)) -> (i32, i32) {
    (BASE[0] + key.0 * SIDE, BASE[1] + key.1 * SIDE)
}

#[derive(Clone)]
pub struct CoarseTile {
    pub field: Vec<f32>,       // SIDE * SIDE
    pub temperature: Vec<f32>, // SIDE * SIDE
    pub rain: Vec<f32>,        // SIDE * SIDE
}

pub struct Coast {
    pub base: (i32, i32),
    pub anchor: (i32, i32),
    pub size: usize,
    pub outline: Vec<(i32, i32)>,
    pub inside: Vec<bool>, // size * size
    pub land: Vec<bool>,   // size * size
    pub coarse_cache: HashMap<(i32, i32), CoarseTile>,
}

/// Walk grid edges with land on the right, separating diagonal islands and
/// escaping enclosed lakes (exact port of `diffusion_river_coast.outer_coast`).
pub fn outer_coast<F>(start: (i32, i32), mut is_land: F) -> Result<Vec<(i32, i32)>>
where
    F: FnMut(i32, i32) -> Result<bool>,
{
    const DIRS: [(i32, i32); 4] = [(0, -1), (1, 0), (0, 1), (-1, 0)];
    const CORNERS: [(i32, i32); 4] = [(0, 1), (0, 0), (1, 0), (1, 1)];
    let (mut x, mut z) = start;
    loop {
        while is_land(x - 1, z)? {
            x -= 1;
        }
        let first = (x, z, 0usize);
        let mut heading = 0usize;
        let mut path = Vec::new();
        let mut west = (x, z);
        loop {
            let (a, b) = CORNERS[heading];
            path.push((x + a, z + b));
            if (x, z) < west {
                west = (x, z);
            }
            let (dx, dz) = DIRS[heading];
            if !is_land(x + dx, z + dz)? {
                heading = (heading + 1) % 4;
            } else {
                x += dx;
                z += dz;
                if is_land(x + dz, z - dx)? {
                    x += dz;
                    z -= dx;
                    heading = (heading + 3) % 4;
                }
            }
            if (x, z, heading) == first {
                break;
            }
        }
        path.push(path[0]);
        let signed_area2: i64 = path
            .windows(2)
            .map(|w| i64::from(w[1].0 - w[0].0) * i64::from(w[0].1 + w[1].1))
            .sum();
        if signed_area2 < 0 {
            return Ok(path);
        }
        (x, z) = west;
    }
}

/// Load perimeter coarse tiles, trace outer coast, fill polygon by scanline parity,
/// and flood-fill the connected continent core from `anchor` inside `domain`.
pub fn discover<R>(
    mut read_coarse: R,
    domain: (i32, i32),
    anchor: (i32, i32),
    vertical_mpb: f32,
) -> Result<Coast>
where
    R: FnMut((i32, i32)) -> Result<CoarseTile>,
{
    let mut cache: HashMap<(i32, i32), CoarseTile> = HashMap::new();
    let side_u = SIDE as usize;
    let mut sample = |x: i32, z: i32| -> Result<f32> {
        let key = tile_key(x, z);
        if !cache.contains_key(&key) {
            ensure!(
                cache.len() < MAX_COARSE_TILES,
                "continent coast exceeded MAX_COARSE_TILES ({MAX_COARSE_TILES})"
            );
            cache.insert(key, read_coarse(key)?);
        }
        let tile = &cache[&key];
        let lx = (x - BASE[0]).rem_euclid(SIDE) as usize;
        let lz = (z - BASE[1]).rem_euclid(SIDE) as usize;
        Ok(tile.field[lx * side_u + lz])
    };
    let mut get_land = |x, z| continent_cell(x, z, vertical_mpb, &mut sample);

    let (ds_x, ds_z) = tile_start(domain);
    let start = (ds_x + anchor.0, ds_z + anchor.1);
    ensure!(get_land(start.0, start.1)?, "anchor outside continent core");

    let mut outline = outer_coast(start, &mut get_land)?;
    let (mut min_x, mut max_x, mut min_z, mut max_z) = (i32::MAX, i32::MIN, i32::MAX, i32::MIN);
    for &(px, pz) in &outline {
        min_x = min_x.min(px);
        max_x = max_x.max(px);
        min_z = min_z.min(pz);
        max_z = max_z.max(pz);
    }
    let ext_x = max_x - min_x;
    let ext_z = max_z - min_z;
    let ext_max = ext_x.max(ext_z);
    let base_x = min_x - 2 - (ext_max - ext_x) / 2;
    let base_z = min_z - 2 - (ext_max - ext_z) / 2;
    let size = (ext_max + 4) as usize;
    ensure!(
        size * (CELL as usize) <= MAX_SIDE,
        "continent wider than {} coarse cells",
        MAX_SIDE / (CELL as usize) - 4
    );
    for p in &mut outline {
        p.0 -= base_x;
        p.1 -= base_z;
    }

    // Scanline parity fill along x-axis (exact match to numpy cumsum % 2).
    let mut toggle = vec![false; size * size];
    for w in outline.windows(2) {
        let (x0, z0) = w[0];
        let (_x1, z1) = w[1];
        if z0 != z1 {
            let z_lo = z0.min(z1) as usize;
            let xi = x0 as usize;
            toggle[xi * size + z_lo] ^= true;
        }
    }
    let mut inside = vec![false; size * size];
    for z in 0..size {
        let mut parity = false;
        for x in 0..size {
            if toggle[x * size + z] {
                parity = !parity;
            }
            inside[x * size + z] = parity;
        }
    }

    let mut dry = vec![false; size * size];
    for x in 0..size {
        for z in 0..size {
            if inside[x * size + z] {
                dry[x * size + z] = get_land(base_x + x as i32, base_z + z as i32)?;
            }
        }
    }
    let mut seed = vec![false; size * size];
    let sx = (start.0 - base_x) as usize;
    let sz = (start.1 - base_z) as usize;
    seed[sx * size + sz] = true;
    let owned = binary_propagation_faces(&seed, &dry, size, size);
    Ok(Coast {
        base: (base_x, base_z),
        anchor: start,
        size,
        outline,
        inside,
        land: owned,
        coarse_cache: cache,
    })
}

/// Border-connected ocean mask (`field < 0` flooded from outer border).
pub fn connected_ocean(field: &[f32], h: usize, w: usize) -> Vec<bool> {
    let submerged: Vec<bool> = field.iter().map(|&v| v < 0.0).collect();
    let mut edge = vec![false; h * w];
    for y in 0..h {
        for x in 0..w {
            if (y == 0 || y + 1 == h || x == 0 || x + 1 == w) && submerged[y * w + x] {
                edge[y * w + x] = true;
            }
        }
    }
    binary_propagation_faces(&edge, &submerged, h, w)
}

/// Label cores before restoring the real beach. A simultaneous four-way flood
/// gives each dry shore pixel to one core without joining cores through it.
/// Row-major seed order breaks ties identically across overlapping surveys.
fn shore_labels(field: &[f32], size: usize) -> (Vec<u32>, u32) {
    // Unknown pixels cannot establish an inland connection. The survey fills
    // the remaining halo around the chosen land and relabels after each batch.
    let water: Vec<_> = field.iter().map(|&h| h.is_nan() || h < 0.0).collect();
    let near_water = binary_dilation_box(&water, size, size, CELL as usize);
    let core: Vec<_> = field
        .iter()
        .zip(near_water)
        .map(|(&h, coastal)| h >= BEACH_HEIGHT || (h >= 0.0 && !coastal))
        .collect();
    let (mut labels, count) = label_components_4(&core, size, size);
    let mut queue = VecDeque::new();
    let expand = |p: usize, labels: &mut [u32], queue: &mut VecDeque<usize>| {
        let x = p / size;
        let z = p % size;
        for q in [
            (x > 0).then(|| p - size),
            (x + 1 < size).then(|| p + size),
            (z > 0).then(|| p - 1),
            (z + 1 < size).then(|| p + 1),
        ]
        .into_iter()
        .flatten()
        {
            if labels[q] == 0 && field[q] >= 0.0 {
                labels[q] = labels[p];
                queue.push_back(q);
            }
        }
    };
    for (p, &seed) in core.iter().enumerate() {
        if seed {
            expand(p, &mut labels, &mut queue);
        }
    }
    while let Some(p) = queue.pop_front() {
        expand(p, &mut labels, &mut queue);
    }
    (labels, count)
}

/// On the first (common) survey, partition the coarse lookups by the latent
/// land covering most of each cell. On later expansions follow the selected
/// subset by overlap, even when component labels change with the padding.
fn connected_land(
    field: &[f32],
    fsize: usize,
    coarse: &mut [bool],
    csize: usize,
    anchor: Option<usize>,
) -> Vec<bool> {
    let (labels, count) = shore_labels(field, fsize);
    if count == 0 {
        return vec![false; fsize * fsize];
    }
    let cell = CELL as usize;
    let mut overlap = vec![0u64; count as usize + 1];
    let mut owners = vec![0usize; coarse.len()];
    let mut votes = vec![(usize::MAX, 0usize); overlap.len()];
    for ci in 0..csize {
        for cj in 0..csize {
            let idx = ci * csize + cj;
            if !coarse[idx] {
                continue;
            }
            for di in 0..cell {
                let row = (ci * cell + di) * fsize + cj * cell;
                for dj in 0..cell {
                    let lbl = labels[row + dj] as usize;
                    if lbl != 0 {
                        overlap[lbl] += 1;
                        if anchor.is_some() {
                            let vote = &mut votes[lbl];
                            if vote.0 != idx {
                                *vote = (idx, 0);
                            }
                            vote.1 += 1;
                            if vote.1 > cell * cell / 2 {
                                owners[idx] = lbl;
                            }
                        }
                    }
                }
            }
        }
    }
    let (best_lbl, &best_w) = overlap
        .iter()
        .enumerate()
        .max_by_key(|&(_, w)| w)
        .unwrap();
    if best_w == 0 || best_lbl == 0 {
        return vec![false; fsize * fsize];
    }
    // A coastal knoll can win a single cell. Avoid repeating a whole survey
    // for such fragments: require four coarse cells of overlap (about two
    // million square blocks, one source at default scale and density).
    let selected = if let Some(idx) = anchor {
        let owner = |id: usize| {
            if overlap[id] < (4 * cell * cell) as u64 {
                best_lbl
            } else {
                id
            }
        };
        let selected = owner(owners[idx]);
        for (owned, id) in coarse.iter_mut().zip(owners) {
            *owned &= owner(id) == selected;
        }
        selected
    } else {
        best_lbl
    };
    labels.into_iter().map(|l| l as usize == selected).collect()
}

/// Survey latent elevation over the coarse polygon + halo, extending dynamically if
/// refined land comes within one coarse cell of the survey border.
pub fn latent_terrain<R>(
    coast: &mut Coast,
    vertical_mpb: f32,
    mut read_latent_batch: R,
) -> Result<(Vec<f32>, Vec<bool>, usize, HashSet<(i32, i32)>)>
where
    R: FnMut(&[(i32, i32)]) -> Result<Vec<Vec<f32>>>,
{
    let cell = CELL as usize;
    let mut offset = (coast.base.0 * CELL, coast.base.1 * CELL);
    let mut fsize = coast.size * cell;
    let mut field = vec![f32::NAN; fsize * fsize];

    let dilated_inside = binary_dilation_box(&coast.inside, coast.size, coast.size, 1);
    let mut pending: HashSet<(i32, i32)> = HashSet::new();
    for ci in 0..coast.size {
        for cj in 0..coast.size {
            if !dilated_inside[ci * coast.size + cj] {
                continue;
            }
            let lo_i = offset.0 + (ci as i32) * CELL;
            let lo_j = offset.1 + (cj as i32) * CELL;
            let a = lo_i.div_euclid(STRIDE);
            let b = lo_j.div_euclid(STRIDE);
            let c = (lo_i + CELL - 1).div_euclid(STRIDE);
            let d = (lo_j + CELL - 1).div_euclid(STRIDE);
            for ki in a..=c {
                for kj in b..=d {
                    pending.insert((ki, kj));
                }
            }
        }
    }

    let mut keys: HashSet<(i32, i32)> = HashSet::new();
    let mut land = vec![false; fsize * fsize];
    let wide = (STRIDE + 2 * STENCIL_PAD) as usize;
    let stride_u = STRIDE as usize;
    let pad_u = STENCIL_PAD as usize;

    while !pending.is_empty() {
        let mut order: Vec<(i32, i32)> = pending.iter().copied().collect();
        order.sort_by_key(|&(ki, kj)| (ki.div_euclid(8), kj.div_euclid(8), ki, kj));
        for batch in order.chunks(8) {
            let tiles = read_latent_batch(batch)?;
            ensure!(tiles.len() == batch.len(), "incomplete latent batch");
            for (&(ki, kj), raw) in batch.iter().zip(tiles) {
                ensure!(raw.len() == wide * wide, "bad raw latent tile size");
                let smooth = gaussian_filter_2d(&raw, wide, wide, 5.0, 5, false);
                let li0 = ki * STRIDE - offset.0;
                let lj0 = kj * STRIDE - offset.1;
                let lo_i = li0.max(0) as usize;
                let lo_j = lj0.max(0) as usize;
                let hi_i = (li0 + STRIDE).min(fsize as i32) as usize;
                let hi_j = (lj0 + STRIDE).min(fsize as i32) as usize;
                if lo_i >= hi_i || lo_j >= hi_j {
                    continue;
                }
                let a = (lo_i as i32 - li0) as usize;
                let b = (lo_j as i32 - lj0) as usize;
                for di in 0..(hi_i - lo_i) {
                    let src_row = (pad_u + a + di) * wide + (pad_u + b);
                    let dst_row = (lo_i + di) * fsize + lo_j;
                    for dj in 0..(hi_j - lo_j) {
                        let s = smooth[src_row + dj];
                        let h = s * s.abs() / vertical_mpb;
                        if !h.is_finite() {
                            bail!("non-finite continent height");
                        }
                        field[dst_row + dj] = h;
                    }
                }
            }
        }
        let anchor = keys.is_empty().then(|| {
            (coast.anchor.0 - coast.base.0) as usize * coast.size
                + (coast.anchor.1 - coast.base.1) as usize
        });
        keys.extend(pending.drain());
        land = connected_land(&field, fsize, &mut coast.land, coast.size, anchor);

        let near_edge = (0..cell).any(|r| {
            (0..fsize).any(|c| {
                land[r * fsize + c]
                    || land[(fsize - 1 - r) * fsize + c]
                    || land[c * fsize + r]
                    || land[c * fsize + (fsize - 1 - r)]
            })
        });
        if near_edge {
            let new_fsize = fsize + 4 * cell;
            ensure!(
                new_fsize <= MAX_SIDE,
                "refined continent coast exceeded MAX_SIDE ({MAX_SIDE})"
            );
            field = pad_square(&field, fsize, 2 * cell, f32::NAN);
            land = pad_square(&land, fsize, 2 * cell, false);
            coast.inside = pad_square(&coast.inside, coast.size, 2, false);
            coast.land = pad_square(&coast.land, coast.size, 2, false);
            for p in &mut coast.outline {
                p.0 += 2;
                p.1 += 2;
            }
            coast.base = (coast.base.0 - 2, coast.base.1 - 2);
            coast.size += 4;
            offset = (offset.0 - 2 * CELL, offset.1 - 2 * CELL);
            fsize = new_fsize;
        }

        let dilated_land = binary_dilation_box(&land, fsize, fsize, cell);
        for i in 0..fsize {
            let row = i * fsize;
            for j in 0..fsize {
                if field[row + j].is_nan() && dilated_land[row + j] {
                    let ki = (offset.0 + i as i32).div_euclid(STRIDE);
                    let kj = (offset.1 + j as i32).div_euclid(STRIDE);
                    pending.insert((ki, kj));
                }
            }
        }
        let _ = stride_u;
    }

    for v in &mut field {
        if v.is_nan() {
            *v = -80.0;
        }
    }
    Ok((field, land, fsize, keys))
}

fn pad_square<T: Copy>(src: &[T], size: usize, pad: usize, fill: T) -> Vec<T> {
    let ns = size + 2 * pad;
    let mut out = vec![fill; ns * ns];
    for y in 0..size {
        let dst = (y + pad) * ns + pad;
        let s = y * size;
        out[dst..dst + size].copy_from_slice(&src[s..s + size]);
    }
    out
}

/// Extract per-coarse-cell `[temperature, rainfall]` for every cell containing refined land.
pub fn climate_on_land<R>(
    coast: &mut Coast,
    land: &[bool],
    fsize: usize,
    mut read_coarse: R,
) -> Result<(Vec<f32>, Vec<f32>)>
where
    R: FnMut((i32, i32)) -> Result<CoarseTile>,
{
    let n = coast.size;
    let cell = CELL as usize;
    let side_u = SIDE as usize;
    let mut temp = vec![0.0_f32; n * n];
    let mut rain = vec![0.0_f32; n * n];
    for ci in 0..n {
        for cj in 0..n {
            let mut active = false;
            'check: for di in 0..cell {
                let row = (ci * cell + di) * fsize + cj * cell;
                for dj in 0..cell {
                    if land[row + dj] {
                        active = true;
                        break 'check;
                    }
                }
            }
            if !active {
                continue;
            }
            let gi = coast.base.0 + ci as i32;
            let gj = coast.base.1 + cj as i32;
            let key = tile_key(gi, gj);
            if !coast.coarse_cache.contains_key(&key) {
                coast.coarse_cache.insert(key, read_coarse(key)?);
            }
            let tile = &coast.coarse_cache[&key];
            let lx = (gi - BASE[0]).rem_euclid(SIDE) as usize;
            let lz = (gj - BASE[1]).rem_euclid(SIDE) as usize;
            temp[ci * n + cj] = tile.temperature[lx * side_u + lz];
            rain[ci * n + cj] = tile.rain[lx * side_u + lz];
        }
    }
    Ok((temp, rain))
}

/// Hash absolute latent land mask independent of ocean padding (matches `continental.land_key`).
pub fn land_key(origin: [i32; 2], land: &[bool], size: usize) -> Option<String> {
    let (mut r0, mut r1, mut c0, mut c1) = (size, 0usize, size, 0usize);
    for r in 0..size {
        let row = r * size;
        for c in 0..size {
            if land[row + c] {
                r0 = r0.min(r);
                r1 = r1.max(r + 1);
                c0 = c0.min(c);
                c1 = c1.max(c + 1);
            }
        }
    }
    if r0 >= r1 || c0 >= c1 {
        return None;
    }
    let h = r1 - r0;
    let w = c1 - c0;
    let mut hsh = Sha256::new();
    hsh.update(b"latent-land:");
    hsh.update((origin[0] as i64 + (r0 as i64) * (LATENT_SCALE as i64)).to_le_bytes());
    hsh.update((origin[1] as i64 + (c0 as i64) * (LATENT_SCALE as i64)).to_le_bytes());
    hsh.update((h as u32).to_le_bytes());
    hsh.update((w as u32).to_le_bytes());
    // Pack each row MSB-first (exact match to numpy.packbits(axis=1)).
    let row_bytes = w.div_ceil(8);
    let mut packed = vec![0u8; row_bytes];
    for r in r0..r1 {
        packed.fill(0);
        let row = r * size;
        for c in 0..w {
            if land[row + c0 + c] {
                packed[c / 8] |= 1u8 << (7 - (c % 8));
            }
        }
        hsh.update(&packed);
    }
    Some(format!("{:x}", hsh.finalize()))
}

pub fn work_counts(decoded: &[(i32, i32)]) -> (usize, usize, usize) {
    let pad = 9 * LATENT_SCALE;
    let res_boxes: Vec<Bounds> = decoded
        .iter()
        .map(|&(i, j)| Bounds::new(i * DECODE_PX - pad, j * DECODE_PX - pad, (i + 1) * DECODE_PX + pad, (j + 1) * DECODE_PX + pad))
        .collect();
    let residual = overlap_windows(&res_boxes, 512, DECODE_PX);
    let mut inputs: Vec<Bounds> = residual
        .iter()
        .map(|&(i, j)| Bounds::new(i * STRIDE, j * STRIDE, i * STRIDE + 64, j * STRIDE + 64))
        .collect();
    for &(i, j) in decoded {
        inputs.push(Bounds::new(
            i * STRIDE - 9,
            j * STRIDE - 9,
            (i + 1) * STRIDE + 9,
            (j + 1) * STRIDE + 9,
        ));
    }
    let step2 = overlap_windows(&inputs, 64, 32);
    let s2_boxes: Vec<Bounds> = step2
        .iter()
        .map(|&(i, j)| Bounds::new(i * 32, j * 32, i * 32 + 64, j * 32 + 64))
        .collect();
    let step1 = overlap_windows(&s2_boxes, 64, 32);
    (residual.len(), step2.len(), step1.len())
}

fn overlap_windows(boxes: &[Bounds], size: i32, stride: i32) -> HashSet<(i32, i32)> {
    let mut out = HashSet::new();
    for b in boxes {
        let i0 = (b.i0 - size).div_euclid(stride) + 1;
        let i1 = (b.i1 - 1).div_euclid(stride);
        let j0 = (b.j0 - size).div_euclid(stride) + 1;
        let j1 = (b.j1 - 1).div_euclid(stride);
        for i in i0..=i1 {
            for j in j0..=j1 {
                out.insert((i, j));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outer_coast_traces_island_with_enclosed_lake() {
        // 7x7 island at [10..17, 10..17] with an enclosed lake at [12..15, 12..15].
        let is_land = |x: i32, z: i32| -> Result<bool> {
            let in_island = (10..17).contains(&x) && (10..17).contains(&z);
            let in_lake = (12..15).contains(&x) && (12..15).contains(&z);
            Ok(in_island && !in_lake)
        };
        // Starting on the east bank of the lake: westward ray hits lake first, must escape to outer shore!
        let outline = outer_coast((15, 13), is_land).unwrap();
        let min_x = outline.iter().map(|p| p.0).min().unwrap();
        let max_x = outline.iter().map(|p| p.0).max().unwrap();
        let min_z = outline.iter().map(|p| p.1).min().unwrap();
        let max_z = outline.iter().map(|p| p.1).max().unwrap();
        assert_eq!((min_x, max_x, min_z, max_z), (10, 17, 10, 17));
    }

    #[test]
    fn discover_excludes_disconnected_diagonal_island() {
        let read = |key: (i32, i32)| -> Result<CoarseTile> {
            let (sx, sz) = tile_start(key);
            let n = SIDE as usize;
            let mut field = vec![-50.0_f32; n * n];
            for lx in 0..n {
                for lz in 0..n {
                    let gx = sx + lx as i32;
                    let gz = sz + lz as i32;
                    // Main island [10..13, 20..23], diagonal island [13..15, 23..25]
                    if ((10..13).contains(&gx) && (20..23).contains(&gz))
                        || ((13..15).contains(&gx) && (23..25).contains(&gz))
                    {
                        field[lx * n + lz] = 20.0;
                    }
                }
            }
            Ok(CoarseTile {
                field,
                temperature: vec![15.0; n * n],
                rain: vec![1000.0; n * n],
            })
        };
        let key = tile_key(11, 21);
        let (sx, sz) = tile_start(key);
        let coast = discover(read, key, (11 - sx, 21 - sz), 5.5).unwrap();
        let owned_count = coast.land.iter().filter(|&&b| b).count();
        assert_eq!(owned_count, 9); // only the 3x3 main island
    }
}

#[cfg(test)]
include!("coast_test.rs");
