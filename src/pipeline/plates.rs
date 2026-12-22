//! Raw 30 m conditioning elevation, in metres. Mirrors `diffusion_tectonics.py`
//! with the fixed GAME_PLATES parameters and its empty velocity edit list.

use fastnoise_lite::{FastNoiseLite, NoiseType};
use std::{cell::Cell, f64::consts::TAU, sync::LazyLock};

const CONTINENT: f64 = 55_000.;
const SHELF: f64 = 4_500.;
const PLATE: f64 = 6_500.;
const BELT: f64 = 4_100.;
const REACH: f64 = 6_000.;
const RIFT: f64 = 1_200.;

fn hash(seed: u64, i: i64, j: i64) -> u64 {
    // Both the signed world seed and negative grid indices retain all 64 bits.
    let mut h = seed ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= (j as u64).wrapping_mul(0xD1B5_4A32_D192_ED03);
    h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ (h >> 31)
}

fn unit(h: u64, shift: u32) -> f64 {
    ((h >> shift) & 1023) as f64 / 1024.
}

fn direction(bits: u64) -> (f64, f64) {
    static DIRECTIONS: LazyLock<[(f64, f64); 1024]> = LazyLock::new(|| {
        std::array::from_fn(|k| {
            let (s, c) = (k as f64 * (TAU / 1024.)).sin_cos();
            (c, s)
        })
    });
    DIRECTIONS[(bits & 1023) as usize]
}

fn smooth(t: f64) -> f64 {
    let t = t.clamp(0., 1.);
    t * t * (3. - 2. * t)
}

fn bend(seed: u64, t: f64) -> f64 {
    let mut drift = 0.;
    for (scale, strength) in [(0.73, 0.10), (0.21, 0.12)] {
        let u = t / scale;
        let i = u.floor() as i64;
        let a = unit(hash(seed, i, 0), 0);
        let b = unit(hash(seed, i + 1, 0), 0);
        drift += scale * strength * (2. * (a + (b - a) * smooth(u - i as f64)) - 1.);
    }
    drift
}

fn centre(i: i64, j: i64, h: u64) -> (f64, f64) {
    (
        i as f64 + 0.16 + 0.68 * unit(h, 0),
        j as f64 + 0.16 + 0.68 * unit(h, 10),
    )
}

/// Signed distance to land and clearance from the strait between competing owners.
fn crust(seed: u64, x: f64, z: f64, coast: f64) -> (f64, f64) {
    let warp = 0.60;
    let stretch = 1. - 0.60;
    let (x, z) = (x / CONTINENT, z / CONTINENT);
    let (x, z) = (
        x + warp * bend(seed ^ 0x7CE5, z),
        z + warp * bend(seed ^ 0x8B6D, x),
    );
    let (ix, iz) = (x.floor() as i64, z.floor() as i64);
    let (mut first, mut second) = (-0.34, -0.34);
    for i in ix - 1..=ix + 1 {
        for j in iz - 1..=iz + 1 {
            let h = hash(seed ^ 0x6593, i, j);
            if unit(h, 20) >= 0.74 {
                continue;
            }
            let (cx, cz) = centre(i, j, h);
            let (dx, dz) = (x - cx, z - cz);
            if dx * dx + dz * dz > 1.14 * 1.14 {
                continue;
            }
            let radius = 0.24 + 0.30 * unit(h, 30) - 0.11 * stretch;
            let (c, s) = direction(h >> 40);
            let (u, v) = (dx * c + dz * s, dz * c - dx * s);
            let lobe = 0.17 + 0.24 * stretch + 0.05 * unit(h, 50);
            let bend = (unit(h, 50) - 0.5) * 0.32;
            let mut score = (radius - u.hypot(v))
                .max(radius * 0.70 - (u - lobe).hypot(v - bend))
                .max(radius * 0.60 - (u + lobe).hypot(v - bend * 0.5));

            // Offshore islands belong to the same owner as the mainland lobes.
            let a = hash(seed ^ 0xA107, i, j);
            if unit(a, 0) < 0.25 {
                let side = if unit(a, 10) < 0.5 { 0.58 } else { -0.58 };
                for k in 0..3 {
                    let r = 0.04 + 0.085 * unit(a, 20 + 10 * k);
                    let offset = 1. - k as f64;
                    score =
                        score.max(r - (u + 0.18 * offset).hypot(v - side + 0.08 * offset.abs()));
                }
            }
            if score > first {
                second = first;
                first = score;
            } else if score > second {
                second = score;
            }
        }
    }
    let gap = 1_800. * (1. + 0.66 * warp);
    let mut clearance = ((first - second) * CONTINENT - gap) * 0.5;
    clearance -= warp * (0.023 - 0.065 * coast).max(0.) * CONTINENT;
    let coast_weight = 1. - 0.94 * smooth(first / 0.24);
    let distance = (first + 0.28 * warp * coast * coast_weight) * CONTINENT;
    (clearance.min(distance), clearance)
}

#[derive(Clone, Copy, Default)]
struct Site {
    cell: (i64, i64),
    x: f64,
    z: f64,
    distance_sq: f64,
}

fn sites(seed: u64, x: f64, z: f64) -> [Site; 4] {
    let mut nearest = [Site {
        distance_sq: f64::INFINITY,
        ..Site::default()
    }; 4];
    let (ix, iz) = (x.floor() as i64, z.floor() as i64);
    for i in ix - 2..=ix + 2 {
        for j in iz - 2..=iz + 2 {
            let (sx, sz) = centre(i, j, hash(seed ^ 0xD9B3, i, j));
            let distance_sq = (sx - x).powi(2) + (sz - z).powi(2);
            if distance_sq >= nearest[3].distance_sq {
                continue;
            }
            // Preserve grid order at equal distances.
            let mut n = 3;
            while n > 0 && distance_sq < nearest[n - 1].distance_sq {
                nearest[n] = nearest[n - 1];
                n -= 1;
            }
            nearest[n] = Site {
                cell: (i, j),
                x: sx,
                z: sz,
                distance_sq,
            };
        }
    }
    nearest
}

fn velocity(seed: u64, i: i64, j: i64) -> (f64, f64) {
    let h = hash(seed ^ 0x4A61, i, j);
    let (c, s) = direction(h);
    let speed = 0.45 + unit(h, 10) * 0.8;
    // Interpolate the common drift across four-plate cells.
    let (a, b) = (i.div_euclid(4), j.div_euclid(4));
    let (dx, dz) = (i.rem_euclid(4) as f64 / 4., j.rem_euclid(4) as f64 / 4.);
    let (mut vx, mut vz) = (0., 0.);
    for (u, wx) in [(a, 1. - dx), (a + 1, dx)] {
        for (v, wz) in [(b, 1. - dz), (b + 1, dz)] {
            let r = hash(seed ^ 0xE879, u, v);
            vx += wx * wz * (2. * unit(r, 0) - 1.);
            vz += wx * wz * (2. * unit(r, 10) - 1.);
        }
    }
    (c * speed * 0.70 + 0.30 * vx, s * speed * 0.70 + 0.30 * vz)
}

#[derive(Clone, Copy)]
struct Plate {
    seed: u64,
    cell: (i64, i64),
    vx: f64,
    vz: f64,
    continental: f64,
    rigidity: f64,
    thickness: f64,
    age: f64,
    volcanic: f64,
}

fn properties(seed: u64, site: Site) -> Plate {
    // Neighbouring coarse points share nuclei. Only properties independent of
    // the sample position and pixel scale are cached.
    thread_local! {
        static CACHE: [Cell<Option<Plate>>; 64] = const { [const { Cell::new(None) }; 64] };
    }
    let (i, j) = site.cell;
    CACHE.with(|cache| {
        let slot = &cache[((i * 131 + j) & 63) as usize];
        if let Some(p) = slot.get()
            && p.seed == seed
            && p.cell == site.cell
        {
            return p;
        }
        let (vx, vz) = velocity(seed, i, j);
        let (core, _) = crust(seed, site.x * PLATE, site.z * PLATE, 0.);
        let h = hash(seed ^ 0x7C69, i, j);
        let plate = Plate {
            seed,
            cell: site.cell,
            vx,
            vz,
            continental: if core > -SHELF * 0.5 { 1. } else { 0. },
            rigidity: 0.65 + 0.7 * unit(h, 0),
            thickness: 0.7 + 0.6 * unit(h, 10),
            age: unit(h, 20),
            volcanic: unit(h, 30),
        };
        slot.set(Some(plate));
        plate
    })
}

fn gaussian(t: f64) -> f64 {
    (-t * t).exp()
}

fn pair(a: Plate, b: Plate, sa: Site, sb: Site, detail: f64) -> f64 {
    let (dx, dz) = (sb.x - sa.x, sb.z - sa.z);
    let (vx, vz) = (a.vx - b.vx, a.vz - b.vz);
    let length = dx.hypot(dz);
    let normal = (dx * vx + dz * vz) / length;
    let tangent = (dx * vz - dz * vx).abs() / length;
    let compression = normal.max(0.) * 138. * 0.01;
    let divergence = (-normal).max(0.) * 138. * 0.01;
    let shear = tangent * 138. * 0.01;
    let d = (sb.distance_sq - sa.distance_sq) * PLATE / (2. * length);
    let reach = REACH * (a.rigidity + b.rigidity) * 0.5;
    let age = (a.age + b.age) * 0.5;
    let wear = 0.50 * (0.6 + 0.4 * age);
    let force = compression * 0.01 * 73.;
    let continental = a.continental + b.continental;
    let polarity = if continental > 0. {
        a.continental - b.continental
    } else {
        b.age - a.age
    };
    // Orient displacement independently of which side is nearer.
    let offset = if a.cell < b.cell { detail } else { -detail };
    let arc = d - BELT * (polarity * 0.87 + 0.55 * offset);
    let ridge = gaussian(arc / BELT);
    let broad = gaussian(arc / reach);
    let mut relief = if continental > 0. { 2850. } else { 1650. } * ridge * (1. - 0.78 * wear);
    relief *= (a.thickness + b.thickness) * 0.5 * (1. + detail * 1.25).max(0.15);
    relief += 1050. * broad * (1. - 0.45 * wear);
    if continental < 2. {
        let trench = gaussian((d / BELT + polarity * 0.62) / 0.48);
        relief += 1750. * ridge * a.volcanic.max(b.volcanic) * detail.max(0.);
        relief -= 1900. * trench * polarity.abs();
    } else {
        relief -= 390. * gaussian((arc.abs() - reach * 0.88) / (reach * 0.32));
    }
    let fault = gaussian((d / BELT + offset * 0.3) / 0.52);
    let rift = if continental > 0. {
        -RIFT * fault
    } else {
        1650. * ridge - 0.4 * RIFT * fault
    };
    let slip = (450. * detail - 210.) * fault * (1. - 0.6 * wear);
    force * relief + divergence * rift + shear * slip
}

fn deformation(seed: u64, sites: [Site; 4], detail: f64) -> f64 {
    // Blend three pairs at junctions, tapering to zero at the fourth site.
    let distances = sites.map(|site| site.distance_sq.sqrt());
    let (mut total, mut delta) = (0_f64, 0.);
    for j in 1..3 {
        let taper = smooth((distances[3] - distances[j]) / 0.12)
            * smooth(1. - (distances[j] - distances[0]) / 0.96);
        if taper == 0. {
            continue;
        }
        let b = properties(seed, sites[j]);
        for i in 0..j {
            let w = taper * smooth(1. - (distances[i] - distances[0]) / 0.25);
            if w > 0. {
                let a = properties(seed, sites[i]);
                total += w;
                delta += w * pair(a, b, sites[i], sites[j], detail);
            }
        }
    }
    delta / total.max(1.)
}

fn texture(seed: u64, i: f32, j: f32, frequency: f64, octaves: u32) -> f64 {
    // Tectonic textures use OpenSimplex2 FBm. Step the octaves explicitly:
    // fastnoise-lite 1.1.1's built-in FBm overflows i32::MAX in debug builds.
    let mut noise = FastNoiseLite::with_seed((seed & 0x7fff_ffff) as i32);
    noise.set_noise_type(Some(NoiseType::OpenSimplex2));
    noise.set_frequency(Some(frequency as f32));
    let mut amplitude = 1. / (2. - 2. / (1 << octaves) as f32);
    let mut sum = 0.;
    for _ in 0..octaves {
        sum += amplitude * noise.get_noise_2d(i, j);
        noise.seed = noise.seed.wrapping_add(1);
        noise.frequency *= 2.;
        amplitude *= 0.5;
    }
    sum as f64
}

/// Sample one coarse point (x = j, z = i) before altitude correction and signed sqrt.
/// These arguments follow `sample`'s coordinate array. The Python `install` wrapper
/// fills that array in (column, row) order, so its callers pass column first here.
pub fn elevation(seed: u64, i: i32, j: i32, blocks_per_pixel: f64) -> f32 {
    let step = 256. * blocks_per_pixel;
    let (i, j) = (i as f32, j as f32);
    let coast = texture(seed ^ 0x71D, i, j, 1.7 * step / CONTINENT, 5);
    let detail = texture(seed ^ 0x1B53, i, j, step / 12_000., 4);
    let (x, z) = (j as f64 * step, i as f64 * step);
    let delta = deformation(seed, sites(seed, x / PLATE, z / PLATE), detail);
    let (d, gap) = crust(seed, x, z, coast);
    let mut base = if d >= 0. {
        550. * (1. - (-d / (0.17 * CONTINENT)).exp()) * (1. + 0.075 * coast)
    } else {
        (-230. * smooth(-d / SHELF) - 4250. * smooth((-d / SHELF - 0.65) / 1.7))
            * (1. + 0.20 * coast)
    };
    if gap <= 0. {
        base = base.min(-1.);
    }
    // Preserve open water at protected straits even after uplift.
    let ceiling = 6500. * smooth(gap / 2000.) - 120. * smooth(-gap / 500.);
    let height = base.max(ceiling).min((base + delta).max(-8500.));
    (if gap <= 0. { height.min(-1.) } else { height }) as f32
}

#[cfg(test)]
include!("plates_test.rs");
