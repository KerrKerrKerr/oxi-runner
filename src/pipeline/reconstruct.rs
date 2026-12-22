//! CPU reconstruction for Terrain Diffusion 30 m. All inputs are planar grids
//! after overlap normalization. Pass nonempty rectangles whose padded origins
//! fit in i32; pixel centers are at (i + 0.5, j + 0.5).
use super::{Grid, Rect};

const LATENT: usize = 8;
const COARSE: usize = 32 * LATENT;
const RADIUS: usize = 5;
const REGRESSION: usize = 15;

fn bounds(grid: &Grid) -> Rect {
    Rect {
        i: grid.i,
        j: grid.j,
        h: grid.h,
        w: grid.w,
    }
}

fn zeros(r: Rect, channels: usize) -> Grid {
    Grid {
        i: r.i,
        j: r.j,
        h: r.h,
        w: r.w,
        data: vec![0.; channels * r.h * r.w],
    }
}

// Floor the start, ceil the exclusive end, then pad in source pixels.
fn source(rect: Rect, scale: usize, pad: usize) -> Rect {
    let axis = |start: i32, len: usize| {
        let start = i64::from(start);
        let s = scale as i64;
        let first = start.div_euclid(s);
        let end = (start + len as i64 + s - 1).div_euclid(s);
        (
            (first - pad as i64) as i32,
            (end - first) as usize + 2 * pad,
        )
    };
    let (i, h) = axis(rect.i, rect.h);
    let (j, w) = axis(rect.j, rect.w);
    Rect { i, j, h, w }
}

/// Native residual and corresponding latent window. The 11-tap blur needs
/// five cells on each side, plus one for final interpolation and one for the
/// antialiased reduction. Seven cells (56 px) keep extrapolation out of view.
pub fn elev_bounds(rect: Rect) -> (Rect, Rect) {
    let low = source(rect, LATENT, RADIUS + 2);
    let high = Rect {
        i: low
            .i
            .checked_mul(LATENT as i32)
            .expect("residual row out of range"),
        j: low
            .j
            .checked_mul(LATENT as i32)
            .expect("residual column out of range"),
        h: low.h * LATENT,
        w: low.w * LATENT,
    };
    (high, low)
}

/// Coarse window for local regression and bilinear interpolation.
pub fn climate_bounds(rect: Rect) -> Rect {
    source(rect, COARSE, REGRESSION / 2 + 1)
}

/// Native crop requested by inference.api._get_terrain.
pub fn scale_bounds(rect: Rect, scale: u32) -> Rect {
    source(rect, scale as usize, usize::from(scale != 1))
}

// Half-pixel centers (align_corners=false). Subtract origins in integer
// space so a subcrop always has the same weights, even far from (0, 0).
fn taps(start: i32, len: usize, origin: i32, scale: i64) -> Vec<(usize, f32)> {
    let offset = i64::from(start) - i64::from(origin) * scale;
    (0..len)
        .map(|x| {
            let p = 2 * (offset + x as i64) + 1 - scale;
            debug_assert!(p >= 0);
            (
                (p / (2 * scale)) as usize,
                (p % (2 * scale)) as f32 / (2 * scale) as f32,
            )
        })
        .collect()
}

fn offset(rect: Rect, grid: &Grid) -> usize {
    debug_assert!(rect.i >= grid.i && rect.j >= grid.j);
    let y = rect.i.abs_diff(grid.i) as usize;
    let x = rect.j.abs_diff(grid.j) as usize;
    debug_assert!(y + rect.h <= grid.h && x + rect.w <= grid.w);
    y * grid.w + x
}

/// Sample only the requested output pixels, without materializing the scaled
/// border. The input must cover `scale_bounds(rect, scale)` (scale >= 1).
pub fn resample(rect: Rect, scale: u32, input: &Grid) -> Grid {
    let area = input.h * input.w;
    let mut out = zeros(rect, input.data.len() / area);
    let dst = out.data.chunks_exact_mut(rect.h * rect.w);
    let planes = input.data.chunks_exact(area).zip(dst);
    if scale == 1 {
        let first = offset(rect, input);
        for (src, dst) in planes {
            for (y, row) in dst.chunks_exact_mut(rect.w).enumerate() {
                let i = first + y * input.w;
                row.copy_from_slice(&src[i..i + rect.w]);
            }
        }
    } else {
        let ys = taps(rect.i, rect.h, input.i, scale.into());
        let xs = taps(rect.j, rect.w, input.j, scale.into());
        for (src, dst) in planes {
            for (&(y, fy), row) in ys.iter().zip(dst.chunks_exact_mut(rect.w)) {
                let top = &src[y * input.w..];
                let bottom = &top[input.w..];
                for (&(x, fx), pixel) in xs.iter().zip(row) {
                    let a = top[x] * (1. - fx) + top[x + 1] * fx;
                    let b = bottom[x] * (1. - fx) + bottom[x + 1] * fx;
                    *pixel = a * (1. - fy) + b * fy;
                }
            }
        }
    }
    out
}

fn add_residual(decoded: &mut Grid, residual: &Grid) {
    let first = offset(bounds(decoded), residual);
    for (y, row) in decoded.data.chunks_exact_mut(decoded.w).enumerate() {
        let start = first + y * residual.w;
        for (value, &r) in row.iter_mut().zip(&residual.data[start..]) {
            *value += r * 0.7;
        }
    }
}

// torchvision's antialiased bilinear reduction at stride 8 has a separable
// triangle with half-pixel offsets: [1,3,...,15,15,...,3,1] / 128.
fn reduce(decoded: &Grid) -> Vec<f32> {
    let weights: [f32; 16] = std::array::from_fn(|i| (2 * i.min(15 - i) + 1) as f32 / 128.);
    let w = decoded.w / LATENT - 1;
    let h = decoded.h / LATENT - 1;
    let mut tmp = Vec::with_capacity(w * decoded.h);
    for row in decoded.data.chunks_exact(decoded.w) {
        for window in row.windows(16).step_by(LATENT) {
            tmp.push(window.iter().zip(weights).map(|(x, k)| x * k).sum::<f32>());
        }
    }
    let mut result = vec![0.; h * w];
    for (y, row) in result.chunks_exact_mut(w).enumerate() {
        let start = y * LATENT * w;
        for (src, k) in tmp[start..].chunks_exact(w).zip(weights) {
            for (out, x) in row.iter_mut().zip(src) {
                *out += x * k;
            }
        }
    }
    result
}

fn denoise(low: &Grid, residual: &Grid, high: Rect) -> Grid {
    // Drop four native pixels on each side. The first and last reduced cells
    // would need extrapolation, but neither contributes to the requested crop.
    let inner = Rect {
        i: high.i + 4,
        j: high.j + 4,
        h: high.h - 8,
        w: high.w - 8,
    };
    let mut decoded = resample(inner, LATENT as u32, low);
    add_residual(&mut decoded, residual);
    let reduced = reduce(&decoded);

    // Valid 11x11 Gaussian, sigma=5. Keep the 8:1 ratio along *both* axes;
    // torchvision.resize with a scalar width would resize the shorter edge
    // of landscape requests instead, changing the result with aspect ratio.
    let mut kernel: [f32; 11] = std::array::from_fn(|i| {
        let x = (i as f32 - RADIUS as f32) / 5.;
        (-0.5 * x * x).exp()
    });
    let sum = kernel.iter().sum::<f32>();
    kernel.iter_mut().for_each(|x| *x /= sum);
    let skip = RADIUS + 1;
    let mut blurred = zeros(
        Rect {
            i: low.i + skip as i32,
            j: low.j + skip as i32,
            h: low.h - 2 * skip,
            w: low.w - 2 * skip,
        },
        1,
    );
    let stride = low.w - 2;
    for (y, row) in blurred.data.chunks_exact_mut(blurred.w).enumerate() {
        for (ky, &wy) in kernel.iter().enumerate() {
            let src = &reduced[(y + ky) * stride..];
            for (kx, &wx) in kernel.iter().enumerate() {
                let weight = wy * wx;
                for (out, x) in row.iter_mut().zip(&src[kx..]) {
                    *out += x * weight;
                }
            }
        }
    }
    blurred
}

/// Laplacian denoise and decode, then restore signed elevations in meters.
pub fn elevation(rect: Rect, residual: &Grid, latents: &Grid) -> Grid {
    let (high, low_rect) = elev_bounds(rect);
    let mut low = zeros(low_rect, 1);
    let first = 4 * latents.h * latents.w + offset(low_rect, latents);
    for (y, row) in low.data.chunks_exact_mut(low.w).enumerate() {
        let start = first + y * latents.w;
        for (value, &x) in row.iter_mut().zip(&latents.data[start..]) {
            *value = x * 38.6 - 31.4;
        }
    }
    let clean = denoise(&low, residual, high);
    let mut out = resample(rect, LATENT as u32, &clean);
    add_residual(&mut out, residual);
    for x in &mut out.data {
        *x *= x.abs();
    }
    out
}

// local_baseline_temperature_torch: average over land only. Keep the separate
// pool and normalization divisions; epsilon is applied to the land fraction.
fn lapse_rate(coarse: &Grid, first: usize) -> f32 {
    const AREA: f32 = (REGRESSION * REGRESSION) as f32;
    const EPS: f32 = 1e-6;
    let mut count = 0.;
    let (mut t, mut e, mut ee, mut et) = (0., 0., 0., 0.);
    for y in 0..REGRESSION {
        let row = first + y * coarse.w;
        for p in row..row + REGRESSION {
            let root = coarse.data[p];
            if root > 0. {
                let height = root * root;
                let temp = coarse.data[p + 2 * coarse.h * coarse.w];
                count += 1.;
                t += temp;
                e += height;
                ee += height * height;
                et += height * temp;
            }
        }
    }
    let fraction = count / AREA;
    let mean = |sum: f32| (sum / AREA) / (fraction + EPS);
    let variance = mean(ee) - mean(e).powi(2);
    if variance < 1. || fraction < 0.02 {
        -0.0065
    } else {
        let covariance = mean(et) - mean(e) * mean(t);
        (covariance / (variance + EPS)).clamp(-0.012, 0.)
    }
}

/// Temperature (°C), temperature seasonality, precipitation, precipitation
/// variability, and local lapse rate beta (°C/m). Only temperature is adjusted
/// for relief; the three other climate fields interpolate in physical units.
pub fn climate(elev: &Grid, coarse: &Grid) -> Grid {
    let rect = bounds(elev);
    let window = climate_bounds(rect);
    let first = offset(window, coarse);
    let mut features = zeros(source(rect, COARSE, 1), 5);
    let area = features.h * features.w;
    let stride = coarse.h * coarse.w;
    for y in 0..features.h {
        for x in 0..features.w {
            let p = first + y * coarse.w + x;
            let center = p + (REGRESSION / 2) * (coarse.w + 1);
            let beta = lapse_rate(coarse, p);
            let height = coarse.data[center].max(0.).powi(2);
            let k = y * features.w + x;
            features.data[k] = coarse.data[center + 2 * stride] - beta * height;
            for c in 1..=3 {
                features.data[k + c * area] = coarse.data[center + (c + 2) * stride];
            }
            features.data[k + 4 * area] = beta;
        }
    }
    let mut out = resample(rect, COARSE as u32, &features);
    let (climate, beta) = out.data.split_at_mut(4 * rect.h * rect.w);
    for ((temp, &height), &b) in climate.iter_mut().zip(&elev.data).zip(beta.iter()) {
        *temp += b * height.max(0.);
    }
    out
}

#[cfg(test)]
include!("reconstruct_test.rs");
