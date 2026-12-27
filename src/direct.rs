//! Direct stride-one, pad-one 3×3 convolution for the three CPU models.
//! Each weight panel is [ky, kx, input channel, 16 output channels].
//! Pad narrow output layers (4, 5 or 6 channels) at load time.
use crate::edm::{CpuNhwc, im2col_strip_rows};
use rayon::prelude::*;
use std::arch::x86_64::*;

pub(super) struct Conv {
    cin: usize,
    cout: usize,
    weights: Vec<f32>,
}

impl Conv {
    pub(super) fn supports(cin: usize, cout: usize) -> bool {
        matches!(cin, 6 | 32 | 64 | 68 | 96 | 128 | 192 | 256 | 288 | 384)
            && (cout.is_multiple_of(16) || matches!(cout, 4..=6))
            && cout > 0
    }

    pub(super) fn new(w: &[f32], cin: usize, cout: usize) -> Self {
        assert!(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"));
        assert!(Self::supports(cin, cout));
        assert_eq!(w.len(), cin * cout * 9);
        let mut weights = vec![0.0; cin * 9 * cout.next_multiple_of(16)];
        for (oc, src) in w.chunks_exact(cin * 9).enumerate() {
            for ic in 0..cin {
                for k in 0..9 {
                    let offset = (oc / 16 * 9 + k) * cin + ic;
                    weights[offset * 16 + oc % 16] = src[ic * 9 + k];
                }
            }
        }
        Self { cin, cout, weights }
    }

    pub(super) fn apply(&self, x: &CpuNhwc, padded: &mut Vec<f32>) -> CpuNhwc {
        let (b, h, w, c) = (x.b, x.h, x.w, x.c);
        assert_eq!(c, self.cin);
        assert_eq!(x.data.len(), b * h * w * c);
        // One halo per image instead of materialising nine copies per pixel.
        let stride = (w + 2) * c;
        padded.resize(b * (h + 2) * stride, 0.0);
        padded
            .par_chunks_exact_mut(stride)
            .enumerate()
            .for_each(|(i, row)| {
                let y = i % (h + 2);
                if y == 0 || y == h + 1 {
                    row.fill(0.0);
                } else {
                    let src = (i / (h + 2) * h + y - 1) * w * c;
                    row[..c].fill(0.0);
                    row[c..stride - c].copy_from_slice(&x.data[src..src + w * c]);
                    row[stride - c..].fill(0.0);
                }
            });
        let small_start = small_gemm_start(x, self.cout);
        let mut data = vec![0.0; b * h * w * self.cout];
        data.par_chunks_exact_mut(w * self.cout)
            .enumerate()
            .for_each(|(i, out)| {
                let src = (i / h * (h + 2) + i % h) * stride;
                let rows = &padded[src..src + 3 * stride];
                // SAFETY: new checked AVX2/FMA, packed complete 16-channel panels
                // and selected one of the supported input channel counts.
                unsafe {
                    match c {
                        _ if self.cout < 16 => self.row::<0, true>(rows, w, out, i >= small_start),
                        _ if i >= small_start => self.row::<0, false>(rows, w, out, true),
                        6 => self.row::<6, false>(rows, w, out, false),
                        32 => self.row::<32, false>(rows, w, out, false),
                        64 => self.row::<64, false>(rows, w, out, false),
                        68 => self.row::<68, false>(rows, w, out, false),
                        96 => self.row::<96, false>(rows, w, out, false),
                        128 => self.row::<128, false>(rows, w, out, false),
                        192 => self.row::<192, false>(rows, w, out, false),
                        256 => self.row::<256, false>(rows, w, out, false),
                        288 => self.row::<288, false>(rows, w, out, false),
                        384 => self.row::<384, false>(rows, w, out, false),
                        _ => unreachable!(),
                    }
                }
            });
        CpuNhwc {
            b,
            h,
            w,
            c: self.cout,
            data,
        }
    }

    #[target_feature(enable = "avx2,fma")]
    fn row<const C: usize, const FINAL: bool>(
        &self,
        rows: &[f32],
        w: usize,
        out: &mut [f32],
        small: bool,
    ) {
        let c = if C == 0 { self.cin } else { C };
        assert_eq!(rows.len(), 3 * (w + 2) * c);
        // Balance the dot product into strips of at most 512 weights per
        // output channel, like Flex's GEMM on AVX2. For these channel counts
        // each 16-output strip holds at most 32 KiB of weights.
        let depth = 9 * c;
        let strip = if small {
            512
        } else {
            depth.div_ceil(depth.div_ceil(512))
        };
        for (block, panel) in self.weights.chunks_exact(depth * 16).enumerate() {
            for start_k in (0..depth).step_by(strip) {
                let end_k = (start_k + strip).min(depth);
                for x in (0..w).step_by(6) {
                    // Six pixels × two vectors = twelve independent accumulators.
                    // Reuse each weight load across all pixels before advancing.
                    let n = (w - x).min(6);
                    let mut lo = [_mm256_setzero_ps(); 6];
                    let mut hi = lo;
                    for ky in start_k / (3 * c)..end_k.div_ceil(3 * c) {
                        let base = (ky * (w + 2) + x) * c;
                        let row_start = ky * 3 * c;
                        for k in start_k.saturating_sub(row_start)..(end_k - row_start).min(3 * c) {
                            // SAFETY: one complete panel contains 9*c pairs of
                            // vectors. At the right edge, clamp inactive lanes to
                            // the last output position; its third tap is in the halo.
                            unsafe {
                                let p = panel.as_ptr().add((row_start + k) * 16);
                                let a = _mm256_loadu_ps(p);
                                let b = _mm256_loadu_ps(p.add(8));
                                for j in 0..6 {
                                    let v = _mm256_set1_ps(
                                        *rows.get_unchecked(base + k + j.min(n - 1) * c),
                                    );
                                    lo[j] = _mm256_fmadd_ps(v, a, lo[j]);
                                    hi[j] = _mm256_fmadd_ps(v, b, hi[j]);
                                }
                            }
                        }
                    }
                    for j in 0..n {
                        let start = (x + j) * self.cout + block * 16;
                        if FINAL {
                            let dst = &mut out[start..start + self.cout];
                            // SAFETY: a vector contains eight contiguous f32s.
                            // Only the first 4–6 lanes contribute. Wider inputs
                            // can have multiple strips even at this final layer.
                            let values = unsafe { std::mem::transmute::<__m256, [f32; 8]>(lo[j]) };
                            for (v, add) in dst.iter_mut().zip(values) {
                                *v = if start_k == 0 { add } else { *v + add };
                            }
                        } else {
                            let dst = &mut out[start..start + 16];
                            // SAFETY: each pair of unaligned vectors covers exactly
                            // this slice. Later strips accumulate the prior partial.
                            unsafe {
                                if start_k != 0 {
                                    lo[j] = _mm256_add_ps(lo[j], _mm256_loadu_ps(dst.as_ptr()));
                                    hi[j] =
                                        _mm256_add_ps(hi[j], _mm256_loadu_ps(dst.as_ptr().add(8)));
                                }
                                _mm256_storeu_ps(dst.as_mut_ptr(), lo[j]);
                                _mm256_storeu_ps(dst.as_mut_ptr().add(8), hi[j]);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Flex's gemm-common 0.19 uses fixed 512-element reductions when both
/// output dimensions are <= 64. Preserve that order for the final short
/// strip (e.g. Base 64L2, batch four: 256 rows in groups of 17, one left).
/// Only compute the boundary here; the direct path never builds im2col.
fn small_gemm_start(x: &CpuNhwc, cout: usize) -> usize {
    let rows = x.b * x.h;
    if cout > 64 || x.w > 64 || 9 * x.c <= 512 {
        return rows;
    }
    let strip = im2col_strip_rows(x);
    if strip * x.w <= 64 {
        return 0;
    }
    let tail = rows % strip;
    if tail * x.w <= 64 { rows - tail } else { rows }
}

#[cfg(test)]
include!("direct_test.rs");
