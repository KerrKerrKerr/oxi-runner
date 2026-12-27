//! Direct stride-one, pad-one convolutions for the decoder's 3×3 layers.
//! Each weight panel is [ky, kx, input channel, 16 output channels]. Only
//! the final layer has four outputs; pad this one tiny panel at load time.
use crate::edm::CpuNhwc;
use rayon::prelude::*;
use std::arch::x86_64::*;

pub(super) struct Conv {
    cin: usize,
    cout: usize,
    weights: Vec<f32>,
}

impl Conv {
    pub(super) fn new(w: &[f32], cin: usize, cout: usize) -> Self {
        assert!(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"));
        assert!(matches!(cin, 32 | 64 | 68 | 128));
        assert!(cout.is_multiple_of(16) || (cin, cout) == (32, 4));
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
                        32 if self.cout == 4 => self.row::<32, true>(rows, w, out),
                        32 => self.row::<32, false>(rows, w, out),
                        64 => self.row::<64, false>(rows, w, out),
                        68 => self.row::<68, false>(rows, w, out),
                        128 => self.row::<128, false>(rows, w, out),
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
    fn row<const C: usize, const FINAL: bool>(&self, rows: &[f32], w: usize, out: &mut [f32]) {
        assert_eq!(rows.len(), 3 * (w + 2) * C);
        // Balance the dot product into strips of at most 512 weights per
        // output channel, like Flex's GEMM on AVX2. For these channel counts
        // this keeps each 16-output strip within 24 KiB of L1.
        let depth = 9 * C;
        let strip = depth.div_ceil(depth.div_ceil(512));
        for (block, panel) in self.weights.chunks_exact(depth * 16).enumerate() {
            for start_k in (0..depth).step_by(strip) {
                let end_k = (start_k + strip).min(depth);
                for x in (0..w).step_by(6) {
                    // Six pixels × two vectors = twelve independent accumulators.
                    // Reuse each weight load across all pixels before advancing.
                    let n = (w - x).min(6);
                    let mut lo = [_mm256_setzero_ps(); 6];
                    let mut hi = lo;
                    for ky in start_k / (3 * C)..end_k.div_ceil(3 * C) {
                        let base = (ky * (w + 2) + x) * C;
                        let row_start = ky * 3 * C;
                        for k in start_k.saturating_sub(row_start)..(end_k - row_start).min(3 * C) {
                            // SAFETY: one complete panel contains 9*C pairs of
                            // vectors. At the right edge, clamp inactive lanes to
                            // the last output position; its third tap is in the halo.
                            unsafe {
                                let p = panel.as_ptr().add((row_start + k) * 16);
                                let a = _mm256_loadu_ps(p);
                                let b = _mm256_loadu_ps(p.add(8));
                                for j in 0..6 {
                                    let v = _mm256_set1_ps(
                                        *rows.get_unchecked(base + k + j.min(n - 1) * C),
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
                            let dst = &mut out[start..start + 4];
                            // SAFETY: store only the four live channels. The high
                            // accumulators compile away for this specialization.
                            unsafe {
                                _mm_storeu_ps(dst.as_mut_ptr(), _mm256_castps256_ps128(lo[j]))
                            };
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
