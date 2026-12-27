//! Shared EDM2 (`EDMUnet2D`) primitives for `Base` and `Coarse`.
//!
//! - On CUDA/CubeCL: keeps activations in NHWC physical layout (via zero-copy
//!   permutes around `conv2d` / `cat` / channel RMS norm), pre-packs conv
//!   weights to OHWI once at load time, and splits decoder skip convolutions
//!   along input channels so `Tensor::cat` never runs in the decoder.
//! - On Flex CPU: contiguous NHWC (`[B, H, W, C]`), Rayon elementwise passes
//!   and either 3×3 `im2col` + Flex matmul or the shared direct CPU kernel.
//!   1×1 projections always use matrix multiplication.
use crate::file;
use anyhow::{Context, Result};
use burn::tensor::{
    DType, Device, FloatDType, Tensor, TensorData,
    activation::silu,
    module::conv2d,
    ops::ConvOptions,
};
use safetensors::SafeTensors;

pub const RES_A: f32 = 0.7 / 0.761_577_3; // 0.7 / sqrt(0.58)
pub const RES_B: f32 = 0.3 / 0.761_577_3; // 0.3 / sqrt(0.58)

pub fn mp_silu<const D: usize>(x: Tensor<D>) -> Tensor<D> {
    silu(x) / 0.596
}

pub fn normalize_dim<const D: usize>(x: Tensor<D>, dim: usize) -> Tensor<D> {
    let dtype = x.dtype();
    let rms = x.clone().cast(FloatDType::F32).square().mean_dim(dim).sqrt();
    x / (rms + 1e-4).cast(dtype)
}

pub fn normalize_channels(x: Tensor<4>, nhwc: bool) -> Tensor<4> {
    if nhwc {
        normalize_dim(x.permute([0, 2, 3, 1]), 3).permute([0, 3, 1, 2])
    } else {
        normalize_dim(x, 1)
    }
}

pub fn cat_channels(a: Tensor<4>, b: Tensor<4>, nhwc: bool) -> Tensor<4> {
    if nhwc {
        Tensor::cat(vec![a.permute([0, 2, 3, 1]), b.permute([0, 2, 3, 1])], 3)
            .permute([0, 3, 1, 2])
    } else {
        Tensor::cat(vec![a, b], 1)
    }
}

pub fn mp_sum_03(a: Tensor<4>, b: Tensor<4>) -> Tensor<4> {
    a * RES_A + b * RES_B
}

pub fn mp_concat_scales(x_ch: usize, skip_ch: usize) -> (f32, f32) {
    if x_ch == skip_ch {
        (1., 1.)
    } else {
        let sum = (x_ch + skip_ch) as f32;
        (
            (sum / (2. * x_ch as f32)).sqrt(),
            (sum / (2. * skip_ch as f32)).sqrt(),
        )
    }
}

/// MPConv global RMS normalization + per-filter fan-in scaling, baked at load time.
pub fn normalize_mp_weight(
    file: &SafeTensors<'_>,
    key: &str,
    shape: &[usize],
    gain: f32,
) -> Result<Vec<f32>> {
    let mut values = file::floats(file, key, shape)?;
    let rms = (values.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / values.len() as f64)
        .sqrt() as f32;
    let scale = gain / ((values.len() / shape[0]) as f32).sqrt();
    for x in &mut values {
        *x = *x / (rms + 1e-4) * scale;
    }
    Ok(values)
}

/// Contiguous FP32 NHWC buffer `[B, H, W, C]` used for the Burn Flex CPU path.
#[derive(Clone)]
pub struct CpuNhwc {
    pub data: Vec<f32>,
    pub b: usize,
    pub h: usize,
    pub w: usize,
    pub c: usize,
}

#[inline(always)]
fn mp_silu_scalar(x: f32) -> f32 {
    x / ((1.0 + (-x).exp()) * 0.596)
}

impl CpuNhwc {
    /// Convert NCHW `[B, C, H, W]` into NHWC `[B, H, W, C + 1]` with a trailing `1.0` bias channel.
    pub fn from_nchw_with_ones(src: &[f32], b: usize, c: usize, h: usize, w: usize) -> Self {
        let hw = h * w;
        let out_c = c + 1;
        let mut data = vec![1.0_f32; b * hw * out_c];
        for bi in 0..b {
            let s_b = bi * c * hw;
            let d_b = bi * hw * out_c;
            for ci in 0..c {
                let s_c = s_b + ci * hw;
                for p in 0..hw {
                    data[d_b + p * out_c + ci] = src[s_c + p];
                }
            }
        }
        Self {
            data,
            b,
            h,
            w,
            c: out_c,
        }
    }

    pub fn to_nchw(&self) -> Vec<f32> {
        let hw = self.h * self.w;
        let mut out = vec![0.0_f32; self.b * self.c * hw];
        for bi in 0..self.b {
            let s_b = bi * hw * self.c;
            let d_b = bi * self.c * hw;
            for p in 0..hw {
                let sp = s_b + p * self.c;
                for ci in 0..self.c {
                    out[d_b + ci * hw + p] = self.data[sp + ci];
                }
            }
        }
        out
    }

    pub fn add_inplace(&mut self, other: &CpuNhwc) {
        debug_assert_eq!(self.data.len(), other.data.len());
        let run = |(dst, src): (&mut [f32], &[f32])| {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d += s;
            }
        };
        #[cfg(feature = "http")]
        {
            use rayon::prelude::*;
            self.data
                .par_chunks_mut(4096)
                .zip(other.data.par_chunks(4096))
                .for_each(run);
        }
        #[cfg(not(feature = "http"))]
        run((&mut self.data, &other.data));
    }

    pub fn normalize_inplace(&mut self) {
        let c = self.c;
        let inv_c = 1.0 / c as f32;
        let norm_chunk = |chunk: &mut [f32]| {
            for px in chunk.chunks_exact_mut(c) {
                let mut sum = 0.0_f32;
                for &v in px.iter() {
                    sum += v * v;
                }
                let inv = ((sum * inv_c).sqrt() + 1e-4).recip();
                for v in px.iter_mut() {
                    *v *= inv;
                }
            }
        };
        #[cfg(feature = "http")]
        {
            use rayon::prelude::*;
            let strip = (c * 64).max(c);
            self.data.par_chunks_mut(strip).for_each(norm_chunk);
        }
        #[cfg(not(feature = "http"))]
        norm_chunk(&mut self.data);
    }

    pub fn mp_silu_scaled(&self, scale: f32) -> Self {
        let mut out = vec![0.0_f32; self.data.len()];
        let work = |(dst, src): (&mut [f32], &[f32])| {
            if scale == 1.0 {
                for (d, &s) in dst.iter_mut().zip(src) {
                    *d = mp_silu_scalar(s);
                }
            } else {
                for (d, &s) in dst.iter_mut().zip(src) {
                    *d = mp_silu_scalar(s * scale);
                }
            }
        };
        #[cfg(feature = "http")]
        {
            use rayon::prelude::*;
            out.par_chunks_mut(4096)
                .zip(self.data.par_chunks(4096))
                .for_each(work);
        }
        #[cfg(not(feature = "http"))]
        work((&mut out, &self.data));
        Self {
            data: out,
            b: self.b,
            h: self.h,
            w: self.w,
            c: self.c,
        }
    }

    /// Fuses optional skip conv sum, per-(batch, channel) FiLM scale, and `mp_silu`.
    pub fn add_film_silu(&self, extra: Option<&CpuNhwc>, scale_bc: &[f32]) -> Self {
        let c = self.c;
        let hw = self.h * self.w;
        debug_assert_eq!(scale_bc.len(), self.b * c);
        let mut out = vec![0.0_f32; self.data.len()];
        let row_elems = self.w * c;
        let process_row = |(row_idx, dst_row): (usize, &mut [f32])| {
            let bi = row_idx / self.h;
            let sc = &scale_bc[bi * c..(bi + 1) * c];
            let s0 = &self.data[row_idx * row_elems..(row_idx + 1) * row_elems];
            if let Some(ex) = extra {
                let s1 = &ex.data[row_idx * row_elems..(row_idx + 1) * row_elems];
                for ((dpx, a), b) in dst_row
                    .chunks_exact_mut(c)
                    .zip(s0.chunks_exact(c))
                    .zip(s1.chunks_exact(c))
                {
                    for ci in 0..c {
                        dpx[ci] = mp_silu_scalar((a[ci] + b[ci]) * sc[ci]);
                    }
                }
            } else {
                for (dpx, a) in dst_row.chunks_exact_mut(c).zip(s0.chunks_exact(c)) {
                    for ci in 0..c {
                        dpx[ci] = mp_silu_scalar(a[ci] * sc[ci]);
                    }
                }
            }
        };
        let _ = hw;
        #[cfg(feature = "http")]
        {
            use rayon::prelude::*;
            out.par_chunks_exact_mut(row_elems)
                .enumerate()
                .for_each(process_row);
        }
        #[cfg(not(feature = "http"))]
        out.chunks_exact_mut(row_elems)
            .enumerate()
            .for_each(process_row);
        Self {
            data: out,
            b: self.b,
            h: self.h,
            w: self.w,
            c: self.c,
        }
    }

    /// Fuses `(a + a_extra_opt) * RES_A + b * RES_B` with optional `clamp(-256, 256)`.
    pub fn mp_sum_03_fused(
        a: &CpuNhwc,
        a_extra: Option<&CpuNhwc>,
        b: &CpuNhwc,
        clamp: bool,
    ) -> Self {
        let n = a.data.len();
        let mut out = vec![0.0_f32; n];
        let run = |(idx, dst): (usize, &mut [f32])| {
            let off = idx * 4096;
            let len = dst.len();
            let sa = &a.data[off..off + len];
            let sb = &b.data[off..off + len];
            match (a_extra, clamp) {
                (Some(ex), true) => {
                    let se = &ex.data[off..off + len];
                    for i in 0..len {
                        dst[i] = ((sa[i] + se[i]) * RES_A + sb[i] * RES_B).clamp(-256., 256.);
                    }
                }
                (Some(ex), false) => {
                    let se = &ex.data[off..off + len];
                    for i in 0..len {
                        dst[i] = (sa[i] + se[i]) * RES_A + sb[i] * RES_B;
                    }
                }
                (None, true) => {
                    for i in 0..len {
                        dst[i] = (sa[i] * RES_A + sb[i] * RES_B).clamp(-256., 256.);
                    }
                }
                (None, false) => {
                    for i in 0..len {
                        dst[i] = sa[i] * RES_A + sb[i] * RES_B;
                    }
                }
            }
        };
        #[cfg(feature = "http")]
        {
            use rayon::prelude::*;
            out.par_chunks_mut(4096).enumerate().for_each(run);
        }
        #[cfg(not(feature = "http"))]
        out.chunks_mut(4096).enumerate().for_each(run);
        Self {
            data: out,
            b: a.b,
            h: a.h,
            w: a.w,
            c: a.c,
        }
    }

    pub fn resample_down(&self) -> Self {
        let oh = self.h / 2;
        let ow = self.w / 2;
        let c = self.c;
        let mut out = vec![0.0_f32; self.b * oh * ow * c];
        for bi in 0..self.b {
            for y in 0..oh {
                let s_row = ((bi * self.h + y * 2) * self.w) * c;
                let d_row = ((bi * oh + y) * ow) * c;
                for x in 0..ow {
                    let s0 = s_row + (x * 2) * c;
                    let d0 = d_row + x * c;
                    out[d0..d0 + c].copy_from_slice(&self.data[s0..s0 + c]);
                }
            }
        }
        Self {
            data: out,
            b: self.b,
            h: oh,
            w: ow,
            c,
        }
    }

    pub fn resample_up(&self) -> Self {
        let oh = self.h * 2;
        let ow = self.w * 2;
        let c = self.c;
        let mut out = vec![0.0_f32; self.b * oh * ow * c];
        for bi in 0..self.b {
            for y in 0..self.h {
                let s_row = (bi * self.h + y) * self.w * c;
                let d_row0 = (bi * oh + y * 2) * ow * c;
                let d_row1 = (bi * oh + y * 2 + 1) * ow * c;
                for x in 0..self.w {
                    let px = &self.data[s_row + x * c..s_row + (x + 1) * c];
                    let dx0 = x * 2 * c;
                    out[d_row0 + dx0..d_row0 + dx0 + c].copy_from_slice(px);
                    out[d_row0 + dx0 + c..d_row0 + dx0 + 2 * c].copy_from_slice(px);
                    out[d_row1 + dx0..d_row1 + dx0 + c].copy_from_slice(px);
                    out[d_row1 + dx0 + c..d_row1 + dx0 + 2 * c].copy_from_slice(px);
                }
            }
        }
        Self {
            data: out,
            b: self.b,
            h: oh,
            w: ow,
            c,
        }
    }
}

/// Row count in one 3×3 Flex matrix multiplication. Keep large workspaces
/// inside L3 without fragmenting small Base batch-one layers.
pub(crate) fn im2col_strip_rows(x: &CpuNhwc) -> usize {
    const SPLIT_THRESHOLD_BYTES: usize = 10 << 20;
    const TARGET_STRIP_BYTES: usize = 5 << 20;
    let rows = x.b * x.h;
    let bytes = x.w * x.c * 9 * size_of::<f32>();
    if rows * bytes <= SPLIT_THRESHOLD_BYTES {
        rows
    } else {
        (TARGET_STRIP_BYTES / bytes).max(1)
    }
}

/// NHWC 3×3 pad=1 im2col for a contiguous slice of `(batch, y)` rows `[row_start..row_end)`
/// into `[n_rows * W, 9 * Cin]`, zeroing only border taps so interior pixels are written once
/// via 3 contiguous `copy_from_slice` calls and stay L3-cache resident for `gemm`.
pub fn im2col_nhwc_3x3_rows(x: &CpuNhwc, row_start: usize, row_end: usize) -> Vec<f32> {
    let (h, w, c) = (x.h, x.w, x.c);
    let n_rows = row_end - row_start;
    let col_w = 9 * c;
    let row_elems = w * col_w;
    let src_row_elems = w * c;
    let mut col = vec![0.0_f32; n_rows * row_elems];

    let fill_row = |(local_idx, dst_row): (usize, &mut [f32])| {
        let bh_idx = row_start + local_idx;
        let bi = bh_idx / h;
        let y = bh_idx % h;
        let src_b = bi * h * src_row_elems;
        for ky in 0..3usize {
            let sy = y as isize + ky as isize - 1;
            if sy < 0 || sy >= h as isize {
                continue;
            }
            let src_y = &x.data
                [src_b + sy as usize * src_row_elems..src_b + (sy as usize + 1) * src_row_elems];
            let k_off = ky * 3 * c;
            if w == 1 {
                dst_row[k_off + c..k_off + 2 * c].copy_from_slice(&src_y[..c]);
            } else {
                dst_row[k_off + c..k_off + 3 * c].copy_from_slice(&src_y[..2 * c]);
                for xi in 1..w - 1 {
                    let d = xi * col_w + k_off;
                    dst_row[d..d + 3 * c].copy_from_slice(&src_y[(xi - 1) * c..(xi + 2) * c]);
                }
                let d = (w - 1) * col_w + k_off;
                dst_row[d..d + 2 * c].copy_from_slice(&src_y[(w - 2) * c..w * c]);
            }
        }
    };

    #[cfg(feature = "http")]
    {
        use rayon::prelude::*;
        col.par_chunks_exact_mut(row_elems)
            .enumerate()
            .for_each(fill_row);
    }
    #[cfg(not(feature = "http"))]
    col.chunks_exact_mut(row_elems)
        .enumerate()
        .for_each(fill_row);
    col
}

/// CPU kernel for Coarse and Base. Direct applies to supported 3×3 shapes
/// only; the two paths use the same normalized weights and skip splits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum EdmKernel {
    Matmul,
    Direct,
}

/// Resolve the two CPU choices together so the cache records the paths
/// actually used. CUDA ignores both and keeps its tensor implementation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EdmKernels {
    pub coarse: EdmKernel,
    pub base: EdmKernel,
}

impl EdmKernels {
    pub fn preferred(device: &Device, dtype: FloatDType) -> Self {
        if !EdmKernel::supports_direct(device, dtype) {
            return Self::both(EdmKernel::Matmul);
        }
        // The small Base layers benefit less from direct convolution. Without
        // parallel rows the existing matrix kernel wins on the tested Xeon.
        Self {
            coarse: EdmKernel::Direct,
            base: if rayon::current_num_threads() == 1 {
                EdmKernel::Matmul
            } else {
                EdmKernel::Direct
            },
        }
    }

    pub fn both(kernel: EdmKernel) -> Self {
        Self {
            coarse: kernel,
            base: kernel,
        }
    }
}

impl EdmKernel {
    fn supports_direct(device: &Device, dtype: FloatDType) -> bool {
        *device == Device::flex() && dtype == FloatDType::F32 && Self::direct_available()
    }

    pub(crate) fn validate(self, device: &Device, dtype: FloatDType) -> Result<()> {
        anyhow::ensure!(
            self == Self::Matmul || Self::supports_direct(device, dtype),
            "direct EDM convolution requires FP32 on an x86-64 CPU with AVX2 and FMA"
        );
        Ok(())
    }

    pub(crate) fn direct_available() -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
        }
        #[cfg(not(target_arch = "x86_64"))]
        false
    }
}

enum ConvImpl {
    #[cfg(target_arch = "x86_64")]
    Direct(crate::direct::Conv),
    Gpu {
        weight: Tensor<4>,
        pad: usize,
    },
    /// Pre-transposed `[k*k*Cin, Cout]` weight matrix (HWC-K order) for `[B*H*W, K] @ [K, Cout]`.
    Cpu {
        weight_kn: Tensor<2>,
        cout: usize,
        cin: usize,
        k: usize,
    },
}

pub struct Conv(ConvImpl);

impl Conv {
    pub fn from_oihw(
        data: Vec<f32>,
        cout: usize,
        cin: usize,
        k: usize,
        device: &Device,
        dtype: FloatDType,
        kernel: EdmKernel,
    ) -> Self {
        let kk = k * k;
        if *device != Device::flex() {
            // OHWI contiguous exposed as OIHW view so burn-cubecl's permute_nchw_to_nhwc is a no-op.
            let mut ohwi = vec![0.0_f32; data.len()];
            for o in 0..cout {
                for i in 0..cin {
                    let src = (o * cin + i) * kk;
                    for p in 0..kk {
                        ohwi[(o * kk + p) * cin + i] = data[src + p];
                    }
                }
            }
            let weight = Tensor::<4>::from_data(TensorData::new(ohwi, [cout, k, k, cin]), device)
                .cast(dtype)
                .permute([0, 3, 1, 2]);
            Self(ConvImpl::Gpu { weight, pad: k / 2 })
        } else {
            #[cfg(target_arch = "x86_64")]
            if kernel == EdmKernel::Direct && k == 3 && crate::direct::Conv::supports(cin, cout) {
                return Self(ConvImpl::Direct(crate::direct::Conv::new(&data, cin, cout)));
            }
            #[cfg(not(target_arch = "x86_64"))]
            debug_assert_eq!(kernel, EdmKernel::Matmul);
            // Pack [K, Cout] with K = (ky*k + kx)*cin + ci so im2col_nhwc_3x3 matches directly.
            let k_total = kk * cin;
            let mut kn = vec![0.0_f32; k_total * cout];
            for o in 0..cout {
                for i in 0..cin {
                    let src = (o * cin + i) * kk;
                    for p in 0..kk {
                        kn[(p * cin + i) * cout + o] = data[src + p];
                    }
                }
            }
            let weight_kn = Tensor::<2>::from_data(TensorData::new(kn, [k_total, cout]), device);
            Self(ConvImpl::Cpu {
                weight_kn,
                cout,
                cin,
                k,
            })
        }
    }

    pub fn dtype(&self) -> DType {
        match &self.0 {
            #[cfg(target_arch = "x86_64")]
            ConvImpl::Direct(_) => DType::F32,
            ConvImpl::Gpu { weight, .. } => weight.dtype(),
            ConvImpl::Cpu { weight_kn, .. } => weight_kn.dtype(),
        }
    }

    pub fn apply_gpu(&self, x: Tensor<4>) -> Tensor<4> {
        match &self.0 {
            ConvImpl::Gpu { weight, pad } => conv2d(
                x,
                weight.clone(),
                None,
                ConvOptions::new([1; 2], [*pad; 2], [1; 2], 1),
            ),
            _ => unreachable!("GPU conv called on CPU weights"),
        }
    }

    pub fn apply_cpu(&self, x: &CpuNhwc, padding: &mut Vec<f32>) -> Result<CpuNhwc> {
        #[cfg(not(target_arch = "x86_64"))]
        let _ = padding;
        match &self.0 {
            #[cfg(target_arch = "x86_64")]
            ConvImpl::Direct(conv) => Ok(conv.apply(x, padding)),
            ConvImpl::Cpu {
                weight_kn,
                cout,
                cin,
                k,
            } => {
                debug_assert_eq!(x.c, *cin);
                let total_rows = x.b * x.h;
                if *k == 1 {
                    let m = total_rows * x.w;
                    let lhs = Tensor::<2>::from_data(
                        TensorData::new(x.data.clone(), [m, *cin]),
                        &Device::flex(),
                    );
                    let data = lhs
                        .matmul(weight_kn.clone())
                        .try_into_vec_as::<f32>()
                        .context("CPU matmul output read")?;
                    return Ok(CpuNhwc {
                        data,
                        b: x.b,
                        h: x.h,
                        w: x.w,
                        c: *cout,
                    });
                }
                debug_assert_eq!(*k, 3);
                let strip_rows = im2col_strip_rows(x);
                if strip_rows == total_rows {
                    let col = im2col_nhwc_3x3_rows(x, 0, total_rows);
                    let lhs = Tensor::<2>::from_data(
                        TensorData::new(col, [total_rows * x.w, *cin * 9]),
                        &Device::flex(),
                    );
                    let data = lhs
                        .matmul(weight_kn.clone())
                        .try_into_vec_as::<f32>()
                        .context("CPU matmul output read")?;
                    return Ok(CpuNhwc {
                        data,
                        b: x.b,
                        h: x.h,
                        w: x.w,
                        c: *cout,
                    });
                }
                let mut data = Vec::with_capacity(total_rows * x.w * *cout);
                let mut row = 0;
                while row < total_rows {
                    let end = (row + strip_rows).min(total_rows);
                    let col = im2col_nhwc_3x3_rows(x, row, end);
                    let lhs = Tensor::<2>::from_data(
                        TensorData::new(col, [(end - row) * x.w, *cin * 9]),
                        &Device::flex(),
                    );
                    let out = lhs
                        .matmul(weight_kn.clone())
                        .try_into_vec_as::<f32>()
                        .context("CPU matmul output read")?;
                    data.extend_from_slice(&out);
                    row = end;
                }
                Ok(CpuNhwc {
                    data,
                    b: x.b,
                    h: x.h,
                    w: x.w,
                    c: *cout,
                })
            }
            ConvImpl::Gpu { .. } => unreachable!("CPU conv called on GPU weights"),
        }
    }
}

/// Split an MPConv weight `[Cout, Cin_a + Cin_b, k, k]` AFTER full-tensor RMS normalization.
#[allow(clippy::too_many_arguments)]
pub fn load_conv_split_in(
    file: &SafeTensors<'_>,
    key: &str,
    cout: usize,
    cin_a: usize,
    cin_b: usize,
    k: usize,
    scale_a: f32,
    scale_b: f32,
    device: &Device,
    dtype: FloatDType,
    kernel: EdmKernel,
) -> Result<(Conv, Conv)> {
    let cin = cin_a + cin_b;
    let data = normalize_mp_weight(file, &format!("{key}.weight"), &[cout, cin, k, k], 1.)?;
    let kk = k * k;
    let mut da = Vec::with_capacity(cout * cin_a * kk);
    let mut db = Vec::with_capacity(cout * cin_b * kk);
    for o in 0..cout {
        let base = o * cin * kk;
        let mid = base + cin_a * kk;
        let end = base + cin * kk;
        if scale_a == 1. {
            da.extend_from_slice(&data[base..mid]);
        } else {
            da.extend(data[base..mid].iter().map(|&v| v * scale_a));
        }
        if scale_b == 1. {
            db.extend_from_slice(&data[mid..end]);
        } else {
            db.extend(data[mid..end].iter().map(|&v| v * scale_b));
        }
    }
    Ok((
        Conv::from_oihw(da, cout, cin_a, k, device, dtype, kernel),
        Conv::from_oihw(db, cout, cin_b, k, device, dtype, kernel),
    ))
}

#[cfg(test)]
include!("edm_test.rs");
