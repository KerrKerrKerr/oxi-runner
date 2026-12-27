//! FP32 decoder. Keep channels adjacent from the input shuffle through all
//! three upsampling levels. Only the single-channel result goes back to Burn.
use super::{CpuKernel, Inputs, Network, PIXELS, Z_LEN};
use crate::edm::{self, CpuNhwc};
use anyhow::Result;
use burn::tensor::{Device, FloatDType, Tensor, TensorData};
use rayon::prelude::*;

#[cfg(target_arch = "x86_64")]
mod direct;

pub(super) struct Conv {
    kernel: Kernel,
    bias: Vec<f32>,
}

enum Kernel {
    Matmul(edm::Conv),
    #[cfg(target_arch = "x86_64")]
    Direct(direct::Conv),
}

impl Conv {
    pub(super) fn new(
        w: Vec<f32>,
        bias: Vec<f32>,
        cin: usize,
        cout: usize,
        kernel: CpuKernel,
    ) -> Self {
        #[cfg(target_arch = "x86_64")]
        if kernel == CpuKernel::Direct {
            let conv = direct::Conv::new(&w, cin, cout);
            return Self {
                kernel: Kernel::Direct(conv),
                bias,
            };
        }
        debug_assert_eq!(kernel, CpuKernel::Matmul);
        Self {
            kernel: Kernel::Matmul(edm::Conv::from_oihw(
                w,
                cout,
                cin,
                3,
                &Device::flex(),
                FloatDType::F32,
            )),
            bias,
        }
    }

    fn apply(&self, x: &CpuNhwc, padding: &mut Vec<f32>) -> Result<CpuNhwc> {
        match &self.kernel {
            Kernel::Matmul(conv) => {
                debug_assert!(padding.is_empty());
                conv.apply_cpu(x)
            }
            #[cfg(target_arch = "x86_64")]
            Kernel::Direct(conv) => Ok(conv.apply(x, padding)),
        }
    }
}

/// Combine the four planar latent channels and each 8×8 noise block directly
/// in the order expected by the first convolution.
fn pack(z: &[f32], noise: &[f32]) -> CpuNhwc {
    let b = z.len() / Z_LEN;
    let mut data = vec![0.0; b * 64 * 64 * 68];
    data.par_chunks_exact_mut(64 * 68)
        .enumerate()
        .for_each(|(row, dst)| {
            let base = row / 64 * Z_LEN + row % 64 * 64;
            for (x, pixel) in dst.chunks_exact_mut(68).enumerate() {
                for c in 0..4 {
                    pixel[c] = z[base + c * 4096 + x];
                }
                for dy in 0..8 {
                    let start = (8 * row + dy) * 512 + 8 * x;
                    pixel[4 + dy * 8..12 + dy * 8].copy_from_slice(&noise[start..start + 8]);
                }
            }
        });
    CpuNhwc {
        b,
        h: 64,
        w: 64,
        c: 68,
        data,
    }
}

/// PyTorch pixel shuffle maps channel `4*c + 2*dy + dx` to the corresponding
/// output subpixel. Add bias during the move to avoid a separate full pass.
fn expand(src: CpuNhwc, bias: &[f32]) -> CpuNhwc {
    let c = src.c / 4;
    let w = src.w * 2;
    let mut data = vec![0.0; src.data.len()];
    data.par_chunks_exact_mut(w * c * 2)
        .zip(src.data.par_chunks_exact(src.w * src.c))
        .for_each(|(dst, row)| {
            for (x, px) in row.chunks_exact(src.c).enumerate() {
                for k in 0..c {
                    let p = 2 * x * c + k;
                    dst[p] = px[4 * k] + bias[4 * k];
                    dst[p + c] = px[4 * k + 1] + bias[4 * k + 1];
                    dst[p + w * c] = px[4 * k + 2] + bias[4 * k + 2];
                    dst[p + w * c + c] = px[4 * k + 3] + bias[4 * k + 3];
                }
            }
        });
    CpuNhwc {
        b: src.b,
        h: src.h * 2,
        w,
        c,
        data,
    }
}

fn activate(x: &mut CpuNhwc, bias: &[f32]) {
    x.data.par_chunks_mut(x.w * x.c).for_each(|row| {
        for px in row.chunks_exact_mut(bias.len()) {
            for (v, &b) in px.iter_mut().zip(bias) {
                let a = *v + b;
                // Same stable sigmoid as Flex, including the negative tail.
                let e = (-a.abs()).exp();
                let numerator = if a >= 0.0 { 1.0 } else { e };
                *v = a * (numerator / (1.0 + e));
            }
        }
    });
}

fn add_residual(x: &mut CpuNhwc, residual: CpuNhwc, bias: &[f32]) {
    let row_len = x.w * x.c;
    x.data
        .par_chunks_exact_mut(row_len)
        .zip(residual.data.par_chunks_exact(row_len))
        .for_each(|(dst, src)| {
            for (d, s) in dst
                .chunks_exact_mut(bias.len())
                .zip(src.chunks_exact(bias.len()))
            {
                for ((v, &a), &b) in d.iter_mut().zip(s).zip(bias) {
                    *v += (a + b) * 0.2;
                }
            }
        });
}

impl Network<Conv> {
    pub(super) fn forward_cpu(&self, input: Inputs) -> Result<Tensor<4>> {
        let z = input.z.try_into_vec_as::<f32>()?;
        let noise = input.noise.try_into_vec_as::<f32>()?;
        // One invocation-local workspace shared by all direct convolutions.
        let mut padding = Vec::new();
        let mut x = self.stem.apply(&pack(&z, &noise), &mut padding)?;
        for px in x.data.chunks_exact_mut(x.c) {
            for (v, &b) in px.iter_mut().zip(&self.stem.bias) {
                *v += b;
            }
        }
        for level in &self.levels {
            for (a, b) in &level.blocks {
                let mut hidden = a.apply(&x, &mut padding)?;
                activate(&mut hidden, &a.bias);
                let residual = b.apply(&hidden, &mut padding)?;
                add_residual(&mut x, residual, &b.bias);
            }
            x = expand(level.expand.apply(&x, &mut padding)?, &level.expand.bias);
        }
        debug_assert_eq!((x.h, x.w, x.c), (512, 512, 1));
        debug_assert_eq!(x.data.len(), x.b * PIXELS);
        Ok(Tensor::from_data(
            TensorData::new(x.data, [x.b, 1, 512, 512]),
            &Device::flex(),
        ))
    }
}

#[cfg(test)]
include!("cpu_test.rs");
