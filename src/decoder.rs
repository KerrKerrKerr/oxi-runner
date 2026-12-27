//! LowResDecoder("proposed"). Public tensors are NCHW; Flex FP32 runs
//! channels-last internally and the device tensor path stays on the GPU.
mod cpu;

use crate::{Stage, file};
use anyhow::{Context, Result, ensure};
use burn::tensor::{
    Device, FloatDType, Tensor, TensorData, activation::silu, module::conv2d, ops::ConvOptions,
};
use safetensors::SafeTensors;
use std::path::Path;

pub const Z_LEN: usize = 4 * 64 * 64;
pub const PIXELS: usize = 512 * 512;

#[derive(Clone)]
pub struct Inputs {
    z: Tensor<4>,
    noise: Tensor<4>,
}

impl Inputs {
    /// Accept already resident latent features and deterministic noise.
    pub fn new(z: Tensor<4>, noise: Tensor<4>) -> Result<Self> {
        let b = z.dims()[0];
        ensure!(
            b > 0 && z.dims() == [b, 4, 64, 64] && noise.dims() == [b, 1, 512, 512],
            "expected z [B,4,64,64] and noise [B,1,512,512]"
        );
        ensure!(
            z.device() == noise.device() && z.dtype() == noise.dtype(),
            "decoder inputs require the same device and precision"
        );
        Ok(Self { z, noise })
    }
}

struct Conv {
    weight: Tensor<4>,
    bias: Tensor<1>,
}

impl Conv {
    fn apply(&self, x: Tensor<4>) -> Tensor<4> {
        conv2d(
            x,
            self.weight.clone(),
            Some(self.bias.clone()),
            ConvOptions::new([1; 2], [1; 2], [1; 2], 1),
        )
    }
}

struct Level<C> {
    blocks: Vec<(C, C)>,
    expand: C,
}

struct Network<C> {
    stem: C,
    levels: Vec<Level<C>>,
}

enum Model {
    Cpu(Network<cpu::Conv>),
    Tensor(Network<Conv>),
}

/// Only `bench` overrides the production choice, so all three measurements
/// can use the same executable, weights and input tensors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum CpuKernel {
    Generic,
    Matmul,
    Direct,
}

impl CpuKernel {
    pub fn preferred() -> Self {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return Self::Direct;
        }
        Self::Matmul
    }
}

pub struct Decoder {
    device: Device,
    dtype: FloatDType,
    model: Model,
}

fn pack(x: Tensor<4>) -> Tensor<4> {
    let [b, _, h, w] = x.dims();
    x.reshape([b, h / 8, 8, w / 8, 8])
        .permute([0, 2, 4, 1, 3])
        .reshape([b, 64, h / 8, w / 8])
}

fn expand(x: Tensor<4>) -> Tensor<4> {
    let [b, c, h, w] = x.dims();
    x.reshape([b, c / 4, 2, 2, h, w])
        .permute([0, 1, 4, 2, 5, 3])
        .reshape([b, c / 4, h * 2, w * 2])
}

impl<C> Network<C> {
    fn load(
        file: &SafeTensors<'_>,
        make: impl Fn(Vec<f32>, Vec<f32>, usize, usize) -> C,
    ) -> Result<Self> {
        let conv = |prefix: &str, cin, cout| -> Result<C> {
            let w = file::floats(file, &format!("{prefix}.weight"), &[cout, cin, 3, 3])?;
            let b = file::floats(file, &format!("{prefix}.bias"), &[cout])?;
            Ok(make(w, b, cin, cout))
        };
        let stem = conv("net.0", 68, 128)?;
        let mut levels = Vec::new();
        for (i, width, depth, out) in [(1, 128, 8, 64), (3, 64, 3, 32), (5, 32, 2, 1)] {
            let mut blocks = Vec::new();
            for block in 0..depth {
                let key = format!("net.{i}.{block}.branch");
                blocks.push((
                    conv(&format!("{key}.0"), width, width)?,
                    conv(&format!("{key}.2"), width, width)?,
                ));
            }
            levels.push(Level {
                blocks,
                expand: conv(&format!("net.{}.0", i + 1), width, out * 4)?,
            });
        }
        Ok(Self { stem, levels })
    }
}

impl Decoder {
    pub fn load(path: &Path, device: Device, dtype: FloatDType) -> Result<Self> {
        let kernel =
            (device == Device::flex() && dtype == FloatDType::F32).then(CpuKernel::preferred);
        Self::load_model(path, device, dtype, kernel)
    }

    pub fn load_cpu(path: &Path, kernel: CpuKernel) -> Result<Self> {
        ensure!(
            kernel != CpuKernel::Direct || CpuKernel::preferred() == kernel,
            "direct convolution requires x86-64 AVX2 and FMA"
        );
        Self::load_model(path, Device::flex(), FloatDType::F32, Some(kernel))
    }

    fn load_model(
        path: &Path,
        device: Device,
        dtype: FloatDType,
        kernel: Option<CpuKernel>,
    ) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| path.display().to_string())?;
        let file = SafeTensors::deserialize(&bytes)?;
        ensure!(
            file.len() == 60,
            "expected exactly 60 Proposed weights and biases"
        );
        let model = match kernel {
            Some(kernel @ (CpuKernel::Matmul | CpuKernel::Direct)) => {
                Model::Cpu(Network::load(&file, |w, b, cin, cout| {
                    cpu::Conv::new(w, b, cin, cout, kernel)
                })?)
            }
            Some(CpuKernel::Generic) | None => {
                Model::Tensor(Network::load(&file, |w, b, cin, cout| Conv {
                    weight: Tensor::<4>::from_data(TensorData::new(w, [cout, cin, 3, 3]), &device)
                        .cast(dtype),
                    bias: Tensor::<1>::from_data(TensorData::new(b, [cout]), &device).cast(dtype),
                })?)
            }
        };
        Ok(Self {
            device,
            dtype,
            model,
        })
    }

    pub fn upload(&self, z: Vec<f32>, noise: Vec<f32>) -> Result<Inputs> {
        let b = z.len() / Z_LEN;
        ensure!(
            b > 0 && z.len() == b * Z_LEN && noise.len() == b * PIXELS,
            "expected z [B,4,64,64] and noise [B,1,512,512]"
        );
        Inputs::new(
            Tensor::<4>::from_data(TensorData::new(z, [b, 4, 64, 64]), &self.device)
                .cast(self.dtype),
            Tensor::<4>::from_data(TensorData::new(noise, [b, 1, 512, 512]), &self.device)
                .cast(self.dtype),
        )
    }

    pub fn sync(&self) -> Result<()> {
        self.device.sync().context("Burn synchronization failed")
    }

    pub fn read(output: Tensor<4>) -> Result<Vec<f32>> {
        let data = output.try_into_vec_as::<f32>()?;
        ensure!(
            data.iter().all(|v| v.is_finite()),
            "decoder produced NaN or infinity"
        );
        Ok(data)
    }
}

impl Stage for Decoder {
    type Input = Inputs;
    type Output = Tensor<4>;

    fn forward(&self, input: Inputs) -> Result<Tensor<4>> {
        let batch = input.z.dims()[0];
        ensure!(
            input.z.device() == self.device && input.z.dtype() == self.dtype.into(),
            "decoder input device or precision mismatch"
        );
        let x = match &self.model {
            Model::Cpu(net) => net.forward_cpu(input)?,
            Model::Tensor(net) => {
                let mut x = net
                    .stem
                    .apply(Tensor::cat(vec![input.z, pack(input.noise)], 1));
                for level in &net.levels {
                    for (a, b) in &level.blocks {
                        let residual = b.apply(silu(a.apply(x.clone())));
                        x = x + residual * 0.2;
                    }
                    x = expand(level.expand.apply(x));
                }
                x
            }
        };
        ensure!(
            x.dims() == [batch, 1, 512, 512],
            "incorrect decoder output shape"
        );
        Ok(x)
    }
}

#[cfg(test)]
include!("decoder_test.rs");
