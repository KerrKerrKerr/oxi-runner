//! Original Terrain Diffusion 30 m Coarse EDM U-Net and its 20-step sampler.
//! The checkpoint's `16x16` keys name the training resolution. WorldPipeline
//! actually runs this fully convolutional network on 64x64 windows.
use crate::{Stage, file};
use anyhow::{Context, Result, ensure};
use burn::tensor::{
    Device, FloatDType, Tensor, TensorData, activation::silu, module::conv2d, ops::ConvOptions,
};
use safetensors::SafeTensors;
use std::path::Path;

pub const SIDE: usize = 64;
pub const NOISE_LEN: usize = 6 * SIDE * SIDE;
pub const CONDITION_LEN: usize = 5 * SIDE * SIDE;
pub const STEPS: usize = 20;
const WIDTH: usize = 128;
const DATA: f32 = 0.5;

/// Karras schedule (rho=7), followed by an exact zero for the final Euler step.
fn sigmas() -> [f32; STEPS + 1] {
    let high = 80_f64.powf(1. / 7.);
    let low = 0.002_f64.powf(1. / 7.);
    std::array::from_fn(|i| {
        if i == STEPS {
            return 0.;
        }
        let step = 1. / (STEPS - 1) as f32;
        let ramp = if i < STEPS / 2 {
            i as f32 * step
        } else {
            (-step).mul_add((STEPS - 1 - i) as f32, 1.)
        };
        (high as f32 + ramp * (low - high) as f32).powf(7.)
    })
}

fn mp_silu<const D: usize>(x: Tensor<D>) -> Tensor<D> {
    silu(x) / 0.596
}

struct Weights<'a> {
    file: SafeTensors<'a>,
    device: Device,
    dtype: FloatDType,
}

impl Weights<'_> {
    fn scalar(&self, key: &str) -> Result<f32> {
        Ok(file::floats(&self.file, key, &[])?[0])
    }

    // MPConv normalizes the entire weight tensor, not individual filters.
    // In eval mode we can fold normalization, fan-in and gains once at load.
    fn normalized(&self, key: &str, shape: &[usize], gain: f32) -> Result<Vec<f32>> {
        let mut values = file::floats(&self.file, key, shape)?;
        let rms = (values.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / values.len() as f64)
            .sqrt() as f32;
        let scale = gain / ((values.len() / shape[0]) as f32).sqrt();
        for x in &mut values {
            *x = *x / (rms + 1e-4) * scale;
        }
        Ok(values)
    }

    fn conv(&self, key: &str, shape: [usize; 4], gain: f32) -> Result<Conv> {
        let data = self.normalized(&format!("{key}.weight"), &shape, gain)?;
        Ok(Conv(
            Tensor::<4>::from_data(TensorData::new(data, shape), &self.device).cast(self.dtype),
        ))
    }

    // Small conditioning matrices run together in FP32 on Flex. This avoids
    // dozens of single-row GPU launches per diffusion step.
    fn linear(&self, key: &str, channels: usize, gain: f32) -> Result<Tensor<2>> {
        let shape = [WIDTH, channels];
        let data = self.normalized(&format!("{key}.weight"), &shape, gain)?;
        Ok(Tensor::<2>::from_data(TensorData::new(data, shape), &Device::flex()).transpose())
    }

    fn frequencies(&self, key: &str) -> Result<Tensor<2>> {
        let values = file::floats(&self.file, key, &[64])?;
        Ok(Tensor::from_data(
            TensorData::new(values, [1, 64]),
            &Device::flex(),
        ))
    }

    fn block(&self, key: &str, skip: bool) -> Result<Block> {
        let cin = if skip { 256 } else { WIDTH };
        let gain = self.scalar(&format!("{key}.emb_gain"))?;
        Ok(Block {
            a: self.conv(&format!("{key}.conv_res0"), [WIDTH, cin, 3, 3], 1.)?,
            b: self.conv(&format!("{key}.conv_res1"), [WIDTH, WIDTH, 3, 3], 1.)?,
            embedding: self.linear(&format!("{key}.emb_linear"), WIDTH, gain)?,
            skip: skip
                .then(|| self.conv(&format!("{key}.conv_skip"), [WIDTH, cin, 1, 1], 1.))
                .transpose()?,
        })
    }
}

struct Conv(Tensor<4>);

impl Conv {
    fn apply(&self, x: Tensor<4>) -> Tensor<4> {
        let pad = self.0.dims()[2] / 2;
        conv2d(
            x,
            self.0.clone(),
            None,
            ConvOptions::new([1; 2], [pad; 2], [1; 2], 1),
        )
    }
}

struct Block {
    a: Conv,
    b: Conv,
    embedding: Tensor<2>,
    skip: Option<Conv>,
}

impl Block {
    fn apply(&self, mut x: Tensor<4>, scale: Tensor<4>, encoder: bool) -> Tensor<4> {
        if encoder {
            let rms = x.clone().cast(FloatDType::F32).square().mean_dim(1).sqrt();
            let dtype = x.dtype();
            x = x / (rms + 1e-4).cast(dtype);
        }
        let y = self.a.apply(mp_silu(x.clone()));
        let y = self.b.apply(mp_silu(y * scale));
        if let Some(projection) = &self.skip {
            x = projection.apply(x);
        }
        ((x * 0.7 + y * 0.3) / 0.58_f32.sqrt()).clamp(-256., 256.)
    }
}

struct Fourier {
    frequencies: Tensor<2>,
    phases: Tensor<2>,
    linear: Tensor<2>,
}

pub struct Coarse {
    device: Device,
    dtype: FloatDType,
    noise_embedding: Tensor<2>,
    conditions: Vec<Fourier>,
    stem: Conv,
    blocks: Vec<Block>,
    out: Conv,
}

#[derive(Clone)]
pub struct Inputs {
    noise: Tensor<4>,
    condition: Tensor<4>,
    scales: Vec<Vec<Tensor<4>>>,
}

impl Coarse {
    pub fn load(path: &Path, device: Device, dtype: FloatDType) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| path.display().to_string())?;
        let w = Weights {
            file: SafeTensors::deserialize(&bytes)?,
            device: device.clone(),
            dtype,
        };
        ensure!(
            w.file.len() == 54,
            "expected the 30 m Coarse checkpoint (54 tensors)"
        );
        // The three logvar tensors are only used by return_logvar=True.
        let t: Vec<_> = sigmas()[..STEPS]
            .iter()
            .map(|s| (s / DATA).atan())
            .collect();
        let angles = Tensor::<2>::from_data(TensorData::new(t, [STEPS, 1]), &Device::flex())
            * w.frequencies("noise_fourier.freqs")?;
        let pos =
            Tensor::cat(vec![angles.clone().sin(), angles.cos()], 1) * std::f32::consts::SQRT_2;
        let noise_embedding = pos.matmul(w.linear("noise_linear", WIDTH, 1.)?);
        let mut conditions = Vec::new();
        for i in 0..5 {
            let key = format!("conditional_layers.{i}");
            conditions.push(Fourier {
                frequencies: w.frequencies(&format!("{key}.0.freqs"))?,
                phases: w.frequencies(&format!("{key}.0.phases"))?,
                linear: w.linear(&format!("{key}.1"), 64, 1.)?,
            });
        }
        let blocks = [
            "enc.16x16_block0",
            "enc.16x16_block1",
            "dec.16x16_in0",
            "dec.16x16_in1",
            "dec.16x16_block0",
            "dec.16x16_block1",
            "dec.16x16_block2",
        ]
        .iter()
        .enumerate()
        .map(|(i, name)| w.block(name, i >= 4))
        .collect::<Result<_>>()?;
        Ok(Self {
            device,
            dtype,
            noise_embedding,
            conditions,
            stem: w.conv("enc.16x16_conv", [WIDTH, 12, 3, 3], 1.)?,
            blocks,
            out: w.conv("out_conv", [6, WIDTH, 3, 3], w.scalar("out_gain")?)?,
        })
    }

    fn scales(&self, labels: [f32; 5]) -> Result<Vec<Vec<Tensor<4>>>> {
        let mut emb = self.noise_embedding.clone();
        for (f, label) in self.conditions.iter().zip(labels) {
            let features =
                (f.frequencies.clone() * label + f.phases.clone()).cos() * std::f32::consts::SQRT_2;
            emb = emb + features.matmul(f.linear.clone()) * 0.2;
        }
        let emb = mp_silu(emb / 1.2_f32.sqrt());
        let mut scales = Vec::new();
        for block in &self.blocks {
            let c = emb.clone().matmul(block.embedding.clone()) + 1.;
            let c = c.clone() / (c.square().mean_dim(1) + 1e-8).sqrt();
            scales.push(c);
        }
        let data = Tensor::cat(scales, 1).try_into_vec_as::<f32>()?;
        ensure!(
            data.iter().all(|v| v.is_finite()),
            "invalid Coarse embedding"
        );
        Ok(data
            .chunks_exact(WIDTH * self.blocks.len())
            .map(|step| {
                step.as_chunks::<WIDTH>()
                    .0
                    .iter()
                    .map(|row| {
                        Tensor::<4>::from_data(
                            TensorData::new(row.to_vec(), [1, WIDTH, 1, 1]),
                            &self.device,
                        )
                        .cast(self.dtype)
                    })
                    .collect()
            })
            .collect())
    }

    /// Standard Gaussian noise, already conditioned map and five log-SNR labels.
    pub fn upload(&self, noise: Vec<f32>, condition: Vec<f32>, labels: [f32; 5]) -> Result<Inputs> {
        ensure!(
            noise.len() == NOISE_LEN && condition.len() == CONDITION_LEN,
            "bad Coarse window"
        );
        ensure!(
            noise
                .iter()
                .chain(&condition)
                .chain(&labels)
                .all(|v| v.is_finite()),
            "non-finite Coarse input"
        );
        Ok(Inputs {
            noise: Tensor::from_data(TensorData::new(noise, [1, 6, SIDE, SIDE]), &self.device),
            condition: Tensor::<4>::from_data(
                TensorData::new(condition, [1, 5, SIDE, SIDE]),
                &self.device,
            )
            .cast(self.dtype),
            scales: self.scales(labels)?,
        })
    }

    fn predict(&self, x: Tensor<4>, scales: Vec<Tensor<4>>) -> Tensor<4> {
        let mut x = self.stem.apply(x);
        let mut skips = vec![x.clone()];
        for (i, (block, scale)) in self.blocks.iter().zip(scales).enumerate() {
            // mp_concat at equal widths and balance 0.5 has unit factors.
            if block.skip.is_some() {
                x = Tensor::cat(vec![x, skips.pop().unwrap()], 1);
            }
            x = block.apply(x, scale, i < 2);
            if i < 2 {
                skips.push(x.clone());
            }
        }
        self.out.apply(x).cast(FloatDType::F32)
    }
}

impl Stage for Coarse {
    type Input = Inputs;
    type Output = Tensor<4>;

    /// DPM-Solver++ midpoint, with first-order startup and terminal zero.
    /// Keep the recurrent state in FP32 even with FP16 convolutions.
    fn forward(&self, input: Inputs) -> Result<Self::Output> {
        ensure!(
            input.noise.device() == self.device && input.condition.dtype() == self.stem.0.dtype(),
            "Coarse device or precision mismatch"
        );
        let sigmas = sigmas();
        let mut sample = input.noise * sigmas[0];
        let mut previous: Option<Tensor<4>> = None;
        let ones = Tensor::<4>::ones([1, 1, SIDE, SIDE], &self.device).cast(self.dtype);
        let fixed = Tensor::cat(vec![input.condition, ones], 1);
        for (i, scales) in input.scales.into_iter().enumerate() {
            let (s, next) = (sigmas[i], sigmas[i + 1]);
            let denom = s * s + DATA * DATA;
            let scaled = (sample.clone() * denom.sqrt().recip()).cast(self.dtype);
            let output = self.predict(Tensor::cat(vec![scaled, fixed.clone()], 1), scales);
            let clean = sample.clone() * (DATA * DATA / denom) + output * (s * DATA / denom.sqrt());
            if next == 0. {
                return Ok(clean / DATA);
            }
            let h = s.ln() - next.ln();
            let alpha = 1. - (-h).exp();
            sample = sample * (next / s) + clean.clone() * alpha;
            if let Some(prev) = previous {
                let h0 = sigmas[i - 1].ln() - s.ln();
                sample = sample + (clean.clone() - prev) * (h / h0) * (0.5 * alpha);
            }
            previous = Some(clean);
        }
        anyhow::bail!("incomplete Coarse schedule")
    }
}

#[cfg(test)]
include!("coarse_test.rs");
