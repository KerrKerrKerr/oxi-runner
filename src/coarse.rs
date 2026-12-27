//! Original Terrain Diffusion 30 m Coarse EDM U-Net and its 20-step sampler.
//! The checkpoint's `16x16` keys name the training resolution. WorldPipeline
//! actually runs this fully convolutional network on 64x64 windows.
use crate::{
    EdmKernel, Stage,
    edm::{
        Conv, CpuNhwc, cat_channels, load_conv_split_in, mp_silu, mp_sum_03, normalize_channels,
        normalize_mp_weight,
    },
    file,
};
use anyhow::{Context, Result, ensure};
use burn::tensor::{Device, FloatDType, Tensor, TensorData};
use safetensors::SafeTensors;
use std::path::Path;

pub const SIDE: usize = 64;
pub const NOISE_LEN: usize = 6 * SIDE * SIDE;
pub const CONDITION_LEN: usize = 5 * SIDE * SIDE;
pub const STEPS: usize = 20;
const WIDTH: usize = 128;
const BLOCKS: usize = 7;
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

struct Weights<'a> {
    file: SafeTensors<'a>,
    device: Device,
    dtype: FloatDType,
    kernel: EdmKernel,
}

impl Weights<'_> {
    fn scalar(&self, key: &str) -> Result<f32> {
        Ok(file::floats(&self.file, key, &[])?[0])
    }

    fn normalized(&self, key: &str, shape: &[usize], gain: f32) -> Result<Vec<f32>> {
        normalize_mp_weight(&self.file, key, shape, gain)
    }

    fn conv(&self, key: &str, cout: usize, cin: usize, k: usize, gain: f32) -> Result<Conv> {
        let data = self.normalized(&format!("{key}.weight"), &[cout, cin, k, k], gain)?;
        Ok(Conv::from_oihw(
            data,
            cout,
            cin,
            k,
            &self.device,
            self.dtype,
            self.kernel,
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
        let gain = self.scalar(&format!("{key}.emb_gain"))?;
        let embedding = self.linear(&format!("{key}.emb_linear"), WIDTH, gain)?;
        let b = self.conv(&format!("{key}.conv_res1"), WIDTH, WIDTH, 3, 1.)?;
        if skip {
            let (a, a_s) = load_conv_split_in(
                &self.file,
                &format!("{key}.conv_res0"),
                WIDTH,
                WIDTH,
                WIDTH,
                3,
                1.,
                1.,
                &self.device,
                self.dtype,
                self.kernel,
            )?;
            let (sk, sk_s) = load_conv_split_in(
                &self.file,
                &format!("{key}.conv_skip"),
                WIDTH,
                WIDTH,
                WIDTH,
                1,
                1.,
                1.,
                &self.device,
                self.dtype,
                self.kernel,
            )?;
            Ok(Block {
                a,
                a_skip: Some(a_s),
                b,
                embedding,
                skip: Some((sk, sk_s)),
            })
        } else {
            Ok(Block {
                a: self.conv(&format!("{key}.conv_res0"), WIDTH, WIDTH, 3, 1.)?,
                a_skip: None,
                b,
                embedding,
                skip: None,
            })
        }
    }
}

struct Block {
    a: Conv,
    a_skip: Option<Conv>,
    b: Conv,
    embedding: Tensor<2>,
    skip: Option<(Conv, Conv)>,
}

impl Block {
    fn apply_gpu(
        &self,
        mut x: Tensor<4>,
        skip_t: Option<Tensor<4>>,
        scale: Tensor<4>,
        encoder: bool,
    ) -> Tensor<4> {
        if encoder {
            x = normalize_channels(x, true);
        }
        let (y0, x_branch) = if let (Some(a_s), Some((sk_x, sk_s))) = (&self.a_skip, &self.skip) {
            let s = skip_t.expect("coarse decoder skip");
            let y0 = self.a.apply_gpu(mp_silu(x.clone())) + a_s.apply_gpu(mp_silu(s.clone()));
            let xp = sk_x.apply_gpu(x) + sk_s.apply_gpu(s);
            (y0, xp)
        } else {
            let y0 = self.a.apply_gpu(mp_silu(x.clone()));
            (y0, x)
        };
        let y = self.b.apply_gpu(mp_silu(y0 * scale));
        mp_sum_03(x_branch, y).clamp(-256., 256.)
    }

    fn apply_cpu(
        &self,
        mut x: CpuNhwc,
        skip_t: Option<CpuNhwc>,
        scale_bc: &[f32],
        encoder: bool,
        padding: &mut Vec<f32>,
    ) -> Result<CpuNhwc> {
        if encoder {
            x.normalize_inplace();
        }
        let (y_act, x_proj, x_proj_s) =
            if let (Some(a_s), Some((sk_x, sk_s))) = (&self.a_skip, &self.skip) {
                let s = skip_t.expect("coarse decoder skip");
                let xa = x.mp_silu_scaled(1.0);
                let sa = s.mp_silu_scaled(1.0);
                let y0_x = self.a.apply_cpu(&xa, padding)?;
                let y0_s = a_s.apply_cpu(&sa, padding)?;
                let y_act = y0_x.add_film_silu(Some(&y0_s), scale_bc);
                let xp = sk_x.apply_cpu(&x, padding)?;
                let xs = sk_s.apply_cpu(&s, padding)?;
                (y_act, xp, Some(xs))
            } else {
                let xa = x.mp_silu_scaled(1.0);
                let y0 = self.a.apply_cpu(&xa, padding)?;
                let y_act = y0.add_film_silu(None, scale_bc);
                (y_act, x, None)
            };
        let y = self.b.apply_cpu(&y_act, padding)?;
        Ok(CpuNhwc::mp_sum_03_fused(
            &x_proj,
            x_proj_s.as_ref(),
            &y,
            true,
        ))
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
    noise_embedding: Tensor<2>, // [STEPS, WIDTH] on Flex FP32
    conditions: Vec<Fourier>,
    /// `enc.16x16_conv` split into sample (6 ch) + constant condition/ones (6 ch)
    /// so the constant branch runs once instead of 20 times per window.
    stem_x: Conv,
    stem_cond: Conv,
    blocks: Vec<Block>,
    out: Conv,
}

#[derive(Clone)]
pub struct Inputs {
    noise: Tensor<4>,
    condition: Tensor<4>,
    /// Packed `[STEPS * BLOCKS * batch * WIDTH]` FiLM scale vectors.
    scales: Tensor<1>,
    batch: usize,
}

impl Coarse {
    pub fn load(path: &Path, device: Device, dtype: FloatDType) -> Result<Self> {
        let kernel = crate::EdmKernels::preferred(&device, dtype).coarse;
        Self::load_with_kernel(path, device, dtype, kernel)
    }

    pub fn load_with_kernel(
        path: &Path,
        device: Device,
        dtype: FloatDType,
        kernel: EdmKernel,
    ) -> Result<Self> {
        kernel.validate(&device, dtype)?;
        let bytes = std::fs::read(path).with_context(|| path.display().to_string())?;
        let w = Weights {
            file: SafeTensors::deserialize(&bytes)?,
            device: device.clone(),
            dtype,
            kernel,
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
        let (stem_x, stem_cond) = load_conv_split_in(
            &w.file,
            "enc.16x16_conv",
            WIDTH,
            6,
            6,
            3,
            1.,
            1.,
            &device,
            dtype,
            kernel,
        )?;
        Ok(Self {
            device,
            dtype,
            noise_embedding,
            conditions,
            stem_x,
            stem_cond,
            blocks,
            out: w.conv("out_conv", 6, WIDTH, 3, w.scalar("out_gain")?)?,
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn sync(&self) -> Result<()> {
        self.device.sync().context("Burn synchronization failed")
    }

    fn scales_batch(&self, labels: &[[f32; 5]]) -> Result<Tensor<1>> {
        let b = labels.len();
        ensure!(b > 0, "empty Coarse batch");
        // Compute [b, WIDTH] conditioning embedding once across all 20 diffusion steps.
        let mut cond_emb = Tensor::<2>::zeros([b, WIDTH], &Device::flex());
        for (i, f) in self.conditions.iter().enumerate() {
            let col: Vec<f32> = labels.iter().map(|row| row[i]).collect();
            let lv = Tensor::<2>::from_data(TensorData::new(col, [b, 1]), &Device::flex());
            let features =
                (lv * f.frequencies.clone() + f.phases.clone()).cos() * std::f32::consts::SQRT_2;
            cond_emb = cond_emb + features.matmul(f.linear.clone()) * 0.2;
        }
        // Expand to [STEPS * b, WIDTH] so all steps x blocks project in 7 batched matmuls.
        let noise_exp = self
            .noise_embedding
            .clone()
            .reshape([STEPS, 1, WIDTH])
            .expand([STEPS, b, WIDTH])
            .reshape([STEPS * b, WIDTH]);
        let cond_exp = cond_emb
            .reshape([1, b, WIDTH])
            .expand([STEPS, b, WIDTH])
            .reshape([STEPS * b, WIDTH]);
        let emb = mp_silu((noise_exp + cond_exp) / 1.2_f32.sqrt()); // [STEPS * b, WIDTH]

        let mut by_block = Vec::with_capacity(BLOCKS);
        for block in &self.blocks {
            let c = emb.clone().matmul(block.embedding.clone()) + 1.;
            let c = c.clone() / (c.square().mean_dim(1) + 1e-8).sqrt();
            by_block.push(c.try_into_vec_as::<f32>()?);
        }
        // Pack as [step][block][b * WIDTH] for contiguous per-(step, block) slices.
        let step_stride = b * WIDTH;
        let mut packed = Vec::with_capacity(STEPS * BLOCKS * step_stride);
        for step in 0..STEPS {
            for blk in &by_block {
                packed.extend_from_slice(&blk[step * step_stride..(step + 1) * step_stride]);
            }
        }
        ensure!(
            packed.iter().all(|v| v.is_finite()),
            "invalid Coarse embedding"
        );
        Ok(Tensor::<1>::from_data(
            TensorData::new(packed, [STEPS * BLOCKS * step_stride]),
            &self.device,
        )
        .cast(self.dtype))
    }

    /// Standard Gaussian noise, already conditioned map and five log-SNR labels.
    pub fn upload(&self, noise: Vec<f32>, condition: Vec<f32>, labels: [f32; 5]) -> Result<Inputs> {
        self.upload_batch(noise, condition, &[labels])
    }

    /// Batched Coarse upload (`B >= 1` windows).
    pub fn upload_batch(
        &self,
        noise: Vec<f32>,
        condition: Vec<f32>,
        labels: &[[f32; 5]],
    ) -> Result<Inputs> {
        let b = labels.len();
        ensure!(
            b > 0 && noise.len() == b * NOISE_LEN && condition.len() == b * CONDITION_LEN,
            "bad Coarse batch"
        );
        ensure!(
            noise
                .iter()
                .chain(&condition)
                .chain(labels.iter().flatten())
                .all(|v| v.is_finite()),
            "non-finite Coarse input"
        );
        Ok(Inputs {
            noise: Tensor::from_data(TensorData::new(noise, [b, 6, SIDE, SIDE]), &self.device),
            condition: Tensor::<4>::from_data(
                TensorData::new(condition, [b, 5, SIDE, SIDE]),
                &self.device,
            )
            .cast(self.dtype),
            scales: self.scales_batch(labels)?,
            batch: b,
        })
    }

    fn predict_gpu(
        &self,
        scaled_nhwc: Tensor<4>,
        fixed_feat: &Tensor<4>,
        step_scales: &Tensor<1>,
        step: usize,
        b: usize,
    ) -> Tensor<4> {
        let mut x = self.stem_x.apply_gpu(scaled_nhwc.permute([0, 3, 1, 2])) + fixed_feat.clone();
        let mut skips = vec![x.clone()];
        let blk_len = b * WIDTH;
        let step_base = step * BLOCKS * blk_len;
        for (i, block) in self.blocks.iter().enumerate() {
            let off = step_base + i * blk_len;
            #[allow(clippy::single_range_in_vec_init)]
            let scale = step_scales
                .clone()
                .slice([off..off + blk_len])
                .reshape([b, 1, 1, WIDTH])
                .permute([0, 3, 1, 2]);
            let skip = block.skip.is_some().then(|| skips.pop().unwrap());
            x = block.apply_gpu(x, skip, scale, i < 2);
            if i < 2 {
                skips.push(x.clone());
            }
        }
        // Return logical NHWC [b, 64, 64, 6] (zero-copy view of conv2d's NHWC output)
        // so the DPM-Solver++ recurrence stays contiguous NHWC across all 20 steps.
        self.out
            .apply_gpu(x)
            .permute([0, 2, 3, 1])
            .cast(FloatDType::F32)
    }

    fn predict_cpu(
        &self,
        x0: &CpuNhwc,
        fixed_feat: &CpuNhwc,
        scales: &[f32],
        step: usize,
        padding: &mut Vec<f32>,
    ) -> Result<Vec<f32>> {
        let mut x = self.stem_x.apply_cpu(x0, padding)?;
        x.add_inplace(fixed_feat);
        let mut skips = vec![x.clone()];
        let blk_len = x0.b * WIDTH;
        let step_base = step * BLOCKS * blk_len;
        for (i, block) in self.blocks.iter().enumerate() {
            let off = step_base + i * blk_len;
            let skip = block.skip.is_some().then(|| skips.pop().unwrap());
            x = block.apply_cpu(x, skip, &scales[off..off + blk_len], i < 2, padding)?;
            if i < 2 {
                skips.push(x.clone());
            }
        }
        Ok(self.out.apply_cpu(&x, padding)?.to_nchw())
    }

    fn forward_cpu(&self, input: Inputs) -> Result<Tensor<4>> {
        let b = input.batch;
        let sigmas = sigmas();
        let noise = input.noise.try_into_vec_as::<f32>()?;
        let cond_nchw = input.condition.try_into_vec_as::<f32>()?;
        let scales = input.scales.try_into_vec_as::<f32>()?;
        let hw = SIDE * SIDE;

        // Pre-pack condition + trailing 1.0 channel and run stem_cond ONCE across all 20 steps.
        let cond_ones = CpuNhwc::from_nchw_with_ones(&cond_nchw, b, 5, SIDE, SIDE);
        let mut padding = Vec::new();
        let fixed_feat = self.stem_cond.apply_cpu(&cond_ones, &mut padding)?;

        let mut sample: Vec<f32> = noise.iter().map(|&v| v * sigmas[0]).collect();
        let mut previous: Option<Vec<f32>> = None;
        let mut x_nhwc = CpuNhwc {
            data: vec![0.0_f32; b * hw * 6],
            b,
            h: SIDE,
            w: SIDE,
            c: 6,
        };

        for i in 0..STEPS {
            let (s, next) = (sigmas[i], sigmas[i + 1]);
            let denom = s * s + DATA * DATA;
            let inv_sqrt_denom = denom.sqrt().recip();

            for bi in 0..b {
                let sb = bi * 6 * hw;
                let db = bi * hw * 6;
                for p in 0..hw {
                    let dp = db + p * 6;
                    for c in 0..6 {
                        x_nhwc.data[dp + c] = sample[sb + c * hw + p] * inv_sqrt_denom;
                    }
                }
            }
            let output = self.predict_cpu(&x_nhwc, &fixed_feat, &scales, i, &mut padding)?;

            let c_sample = DATA * DATA / denom;
            let c_out = s * DATA / denom.sqrt();
            let mut clean = vec![0.0_f32; sample.len()];
            for k in 0..sample.len() {
                clean[k] = sample[k] * c_sample + output[k] * c_out;
            }
            if next == 0. {
                for v in &mut clean {
                    *v /= DATA;
                }
                return Ok(Tensor::<4>::from_data(
                    TensorData::new(clean, [b, 6, SIDE, SIDE]),
                    &self.device,
                ));
            }
            let h_step = s.ln() - next.ln();
            let alpha = 1. - (-h_step).exp();
            let ratio = next / s;
            if let Some(prev) = &previous {
                let h0 = sigmas[i - 1].ln() - s.ln();
                let c_prev = (h_step / h0) * (0.5 * alpha);
                for k in 0..sample.len() {
                    sample[k] = sample[k] * ratio + clean[k] * alpha + (clean[k] - prev[k]) * c_prev;
                }
            } else {
                for k in 0..sample.len() {
                    sample[k] = sample[k] * ratio + clean[k] * alpha;
                }
            }
            previous = Some(clean);
        }
        anyhow::bail!("incomplete Coarse schedule")
    }
}

impl Stage for Coarse {
    type Input = Inputs;
    type Output = Tensor<4>;

    /// DPM-Solver++ midpoint, with first-order startup and terminal zero.
    /// Keep the recurrent state in FP32 even with FP16 convolutions.
    fn forward(&self, input: Inputs) -> Result<Self::Output> {
        let b = input.batch;
        ensure!(
            input.noise.device() == self.device
                && input.condition.dtype() == self.stem_x.dtype()
                && input.noise.dims() == [b, 6, SIDE, SIDE],
            "Coarse device, precision, or shape mismatch"
        );
        if self.device == Device::flex() {
            return self.forward_cpu(input);
        }
        let sigmas = sigmas();
        let ones = Tensor::<4>::ones([b, 1, SIDE, SIDE], &self.device).cast(self.dtype);
        let fixed_feat = self
            .stem_cond
            .apply_gpu(cat_channels(input.condition, ones, true));
        // Keep the DPM-Solver++ recurrence in contiguous NHWC [b, 64, 64, 6]
        // across all 20 steps so stem_x and out_conv need zero transposes or cats.
        let mut sample = input.noise.permute([0, 2, 3, 1]) * sigmas[0];
        let mut previous: Option<Tensor<4>> = None;
        for i in 0..STEPS {
            let (s, next) = (sigmas[i], sigmas[i + 1]);
            let denom = s * s + DATA * DATA;
            let scaled = (sample.clone() * denom.sqrt().recip()).cast(self.dtype);
            let output = self.predict_gpu(scaled, &fixed_feat, &input.scales, i, b);
            let clean = sample.clone() * (DATA * DATA / denom) + output * (s * DATA / denom.sqrt());
            if next == 0. {
                return Ok((clean / DATA).permute([0, 3, 1, 2]));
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
