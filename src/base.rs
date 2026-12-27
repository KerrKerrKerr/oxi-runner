//! Terrain Diffusion 30 m Base (Latent) EDM2 U-Net (`EDMUnet2D`) on Burn.
//!
//! Automatically infers channel width (`model_channels`), per-level block counts
//! (`layers_per_block`), and attention blocks directly from the SafeTensors
//! checkpoint, so one loader runs `64L2`, `96L2`, `128L3`, `192L1`, and the
//! upstream `192L3` teacher checkpoint identically.
use crate::{
    EdmKernel, Stage,
    edm::{
        Conv, CpuNhwc, cat_channels, load_conv_split_in, mp_concat_scales, mp_silu, mp_sum_03,
        normalize_channels, normalize_dim, normalize_mp_weight,
    },
    file,
};
use anyhow::{Context, Result, ensure};
use burn::tensor::{
    Device, FloatDType, Tensor, TensorData,
    activation::softmax,
    module::interpolate,
    ops::{InterpolateMode, InterpolateOptions},
    s,
};
use safetensors::SafeTensors;
use std::path::Path;

pub const SIDE: usize = 64;
pub const CHANNELS: usize = 5;
pub const X_LEN: usize = CHANNELS * SIDE * SIDE;
pub const COND_LEN: usize = 58;

const RES_NAMES: [usize; 4] = [512, 256, 128, 64];
const ATTN_HEAD_DIM: usize = 64;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Architecture {
    pub model_channels: usize,
    pub level_channels: [usize; 4],
    pub layers_per_block: [usize; 4],
    pub emb_channels: usize,
    pub total_blocks: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Resample {
    Keep,
    Down,
    Up,
}

fn resample_gpu(x: Tensor<4>, mode: Resample) -> Tensor<4> {
    match mode {
        Resample::Keep => x,
        Resample::Down => x.slice(s![.., .., ..;2, ..;2]),
        Resample::Up => {
            let [_, _, h, w] = x.dims();
            interpolate(
                x,
                InterpolateOptions::new(InterpolateMode::Nearest).with_output_size([h * 2, w * 2]),
            )
        }
    }
}

struct Attention {
    num_heads: usize,
    qkv: Conv,
    proj: Conv,
}

impl Attention {
    fn apply_gpu(&self, x: Tensor<4>) -> Tensor<4> {
        let [b, c, h, w] = x.dims();
        let n = h * w;
        let nh = self.num_heads;
        let d = c / nh;
        // Exact PyTorch UNetBlock.attn layout: [B, nh, d, 3, H*W] -> fold B*nh into dim 0.
        let y = self.qkv.apply_gpu(x).reshape([b * nh, d, 3, n]);
        let y = normalize_dim(y, 1);
        let q = y
            .clone()
            .slice([0..b * nh, 0..d, 0..1, 0..n])
            .reshape([b * nh, d, n]);
        let k = y
            .clone()
            .slice([0..b * nh, 0..d, 1..2, 0..n])
            .reshape([b * nh, d, n]);
        let v = y
            .slice([0..b * nh, 0..d, 2..3, 0..n])
            .reshape([b * nh, d, n]);
        let scale = (d as f32).sqrt().recip();
        let dtype = q.dtype();
        let scores = q.swap_dims(1, 2).matmul(k) * scale;
        let weights = softmax(scores.cast(FloatDType::F32), 2).cast(dtype);
        let out = weights
            .matmul(v.swap_dims(1, 2))
            .swap_dims(1, 2)
            .reshape([b, c, h, w]);
        self.proj.apply_gpu(out)
    }

    fn apply_cpu(&self, x: &CpuNhwc, padding: &mut Vec<f32>) -> Result<CpuNhwc> {
        let (b, h, w, c) = (x.b, x.h, x.w, x.c);
        let n = h * w;
        let nh = self.num_heads;
        let d = c / nh;
        let scale = (d as f32).sqrt().recip();
        let inv_d = 1.0 / d as f32;
        let y = self.qkv.apply_cpu(x, padding)?; // [b, h, w, 3*c] with channel layout [nh, d, 3]
        let mut out_data = vec![0.0_f32; b * n * c];

        let mut q = vec![0.0_f32; n * d];
        let mut k = vec![0.0_f32; n * d];
        let mut v = vec![0.0_f32; n * d];
        let mut scores = vec![0.0_f32; n];

        for bi in 0..b {
            let y_b = &y.data[bi * n * 3 * c..(bi + 1) * n * 3 * c];
            let o_b = &mut out_data[bi * n * c..(bi + 1) * n * c];
            for hi in 0..nh {
                let h_off = hi * d * 3;
                for p in 0..n {
                    let py = &y_b[p * 3 * c + h_off..p * 3 * c + h_off + d * 3];
                    let (mut sq, mut sk, mut sv) = (0.0_f32, 0.0_f32, 0.0_f32);
                    for di in 0..d {
                        let qv = py[di * 3];
                        let kv = py[di * 3 + 1];
                        let vv = py[di * 3 + 2];
                        sq += qv * qv;
                        sk += kv * kv;
                        sv += vv * vv;
                    }
                    let iq = ((sq * inv_d).sqrt() + 1e-4).recip();
                    let ik = ((sk * inv_d).sqrt() + 1e-4).recip();
                    let iv = ((sv * inv_d).sqrt() + 1e-4).recip();
                    let dst = p * d;
                    for di in 0..d {
                        q[dst + di] = py[di * 3] * iq;
                        k[dst + di] = py[di * 3 + 1] * ik;
                        v[dst + di] = py[di * 3 + 2] * iv;
                    }
                }
                for pq in 0..n {
                    let qp = &q[pq * d..(pq + 1) * d];
                    let mut max_s = f32::NEG_INFINITY;
                    for pk in 0..n {
                        let kp = &k[pk * d..(pk + 1) * d];
                        let mut dot = 0.0_f32;
                        for di in 0..d {
                            dot += qp[di] * kp[di];
                        }
                        let s = dot * scale;
                        scores[pk] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut sum_e = 0.0_f32;
                    for s in &mut scores {
                        *s = (*s - max_s).exp();
                        sum_e += *s;
                    }
                    let inv_e = sum_e.recip();
                    let out_p = &mut o_b[pq * c + hi * d..pq * c + (hi + 1) * d];
                    for pk in 0..n {
                        let wt = scores[pk] * inv_e;
                        let vp = &v[pk * d..(pk + 1) * d];
                        for di in 0..d {
                            out_p[di] += wt * vp[di];
                        }
                    }
                }
            }
        }
        let ctx = CpuNhwc {
            data: out_data,
            b,
            h,
            w,
            c,
        };
        self.proj.apply_cpu(&ctx, padding)
    }
}

/// Decoder skip block splits `conv_res0` and `conv_skip` along input channels at
/// load time (after full-tensor MPConv normalization), eliminating `Tensor::cat`
/// copies and branchy concat fusion kernels on all 12 skip connections.
struct SkipSplit {
    sx: f32,
    ss: f32,
    conv_res0_s: Conv,
    conv_skip_s: Conv,
}

struct Block {
    encoder: bool,
    resample: Resample,
    out_channels: usize,
    scale_offset: usize,
    skip_split: Option<SkipSplit>,
    conv_res0: Conv,
    conv_res1: Conv,
    conv_skip: Option<Conv>,
    emb_linear: Tensor<2>, // [emb_channels, out_channels] on Flex FP32
    attn: Option<Attention>,
}

impl Block {
    fn apply_gpu(&self, mut x: Tensor<4>, skip: Option<Tensor<4>>, scale: Tensor<4>) -> Tensor<4> {
        x = resample_gpu(x, self.resample);
        if self.encoder {
            if let Some(proj) = &self.conv_skip {
                x = proj.apply_gpu(x);
            }
            x = normalize_channels(x, true);
        }
        let (y0, x_branch) = if let Some(sp) = &self.skip_split {
            let s = skip.expect("decoder skip tensor");
            let xa = if sp.sx == 1. {
                mp_silu(x.clone())
            } else {
                mp_silu(x.clone() * sp.sx)
            };
            let sa = if sp.ss == 1. {
                mp_silu(s.clone())
            } else {
                mp_silu(s.clone() * sp.ss)
            };
            let y0 = self.conv_res0.apply_gpu(xa) + sp.conv_res0_s.apply_gpu(sa);
            let x_proj =
                self.conv_skip.as_ref().expect("skip proj").apply_gpu(x) + sp.conv_skip_s.apply_gpu(s);
            (y0, x_proj)
        } else {
            let y0 = self.conv_res0.apply_gpu(mp_silu(x.clone()));
            let x_branch = if !self.encoder
                && let Some(proj) = &self.conv_skip
            {
                proj.apply_gpu(x)
            } else {
                x
            };
            (y0, x_branch)
        };
        let y = self.conv_res1.apply_gpu(mp_silu(y0 * scale));
        let mut x = mp_sum_03(x_branch, y);
        if let Some(attn) = &self.attn {
            let a = attn.apply_gpu(x.clone());
            x = mp_sum_03(x, a);
        }
        x.clamp(-256., 256.)
    }

    fn apply_cpu(
        &self,
        x: CpuNhwc,
        skip: Option<CpuNhwc>,
        scale_bc: &[f32],
        padding: &mut Vec<f32>,
    ) -> Result<CpuNhwc> {
        let mut x = match self.resample {
            Resample::Keep => x,
            Resample::Down => x.resample_down(),
            Resample::Up => x.resample_up(),
        };
        if self.encoder {
            if let Some(proj) = &self.conv_skip {
                x = proj.apply_cpu(&x, padding)?;
            }
            x.normalize_inplace();
        }
        let (y_act, x_proj, x_proj_s) = if let Some(sp) = &self.skip_split {
            let s = skip.expect("decoder skip tensor");
            let xa = x.mp_silu_scaled(sp.sx);
            let sa = s.mp_silu_scaled(sp.ss);
            let y0_x = self.conv_res0.apply_cpu(&xa, padding)?;
            let y0_s = sp.conv_res0_s.apply_cpu(&sa, padding)?;
            let y_act = y0_x.add_film_silu(Some(&y0_s), scale_bc);
            let xp = self
                .conv_skip
                .as_ref()
                .expect("skip proj")
                .apply_cpu(&x, padding)?;
            let xs = sp.conv_skip_s.apply_cpu(&s, padding)?;
            (y_act, xp, Some(xs))
        } else {
            let xa = x.mp_silu_scaled(1.0);
            let y0 = self.conv_res0.apply_cpu(&xa, padding)?;
            let y_act = y0.add_film_silu(None, scale_bc);
            let xp = if !self.encoder
                && let Some(proj) = &self.conv_skip
            {
                proj.apply_cpu(&x, padding)?
            } else {
                x
            };
            (y_act, xp, None)
        };
        let y = self.conv_res1.apply_cpu(&y_act, padding)?;
        let has_attn = self.attn.is_some();
        let mut out = CpuNhwc::mp_sum_03_fused(&x_proj, x_proj_s.as_ref(), &y, !has_attn);
        if let Some(attn) = &self.attn {
            let a = attn.apply_cpu(&out, padding)?;
            out = CpuNhwc::mp_sum_03_fused(&out, None, &a, true);
        }
        Ok(out)
    }
}

struct Loader<'a> {
    file: SafeTensors<'a>,
    device: Device,
    dtype: FloatDType,
    kernel: EdmKernel,
    used: usize,
}

impl Loader<'_> {
    fn has(&self, key: &str) -> bool {
        self.file.tensor(key).is_ok()
    }

    fn shape(&self, key: &str) -> Result<Vec<usize>> {
        Ok(self
            .file
            .tensor(key)
            .with_context(|| format!("missing {key}"))?
            .shape()
            .to_vec())
    }

    fn scalar(&mut self, key: &str) -> Result<f32> {
        self.used += 1;
        Ok(file::floats(&self.file, key, &[])?[0])
    }

    fn conv(&mut self, key: &str, cout: usize, cin: usize, k: usize, gain: f32) -> Result<Conv> {
        self.used += 1;
        let data = normalize_mp_weight(
            &self.file,
            &format!("{key}.weight"),
            &[cout, cin, k, k],
            gain,
        )?;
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

    #[allow(clippy::too_many_arguments)]
    fn conv_split(
        &mut self,
        key: &str,
        cout: usize,
        cin_a: usize,
        cin_b: usize,
        k: usize,
        scale_a: f32,
        scale_b: f32,
    ) -> Result<(Conv, Conv)> {
        self.used += 1;
        load_conv_split_in(
            &self.file,
            key,
            cout,
            cin_a,
            cin_b,
            k,
            scale_a,
            scale_b,
            &self.device,
            self.dtype,
            self.kernel,
        )
    }

    fn linear_flex(&mut self, key: &str, cout: usize, cin: usize, gain: f32) -> Result<Tensor<2>> {
        self.used += 1;
        let shape = [cout, cin];
        let data = normalize_mp_weight(&self.file, &format!("{key}.weight"), &shape, gain)?;
        Ok(Tensor::<2>::from_data(TensorData::new(data, shape), &Device::flex()).transpose())
    }

    #[allow(clippy::too_many_arguments)]
    fn block(
        &mut self,
        key: &str,
        in_ch: usize,
        out_ch: usize,
        emb_ch: usize,
        encoder: bool,
        resample: Resample,
        skip_concat: Option<(usize, usize)>,
        scale_offset: usize,
    ) -> Result<Block> {
        let emb_gain = self.scalar(&format!("{key}.emb_gain"))?;
        let conv_res1 = self.conv(&format!("{key}.conv_res1"), out_ch, out_ch, 3, 1.)?;
        let emb_linear =
            self.linear_flex(&format!("{key}.emb_linear"), out_ch, emb_ch, emb_gain)?;
        let (conv_res0, conv_skip, skip_split) = if let Some((x_ch, skip_ch)) = skip_concat {
            ensure!(!encoder && in_ch == x_ch + skip_ch && in_ch != out_ch);
            let (sx, ss) = mp_concat_scales(x_ch, skip_ch);
            let (r0_x, r0_s) =
                self.conv_split(&format!("{key}.conv_res0"), out_ch, x_ch, skip_ch, 3, 1., 1.)?;
            let (sk_x, sk_s) =
                self.conv_split(&format!("{key}.conv_skip"), out_ch, x_ch, skip_ch, 1, sx, ss)?;
            (
                r0_x,
                Some(sk_x),
                Some(SkipSplit {
                    sx,
                    ss,
                    conv_res0_s: r0_s,
                    conv_skip_s: sk_s,
                }),
            )
        } else {
            let res0_in = if encoder { out_ch } else { in_ch };
            let r0 = self.conv(&format!("{key}.conv_res0"), out_ch, res0_in, 3, 1.)?;
            let sk = if in_ch != out_ch {
                Some(self.conv(&format!("{key}.conv_skip"), out_ch, in_ch, 1, 1.)?)
            } else {
                ensure!(
                    !self.has(&format!("{key}.conv_skip.weight")),
                    "unexpected {key}.conv_skip.weight when in_ch == out_ch"
                );
                None
            };
            (r0, sk, None)
        };
        let attn = if self.has(&format!("{key}.attn_qkv.weight")) {
            ensure!(
                out_ch.is_multiple_of(ATTN_HEAD_DIM),
                "{key}: attention channels {out_ch} must be divisible by {ATTN_HEAD_DIM}"
            );
            let qkv = self.conv(&format!("{key}.attn_qkv"), out_ch * 3, out_ch, 1, 1.)?;
            let proj = self.conv(&format!("{key}.attn_proj"), out_ch, out_ch, 1, 1.)?;
            Some(Attention {
                num_heads: out_ch / ATTN_HEAD_DIM,
                qkv,
                proj,
            })
        } else {
            None
        };
        Ok(Block {
            encoder,
            resample,
            out_channels: out_ch,
            scale_offset,
            skip_split,
            conv_res0,
            conv_res1,
            conv_skip,
            emb_linear,
            attn,
        })
    }
}

#[derive(Clone)]
pub struct Inputs {
    x: Tensor<4>,
    scales: Tensor<1>,
    batch: usize,
}

impl Inputs {
    pub fn batch(&self) -> usize {
        self.batch
    }
}

pub struct BaseModel {
    device: Device,
    dtype: FloatDType,
    arch: Architecture,
    total_scale_channels: usize,
    noise_freqs: Tensor<2>,  // [1, model_channels / 2] on Flex FP32
    noise_linear: Tensor<2>, // [model_channels, emb_channels] on Flex FP32
    cond_linear: Tensor<2>,  // [58, emb_channels] on Flex FP32
    stem: Conv,
    enc_blocks: Vec<Block>,
    dec_blocks: Vec<Block>,
    out_conv: Conv,
}

impl BaseModel {
    pub fn load(path: &Path, device: Device, dtype: FloatDType) -> Result<Self> {
        let kernel = crate::EdmKernels::preferred(&device, dtype).base;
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
        Self::load_bytes(&bytes, device, dtype, kernel)
    }

    pub fn from_safetensors_bytes(bytes: &[u8], device: Device, dtype: FloatDType) -> Result<Self> {
        let kernel = crate::EdmKernels::preferred(&device, dtype).base;
        Self::load_bytes(bytes, device, dtype, kernel)
    }

    fn load_bytes(
        bytes: &[u8],
        device: Device,
        dtype: FloatDType,
        kernel: EdmKernel,
    ) -> Result<Self> {
        let file = SafeTensors::deserialize(bytes)?;
        let non_logvar = file
            .names()
            .into_iter()
            .filter(|k| !k.starts_with("logvar_"))
            .count();
        let mut w = Loader {
            file,
            device: device.clone(),
            dtype,
            kernel,
            used: 0,
        };

        let stem_shape = w.shape("enc.512x512_conv.weight")?;
        ensure!(
            stem_shape.len() == 4 && stem_shape[1] == 6 && stem_shape[2] == 3 && stem_shape[3] == 3,
            "unexpected enc.512x512_conv.weight shape {stem_shape:?}"
        );
        let model_channels = stem_shape[0];
        ensure!(
            model_channels > 0 && model_channels.is_multiple_of(2),
            "invalid model_channels {model_channels}"
        );

        let nl_shape = w.shape("noise_linear.weight")?;
        ensure!(
            nl_shape.len() == 2 && nl_shape[1] == model_channels,
            "unexpected noise_linear.weight shape {nl_shape:?}"
        );
        let emb_channels = nl_shape[0];

        let mut layers_per_block = [0usize; 4];
        let mut level_channels = [0usize; 4];
        for (lvl, &res) in RES_NAMES.iter().enumerate() {
            let mut nb = 0;
            while w.has(&format!("enc.{res}x{res}_block{nb}.conv_res0.weight")) {
                nb += 1;
            }
            ensure!(nb >= 1, "missing encoder blocks at resolution {res}x{res}");
            layers_per_block[lvl] = nb;
            let s = w.shape(&format!("enc.{res}x{res}_block0.conv_res0.weight"))?;
            ensure!(s.len() == 4, "bad block0 conv_res0 shape {s:?}");
            level_channels[lvl] = s[0];
        }

        let freqs_vec = file::floats(&w.file, "noise_fourier.freqs", &[model_channels / 2])?;
        w.used += 1;
        let noise_freqs = Tensor::<2>::from_data(
            TensorData::new(freqs_vec, [1, model_channels / 2]),
            &Device::flex(),
        );
        let noise_linear = w.linear_flex("noise_linear", emb_channels, model_channels, 1.)?;
        let cond_linear = w.linear_flex("conditional_layers.0", emb_channels, COND_LEN, 1.)?;

        let stem = w.conv("enc.512x512_conv", level_channels[0], 6, 3, 1.)?;
        let mut cout = level_channels[0];
        let mut skip_channels = vec![cout];
        let mut scale_offset = 0usize;

        let mut enc_blocks = Vec::new();
        for (lvl, (&res, (&ch, &nb))) in RES_NAMES
            .iter()
            .zip(level_channels.iter().zip(&layers_per_block))
            .enumerate()
        {
            if lvl > 0 {
                let key = format!("enc.{res}x{res}_down");
                let blk = w.block(
                    &key,
                    cout,
                    cout,
                    emb_channels,
                    true,
                    Resample::Down,
                    None,
                    scale_offset,
                )?;
                scale_offset += blk.out_channels;
                enc_blocks.push(blk);
                skip_channels.push(cout);
            }
            for idx in 0..nb {
                let key = format!("enc.{res}x{res}_block{idx}");
                let blk = w.block(
                    &key,
                    cout,
                    ch,
                    emb_channels,
                    true,
                    Resample::Keep,
                    None,
                    scale_offset,
                )?;
                scale_offset += blk.out_channels;
                cout = ch;
                enc_blocks.push(blk);
                skip_channels.push(cout);
            }
        }

        let mut dec_blocks = Vec::new();
        for (lvl, (&res, (&ch, &nb))) in RES_NAMES
            .iter()
            .zip(level_channels.iter().zip(&layers_per_block))
            .enumerate()
            .rev()
        {
            if lvl == 3 {
                for in_idx in 0..2 {
                    let key = format!("dec.{res}x{res}_in{in_idx}");
                    let blk = w.block(
                        &key,
                        cout,
                        cout,
                        emb_channels,
                        false,
                        Resample::Keep,
                        None,
                        scale_offset,
                    )?;
                    scale_offset += blk.out_channels;
                    dec_blocks.push(blk);
                }
            } else {
                let key = format!("dec.{res}x{res}_up");
                let blk = w.block(
                    &key,
                    cout,
                    cout,
                    emb_channels,
                    false,
                    Resample::Up,
                    None,
                    scale_offset,
                )?;
                scale_offset += blk.out_channels;
                dec_blocks.push(blk);
            }
            for idx in 0..=nb {
                let skip_ch = skip_channels.pop().context("skip stack underflow")?;
                let key = format!("dec.{res}x{res}_block{idx}");
                let blk = w.block(
                    &key,
                    cout + skip_ch,
                    ch,
                    emb_channels,
                    false,
                    Resample::Keep,
                    Some((cout, skip_ch)),
                    scale_offset,
                )?;
                scale_offset += blk.out_channels;
                cout = ch;
                dec_blocks.push(blk);
            }
        }
        ensure!(skip_channels.is_empty(), "unconsumed encoder skips");

        let out_gain = w.scalar("out_gain")?;
        let out_conv = w.conv("out_conv", CHANNELS, cout, 3, out_gain)?;

        ensure!(
            w.used == non_logvar,
            "checkpoint has {} unused non-logvar tensors (used {}, total {})",
            non_logvar.saturating_sub(w.used),
            w.used,
            non_logvar
        );

        let arch = Architecture {
            model_channels,
            level_channels,
            layers_per_block,
            emb_channels,
            total_blocks: enc_blocks.len() + dec_blocks.len(),
        };
        Ok(Self {
            device,
            dtype,
            arch,
            total_scale_channels: scale_offset,
            noise_freqs,
            noise_linear,
            cond_linear,
            stem,
            enc_blocks,
            dec_blocks,
            out_conv,
        })
    }

    pub fn arch(&self) -> &Architecture {
        &self.arch
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn dtype(&self) -> FloatDType {
        self.dtype
    }

    pub fn sync(&self) -> Result<()> {
        self.device.sync().context("Burn synchronization failed")
    }

    fn compute_scales(&self, angles: &[f32], condition: &[f32]) -> Result<Tensor<1>> {
        let b = angles.len();
        ensure!(
            b > 0 && condition.len() == b * COND_LEN,
            "expected angles [{b}] and condition [{b}, {COND_LEN}]"
        );
        let t = Tensor::<2>::from_data(TensorData::new(angles.to_vec(), [b, 1]), &Device::flex());
        let y = t * self.noise_freqs.clone();
        let pos = Tensor::cat(vec![y.clone().sin(), y.cos()], 1) * std::f32::consts::SQRT_2;
        let e_noise = pos.matmul(self.noise_linear.clone());

        let cond = Tensor::<2>::from_data(
            TensorData::new(condition.to_vec(), [b, COND_LEN]),
            &Device::flex(),
        );
        // conditional_layers.0 is a bare MPConv, so EDMUnet2D applies mp_silu before mp_sum.
        let e_cond = mp_silu(cond.matmul(self.cond_linear.clone()));
        let emb = mp_silu((e_noise + e_cond) * std::f32::consts::FRAC_1_SQRT_2);

        let mut flat = Vec::with_capacity(b * self.total_scale_channels);
        for block in self.enc_blocks.iter().chain(&self.dec_blocks) {
            let c = emb.clone().matmul(block.emb_linear.clone()) + 1.;
            let c = c.clone() / (c.square().mean_dim(1) + 1e-8).sqrt();
            flat.extend(c.try_into_vec_as::<f32>()?);
        }
        ensure!(
            flat.len() == b * self.total_scale_channels && flat.iter().all(|v| v.is_finite()),
            "invalid Base FiLM scales"
        );
        Ok(
            Tensor::<1>::from_data(
                TensorData::new(flat, [b * self.total_scale_channels]),
                &self.device,
            )
            .cast(self.dtype),
        )
    }

    pub fn upload(&self, x: Vec<f32>, angle: f32, condition: Vec<f32>) -> Result<Inputs> {
        let b = condition.len() / COND_LEN;
        ensure!(b > 0, "empty Base batch");
        self.upload_with_angles(x, &vec![angle; b], condition)
    }

    pub fn upload_with_angles(
        &self,
        x: Vec<f32>,
        angles: &[f32],
        condition: Vec<f32>,
    ) -> Result<Inputs> {
        let b = angles.len();
        ensure!(
            b > 0 && x.len() == b * X_LEN && condition.len() == b * COND_LEN,
            "expected x [{b},5,64,64] and condition [{b},58]"
        );
        ensure!(
            x.iter()
                .chain(angles)
                .chain(&condition)
                .all(|v| v.is_finite()),
            "non-finite Base input"
        );
        let scales = self.compute_scales(angles, &condition)?;
        let x_dev =
            Tensor::<4>::from_data(TensorData::new(x, [b, CHANNELS, SIDE, SIDE]), &self.device)
                .cast(self.dtype);
        Ok(Inputs {
            x: x_dev,
            scales,
            batch: b,
        })
    }

    pub fn read(output: Tensor<4>) -> Result<Vec<f32>> {
        let data = output.try_into_vec_as::<f32>()?;
        ensure!(
            data.iter().all(|v| v.is_finite()),
            "Base produced NaN or infinity"
        );
        Ok(data)
    }

    fn forward_cpu(&self, input: Inputs) -> Result<Tensor<4>> {
        let b = input.batch;
        let x_nchw = input.x.try_into_vec_as::<f32>()?;
        let scales = input.scales.try_into_vec_as::<f32>()?;
        let x0 = CpuNhwc::from_nchw_with_ones(&x_nchw, b, CHANNELS, SIDE, SIDE);
        let mut padding = Vec::new();
        let mut x = self.stem.apply_cpu(&x0, &mut padding)?;
        let mut skips = Vec::with_capacity(self.enc_blocks.len() + 1);
        skips.push(x.clone());

        for block in &self.enc_blocks {
            let start = block.scale_offset * b;
            let len = block.out_channels * b;
            x = block.apply_cpu(x, None, &scales[start..start + len], &mut padding)?;
            skips.push(x.clone());
        }
        for block in &self.dec_blocks {
            let skip = block
                .skip_split
                .as_ref()
                .map(|_| skips.pop().expect("skip stack balanced"));
            let start = block.scale_offset * b;
            let len = block.out_channels * b;
            x = block.apply_cpu(x, skip, &scales[start..start + len], &mut padding)?;
        }
        debug_assert!(skips.is_empty());
        let out = self.out_conv.apply_cpu(&x, &mut padding)?;
        Ok(Tensor::<4>::from_data(
            TensorData::new(out.to_nchw(), [b, CHANNELS, SIDE, SIDE]),
            &self.device,
        ))
    }
}

impl Stage for BaseModel {
    type Input = Inputs;
    type Output = Tensor<4>;

    fn forward(&self, input: Inputs) -> Result<Tensor<4>> {
        let b = input.batch;
        ensure!(
            input.x.device() == self.device
                && input.x.dtype() == self.stem.dtype()
                && input.x.dims() == [b, CHANNELS, SIDE, SIDE],
            "Base input device, precision, or shape mismatch"
        );
        if self.device == Device::flex() {
            return self.forward_cpu(input);
        }
        let ones = Tensor::<4>::ones([b, 1, SIDE, SIDE], &self.device).cast(self.dtype);
        let mut x = self.stem.apply_gpu(cat_channels(input.x, ones, true));
        let mut skips = Vec::with_capacity(self.enc_blocks.len() + 1);
        skips.push(x.clone());

        let slice_scale = |blk: &Block| {
            let start = blk.scale_offset * b;
            let len = blk.out_channels * b;
            #[allow(clippy::single_range_in_vec_init)]
            input
                .scales
                .clone()
                .slice([start..start + len])
                .reshape([b, 1, 1, blk.out_channels])
                .permute([0, 3, 1, 2])
        };

        for block in &self.enc_blocks {
            let scale = slice_scale(block);
            x = block.apply_gpu(x, None, scale);
            skips.push(x.clone());
        }
        for block in &self.dec_blocks {
            let skip = block
                .skip_split
                .as_ref()
                .map(|_| skips.pop().expect("skip stack balanced"));
            let scale = slice_scale(block);
            x = block.apply_gpu(x, skip, scale);
        }
        debug_assert!(skips.is_empty());
        let out = self.out_conv.apply_gpu(x).cast(FloatDType::F32);
        ensure!(
            out.dims() == [b, CHANNELS, SIDE, SIDE],
            "incorrect Base output shape"
        );
        Ok(out)
    }
}

/// Adapter that implements `pipeline::Base` on a resident Burn `BaseModel`,
/// optionally padding partial batches to a fixed batch size on CUDA so autotuned
/// convolution shapes stay invariant across cache misses.
#[cfg(feature = "http")]
pub struct BurnBase {
    model: BaseModel,
    fixed_batch: Option<usize>,
}

#[cfg(feature = "http")]
impl BurnBase {
    pub fn new(model: BaseModel, fixed_batch: Option<usize>) -> Self {
        Self { model, fixed_batch }
    }

    pub fn model(&self) -> &BaseModel {
        &self.model
    }
}

#[cfg(feature = "http")]
impl crate::pipeline::Base for BurnBase {
    fn predict(&mut self, x: &[f32], angle: f32, condition: &[f32]) -> Result<Vec<f32>> {
        let n = condition.len() / COND_LEN;
        ensure!(
            (1..=32).contains(&n) && n * COND_LEN == condition.len() && x.len() == n * X_LEN,
            "invalid Base batch"
        );
        let pad_to = self.fixed_batch.filter(|&fb| n < fb);
        let (x_vec, c_vec) = if let Some(fb) = pad_to {
            let mut xv = Vec::with_capacity(fb * X_LEN);
            xv.extend_from_slice(x);
            for _ in n..fb {
                xv.extend_from_slice(&x[..X_LEN]);
            }
            let mut cv = Vec::with_capacity(fb * COND_LEN);
            cv.extend_from_slice(condition);
            for _ in n..fb {
                cv.extend_from_slice(&condition[..COND_LEN]);
            }
            (xv, cv)
        } else {
            (x.to_vec(), condition.to_vec())
        };
        let inputs = self.model.upload(x_vec, angle, c_vec)?;
        let out = self.model.forward(inputs)?;
        let mut values = BaseModel::read(out)?;
        values.truncate(n * X_LEN);
        Ok(values)
    }
}

#[cfg(test)]
include!("base_test.rs");
