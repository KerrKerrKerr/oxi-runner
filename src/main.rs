use anyhow::{Context, Result, ensure};
use burn::tensor::{Device, FloatDType};
use clap::{Parser, Subcommand, ValueEnum};
use oxi_runner::{
    EdmKernel, EdmKernels, Stage,
    base::BaseModel,
    coarse::Coarse,
    decoder::{CpuKernel, Decoder},
    file,
};
use safetensors::SafeTensors;
use serde_json::json;
use std::{path::PathBuf, time::Instant};

#[cfg(feature = "http")]
mod http;
#[cfg(feature = "http")]
mod tile_cache;

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Backend {
    Cpu,
    #[cfg(feature = "cuda")]
    Cuda,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum Precision {
    Fp32,
    Fp16,
}

#[derive(Parser)]
#[command(
    version,
    about = "Pure-Rust Terrain Diffusion 30 m runner, watershed planner, and HTTP server"
)]
struct Args {
    /// Model SafeTensors path (decoder weights for `decode`/`bench`/`serve`/`managed`,
    /// or the stage checkpoint for `base`/`coarse`). Optional for `serve` when
    /// `--model-dir` or `--decoder-weights` is provided.
    #[arg(long)]
    weights: Option<PathBuf>,
    #[arg(long, value_enum, default_value = "cpu")]
    device: Backend,
    #[arg(long, value_enum, default_value = "fp32")]
    dtype: Precision,
    /// CPU Coarse and Base 3×3 convolution override (default: auto by CPU and thread count).
    #[arg(long, value_enum)]
    edm_kernel: Option<EdmKernel>,
    #[command(subcommand)]
    command: Mode,
}

#[derive(Subcommand)]
enum Mode {
    /// Run or benchmark a Base (Latent) EDMUnet2D checkpoint (64L2, 96L2, 192L3, ...).
    Base {
        input: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
        /// Replay a captured CUDA graph on the same fixed device buffers.
        #[arg(long)]
        graph: bool,
        #[arg(long, default_value_t = 0)]
        warmup: usize,
        /// Additional timed, synchronized passes after the first pass.
        #[arg(long, default_value_t = 0)]
        runs: usize,
    },
    /// Sample a normalized 6-channel Coarse window from the original weights.
    Coarse {
        input: PathBuf,
        #[arg(long)]
        output: PathBuf,
        /// Replay a captured CUDA graph on the same fixed device buffers.
        #[arg(long)]
        graph: bool,
        #[arg(long, default_value_t = 0)]
        warmup: usize,
        /// Repeat a single-window input fixture B times to benchmark batched Coarse.
        #[arg(long, default_value_t = 1)]
        batch: usize,
        /// Additional timed, synchronized windows after the first pass.
        #[arg(long, default_value_t = 0)]
        runs: usize,
    },
    /// Decode one or more single-window safetensors as a batch.
    Decode {
        #[arg(long)]
        output: PathBuf,
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
    },
    /// Time complete synchronized forward passes with device-resident data.
    Bench {
        /// Compare the original Flex conv2d, channels-last matmul, or direct AVX2/FMA.
        #[arg(long, value_enum)]
        cpu_kernel: Option<CpuKernel>,
        /// Replay a captured CUDA graph on the same fixed device buffers.
        #[arg(long)]
        graph: bool,
        #[arg(long, default_value_t = 10)]
        warmup: usize,
        #[arg(long, default_value_t = 50)]
        runs: usize,
        #[arg(long)]
        output: Option<PathBuf>,
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
    },
    /// Standalone pure-Rust HTTP terrain server (Coarse + Base + Decoder + optional watershed rivers).
    #[cfg(feature = "http")]
    Serve(http::Options),
    /// Managed HTTP server mode (prints ephemeral loopback port on stdout after warm-up).
    #[cfg(feature = "http")]
    Managed(http::ManagedOptions),
}

fn require_weights(weights: Option<PathBuf>) -> Result<PathBuf> {
    weights.context("--weights is required for this subcommand")
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        args.edm_kernel.is_none()
            || (matches!(args.device, Backend::Cpu)
                && !matches!(args.command, Mode::Bench { .. } | Mode::Decode { .. })),
        "--edm-kernel requires CPU Coarse or Base inference"
    );
    #[cfg(feature = "http")]
    if matches!(args.command, Mode::Managed { .. } | Mode::Serve(_))
        && std::env::var_os("RAYON_NUM_THREADS").is_none()
    {
        let cores = std::thread::available_parallelism().map_or(1, usize::from);
        rayon::ThreadPoolBuilder::new()
            .num_threads((cores / 2).clamp(1, 8))
            .build_global()?;
    }
    let started = Instant::now();
    let device = match args.device {
        Backend::Cpu => {
            ensure!(matches!(args.dtype, Precision::Fp32), "CPU requires fp32");
            Device::flex()
        }
        #[cfg(feature = "cuda")]
        Backend::Cuda => Device::cuda(0),
    };
    let dtype = match args.dtype {
        Precision::Fp32 => FloatDType::F32,
        Precision::Fp16 => FloatDType::F16,
    };
    let kernels = args
        .edm_kernel
        .map_or_else(|| EdmKernels::preferred(&device, dtype), EdmKernels::both);
    let (paths, output, warmup, runs, graph, cpu_kernel) = match args.command {
        Mode::Base {
            input,
            output,
            graph,
            warmup,
            runs,
        } => {
            let weights = require_weights(args.weights)?;
            ensure!(
                !graph || !matches!(args.device, Backend::Cpu),
                "graph requires CUDA"
            );
            if let Some(out) = &output {
                ensure!(
                    out != &input && out != &weights,
                    "refusing to overwrite inputs"
                );
            }
            let model = BaseModel::load_with_kernel(&weights, device.clone(), dtype, kernels.base)?;
            model.sync()?;
            let init_ms = elapsed(started);
            let bytes = std::fs::read(&input).with_context(|| input.display().to_string())?;
            let data = SafeTensors::deserialize(&bytes)?;
            let x_shape = data
                .tensor("x")
                .context("missing x")?
                .shape()
                .to_vec();
            ensure!(
                x_shape.len() == 4 && x_shape[0] > 0 && x_shape[1..] == [5, 64, 64],
                "expected x [B,5,64,64], got {x_shape:?}"
            );
            let batch = x_shape[0];
            let x = file::floats(&data, "x", &[batch, 5, 64, 64])?;
            let cond = file::floats(&data, "condition", &[batch, 58])?;
            let angle_view = data.tensor("angle").context("missing angle")?;
            let angles = match angle_view.shape() {
                [] | [1] => vec![file::floats(&data, "angle", angle_view.shape())?[0]; batch],
                [b] if *b == batch => file::floats(&data, "angle", &[batch])?,
                other => anyhow::bail!("angle: expected scalar, [1], or [{batch}], got {other:?}"),
            };
            let expected = if data.tensor("expected").is_ok() {
                Some(file::floats(&data, "expected", &[batch, 5, 64, 64])?)
            } else {
                None
            };
            let inputs = model.upload_with_angles(x, &angles, cond)?;
            model.sync()?;
            let mut captured =
                graph.then(|| burn::tensor::capture(&device, || model.forward(inputs.clone())));
            if let Some(g) = &captured {
                ensure!(g.is_hardware(), "CUDA graph capture failed");
                g.output().as_ref().map_err(|e| anyhow::anyhow!("{e}"))?;
            }
            let mut pass = || -> Result<_> {
                let start = Instant::now();
                let y = if let Some(g) = &mut captured {
                    // SAFETY: single thread and stream, fixed inputs, weights and graph
                    // output alive through every sync. No reads until the final sync.
                    unsafe { g.replay() }.as_ref().unwrap().clone()
                } else {
                    model.forward(inputs.clone())?
                };
                model.sync()?;
                Ok((y, elapsed(start)))
            };
            let (mut y, first_ms) = pass()?;
            for _ in 0..warmup {
                drop(pass()?);
            }
            let mut times = Vec::with_capacity(runs);
            for _ in 0..runs {
                let (out, ms) = pass()?;
                times.push(ms);
                y = out;
            }
            let values = BaseModel::read(y)?;
            if let Some(out) = output {
                file::save_named(&out, "pred", &[batch, 5, 64, 64], &values)?;
            }
            let error = expected.map(|reference| {
                let mut sum = 0.0_f64;
                let mut max = 0.0_f64;
                for (a, b) in reference.iter().zip(&values) {
                    let d = (a - b).abs() as f64;
                    sum += d;
                    if d > max {
                        max = d;
                    }
                }
                json!({"mae": sum / values.len() as f64, "max": max})
            });
            let (p50, p95, per_win, win_s) = if runs > 0 {
                let mut sorted = times.clone();
                sorted.sort_by(f64::total_cmp);
                let p50 = (sorted[(runs - 1) / 2] + sorted[runs / 2]) / 2.;
                let p95 = sorted[(95 * runs).div_ceil(100) - 1];
                (
                    Some(p50),
                    Some(p95),
                    Some(p50 / batch as f64),
                    Some(1000. * batch as f64 / p50),
                )
            } else {
                (None, None, None, None)
            };
            let arch = model.arch();
            println!(
                "{}",
                json!({
                    "backend": "burn",
                    "edm_kernel": matches!(args.device, Backend::Cpu).then_some(kernels.base),
                    "device": format!("{:?}", args.device),
                    "dtype": format!("{:?}", args.dtype).to_lowercase(),
                    "graph": graph,
                    "arch": {
                        "model_channels": arch.model_channels,
                        "level_channels": arch.level_channels,
                        "layers_per_block": arch.layers_per_block,
                        "total_blocks": arch.total_blocks,
                    },
                    "batch": batch,
                    "warmup": warmup,
                    "init_ms": init_ms,
                    "first_ms": first_ms,
                    "times_ms": times,
                    "p50_ms": p50,
                    "p95_ms": p95,
                    "per_win_ms": per_win,
                    "windows_per_s": win_s,
                    "error": error,
                })
            );
            return Ok(());
        }
        Mode::Coarse {
            input,
            output,
            graph,
            warmup,
            batch,
            runs,
        } => {
            let weights = require_weights(args.weights)?;
            ensure!(
                !graph || !matches!(args.device, Backend::Cpu),
                "graph requires CUDA"
            );
            ensure!(batch > 0, "batch must be >= 1");
            ensure!(
                output != input && output != weights,
                "refusing to overwrite inputs"
            );
            let model = Coarse::load_with_kernel(&weights, device.clone(), dtype, kernels.coarse)?;
            let bytes = std::fs::read(&input).with_context(|| input.display().to_string())?;
            let data = SafeTensors::deserialize(&bytes)?;
            let noise_one = file::floats(&data, "noise", &[1, 6, 64, 64])?;
            let cond_one = file::floats(&data, "condition", &[1, 5, 64, 64])?;
            let label_one: [f32; 5] = file::floats(&data, "labels", &[5])?.try_into().unwrap();
            let mut noise = Vec::with_capacity(batch * noise_one.len());
            let mut cond = Vec::with_capacity(batch * cond_one.len());
            for _ in 0..batch {
                noise.extend_from_slice(&noise_one);
                cond.extend_from_slice(&cond_one);
            }
            let labels = vec![label_one; batch];
            let inputs = model.upload_batch(noise, cond, &labels)?;
            device.sync()?;
            let init_ms = elapsed(started);
            let mut captured =
                graph.then(|| burn::tensor::capture(&device, || model.forward(inputs.clone())));
            if let Some(g) = &captured {
                ensure!(g.is_hardware(), "CUDA graph capture failed");
                g.output().as_ref().map_err(|e| anyhow::anyhow!("{e}"))?;
            }
            let mut pass = || -> Result<_> {
                let start = Instant::now();
                let y = if let Some(g) = &mut captured {
                    // SAFETY: single thread and stream, fixed inputs, weights and graph
                    // output alive through every sync. No reads until the final sync.
                    unsafe { g.replay() }.as_ref().unwrap().clone()
                } else {
                    model.forward(inputs.clone())?
                };
                device.sync()?;
                Ok((y, elapsed(start)))
            };
            let (mut y, first_ms) = pass()?;
            for _ in 0..warmup {
                drop(pass()?);
            }
            let mut times = Vec::with_capacity(runs);
            for _ in 0..runs {
                let (out, ms) = pass()?;
                times.push(ms);
                y = out;
            }
            let values = y.try_into_vec_as::<f32>()?;
            ensure!(
                values.iter().all(|v| v.is_finite()),
                "non-finite Coarse result"
            );
            file::save_named(&output, "sample", &[batch, 6, 64, 64], &values)?;
            let p50 = if runs > 0 {
                let mut sorted = times.clone();
                sorted.sort_by(f64::total_cmp);
                Some((sorted[(runs - 1) / 2] + sorted[runs / 2]) / 2.)
            } else {
                None
            };
            println!(
                "{}",
                json!({
                    "edm_kernel": matches!(args.device, Backend::Cpu).then_some(kernels.coarse),
                    "init_ms": init_ms,
                    "first_ms": first_ms,
                    "times_ms": times,
                    "batch": batch,
                    "graph": graph,
                    "p50_ms": p50,
                    "per_win_ms": p50.map(|v| v / batch as f64),
                })
            );
            return Ok(());
        }
        Mode::Decode { inputs, output } => (inputs, Some(output), 0, 0, false, None),
        Mode::Bench {
            cpu_kernel,
            inputs,
            output,
            warmup,
            runs,
            graph,
        } => {
            ensure!(runs > 0, "use at least one measured pass");
            ensure!(
                !graph || !matches!(args.device, Backend::Cpu),
                "graph requires CUDA"
            );
            ensure!(
                cpu_kernel.is_none() || matches!(args.device, Backend::Cpu),
                "--cpu-kernel requires --device cpu"
            );
            (inputs, output, warmup, runs, graph, cpu_kernel)
        }
        #[cfg(feature = "http")]
        Mode::Serve(opts) => {
            let (decoder_path, coarse_path, base_path) =
                opts.resolve_weights(args.weights.as_deref())?;
            let model = Decoder::load(&decoder_path, device.clone(), dtype)?;
            let coarse =
                Coarse::load_with_kernel(&coarse_path, device.clone(), dtype, kernels.coarse)?;
            let base = BaseModel::load_with_kernel(&base_path, device, dtype, kernels.base)?;
            model.sync()?;
            return http::serve(
                opts,
                model,
                coarse,
                base,
                &decoder_path,
                &coarse_path,
                &base_path,
                args.device,
                args.dtype,
                kernels,
            );
        }
        #[cfg(feature = "http")]
        Mode::Managed(opts) => {
            let weights = require_weights(args.weights)?;
            let coarse_path = opts.coarse_path();
            let base_path = http::resolve_base_weights(opts.base_weights.as_deref());
            let decoder = Decoder::load(&weights, device.clone(), dtype)?;
            let coarse =
                Coarse::load_with_kernel(&coarse_path, device.clone(), dtype, kernels.coarse)?;
            let base = BaseModel::load_with_kernel(&base_path, device, dtype, kernels.base)?;
            decoder.sync()?;
            return http::managed(
                opts,
                decoder,
                coarse,
                base,
                &weights,
                &coarse_path,
                &base_path,
                args.device,
                kernels,
            );
        }
    };

    let weights = require_weights(args.weights)?;
    let model = match cpu_kernel {
        Some(kernel) => Decoder::load_cpu(&weights, kernel)?,
        None => Decoder::load(&weights, device.clone(), dtype)?,
    };
    model.sync()?;
    let init_ms = elapsed(started);
    let batch = paths.len();
    let (mut z, mut noise) = (Vec::new(), Vec::new());
    let mut references = Vec::new();
    for path in &paths {
        let data = std::fs::read(path).with_context(|| path.display().to_string())?;
        let file = SafeTensors::deserialize(&data)?;
        z.extend(file::floats(&file, "z", &[1, 4, 64, 64])?);
        noise.extend(file::floats(&file, "noise", &[1, 1, 512, 512])?);
        if runs > 0 {
            references.push(file::floats(&file, "expected", &[1, 1, 512, 512])?);
        }
    }
    let inputs = model.upload(z, noise)?;
    model.sync()?;
    let mut captured =
        graph.then(|| burn::tensor::capture(&device, || model.forward(inputs.clone())));
    if let Some(g) = &captured {
        ensure!(g.is_hardware(), "CUDA graph capture failed");
        g.output().as_ref().map_err(|e| anyhow::anyhow!("{e}"))?;
    }
    let mut pass = || -> Result<_> {
        let start = Instant::now();
        let y = if let Some(g) = &mut captured {
            // SAFETY: single thread and stream, fixed inputs, weights and graph
            // output alive through every sync. No reads until the final sync.
            unsafe { g.replay() }.as_ref().unwrap().clone()
        } else {
            model.forward(inputs.clone())?
        };
        model.sync()?;
        Ok((y, elapsed(start)))
    };
    let (mut y, first_ms) = pass()?;
    for _ in 0..warmup {
        drop(pass()?);
    }
    let mut times = Vec::new();
    for _ in 0..runs {
        let (out, ms) = pass()?;
        times.push(ms);
        y = out;
    }
    let values = Decoder::read(y)?;
    if let Some(path) = output {
        ensure!(
            path != weights && !paths.contains(&path),
            "refusing to overwrite inputs"
        );
        file::save(&path, &[batch, 1, 512, 512], &values)?;
    }
    if runs > 0 {
        let mut errors = Vec::new();
        for (reference, actual) in references.iter().zip(values.chunks(512 * 512)) {
            let delta = reference
                .iter()
                .zip(actual)
                .map(|(a, b)| (a - b).abs() as f64);
            let mae = delta.clone().sum::<f64>() / actual.len() as f64;
            let max = delta.fold(0., f64::max);
            errors.push(json!({"mae":mae,"max":max}));
        }
        let mut sorted = times.clone();
        sorted.sort_by(f64::total_cmp);
        let p50 = (sorted[(runs - 1) / 2] + sorted[runs / 2]) / 2.;
        let p95 = sorted[(95 * runs).div_ceil(100) - 1];
        let kernel = matches!(args.device, Backend::Cpu).then(|| {
            format!("{:?}", cpu_kernel.unwrap_or_else(CpuKernel::preferred)).to_lowercase()
        });
        println!(
            "{}",
            json!({"backend":"burn","device":format!("{:?}",args.device),"graph":graph,
            "cpu_kernel":kernel,
            "dtype":format!("{:?}",args.dtype).to_lowercase(),"batch":batch,"warmup":warmup,
            "init_ms":init_ms,"first_ms":first_ms,"times_ms":times,"p50_ms":p50,"p95_ms":p95,
            "windows_per_s":1000.*batch as f64/p50,"errors":errors})
        );
    }
    Ok(())
}

fn elapsed(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.
}
