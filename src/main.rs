use anyhow::{Context, Result, ensure};
use burn::tensor::{Device, FloatDType};
use clap::{Parser, Subcommand, ValueEnum};
use oxi_runner::{Stage, coarse::Coarse, decoder::Decoder, file};
use safetensors::SafeTensors;
use serde_json::json;
use std::{path::PathBuf, time::Instant};

#[cfg(feature = "http")]
mod http;
#[cfg(feature = "http")]
mod peer;

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Backend {
    Cpu,
    #[cfg(feature = "cuda")]
    Cuda,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Precision {
    Fp32,
    Fp16,
}

#[derive(Parser)]
#[command(version, about = "Terrain Diffusion 30 m • Oxidation")]
struct Args {
    #[arg(long)]
    weights: PathBuf,
    #[arg(long, value_enum, default_value = "cpu")]
    device: Backend,
    #[arg(long, value_enum, default_value = "fp32")]
    dtype: Precision,
    #[command(subcommand)]
    command: Mode,
}

#[derive(Subcommand)]
enum Mode {
    /// Sample a normalized 6-channel Coarse window from the original weights.
    Coarse {
        input: PathBuf,
        #[arg(long)]
        output: PathBuf,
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
    /// Terrain Diffusion compatible HTTP with a persistent Latent worker.
    #[cfg(feature = "http")]
    Serve(http::Options),
    /// Oxidation-owned worker with a private Base and watershed process.
    #[cfg(feature = "http")]
    Managed {
        #[arg(long)]
        seed: u64,
        #[arg(last = true, required = true)]
        planner: Vec<std::ffi::OsString>,
    },
}

fn main() -> Result<()> {
    let args = Args::parse();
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
    let (paths, output, warmup, runs, graph) = match args.command {
        Mode::Coarse {
            input,
            output,
            runs,
        } => {
            ensure!(
                output != input && output != args.weights,
                "refusing to overwrite inputs"
            );
            let model = Coarse::load(&args.weights, device.clone(), dtype)?;
            let bytes = std::fs::read(&input).with_context(|| input.display().to_string())?;
            let data = SafeTensors::deserialize(&bytes)?;
            let inputs = model.upload(
                file::floats(&data, "noise", &[1, 6, 64, 64])?,
                file::floats(&data, "condition", &[1, 5, 64, 64])?,
                file::floats(&data, "labels", &[5])?.try_into().unwrap(),
            )?;
            device.sync()?;
            let init_ms = elapsed(started);
            let start = Instant::now();
            let mut y = model.forward(inputs.clone())?;
            device.sync()?;
            let first_ms = elapsed(start);
            let mut times = Vec::new();
            for _ in 0..runs {
                let start = Instant::now();
                y = model.forward(inputs.clone())?;
                device.sync()?;
                times.push(elapsed(start));
            }
            let values = y.try_into_vec_as::<f32>()?;
            ensure!(
                values.iter().all(|v| v.is_finite()),
                "non-finite Coarse result"
            );
            file::save_named(&output, "sample", &[1, 6, 64, 64], &values)?;
            println!(
                "{}",
                json!({"init_ms":init_ms, "first_ms":first_ms, "times_ms":times})
            );
            return Ok(());
        }
        Mode::Decode { inputs, output } => (inputs, Some(output), 0, 0, false),
        Mode::Bench {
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
            (inputs, output, warmup, runs, graph)
        }
        #[cfg(feature = "http")]
        Mode::Serve(opts) => {
            let model = Decoder::load(&args.weights, device.clone(), dtype)?;
            let coarse = Coarse::load(&opts.coarse_path()?, device, dtype)?;
            model.sync()?;
            return http::serve(opts, model, coarse, args.device);
        }
        #[cfg(feature = "http")]
        Mode::Managed { seed, planner } => {
            let decoder = Decoder::load(&args.weights, device.clone(), dtype)?;
            let coarse = Coarse::load(std::path::Path::new(peer::COARSE), device, dtype)?;
            decoder.sync()?;
            return peer::managed(seed, planner, decoder, coarse, &args.weights, args.device);
        }
    };

    let model = Decoder::load(&args.weights, device.clone(), dtype)?;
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
            path != args.weights && !paths.contains(&path),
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
        println!(
            "{}",
            json!({"backend":"burn","device":format!("{:?}",args.device),"graph":graph,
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
