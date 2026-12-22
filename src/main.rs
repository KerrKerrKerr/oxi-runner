use anyhow::{Context, Result, ensure};
use burn::tensor::{Device, FloatDType};
use clap::{Parser, Subcommand, ValueEnum};
use oxi_runner::{Stage, decoder::Decoder, file};
use safetensors::SafeTensors;
use serde_json::json;
use std::{path::PathBuf, time::Instant};

#[cfg(feature = "http")]
mod http;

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
#[command(version, about = "Terrain Diffusion • Proposed decoder")]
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
    /// Terrain Diffusion compatible HTTP with a persistent Coarse/Latent worker.
    #[cfg(feature = "http")]
    Serve(http::Options),
}

fn main() -> Result<()> {
    let args = Args::parse();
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
    let model = Decoder::load(&args.weights, device.clone(), dtype)?;
    model.sync()?;
    let init_ms = elapsed(started);
    let (paths, output, warmup, runs, graph) = match args.command {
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
        Mode::Serve(opts) => return http::serve(opts, model, args.device),
    };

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
