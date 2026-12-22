//! Serial requests preserve WorldPipeline's mutable seed and tile cache.
use super::Backend;
use anyhow::{Context, Result, bail, ensure};
use oxi_runner::{
    Stage,
    coarse::{CONDITION_LEN, Coarse, NOISE_LEN},
    decoder::{Decoder, PIXELS, Z_LEN},
    file,
};
use serde::Serialize;
use std::{
    io::{Cursor, Read, Write},
    path::PathBuf,
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
};
use tiny_http::{Header, Method, Response, Server};

#[derive(clap::Args)]
pub struct Options {
    #[arg(long, default_value_t = 8000)]
    port: u16,
    /// Path to the experiment's environment launcher (./run cpu|0 SCRIPT ...).
    #[arg(long)]
    launcher: PathBuf,
    /// Original 30 m Coarse SafeTensors (defaults to model-30m beside the launcher).
    #[arg(long)]
    coarse_weights: Option<PathBuf>,
    /// GPU id understood by the launcher; defaults to the decoder's first visible GPU.
    #[arg(long)]
    worker_device: Option<String>,
    #[arg(long, default_value_t = 12345)]
    seed: u64,
}

impl Options {
    pub fn coarse_path(&self) -> Result<PathBuf> {
        if let Some(path) = &self.coarse_weights {
            return Ok(path.clone());
        }
        let launcher = self.launcher.canonicalize().context("resolve launcher")?;
        Ok(launcher
            .parent()
            .context("missing launcher directory")?
            .join("model-30m/coarse_model/diffusion_pytorch_model.safetensors"))
    }
}

#[derive(Debug, Serialize)]
struct Query {
    i1: i32,
    j1: i32,
    i2: i32,
    j2: i32,
    scale: u32,
    seed: Option<u64>,
}

impl Query {
    fn parse(raw: &str) -> Result<Self> {
        let pairs: Vec<_> = form_urlencoded::parse(raw.as_bytes()).collect();
        let get = |k: &str| {
            pairs
                .iter()
                .find(|(name, _)| name == k)
                .map(|p| p.1.as_ref())
        };
        let coord = |k: &str| {
            get(k)
                .and_then(|v| v.parse().ok())
                .with_context(|| format!("Missing required query param '{k}'"))
        };
        let scale = get("scale")
            .and_then(|s| s.parse::<i64>().ok())
            .unwrap_or(1);
        ensure!(scale >= 1, "scale must be >= 1");
        ensure!(scale <= 64, "scale exceeds 64");
        let q = Self {
            i1: coord("i1")?,
            j1: coord("j1")?,
            i2: coord("i2")?,
            j2: coord("j2")?,
            scale: scale as u32,
            seed: get("seed")
                .and_then(|s| s.parse::<i128>().ok())
                .map(|n| n as u64),
        };
        ensure!(q.i2 > q.i1 && q.j2 > q.j1, "Expected i2>i1 and j2>j1");
        let (h, w) = q.shape();
        ensure!(
            h <= 4096 && w <= 4096 && h * w <= 4_194_304,
            "request exceeds tile limit"
        );
        Ok(q)
    }

    fn shape(&self) -> (usize, usize) {
        (
            self.i2.abs_diff(self.i1) as usize,
            self.j2.abs_diff(self.j1) as usize,
        )
    }
}

/// A future native pipeline can replace the adapter without changing routing.
trait Terrain {
    fn generate(&mut self, query: &Query) -> Result<Vec<u8>>;
}

struct Hybrid {
    child: Child,
    input: ChildStdin,
    output: ChildStdout,
    decoder: Decoder,
    coarse: Coarse,
}

impl Drop for Hybrid {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Hybrid {
    fn start(opts: &Options, decoder: Decoder, coarse: Coarse, backend: Backend) -> Result<Self> {
        let worker = match opts.worker_device.as_deref() {
            Some(id) => id.to_string(),
            None => match backend {
                Backend::Cpu => "cpu".to_owned(),
                #[cfg(feature = "cuda")]
                Backend::Cuda => {
                    let gpu = std::env::var("CUDA_VISIBLE_DEVICES").unwrap_or_default();
                    ensure!(
                        gpu.starts_with("GPU-") && !gpu.contains(','),
                        "isolate one GPU by UUID or set --worker-device"
                    );
                    gpu
                }
            },
        };
        // The experiment's launcher takes a numeric GPU index; a UUID is
        // forwarded inside the script to keep the same physical CUDA device.
        let mut child = Command::new(&opts.launcher)
            .arg(if worker.starts_with("GPU-") {
                "cpu"
            } else {
                &worker
            })
            .args([
                "-c",
                include_str!("../tools/upstream.py"),
                &worker,
                &opts.seed.to_string(),
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .context("start terrain worker")?;
        let input = child.stdin.take().unwrap();
        let output = child.stdout.take().unwrap();
        let mut model = Self {
            child,
            input,
            output,
            decoder,
            coarse,
        };
        let mut ready = [0; 4];
        model
            .output
            .read_exact(&mut ready)
            .context("terrain worker startup")?;
        ensure!(&ready == b"OXI2", "bad worker handshake");
        Ok(model)
    }

    fn values(&mut self, n: usize) -> Result<Vec<f32>> {
        let mut buf = vec![0; n * 4];
        self.output.read_exact(&mut buf)?;
        file::decode(&buf)
    }
}

impl Terrain for Hybrid {
    fn generate(&mut self, q: &Query) -> Result<Vec<u8>> {
        serde_json::to_writer(&mut self.input, q)?;
        self.input.write_all(b"\n")?;
        let (h, w) = q.shape();
        loop {
            let mut tag = [0; 1];
            self.output.read_exact(&mut tag)?;
            match tag[0] {
                b'C' => {
                    let noise = self.values(NOISE_LEN)?;
                    let condition = self.values(CONDITION_LEN)?;
                    let labels = self.values(5)?.try_into().unwrap();
                    let out = self
                        .coarse
                        .forward(self.coarse.upload(noise, condition, labels)?)?;
                    let sample = out.try_into_vec_as::<f32>()?;
                    ensure!(
                        sample.len() == NOISE_LEN && sample.iter().all(|v| v.is_finite()),
                        "bad Coarse output"
                    );
                    self.input.write_all(&file::encode(&sample))?;
                }
                b'D' => {
                    let z = self.values(Z_LEN)?;
                    let noise = self.values(PIXELS)?;
                    let out = self.decoder.forward(self.decoder.upload(z, noise)?)?;
                    self.input.write_all(&file::encode(&Decoder::read(out)?))?;
                }
                b'T' => {
                    let mut data = vec![0; h * w * 18];
                    self.output.read_exact(&mut data)?;
                    return Ok(data);
                }
                _ => bail!("unknown worker tag {:?}", tag),
            }
        }
    }
}

type Reply = Response<Cursor<Vec<u8>>>;

fn header(name: &str, value: &str) -> Header {
    Header::from_bytes(name, value).expect("constant header name and ASCII value")
}

fn json(code: u16, value: serde_json::Value) -> Reply {
    Response::from_string(value.to_string())
        .with_status_code(code)
        .with_header(header("Content-Type", "application/json"))
}

fn route(model: &mut impl Terrain, url: &str) -> Result<Reply> {
    let (path, raw) = url.split_once('?').unwrap_or((url, ""));
    match path {
        "/health" => Ok(json(200, serde_json::json!({"status":"ok"}))),
        "/terrain" => {
            let q = match Query::parse(raw) {
                Ok(q) => q,
                Err(e) => return Ok(json(400, serde_json::json!({"error":e.to_string()}))),
            };
            let (h, w) = q.shape();
            let payload = model.generate(&q)?;
            ensure!(payload.len() == h * w * 18, "bad terrain payload size");
            Ok(Response::from_data(payload)
                .with_header(header("Content-Type", "application/octet-stream"))
                .with_header(header("X-Height", &h.to_string()))
                .with_header(header("X-Width", &w.to_string())))
        }
        _ => Ok(json(404, serde_json::json!({"error":"not found"}))),
    }
}

pub fn serve(opts: Options, decoder: Decoder, coarse: Coarse, backend: Backend) -> Result<()> {
    let mut model = Hybrid::start(&opts, decoder, coarse, backend)?;
    let server = Server::http(("0.0.0.0", opts.port)).map_err(|e| anyhow::anyhow!("{e}"))?;
    eprintln!(
        "listening on {} (Rust Coarse and decoder + upstream Latent)",
        server.server_addr()
    );
    for request in server.incoming_requests() {
        if model.child.try_wait()?.is_some() {
            bail!("terrain worker exited");
        }
        let response = if request.method() != &Method::Get {
            json(405, serde_json::json!({"error":"GET required"}))
        } else {
            match route(&mut model, request.url()) {
                Ok(r) => r,
                Err(err) => {
                    // The pipe may be out of sync. Do not serve stale bytes.
                    let _ = request.respond(json(
                        503,
                        serde_json::json!({"error":"terrain worker failed"}),
                    ));
                    return Err(err);
                }
            }
        };
        if let Err(e) = request.respond(response) {
            eprintln!("client disconnected: {e}");
        }
    }
    Ok(())
}

#[cfg(test)]
include!("http_test.rs");
