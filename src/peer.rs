//! Base IPC. In managed mode the same process also runs the existing Python
//! watershed planner. Its requests and our Base callbacks are strictly nested.
use super::Backend;
use anyhow::{Context, Result, bail, ensure};
use oxi_runner::{
    coarse::Coarse,
    decoder::Decoder,
    file,
    pipeline::{Base, Grid, Rect, Settings, Timings, World},
};
use sha2::{Digest, Sha256};
use std::{
    ffi::OsString,
    fs::File,
    io::{BufRead, BufReader, Read, Write},
    path::Path,
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
    time::{Duration, Instant},
};

pub const COARSE: &str = "model-30m/coarse_model/diffusion_pytorch_model.safetensors";
pub const SCRIPT: &str = include_str!("../tools/base.py");

pub struct Peer {
    child: Child,
    tx: ChildStdin,
    rx: BufReader<ChildStdout>,
}

impl Drop for Peer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Peer {
    pub fn spawn(
        cmd: &mut Command,
        decoder: Decoder,
        coarse: Coarse,
        seed: u64,
        bpp: Option<f64>,
        bias: u8,
        cache_mb: usize,
    ) -> Result<World<Self>> {
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::process::CommandExt;
            let parent = std::process::id() as libc::pid_t;
            // SAFETY: only async-signal-safe syscalls between fork and exec.
            unsafe {
                cmd.pre_exec(move || {
                    if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) == -1 {
                        return Err(std::io::Error::last_os_error());
                    }
                    if libc::getppid() != parent {
                        return Err(std::io::Error::from_raw_os_error(libc::ESRCH));
                    }
                    Ok(())
                });
            }
        }
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .context("launch Base")?;
        let mut peer = Self {
            tx: child.stdin.take().unwrap(),
            rx: BufReader::new(child.stdout.take().unwrap()),
            child,
        };
        let mut ready = [0; 6];
        peer.rx
            .read_exact(&mut ready)
            .context("Base handshake failed")?;
        ensure!(&ready[..4] == b"OXI3", "wrong Base protocol");
        let config = Settings {
            seed,
            tectonic_bpp: bpp,
            plains_bias: bias,
            latent_batch: ready[4] as usize,
            decoder_batch: ready[5] as usize,
            cache_mb,
        };
        eprintln!(
            "worldgen: oxi-runner Rust 30m seed={seed} tectonic_bpp={bpp:?} plains={bias} cache={cache_mb} MiB Base batch={} decoder batch={}",
            config.latent_batch, config.decoder_batch
        );
        World::new(coarse, decoder, peer, Path::new(""), config)
    }

    pub fn exited(&mut self) -> Result<bool> {
        Ok(self.child.try_wait()?.is_some())
    }

    fn floats(&mut self, len: usize) -> Result<Vec<f32>> {
        let mut bytes = vec![0; len * 4];
        self.rx.read_exact(&mut bytes)?;
        file::decode(&bytes)
    }

    fn read<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut data = [0; N];
        self.rx.read_exact(&mut data)?;
        Ok(data)
    }

    fn rect(&mut self) -> Result<Rect> {
        let mut bounds = [0; 4];
        for value in &mut bounds {
            *value = i32::from_le_bytes(self.read()?);
        }
        let [i, j, end_i, end_j] = bounds;
        Rect::checked(i, j, end_i, end_j)
    }

    fn reply(&mut self, counts: [u64; 3], grids: &[Grid]) -> Result<()> {
        self.tx.write_all(b"G")?;
        for n in counts {
            self.tx.write_all(&n.to_le_bytes())?;
        }
        for grid in grids {
            ensure!(
                grid.data.iter().all(|v| v.is_finite()),
                "non-finite terrain result"
            );
            for chunk in grid.data.chunks(16384) {
                self.tx.write_all(&file::encode(chunk))?;
            }
        }
        Ok(())
    }
}

impl Base for Peer {
    fn predict(&mut self, x: &[f32], angle: f32, condition: &[f32]) -> Result<Vec<f32>> {
        let n = condition.len() / 58;
        ensure!(
            (1..=32).contains(&n) && n * 58 == condition.len() && x.len() == n * 5 * 4096,
            "invalid Base batch"
        );
        self.tx.write_all(&[b'B', n as u8])?;
        self.tx.write_all(&angle.to_le_bytes())?;
        self.tx.write_all(&file::encode(condition))?;
        self.tx.write_all(&file::encode(x))?;
        self.floats(x.len())
    }
}

fn timing_line(
    world: &World<Peer>,
    previous: &Timings,
    previous_counts: [u64; 3],
    requests: [u64; 8],
) -> String {
    let counts = std::array::from_fn(|i| world.counts[i] - previous_counts[i]);
    format!(
        "worldgen: timing requests(C={},L={},E={},K={},T={},F={},D={},P={}) {}",
        requests[0],
        requests[1],
        requests[2],
        requests[3],
        requests[4],
        requests[5],
        requests[6],
        requests[7],
        world.timings().summary(previous, counts),
    )
}

fn recipe(weights: &Path) -> Result<String> {
    // Namespace disk plans by actual executable and checkpoint contents.
    let mut hash = Sha256::new();
    let exe = std::env::current_exe()?;
    for path in [
        exe.as_path(),
        weights,
        Path::new(COARSE),
        Path::new("model-30m/base_model/diffusion_pytorch_model.safetensors"),
        Path::new("model-30m/base_model/config.json"),
    ] {
        let mut input = File::open(path).with_context(|| path.display().to_string())?;
        hash.update(input.metadata()?.len().to_le_bytes());
        std::io::copy(&mut input, &mut hash)?;
    }
    // The tile partition changes kernel selection (and FP16 rounding), so it
    // is part of the recipe identity even though the executable is hashed too.
    hash.update(format!("OXI_TILES={:?}", std::env::var_os("OXI_TILES")).as_bytes());
    Ok(format!("{:x}", hash.finalize()))
}

pub fn managed(
    seed: u64,
    planner: Vec<OsString>,
    decoder: Decoder,
    coarse: Coarse,
    weights: &Path,
    backend: Backend,
) -> Result<()> {
    let mut cmd = Command::new(&planner[0]);
    cmd.args(&planner[1..])
        .env("OXI_BASE_SRC", SCRIPT)
        .env("OXI_RECIPE", recipe(weights)?);
    let bpp = match std::env::var("VS_TERRAIN_DIFFUSION_NOISE")
        .as_deref()
        .unwrap_or("tectonic")
    {
        "perlin" => None,
        "tectonic" => {
            let scale = std::env::var("VS_TERRAIN_DIFFUSION_TECTONICS_BPP")?.parse::<f64>()?;
            ensure!(scale.is_finite() && scale > 0., "invalid tectonic scale");
            Some(scale)
        }
        _ => bail!("unknown terrain noise"),
    };
    let bias = std::env::var("VS_TERRAIN_DIFFUSION_PLAINS_BIAS")?.parse()?;
    let default_cache = if matches!(backend, Backend::Cpu) {
        256
    } else {
        512
    };
    let cache = std::env::var("VS_TERRAIN_DIFFUSION_CACHE_SIZE")
        .ok()
        .map(|s| s.trim_end_matches('M').parse())
        .transpose()?
        .unwrap_or(default_cache);
    let mut world = Peer::spawn(&mut cmd, decoder, coarse, seed, bpp, bias, cache)?;
    let mut ready = false;
    let mut timing_started = Instant::now();
    let mut timing_previous = world.timings();
    let mut timing_counts = world.counts;
    let mut timing_requests = [0u64; 8];
    loop {
        // A finite planner (e.g. a reference comparison) may exit between
        // requests. EOF inside any frame is always an error.
        let mut tag = [0];
        if world.base.rx.read(&mut tag)? == 0 {
            if timing_requests.iter().sum::<u64>() > 0 {
                eprintln!(
                    "{}",
                    timing_line(&world, &timing_previous, timing_counts, timing_requests)
                );
            }
            let status = world.base.child.wait()?;
            ensure!(status.success(), "planner exited with {status}");
            return Ok(());
        }
        let [tag] = tag;
        match tag {
            b'P' if !ready => {
                let mut line = String::new();
                world.base.rx.read_line(&mut line)?;
                let port = line.trim().parse::<u16>()?;
                ensure!(port != 0, "invalid planner port");
                println!("{port}");
                std::io::stdout().flush()?;
                ready = true;
            }
            b'F' | b'D' => {
                let [n] = world.base.read()?;
                ensure!((1..=64).contains(&n), "invalid prefetch count");
                let rects = (0..n)
                    .map(|_| world.base.rect())
                    .collect::<Result<Vec<_>>>()?;
                ensure!(
                    rects.iter().all(|r| r.w <= 512 && r.h <= 512),
                    "oversize survey tile"
                );
                world.prefetch(tag == b'D', &rects)?;
                world.base.reply(world.counts, &[])?;
            }
            b'C' | b'L' | b'E' | b'K' | b'T' => {
                let r = world.base.rect()?;
                let grids = match tag {
                    b'C' => vec![world.coarse_field(r)?],
                    b'L' => vec![world.latent_elevation(r)?],
                    b'E' => vec![world.elevation(r)?],
                    b'K' => {
                        let input = Grid {
                            i: r.i,
                            j: r.j,
                            h: r.h,
                            w: r.w,
                            data: world.base.floats(r.h * r.w)?,
                        };
                        vec![world.climate(r, &input)?]
                    }
                    b'T' => {
                        let scale = u32::from_le_bytes(world.base.read()?);
                        let (e, c) = world.terrain(r, scale)?;
                        vec![e, c]
                    }
                    _ => unreachable!(),
                };
                world.base.reply(world.counts, &grids)?;
            }
            _ => bail!("unknown planner request {tag}"),
        }
        let slot = match tag {
            b'C' => 0,
            b'L' => 1,
            b'E' => 2,
            b'K' => 3,
            b'T' => 4,
            b'F' => 5,
            b'D' => 6,
            _ => 7,
        };
        timing_requests[slot] += 1;
        if timing_started.elapsed() >= Duration::from_secs(5) {
            eprintln!(
                "{}",
                timing_line(&world, &timing_previous, timing_counts, timing_requests)
            );
            timing_started = Instant::now();
            timing_previous = world.timings();
            timing_counts = world.counts;
            timing_requests = [0; 8];
        }
    }
}
