//! Disk tile cache and `manifest.json` management for managed `diffusion-v2` worlds.
//! Keeps exact wire/manifest compatibility with Oxidation's `cache_only::CacheRecipe`.
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

pub const MAX_LAKE_METADATA: usize = 98_304;

pub fn valid_tile_size(size: usize, pixels: usize, rivers: bool, lakes: bool) -> bool {
    let base = pixels * if rivers { 20 } else { 18 };
    if lakes {
        base < size && size <= base + MAX_LAKE_METADATA
    } else {
        size == base
    }
}

/// SHA-256 recipe identity over executable, weights, and `OXI_TILES`.
pub fn weights_recipe(
    decoder_weights: &Path,
    coarse_weights: &Path,
    base_weights: &Path,
) -> Result<String> {
    let mut hash = Sha256::new();
    let exe = std::env::current_exe().context("resolve oxi-runner exe")?;
    for path in [exe.as_path(), decoder_weights, coarse_weights, base_weights] {
        let mut f = File::open(path).with_context(|| path.display().to_string())?;
        hash.update(f.metadata()?.len().to_le_bytes());
        std::io::copy(&mut f, &mut hash)?;
    }
    hash.update(format!("OXI_TILES={:?}", std::env::var_os("OXI_TILES")).as_bytes());
    Ok(format!("{:x}", hash.finalize()))
}

pub struct CacheSpec {
    pub edm_kernels: oxi_runner::EdmKernels,
    pub root: PathBuf,
    pub seed: u64,
    pub model: String,
    pub scale: u32,
    pub bpp_str: String,
    pub vmpb_str: String,
    pub device: String,
    pub dtype: String,
    pub noise: String,
    pub plains_bias: u8,
    pub recipe_hash: String,
    pub planner_fingerprint: String,
    pub settings: BTreeMap<String, String>,
}

pub struct TileCache {
    dir: PathBuf,
    plan_dir: PathBuf,
    manifest: Value,
    manifest_confirmed: bool,
}

impl TileCache {
    pub fn new(spec: CacheSpec) -> Self {
        let backend_id = (spec.device == "cuda").then_some("burn-cubecl-cuda");
        let mut h = Sha256::new();
        // The same portable executable can pick different FP32 reduction
        // orders on two hosts. Keep their cached tiles and plans separate.
        if spec.device == "cpu" {
            h.update(format!(
                "decoder={:?};coarse={:?};base={:?}",
                oxi_runner::decoder::CpuKernel::preferred(),
                spec.edm_kernels.coarse,
                spec.edm_kernels.base
            ));
        }
        let sig_input = json!({
            "tile_format": "terrain-tile-v2",
            "model": spec.model,
            "seed": spec.seed,
            "device": spec.device,
            "dtype": spec.dtype,
            "runtime": "oxi-runner",
            "backend_id": backend_id,
            "planner": "continental-v2",
            "bpp": spec.bpp_str,
            "vmpb": spec.vmpb_str,
            "noise": spec.noise,
            "plains_bias": spec.plains_bias,
            "recipe": spec.recipe_hash,
            "planner_fingerprint": spec.planner_fingerprint,
            "settings": spec.settings,
        });
        h.update(sig_input.to_string().as_bytes());
        let signature = format!("{:x}", h.finalize());
        let dir = spec.root.join(&signature[..24]);
        let plan_dir = dir.join("continents");

        let mut settings_obj = Map::new();
        for (k, v) in spec.settings {
            settings_obj.insert(k, Value::String(v));
        }
        let manifest = json!({
            "version": 1,
            "tile_format": "terrain-tile-v2",
            "signature": signature,
            "seed": spec.seed,
            "model": spec.model,
            "native_resolution": 30,
            "scale": spec.scale,
            "blocks_per_pixel": spec.bpp_str,
            "vertical_metres_per_block": spec.vmpb_str,
            "planner": "continental-v2",
            "noise": spec.noise,
            "plains_bias": spec.plains_bias,
            "settings": Value::Object(settings_obj),
            "producer": {
                "device": spec.device,
                "dtype": spec.dtype,
                "runtime": "oxi-runner",
                "gpu": if spec.device == "cuda" { Value::String("cuda".into()) } else { Value::Null },
                "cuda": backend_id.map(|s| Value::String(s.into())).unwrap_or(Value::Null),
            },
        });
        Self {
            dir,
            plan_dir,
            manifest,
            manifest_confirmed: false,
        }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn plan_dir(&self) -> &Path {
        &self.plan_dir
    }

    pub fn overview_dir(&self) -> PathBuf {
        self.dir.join("overviews")
    }

    pub fn windows_dir(&self) -> PathBuf {
        self.dir.join("windows")
    }

    pub fn tile_path(&self, i1: i32, j1: i32, i2: i32, j2: i32) -> PathBuf {
        self.dir.join(format!("{i1}_{j1}_{i2}_{j2}.tile"))
    }

    pub fn ensure_manifest(&mut self, create: bool) -> Result<()> {
        if self.manifest_confirmed {
            return Ok(());
        }
        let path = self.dir.join("manifest.json");
        let existing = match fs::read(&path) {
            Ok(bytes) => Some(bytes),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => return Err(e).with_context(|| path.display().to_string()),
        };
        let raw = match existing {
            Some(bytes) => bytes,
            None => {
                if !create {
                    return Ok(());
                }
                let body = format!("{}\n", serde_json::to_string_pretty(&self.manifest)?);
                let _ = store_file_atomic(&path, body.as_bytes(), false);
                fs::read(&path).with_context(|| path.display().to_string())?
            }
        };
        let found: Value =
            serde_json::from_slice(&raw).with_context(|| format!("parse {}", path.display()))?;
        ensure!(
            found == self.manifest,
            "diffusion cache recipe does not match {}",
            path.display()
        );
        self.manifest_confirmed = true;
        Ok(())
    }

    /// Look up a cached tile. For `pregen`, returns only the lake JSON trailer (`expected..`).
    pub fn get_tile(
        &self,
        i1: i32,
        j1: i32,
        i2: i32,
        j2: i32,
        pixels: usize,
        pregen: bool,
    ) -> Result<Option<Vec<u8>>> {
        let path = self.tile_path(i1, j1, i2, j2);
        let meta = match fs::metadata(&path) {
            Ok(m) => m,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(_) if !pregen => return Ok(None),
            Err(e) => return Err(e).with_context(|| path.display().to_string()),
        };
        if !valid_tile_size(meta.len() as usize, pixels, true, true) {
            return Ok(None);
        }
        if pregen {
            let expected = (pixels * 20) as u64;
            let mut f = File::open(&path)?;
            f.seek(SeekFrom::Start(expected))?;
            let mut trailer = Vec::new();
            f.take((MAX_LAKE_METADATA + 1) as u64)
                .read_to_end(&mut trailer)?;
            return Ok(Some(trailer));
        }
        match fs::read(&path) {
            Ok(body) if valid_tile_size(body.len(), pixels, true, true) => Ok(Some(body)),
            Ok(_) => Ok(None),
            Err(_) => Ok(None),
        }
    }

    pub fn put_tile(&self, i1: i32, j1: i32, i2: i32, j2: i32, body: &[u8]) -> Result<()> {
        let path = self.tile_path(i1, j1, i2, j2);
        store_file_atomic(&path, body, true)
    }
}

/// Collect the deterministic worker settings that participate in the tile cache signature.
pub fn collect_env_settings() -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for (k, v) in std::env::vars() {
        if k.starts_with("VS_TERRAIN_DIFFUSION_INLAND_")
            || k.starts_with("VS_TERRAIN_DIFFUSION_RIVER_")
            || matches!(
                k.as_str(),
                "VS_TERRAIN_DIFFUSION_LATENT_BS" | "VS_TERRAIN_DIFFUSION_DECODER_BS"
            )
        {
            map.insert(k, v);
        }
    }
    map
}

fn store_file_atomic(path: &Path, body: &[u8], overwrite: bool) -> Result<()> {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_file_name(format!(
        ".tmp-{}-{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let res = (|| -> Result<()> {
        let mut f = File::create(&tmp)?;
        f.write_all(body)?;
        f.flush()?;
        drop(f);
        if overwrite {
            fs::rename(&tmp, path)?;
        } else if let Err(e) = fs::hard_link(&tmp, path)
            && e.kind() != std::io::ErrorKind::AlreadyExists
        {
            bail!(e);
        }
        Ok(())
    })();
    let _ = fs::remove_file(&tmp);
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    include!("tile_cache_test.rs");

    fn test_spec(root: PathBuf) -> CacheSpec {
        CacheSpec {
            edm_kernels: oxi_runner::EdmKernels::both(oxi_runner::EdmKernel::Matmul),
            root,
            seed: 42,
            model: "xandergos/terrain-diffusion-30m".into(),
            scale: 1,
            bpp_str: "2.727272727272727".into(),
            vmpb_str: "5.5".into(),
            device: "cpu".into(),
            dtype: "fp32".into(),
            noise: "tectonic".into(),
            plains_bias: 50,
            recipe_hash: "deadbeef".into(),
            planner_fingerprint: "abc".into(),
            settings: BTreeMap::new(),
        }
    }

    #[test]
    fn valid_tile_size_matches_contract() {
        let px = 256;
        assert!(valid_tile_size(px * 18, px, false, false));
        assert!(!valid_tile_size(px * 18 + 1, px, false, false));
        assert!(!valid_tile_size(px * 20, px, true, true));
        assert!(valid_tile_size(px * 20 + 2, px, true, true));
        assert!(valid_tile_size(px * 20 + MAX_LAKE_METADATA, px, true, true));
        assert!(!valid_tile_size(px * 20 + MAX_LAKE_METADATA + 1, px, true, true));
    }

    #[test]
    fn manifest_round_trip_and_tile_cache() {
        let root = std::env::temp_dir().join(format!("oxi-tile-cache-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let mut cache = TileCache::new(test_spec(root.clone()));
        // create=false on missing manifest is a no-op
        cache.ensure_manifest(false).unwrap();
        assert!(!cache.dir().join("manifest.json").exists());
        // create=true writes manifest and confirms
        cache.ensure_manifest(true).unwrap();
        assert!(cache.dir().join("manifest.json").exists());
        // Re-opening with identical spec succeeds
        let mut cache2 = TileCache::new(test_spec(root.clone()));
        cache2.ensure_manifest(false).unwrap();
        // Store and retrieve tile + pregen trailer
        let pixels = 4;
        let mut body = vec![0u8; pixels * 20];
        body.extend_from_slice(b"[{\"id\":1}]");
        cache.put_tile(0, 0, 2, 2, &body).unwrap();
        assert_eq!(cache.get_tile(0, 0, 2, 2, pixels, false).unwrap(), Some(body));
        assert_eq!(
            cache.get_tile(0, 0, 2, 2, pixels, true).unwrap(),
            Some(b"[{\"id\":1}]".to_vec())
        );
        let _ = fs::remove_dir_all(&root);
    }
}
