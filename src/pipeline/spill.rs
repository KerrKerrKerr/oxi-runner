//! Private, seed-scoped backing for immutable f32 grids. Only the first eviction
//! writes data. The OS reclaims the unnamed file even on a killed managed worker.
use crate::tile_log::LayerCacheStats;
use anyhow::{Context, Result, ensure};
use lru::LruCache;
use std::{
    collections::HashMap,
    fs::File,
    io::{Read, Seek, SeekFrom, Write},
    num::NonZeroUsize,
    path::{Path, PathBuf},
    sync::Arc,
};

type Key = (i32, i32);

enum Location {
    Resident,
    // Coarse/Latent already have recipe-scoped backing. Verify on every reload.
    Persistent(u32),
    Scratch { offset: u64, crc: u32 },
}

/// Separate fixed-count LRUs for Gaussian inputs and reconstructed elevations.
/// A batch can pin returned Arcs while later lookups evict the same keys.
pub(crate) struct TileLru {
    ram: LruCache<Key, Arc<Vec<f32>>>,
    backing: Spill,
    len: usize,
    stats: LayerCacheStats,
}

impl TileLru {
    pub(crate) fn new(cap: usize, side: usize) -> Self {
        Self {
            ram: LruCache::new(NonZeroUsize::new(cap).unwrap()),
            backing: Spill::default(),
            len: side * side,
            stats: LayerCacheStats::default(),
        }
    }

    pub(crate) fn stats(&self) -> (LayerCacheStats, u64) {
        (self.stats, self.backing.bytes())
    }

    pub(crate) fn contains(&self, key: Key) -> bool {
        self.backing.contains(key)
    }

    fn admit(&mut self, key: Key, data: Arc<Vec<f32>>, dir: Option<&Path>) -> Result<()> {
        if self.ram.len() == self.ram.cap().get() {
            let (&old_key, old) = self.ram.peek_lru().unwrap();
            self.backing.evict(old_key, old, dir)?;
            self.stats.evictions += 1;
        }
        self.ram.put(key, data);
        self.stats.puts += 1;
        Ok(())
    }

    pub(crate) fn insert(
        &mut self,
        key: Key,
        data: Arc<Vec<f32>>,
        dir: Option<&Path>,
    ) -> Result<()> {
        ensure!(data.len() == self.len, "invalid grid dimensions at {key:?}");
        self.backing.register(key, None)?;
        self.stats.misses += 1;
        self.admit(key, data, dir)
    }

    pub(crate) fn lookup(
        &mut self,
        key: Key,
        dir: Option<&Path>,
    ) -> Result<Option<&Arc<Vec<f32>>>> {
        if !self.ram.contains(&key) {
            let Some(data) = self.backing.reload(key, self.len, || None)? else {
                return Ok(None);
            };
            self.admit(key, Arc::new(data), dir)?;
            self.stats.disk_hits += 1;
        }
        self.stats.hits += 1;
        Ok(self.ram.get(&key))
    }

    pub(crate) fn peek(&self, key: Key) -> &[f32] {
        self.ram.peek(&key).expect("just promoted or inserted")
    }
}

#[derive(Default)]
pub(crate) struct Spill {
    index: HashMap<Key, Location>,
    file: Option<File>,
    bytes: u64,
}

fn scratch_dir() -> PathBuf {
    std::env::var_os("XDG_CACHE_HOME")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
        .unwrap_or_else(std::env::temp_dir)
        .join("oxi-runner")
}

impl Spill {
    pub(crate) fn contains(&self, key: Key) -> bool {
        self.index.contains_key(&key)
    }

    pub(crate) fn len(&self) -> u64 {
        self.index.len() as u64
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Register exactly once, whether the grid came from inference or a cold
    /// persistent hit. This index outlives every eviction and promotion.
    pub(crate) fn register(&mut self, key: Key, persistent: Option<&[f32]>) -> Result<()> {
        ensure!(!self.contains(key), "duplicate grid production at {key:?}");
        let location = match persistent {
            Some(data) => Location::Persistent(crc32fast::hash(bytemuck::cast_slice(data))),
            None => Location::Resident,
        };
        self.index.insert(key, location);
        Ok(())
    }

    /// Call *before* dropping the resident copy. On failure it is still resident.
    pub(crate) fn evict(&mut self, key: Key, data: &[f32], dir: Option<&Path>) -> Result<()> {
        let slot = self
            .index
            .get_mut(&key)
            .context("unregistered grid eviction")?;
        if !matches!(slot, Location::Resident) {
            return Ok(());
        }
        if self.file.is_none() {
            let dir = dir.map(Path::to_owned).unwrap_or_else(scratch_dir);
            std::fs::create_dir_all(&dir)
                .with_context(|| format!("create spill dir {}", dir.display()))?;
            self.file = Some(
                tempfile::tempfile_in(&dir)
                    .with_context(|| format!("open spill file in {}", dir.display()))?,
            );
        }
        let file = self.file.as_mut().unwrap();
        let bytes = bytemuck::cast_slice(data);
        let offset = self.bytes;
        file.seek(SeekFrom::Start(offset))?;
        file.write_all(bytes)
            .with_context(|| format!("spill grid {key:?} at {offset}"))?;
        *slot = Location::Scratch {
            offset,
            crc: crc32fast::hash(bytes),
        };
        self.bytes += bytes.len() as u64;
        Ok(())
    }

    /// A known key must be recoverable. Only a genuinely new key can miss.
    pub(crate) fn reload(
        &mut self,
        key: Key,
        len: usize,
        persistent: impl FnOnce() -> Option<Vec<f32>>,
    ) -> Result<Option<Vec<f32>>> {
        let Some(slot) = self.index.get(&key) else {
            return Ok(None);
        };
        let (data, expected) = match *slot {
            Location::Resident => anyhow::bail!("lost resident grid {key:?}"),
            Location::Persistent(crc) => (
                persistent().with_context(|| format!("lost persistent grid {key:?}"))?,
                crc,
            ),
            Location::Scratch { offset, crc } => {
                let file = self.file.as_mut().context("lost spill file")?;
                file.seek(SeekFrom::Start(offset))?;
                let mut data = vec![0.0; len];
                file.read_exact(bytemuck::cast_slice_mut(&mut data))
                    .with_context(|| format!("reload spilled grid {key:?} at {offset}"))?;
                (data, crc)
            }
        };
        ensure!(
            data.len() == len && crc32fast::hash(bytemuck::cast_slice(&data)) == expected,
            "damaged grid {key:?}"
        );
        Ok(Some(data))
    }
}

#[cfg(test)]
include!("spill_test.rs");
