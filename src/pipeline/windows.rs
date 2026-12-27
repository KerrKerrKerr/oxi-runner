use super::{Grid, Rect, spill::Spill};
pub use crate::tile_log::{CacheStats, LayerCacheStats};
use anyhow::{Context, Result, ensure};
use lru::LruCache;
use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

static DISK_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

pub(super) type Key = (i32, i32);
type Window = Arc<Vec<f32>>;
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) enum Layer {
    Coarse,
    Init,
    Latent,
    Residual,
}

impl Layer {
    #[inline]
    fn idx(self) -> usize {
        match self {
            Self::Coarse => 0,
            Self::Init => 1,
            Self::Latent => 2,
            Self::Residual => 3,
        }
    }
    fn disk_subdir(self) -> Option<&'static str> {
        match self {
            Self::Coarse => Some("coarse"),
            Self::Latent => Some("latent"),
            Self::Init | Self::Residual => None,
        }
    }
    fn geometry(self) -> (i32, i32, usize) {
        match self {
            Self::Coarse => (64, 48, 6),
            Self::Init | Self::Latent => (64, 32, 5),
            Self::Residual => (512, 384, 1),
        }
    }
    pub(super) fn len(self) -> usize {
        let (side, _, channels) = self.geometry();
        (side * side) as usize * channels
    }
    pub(super) fn keys(self, r: Rect) -> impl Iterator<Item = Key> {
        let (side, stride, _) = self.geometry();
        let range = move |p: i32, n: usize| {
            (p - side).div_euclid(stride) + 1..=(p + n as i32 - 1).div_euclid(stride)
        };
        range(r.i, r.h).flat_map(move |i| range(r.j, r.w).map(move |j| (i, j)))
    }
}

const MEMINFO_REFRESH_INTERVAL: Duration = Duration::from_secs(2);

/// Read Linux `(MemTotal, MemAvailable)` in bytes from `/proc/meminfo`.
fn read_linux_meminfo_bytes() -> Option<(usize, usize)> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let mut total_kib = None;
    let mut avail_kib = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kib = rest.split_whitespace().next()?.parse::<usize>().ok();
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kib = rest.split_whitespace().next()?.parse::<usize>().ok();
        }
        if total_kib.is_some() && avail_kib.is_some() {
            break;
        }
    }
    Some((total_kib? * 1024, avail_kib? * 1024))
}

/// Compute a demand-driven cache limit from current occupancy and host RAM.
/// Leaves 2–4 GiB OS headroom (25% of MemTotal clamped to [2 GiB, 4 GiB]) and caps at
/// `min(max_cap, MemTotal / 2)`, shrinking automatically if `mem_available` dips below reserve.
fn compute_dynamic_limit(
    bytes: usize,
    soft_floor: usize,
    max_cap: usize,
    mem_total: usize,
    mem_available: usize,
) -> usize {
    let reserve = (mem_total / 4).clamp(2usize << 30, 4usize << 30);
    let host_cap = (mem_total / 2).min(max_cap).max(soft_floor);
    let target = if mem_available >= reserve {
        bytes.saturating_add(mem_available - reserve)
    } else {
        bytes.saturating_sub(reserve - mem_available)
    };
    target.clamp(soft_floor, host_cap)
}

pub(super) struct Cache {
    layers: [LruCache<Key, Window>; 4],
    backing: [Spill; 4],
    failed: Option<String>,
    layer_bytes: [usize; 4],
    bytes: usize,
    limit: usize,
    soft_floor: usize,
    auto_max: Option<usize>,
    last_mem_check: Option<Instant>,
    disk_dir: Option<PathBuf>,
    created_dirs: HashSet<PathBuf>,
    stats: CacheStats,
}

impl Cache {
    pub(super) fn new(limit: usize) -> Self {
        Self::build(limit, None)
    }

    pub(super) fn new_expandable(soft_floor: usize, max_cap: usize) -> Self {
        let cap = max_cap.max(soft_floor);
        let mut cache = Self::build(soft_floor, Some(cap));
        cache.refresh_dynamic_limit(true);
        cache
    }

    pub(super) fn set_disk_dir(&mut self, dir: PathBuf) {
        self.disk_dir = Some(dir);
        self.created_dirs.clear();
    }

    pub(super) fn disk_dir(&self) -> Option<&Path> {
        self.disk_dir.as_deref()
    }

    pub(super) fn fail_batch(&mut self, error: &anyhow::Error) {
        self.failed = Some(format!("unfinished inference batch: {error:#}"));
    }

    fn build(soft_floor: usize, auto_max: Option<usize>) -> Self {
        Self {
            layers: [
                LruCache::unbounded(),
                LruCache::unbounded(),
                LruCache::unbounded(),
                LruCache::unbounded(),
            ],
            layer_bytes: [0; 4],
            backing: Default::default(),
            failed: None,
            bytes: 0,
            limit: soft_floor,
            soft_floor,
            auto_max,
            last_mem_check: None,
            disk_dir: None,
            created_dirs: HashSet::new(),
            stats: CacheStats::default(),
        }
    }

    fn disk_path(root: &Path, layer: Layer, key: Key) -> Option<(PathBuf, PathBuf)> {
        let sub = layer.disk_subdir()?;
        let bx = key.0.div_euclid(16);
        let bz = key.1.div_euclid(16);
        let bucket = root.join(sub).join(format!("{bx}_{bz}"));
        let file = bucket.join(format!("{}_{}.f32", key.0, key.1));
        Some((bucket, file))
    }

    fn read_disk(root: Option<&Path>, layer: Layer, key: Key) -> Option<Vec<f32>> {
        let (_, path) = Self::disk_path(root?, layer, key)?;
        let bytes = std::fs::read(&path).ok()?;
        let expected_len = layer.len();
        if bytes.len() != expected_len * 4 {
            return None;
        }
        let mut floats = Vec::with_capacity(expected_len);
        for chunk in bytes.chunks_exact(4) {
            let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if !v.is_finite() {
                return None;
            }
            floats.push(v);
        }
        Some(floats)
    }

    fn write_disk(&mut self, layer: Layer, key: Key, data: &[f32]) -> bool {
        let Some(root) = self.disk_dir.as_deref() else {
            return false;
        };
        let Some((bucket, path)) = Self::disk_path(root, layer, key) else {
            return false;
        };
        if !self.created_dirs.contains(&bucket) {
            if std::fs::create_dir_all(&bucket).is_err() {
                return false;
            }
            self.created_dirs.insert(bucket.clone());
        }
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let seq = DISK_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = bucket.join(format!(".tmp.{}.{seq}.f32", std::process::id()));
        if std::fs::write(&tmp, &bytes).is_err() {
            let _ = std::fs::remove_file(&tmp);
            return false;
        }
        if std::fs::rename(&tmp, &path).is_err() {
            let _ = std::fs::remove_file(&tmp);
            return false;
        }
        true
    }

    fn insert_ram(&mut self, layer: Layer, key: Key, data: Vec<f32>) -> Result<Window> {
        let idx = layer.idx();
        let window = Arc::new(data);
        let added = window.capacity() * 4;
        self.bytes += added;
        self.layer_bytes[idx] += added;
        if let Some(old) = self.layers[idx].put(key, window.clone()) {
            let removed = old.capacity() * 4;
            self.bytes = self.bytes.saturating_sub(removed);
            self.layer_bytes[idx] = self.layer_bytes[idx].saturating_sub(removed);
        }
        self.layer_stats_mut(layer).puts += 1;
        // Periodically check host RAM when above soft floor (handles both expansion and pressure).
        if self.bytes > self.limit || self.bytes > self.soft_floor {
            self.refresh_dynamic_limit(self.bytes > self.limit);
        }
        if let Err(error) = self.evict_to_limit() {
            // Some results in a multi-window inference batch may still be unpublished.
            // Never retry that batch as if its missing keys were cold.
            self.fail_batch(&error);
            return Err(error);
        }
        Ok(window)
    }

    fn total_entries(&self) -> usize {
        self.layers.iter().map(LruCache::len).sum()
    }

    fn layer_stats_mut(&mut self, layer: Layer) -> &mut LayerCacheStats {
        match layer {
            Layer::Coarse => &mut self.stats.coarse,
            Layer::Init => &mut self.stats.init,
            Layer::Latent => &mut self.stats.latent,
            Layer::Residual => &mut self.stats.residual,
        }
    }

    fn refresh_dynamic_limit(&mut self, force: bool) {
        let Some(max_cap) = self.auto_max else {
            return;
        };
        let now = Instant::now();
        if !force
            && let Some(prev) = self.last_mem_check
            && now.duration_since(prev) < MEMINFO_REFRESH_INTERVAL
        {
            return;
        }
        self.last_mem_check = Some(now);
        if let Some((total, avail)) = read_linux_meminfo_bytes() {
            self.limit = compute_dynamic_limit(self.bytes, self.soft_floor, max_cap, total, avail);
        }
    }

    fn pop_layer_lru(&mut self, layer: Layer) -> Result<bool> {
        let idx = layer.idx();
        let Some((&key, old)) = self.layers[idx].peek_lru() else {
            return Ok(false);
        };
        self.backing[idx]
            .evict(key, old, self.disk_dir.as_deref())
            .with_context(|| format!("evict {layer:?} {key:?}"))?;
        let freed = old.capacity() * 4;
        self.layers[idx].pop_lru();
        self.layer_bytes[idx] = self.layer_bytes[idx].saturating_sub(freed);
        self.bytes = self.bytes.saturating_sub(freed);
        self.layer_stats_mut(layer).evictions += 1;
        Ok(true)
    }

    fn evict_to_limit(&mut self) -> Result<()> {
        if self.bytes <= self.limit {
            return Ok(());
        }
        // 1. Trim stale Init windows (> 12.5% of limit): once Latent is cached, Init is dead weight.
        let init_soft = self.limit / 8;
        while self.bytes > self.limit && self.layer_bytes[Layer::Init.idx()] > init_soft {
            if !self.pop_layer_lru(Layer::Init)? {
                break;
            }
        }
        // 2. Trim Residual windows (> 55% of limit) so 1 MiB decoder tiles cannot wipe Latent.
        let residual_soft = (self.limit * 55) / 100;
        while self.bytes > self.limit && self.layer_bytes[Layer::Residual.idx()] > residual_soft {
            if !self.pop_layer_lru(Layer::Residual)? {
                break;
            }
        }
        // 3. Fallback priority: Init -> Residual -> Latent -> Coarse.
        for layer in [Layer::Init, Layer::Residual, Layer::Latent, Layer::Coarse] {
            while self.bytes > self.limit {
                if !self.pop_layer_lru(layer)? {
                    break;
                }
            }
        }
        Ok(())
    }

    pub(super) fn get(&mut self, layer: Layer, key: Key) -> Result<Option<Window>> {
        if let Some(err) = &self.failed {
            anyhow::bail!("{err}");
        }
        if let Some(hit) = self.layers[layer.idx()].get(&key).cloned() {
            self.layer_stats_mut(layer).hits += 1;
            return Ok(Some(hit));
        }
        let backing = &mut self.backing[layer.idx()];
        let read = || Self::read_disk(self.disk_dir.as_deref(), layer, key);
        let data = if let Some(grid) = backing
            .reload(key, layer.len(), read)
            .with_context(|| format!("reload {layer:?} {key:?}"))?
        {
            Some(grid)
        } else if let Some(grid) = read() {
            backing.register(key, Some(&grid))?;
            Some(grid)
        } else {
            None
        };
        if let Some(disk_data) = data {
            let win = self.insert_ram(layer, key, disk_data)?;
            let stats = self.layer_stats_mut(layer);
            stats.hits += 1;
            stats.disk_hits += 1;
            return Ok(Some(win));
        }
        self.layer_stats_mut(layer).misses += 1;
        Ok(None)
    }

    pub(super) fn put(&mut self, layer: Layer, key: Key, data: Vec<f32>) -> Result<Window> {
        ensure!(
            self.failed.is_none(),
            "window cache unavailable after spill failure"
        );
        ensure!(
            !self.backing[layer.idx()].contains(key),
            "duplicate {layer:?} window {key:?}"
        );
        let written = self.write_disk(layer, key, &data);
        self.backing[layer.idx()].register(key, written.then_some(data.as_slice()))?;
        self.insert_ram(layer, key, data)
    }

    pub fn stats(&self) -> CacheStats {
        CacheStats {
            bytes: self.bytes,
            limit_bytes: self.limit,
            entries: self.total_entries(),
            decoder_unique: self.backing[Layer::Residual.idx()].len(),
            spill_bytes: self.backing.iter().map(Spill::bytes).sum(),
            ..self.stats
        }
    }
}

pub(super) struct Windows {
    layer: Layer,
    pinned: HashMap<Key, Window>,
}

impl Windows {
    pub(super) fn new(layer: Layer) -> Self {
        Self {
            layer,
            pinned: HashMap::new(),
        }
    }
    pub(super) fn insert(&mut self, key: Key, window: Window) {
        self.pinned.insert(key, window);
    }

    pub(super) fn stitch(&self, r: Rect) -> Grid {
        let (side, stride, channels) = self.layer.geometry();
        let mid = (side - 1) as f32 / 2.;
        let weight = |p: i32| 1. - 0.999 * ((p as f32 - mid).abs() / mid);
        let n = r.h * r.w;
        let mut dst = vec![0.; n * channels];
        let mut sum = vec![0.; n];
        // World order is independent of request size, hash iteration and cache hits.
        for (i, j) in self.layer.keys(r) {
            let data = &self.pinned[&(i, j)];
            let (a, b) = (i * stride, j * stride);
            for y in a.max(r.i)..(a + side).min(r.i + r.h as i32) {
                let wy = weight(y - a);
                for x in b.max(r.j)..(b + side).min(r.j + r.w as i32) {
                    let factor = wy * weight(x - b);
                    let p = (y - r.i) as usize * r.w + (x - r.j) as usize;
                    let k = ((y - a) * side + x - b) as usize;
                    sum[p] += factor;
                    for c in 0..channels {
                        dst[c * n + p] += factor * data[c * (side * side) as usize + k];
                    }
                }
            }
        }
        for plane in dst.chunks_exact_mut(n) {
            for (value, w) in plane.iter_mut().zip(&sum) {
                *value /= w;
            }
        }
        r.grid(dst)
    }
}

#[cfg(test)]
include!("windows_test.rs");
