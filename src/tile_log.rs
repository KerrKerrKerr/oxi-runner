//! Structured, grep-friendly logging for tiles, overviews, and watershed surveys.

use crate::pipeline::Timings;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

static NEXT_REQ_ID: AtomicU64 = AtomicU64::new(1);

/// Monotonic identifier assigned to each logged HTTP/tile/overview request.
pub fn next_req_id() -> u64 {
    NEXT_REQ_ID.fetch_add(1, Ordering::Relaxed)
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct LayerCacheStats {
    pub hits: u64,
    pub disk_hits: u64,
    pub misses: u64,
    pub puts: u64,
    pub evictions: u64,
}

impl LayerCacheStats {
    pub fn since(&self, prev: &Self) -> Self {
        Self {
            hits: self.hits.saturating_sub(prev.hits),
            disk_hits: self.disk_hits.saturating_sub(prev.disk_hits),
            misses: self.misses.saturating_sub(prev.misses),
            puts: self.puts.saturating_sub(prev.puts),
            evictions: self.evictions.saturating_sub(prev.evictions),
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct CacheStats {
    pub coarse: LayerCacheStats,
    pub init: LayerCacheStats,
    pub latent: LayerCacheStats,
    pub residual: LayerCacheStats,
    pub bytes: usize,
    pub limit_bytes: usize,
    pub entries: usize,
    pub decoder_unique: u64,
    pub decoder_padding: u64,
    pub noise: LayerCacheStats,
    pub noise_spill_bytes: u64,
    pub spill_bytes: u64,
}

impl CacheStats {
    /// Returns saturating counter deltas against `prev` while keeping current
    /// live occupancy (`bytes`, `limit_bytes`, `entries`) from `self`.
    pub fn since(&self, prev: &Self) -> Self {
        Self {
            coarse: self.coarse.since(&prev.coarse),
            init: self.init.since(&prev.init),
            latent: self.latent.since(&prev.latent),
            residual: self.residual.since(&prev.residual),
            bytes: self.bytes,
            limit_bytes: self.limit_bytes,
            entries: self.entries,
            decoder_unique: self.decoder_unique.saturating_sub(prev.decoder_unique),
            decoder_padding: self.decoder_padding.saturating_sub(prev.decoder_padding),
            noise: self.noise.since(&prev.noise),
            noise_spill_bytes: self.noise_spill_bytes.saturating_sub(prev.noise_spill_bytes),
            spill_bytes: self.spill_bytes.saturating_sub(prev.spill_bytes),
        }
    }

    pub fn total_evictions(&self) -> u64 {
        self.coarse.evictions
            + self.init.evictions
            + self.latent.evictions
            + self.residual.evictions
    }

    pub fn total_disk_hits(&self) -> u64 {
        self.coarse.disk_hits + self.init.disk_hits + self.latent.disk_hits + self.residual.disk_hits
    }

    pub fn decoder_summary(&self, evaluations: u64) -> String {
        let r = self.residual;
        format!(
            "decoder_keys(new={},repeat={},pad={},ram={},disk={},evict={}) window_spill={:.1}MiB \
             noise_tiles(new={},ram={},disk={},evict={},spill={:.1}MiB)",
            self.decoder_unique,
            evaluations.saturating_sub(self.decoder_unique),
            self.decoder_padding,
            r.hits.saturating_sub(r.disk_hits),
            r.disk_hits,
            r.evictions,
            mib(self.spill_bytes as usize),
            self.noise.misses,
            self.noise.hits.saturating_sub(self.noise.disk_hits),
            self.noise.disk_hits,
            self.noise.evictions,
            mib(self.noise_spill_bytes as usize),
        )
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct WaterSimTimings {
    /// Total wall time spent in `plans_for` (includes any survey sub-phases below).
    pub plans_for: Duration,
    pub coast_discover: Duration,
    pub latent_survey: Duration,
    pub climate_land: Duration,
    pub drainage: Duration,
    pub route_decode: Duration,
    pub closed_lakes: Duration,
    pub plan_assemble: Duration,
    pub plan_save: Duration,
    pub decoded_elev: Duration,
    pub river_project: Duration,
    pub lake_project: Duration,
    pub climate: Duration,
    pub encode: Duration,
    pub continents_touched: usize,
    pub continents_surveyed: usize,
    pub lakes_projected: usize,
    pub tiles: LayerCacheStats,
    pub tile_spill_bytes: u64,
}

impl WaterSimTimings {
    /// Sum of top-level watershed stages (survey sub-phases live inside `plans_for`).
    pub fn total_watershed_overhead(&self) -> Duration {
        self.plans_for
            + self.decoded_elev
            + self.river_project
            + self.lake_project
            + self.climate
            + self.encode
    }

    pub fn has_survey_breakdown(&self) -> bool {
        self.continents_surveyed > 0
            || !self.coast_discover.is_zero()
            || !self.latent_survey.is_zero()
            || !self.climate_land.is_zero()
            || !self.drainage.is_zero()
            || !self.route_decode.is_zero()
            || !self.closed_lakes.is_zero()
            || !self.plan_assemble.is_zero()
            || !self.plan_save.is_zero()
    }

    pub fn format_summary(&self) -> String {
        let mut out = format!(
            "water(plans={:.1}ms[touched={},surveyed={}], dec_elev={:.1}ms, river_proj={:.1}ms, lake_proj={:.1}ms[lakes={}], climate={:.1}ms, encode={:.1}ms)",
            ms(self.plans_for),
            self.continents_touched,
            self.continents_surveyed,
            ms(self.decoded_elev),
            ms(self.river_project),
            ms(self.lake_project),
            self.lakes_projected,
            ms(self.climate),
            ms(self.encode),
        );
        if self.has_survey_breakdown() {
            let mut parts = Vec::with_capacity(8);
            push_if_nonzero(&mut parts, "coast", self.coast_discover);
            push_if_nonzero(&mut parts, "survey_lat", self.latent_survey);
            push_if_nonzero(&mut parts, "climate_land", self.climate_land);
            push_if_nonzero(&mut parts, "drain", self.drainage);
            push_if_nonzero(&mut parts, "routes", self.route_decode);
            push_if_nonzero(&mut parts, "closed_lakes", self.closed_lakes);
            push_if_nonzero(&mut parts, "assemble", self.plan_assemble);
            push_if_nonzero(&mut parts, "save", self.plan_save);
            if !parts.is_empty() {
                out.push_str(" [");
                out.push_str(&parts.join(" "));
                out.push(']');
            }
        }
        let t = self.tiles;
        out.push_str(&format!(
            " elevation_tiles(new={},ram={},disk={},evict={},spill={:.1}MiB)",
            t.misses, t.hits.saturating_sub(t.disk_hits), t.disk_hits, t.evictions,
            mib(self.tile_spill_bytes as usize)
        ));
        out
    }
}

pub struct TileRequestLog {
    pub req_id: u64,
    pub endpoint: &'static str,
    pub bounds: [i32; 4],
    pub scale: u32,
    pub pregen: bool,
    pub warmup: bool,
    pub rivers: bool,
    pub source: &'static str,
    pub wall: Duration,
    pub timings_delta: Timings,
    pub windows_delta: [u64; 3],
    pub cache_delta: CacheStats,
    pub water: Option<WaterSimTimings>,
    pub payload_bytes: usize,
}

impl TileRequestLog {
    pub fn format_line(&self) -> String {
        let [i1, j1, i2, j2] = self.bounds;
        let h = i2.saturating_sub(i1).max(0);
        let w = j2.saturating_sub(j1).max(0);
        let mut flags = String::new();
        if self.pregen {
            flags.push_str(" pregen");
        }
        if self.warmup {
            flags.push_str(" warmup");
        }
        if self.rivers {
            flags.push_str(" rivers");
        }
        let ep = if self.endpoint == "/terrain" {
            String::new()
        } else {
            format!(" ep={}", self.endpoint)
        };
        let d = &self.timings_delta;
        let c = &self.cache_delta;
        let coarse_ms = ms(d.coarse_conditioning + d.coarse_model + d.plains);
        let latent_ms = ms(d.latent_condition + d.latent_noise + d.latent_base + d.latent_math);
        let decode_ms = ms(d.decoder_noise + d.decoder_z + d.decoder_model + d.stitch + d.elevation);
        let lat_hits = c.init.hits + c.latent.hits;
        let lat_misses = c.init.misses + c.latent.misses;
        let used_mb = mib(c.bytes);
        let limit_mb = mib(c.limit_bytes);
        let evict_note = if c.total_evictions() > 0 {
            format!(",evict={}", c.total_evictions())
        } else {
            String::new()
        };
        let disk_hits = c.total_disk_hits();
        let disk_note = if disk_hits > 0 {
            format!(" disk_win={disk_hits}")
        } else {
            String::new()
        };
        let measured = d.total();
        let residual_time = self.wall.saturating_sub(measured);
        let water_part = match &self.water {
            Some(water) => format!(" {} overhead={:.1}ms", water.format_summary(), ms(residual_time)),
            None => format!(" unaccounted={:.1}ms", ms(residual_time)),
        };

        format!(
            "worldgen: tile #{}{} req=({},{},{},{}) {}x{} scale={} src={}{} wall={:.1}ms bytes={} \
             coarse={:.1}ms(win={},hit/miss={}/{}) \
             latent={:.1}ms(win={},base={:.1}ms,noise={:.1}ms,cond={:.1}ms,hit/miss={}/{}) \
             decode={:.1}ms(win={},model={:.1}ms,noise={:.1}ms,stitch={:.1}ms,elev={:.1}ms,hit/miss={}/{}) \
             climate={:.1}ms cache={:.1}/{:.1}MiB{}{}{} {}",
            self.req_id,
            ep,
            i1,
            j1,
            i2,
            j2,
            h,
            w,
            self.scale,
            self.source,
            flags,
            ms(self.wall),
            self.payload_bytes,
            coarse_ms,
            self.windows_delta[0],
            c.coarse.hits,
            c.coarse.misses,
            latent_ms,
            self.windows_delta[1],
            ms(d.latent_base),
            ms(d.latent_noise),
            ms(d.latent_condition),
            lat_hits,
            lat_misses,
            decode_ms,
            self.windows_delta[2],
            ms(d.decoder_model),
            ms(d.decoder_noise),
            ms(d.stitch),
            ms(d.elevation),
            c.residual.hits,
            c.residual.misses,
            ms(d.climate),
            used_mb,
            limit_mb,
            evict_note,
            disk_note,
            water_part,
            c.decoder_summary(self.windows_delta[2]),
        )
    }
}

pub struct OverviewRequestLog {
    pub req_id: u64,
    pub di: i32,
    pub dj: i32,
    pub mode: String,
    pub source: &'static str,
    pub wall: Duration,
    pub render: Duration,
    pub encode_png: Duration,
    pub timings_delta: Timings,
    pub windows_delta: [u64; 3],
    pub cache_delta: CacheStats,
    pub payload_bytes: usize,
}

impl OverviewRequestLog {
    pub fn format_line(&self) -> String {
        let d = &self.timings_delta;
        let c = &self.cache_delta;
        let coarse_ms = ms(d.coarse_conditioning + d.coarse_model + d.plains);
        let latent_ms = ms(d.latent_condition + d.latent_noise + d.latent_base + d.latent_math);
        let decode_ms = ms(d.decoder_noise + d.decoder_z + d.decoder_model + d.stitch + d.elevation);
        let lat_hits = c.init.hits + c.latent.hits;
        let lat_misses = c.init.misses + c.latent.misses;
        let overhead = self
            .wall
            .saturating_sub(d.total() + self.render + self.encode_png);

        format!(
            "worldgen: overview #{} ({},{}) mode={} src={} wall={:.1}ms render={:.1}ms png={:.1}ms bytes={} \
             coarse={:.1}ms(win={},hit/miss={}/{}) \
             latent={:.1}ms(win={},hit/miss={}/{}) \
             decode={:.1}ms(win={},hit/miss={}/{}) \
             cache={:.1}/{:.1}MiB overhead={:.1}ms",
            self.req_id,
            self.di,
            self.dj,
            self.mode,
            self.source,
            ms(self.wall),
            ms(self.render),
            ms(self.encode_png),
            self.payload_bytes,
            coarse_ms,
            self.windows_delta[0],
            c.coarse.hits,
            c.coarse.misses,
            latent_ms,
            self.windows_delta[1],
            lat_hits,
            lat_misses,
            decode_ms,
            self.windows_delta[2],
            c.residual.hits,
            c.residual.misses,
            mib(c.bytes),
            mib(c.limit_bytes),
            ms(overhead),
        )
    }
}

pub struct SurveyDeltaLog {
    pub cell: (i32, i32),
    pub elapsed: Duration,
    pub stage: String,
    pub detail: String,
    pub windows_delta: [u64; 3],
    pub timings_delta: Timings,
    pub cache_delta: CacheStats,
}

impl SurveyDeltaLog {
    /// Default heartbeat interval for continental survey progress logging.
    pub const DEFAULT_INTERVAL: Duration = Duration::from_secs(5);

    /// Preserves the `worldgen: continent (` prefix and `: ready owner=` marker
    /// matched by Oxidation's dashboard progress parser.
    pub fn format_line(&self) -> String {
        let d = &self.timings_delta;
        let c = &self.cache_delta;
        let coarse_ms = ms(d.coarse_conditioning + d.coarse_model + d.plains);
        let lat_hits = c.init.hits + c.latent.hits;
        let lat_misses = c.init.misses + c.latent.misses;
        let stage_text = if self.detail.is_empty() {
            self.stage.clone()
        } else {
            format!("{} {}", self.stage, self.detail)
        };
        let disk_hits = c.total_disk_hits();
        let disk_note = if disk_hits > 0 {
            format!(" disk_win={disk_hits}")
        } else {
            String::new()
        };
        format!(
            "worldgen: continent ({}, {}) +{:.1}s: {} | win(c={},l={},d={}) | \
             dt(coarse={:.1}ms base={:.1}ms dec={:.1}ms dec_noise={:.1}ms stitch={:.1}ms) | \
             cache_hit(c={}/{} l={}/{} d={}/{}){}",
            self.cell.0,
            self.cell.1,
            self.elapsed.as_secs_f64(),
            stage_text,
            self.windows_delta[0],
            self.windows_delta[1],
            self.windows_delta[2],
            coarse_ms,
            ms(d.latent_base),
            ms(d.decoder_model),
            ms(d.decoder_noise),
            ms(d.stitch),
            c.coarse.hits,
            c.coarse.misses,
            lat_hits,
            lat_misses,
            c.residual.hits,
            c.residual.misses,
            disk_note,
        )
    }
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

fn mib(bytes: usize) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

fn push_if_nonzero(parts: &mut Vec<String>, label: &str, d: Duration) {
    if !d.is_zero() {
        parts.push(format!("{label}={:.1}ms", ms(d)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ms_dur(v: u64) -> Duration {
        Duration::from_millis(v)
    }

    #[test]
    fn req_ids_are_monotonic() {
        let a = next_req_id();
        let b = next_req_id();
        assert!(b > a);
    }

    #[test]
    fn cache_stats_since_saturates_counters_and_keeps_occupancy() {
        let prev = CacheStats {
            coarse: LayerCacheStats {
                hits: 10,
                misses: 4,
                puts: 4,
                evictions: 1,
                ..Default::default()
            },
            init: LayerCacheStats {
                hits: 2,
                misses: 2,
                puts: 2,
                evictions: 0,
                ..Default::default()
            },
            latent: LayerCacheStats::default(),
            residual: LayerCacheStats {
                hits: 5,
                misses: 3,
                puts: 3,
                evictions: 0,
                ..Default::default()
            },
            bytes: 1024,
            limit_bytes: 4096,
            entries: 10,
            ..Default::default()
        };
        let curr = CacheStats {
            coarse: LayerCacheStats {
                hits: 15,
                misses: 2, // simulate reset after seed change
                puts: 6,
                evictions: 3,
                ..Default::default()
            },
            init: LayerCacheStats {
                hits: 5,
                misses: 3,
                puts: 3,
                evictions: 1,
                ..Default::default()
            },
            latent: LayerCacheStats {
                hits: 1,
                disk_hits: 1,
                misses: 4,
                puts: 4,
                evictions: 0,
            },
            residual: LayerCacheStats {
                hits: 8,
                misses: 3,
                puts: 3,
                evictions: 2,
                ..Default::default()
            },
            bytes: 2048,
            limit_bytes: 4096,
            entries: 12,
            ..Default::default()
        };
        let delta = curr.since(&prev);
        assert_eq!(delta.coarse.hits, 5);
        assert_eq!(delta.coarse.misses, 0);
        assert_eq!(delta.coarse.puts, 2);
        assert_eq!(delta.coarse.evictions, 2);
        assert_eq!(delta.init.hits, 3);
        assert_eq!(delta.latent.misses, 4);
        assert_eq!(delta.residual.evictions, 2);
        assert_eq!(delta.bytes, 2048);
        assert_eq!(delta.limit_bytes, 4096);
        assert_eq!(delta.entries, 12);
        assert_eq!(delta.total_evictions(), 5);
    }

    #[test]
    fn formats_disk_cache_tile_hit() {
        let log = TileRequestLog {
            req_id: 42,
            endpoint: "/terrain",
            bounds: [0, 0, 256, 256],
            scale: 2,
            pregen: true,
            warmup: false,
            rivers: false,
            source: "disk_cache",
            wall: ms_dur(12),
            timings_delta: Timings::default(),
            windows_delta: [0, 0, 0],
            cache_delta: CacheStats {
                bytes: 16 << 20,
                limit_bytes: 256 << 20,
                ..CacheStats::default()
            },
            water: None,
            payload_bytes: 65536,
        };
        let line = log.format_line();
        assert!(line.starts_with("worldgen: tile #42 req=(0,0,256,256) 256x256 scale=2 src=disk_cache pregen wall=12.0ms bytes=65536"), "{line}");
        assert!(line.contains("coarse=0.0ms(win=0,hit/miss=0/0)"), "{line}");
        assert!(line.contains("cache=16.0/256.0MiB"), "{line}");
        assert!(line.contains("unaccounted=12.0ms"), "{line}");
        assert!(!line.contains("water("), "{line}");
    }

    #[test]
    fn formats_generated_tile_with_neural_and_water_survey_timings() {
        let water = WaterSimTimings {
            plans_for: ms_dur(500),
            coast_discover: ms_dur(80),
            latent_survey: ms_dur(190),
            climate_land: ms_dur(0),
            drainage: ms_dur(95),
            route_decode: ms_dur(60),
            closed_lakes: ms_dur(20),
            plan_assemble: ms_dur(30),
            plan_save: ms_dur(25),
            decoded_elev: ms_dur(40),
            river_project: ms_dur(15),
            lake_project: ms_dur(10),
            climate: ms_dur(12),
            encode: ms_dur(8),
            continents_touched: 2,
            continents_surveyed: 1,
            lakes_projected: 3,
            tiles: LayerCacheStats {
                hits: 17,
                disk_hits: 6,
                misses: 3,
                ..Default::default()
            },
            tile_spill_bytes: 3 << 20,
        };
        assert_eq!(water.total_watershed_overhead(), ms_dur(585));

        let log = TileRequestLog {
            req_id: 7,
            endpoint: "/terrain",
            bounds: [-128, 64, 128, 320],
            scale: 4,
            pregen: false,
            warmup: true,
            rivers: true,
            source: "generated",
            wall: ms_dur(750),
            timings_delta: Timings {
                coarse_conditioning: ms_dur(5),
                coarse_model: ms_dur(25),
                plains: ms_dur(3),
                latent_condition: ms_dur(4),
                latent_noise: ms_dur(10),
                latent_base: ms_dur(120),
                latent_math: ms_dur(6),
                decoder_noise: ms_dur(35),
                decoder_z: ms_dur(5),
                decoder_model: ms_dur(200),
                stitch: ms_dur(18),
                elevation: ms_dur(12),
                climate: ms_dur(7),
                resample: ms_dur(2),
            },
            windows_delta: [2, 6, 4],
            cache_delta: CacheStats {
                coarse: LayerCacheStats {
                    hits: 3,
                    misses: 2,
                    puts: 2,
                    evictions: 0,
                    ..Default::default()
                },
                init: LayerCacheStats {
                    hits: 1,
                    misses: 3,
                    puts: 3,
                    evictions: 0,
                    ..Default::default()
                },
                latent: LayerCacheStats {
                    hits: 2,
                    misses: 3,
                    puts: 3,
                    evictions: 1,
                    ..Default::default()
                },
                residual: LayerCacheStats {
                    hits: 4,
                    misses: 4,
                    puts: 4,
                    evictions: 0,
                    disk_hits: 3,
                },
                bytes: 128 << 20,
                limit_bytes: 512 << 20,
                entries: 50,
                decoder_unique: 3,
                decoder_padding: 2,
                spill_bytes: 5 << 20,
                noise: LayerCacheStats {
                    misses: 5, hits: 9, disk_hits: 2, evictions: 4, ..Default::default()
                },
                noise_spill_bytes: 4 << 20,
            },
            water: Some(water),
            payload_bytes: 131072,
        };
        let line = log.format_line();
        assert!(line.contains("warmup rivers wall=750.0ms"), "{line}");
        assert!(line.contains("coarse=33.0ms(win=2,hit/miss=3/2)"), "{line}");
        assert!(line.contains("latent=140.0ms(win=6,base=120.0ms,noise=10.0ms,cond=4.0ms,hit/miss=3/6)"), "{line}");
        assert!(line.contains("decode=270.0ms(win=4,model=200.0ms,noise=35.0ms,stitch=18.0ms,elev=12.0ms,hit/miss=4/4)"), "{line}");
        assert!(line.contains("cache=128.0/512.0MiB,evict=1"), "{line}");
        assert!(line.contains("water(plans=500.0ms[touched=2,surveyed=1], dec_elev=40.0ms, river_proj=15.0ms, lake_proj=10.0ms[lakes=3], climate=12.0ms, encode=8.0ms)"), "{line}");
        assert!(line.contains("[coast=80.0ms survey_lat=190.0ms drain=95.0ms routes=60.0ms closed_lakes=20.0ms assemble=30.0ms save=25.0ms]"), "{line}");
        assert!(line.contains("overhead=298.0ms"), "{line}");
        assert!(line.contains("disk_win=3"), "{line}");
        assert!(line.contains("decoder_keys(new=3,repeat=1,pad=2,ram=1,disk=3,evict=0) window_spill=5.0MiB"), "{line}");
        assert!(line.contains("noise_tiles(new=5,ram=7,disk=2,evict=4,spill=4.0MiB)"), "{line}");
        assert!(line.contains("elevation_tiles(new=3,ram=11,disk=6,evict=0,spill=3.0MiB)"), "{line}");
    }

    #[test]
    fn formats_overview_request_log() {
        let log = OverviewRequestLog {
            req_id: 9,
            di: -1,
            dj: 3,
            mode: "rivers".into(),
            source: "continent_plan",
            wall: ms_dur(80),
            render: ms_dur(22),
            encode_png: ms_dur(8),
            timings_delta: Timings {
                coarse_model: ms_dur(10),
                ..Timings::default()
            },
            windows_delta: [1, 0, 0],
            cache_delta: CacheStats {
                coarse: LayerCacheStats {
                    hits: 2,
                    misses: 1,
                    puts: 1,
                    evictions: 0,
                    ..Default::default()
                },
                bytes: 64 << 20,
                limit_bytes: 512 << 20,
                entries: 8,
                ..CacheStats::default()
            },
            payload_bytes: 20480,
        };
        let line = log.format_line();
        assert!(line.starts_with("worldgen: overview #9 (-1,3) mode=rivers src=continent_plan wall=80.0ms render=22.0ms png=8.0ms bytes=20480"), "{line}");
        assert!(line.contains("coarse=10.0ms(win=1,hit/miss=2/1)"), "{line}");
        assert!(line.contains("overhead=40.0ms"), "{line}");
    }

    #[test]
    fn survey_delta_log_preserves_ready_marker() {
        let log = SurveyDeltaLog {
            cell: (1, -2),
            elapsed: Duration::from_secs_f64(14.5),
            stage: "ready".into(),
            detail: "owner=river_001 rivers=4 lakes=2".into(),
            windows_delta: [3, 12, 8],
            timings_delta: Timings {
                coarse_model: ms_dur(45),
                latent_base: ms_dur(300),
                decoder_model: ms_dur(600),
                decoder_noise: ms_dur(50),
                stitch: ms_dur(25),
                ..Timings::default()
            },
            cache_delta: CacheStats {
                coarse: LayerCacheStats {
                    hits: 1,
                    misses: 3,
                    puts: 3,
                    evictions: 0,
                    ..Default::default()
                },
                init: LayerCacheStats {
                    hits: 2,
                    misses: 6,
                    puts: 6,
                    evictions: 0,
                    ..Default::default()
                },
                latent: LayerCacheStats {
                    hits: 4,
                    misses: 6,
                    puts: 6,
                    evictions: 0,
                    ..Default::default()
                },
                residual: LayerCacheStats {
                    hits: 0,
                    misses: 8,
                    puts: 8,
                    evictions: 0,
                    ..Default::default()
                },
                ..CacheStats::default()
            },
        };
        let line = log.format_line();
        assert!(line.starts_with("worldgen: continent (1, -2) +14.5s: "), "{line}");
        assert!(line.contains(": ready owner=river_001"), "{line}");
        assert!(line.contains("| win(c=3,l=12,d=8) |"), "{line}");
        assert!(line.contains("dt(coarse=45.0ms base=300.0ms dec=600.0ms dec_noise=50.0ms stitch=25.0ms)"), "{line}");
        assert!(line.contains("cache_hit(c=1/3 l=6/12 d=0/8)"), "{line}");
        assert_eq!(SurveyDeltaLog::DEFAULT_INTERVAL, Duration::from_secs(5));
    }
}
