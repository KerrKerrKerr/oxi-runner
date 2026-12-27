#[test]
fn absolute_blend_survives_eviction_and_negative_crossings() {
    let r=Rect::checked(-33,-17,48,49).unwrap();
    let part=Rect::checked(-2,-3,19,17).unwrap();
    for layer in [Layer::Coarse,Layer::Init,Layer::Residual] {
        let mut cache=Cache::new(layer.len()*4);
        let mut pinned=Windows::new(layer);
        for key in layer.keys(r) {
            let tile=vec![(key.0*5+key.1) as f32;layer.len()];
            pinned.insert(key,cache.put(layer,key,tile).unwrap());
        }
        assert_eq!(cache.total_entries(),1);
        let full=pinned.stitch(r);
        let crop=pinned.stitch(part);
        for i in 0..part.h {
            let p=(i+31)*r.w+14;
            assert_eq!(full.data[p..p+part.w],crop.data[i*part.w..(i+1)*part.w]);
        }
        assert!(crop.data.iter().all(|x|x.is_finite()));
    }
}

#[test]
fn stride_edges_include_partial_windows_only() {
    let keys=|a,b|Layer::Residual.keys(Rect::checked(a,a,b,b).unwrap()).collect::<Vec<_>>();
    assert_eq!(keys(-256,0),vec![(-1,-1)]);
    assert_eq!(keys(0,1),vec![(-1,-1),(-1,0),(0,-1),(0,0)]);
    assert_eq!(keys(128,384),vec![(0,0)]);
}

#[test]
fn cache_stats_track_hits_misses_puts_evictions_and_deltas() -> Result<()> {
    let limit = Layer::Coarse.len() * 4 * 2;
    let mut cache = Cache::new(limit);
    assert!(cache.get(Layer::Coarse, (0, 0))?.is_none());
    cache.put(Layer::Coarse, (0, 0), vec![1.0; Layer::Coarse.len()])?;
    assert!(cache.get(Layer::Coarse, (0, 0))?.is_some());
    cache.put(Layer::Coarse, (0, 1), vec![2.0; Layer::Coarse.len()])?;
    let snap = cache.stats();
    assert_eq!(snap.coarse.hits, 1);
    assert_eq!(snap.coarse.misses, 1);
    assert_eq!(snap.coarse.puts, 2);
    assert_eq!(snap.coarse.evictions, 0);
    assert_eq!(snap.entries, 2);
    assert_eq!(snap.bytes, limit);
    assert_eq!(snap.limit_bytes, limit);

    // Inserting a third entry evicts the LRU entry (0, 0) since (0, 1) was inserted more recently.
    cache.put(Layer::Coarse, (0, 2), vec![3.0; Layer::Coarse.len()])?;
    let after = cache.stats();
    let delta = after.since(&snap);
    assert_eq!(delta.coarse.puts, 1);
    assert_eq!(delta.coarse.evictions, 1);
    assert_eq!(after.entries, 2);
    assert_eq!(after.coarse.evictions, 1);
    assert!(cache.get(Layer::Coarse, (0, 1))?.is_some());
    assert_eq!(cache.get(Layer::Coarse, (0, 0))?.unwrap()[0], 1.0);
    assert_eq!(cache.stats().coarse.disk_hits, 1);
    Ok(())
}

#[test]
fn dynamic_limit_expands_with_headroom_and_shrinks_under_pressure() {
    let floor = 512usize << 20;
    let max_cap = 8usize << 30;

    // 128 GiB server with 40 GiB available expands cleanly to max_cap (8 GiB).
    let srv = compute_dynamic_limit(600 << 20, floor, max_cap, 128 << 30, 40 << 30);
    assert_eq!(srv, max_cap);

    // 8 GiB laptop with 3.5 GiB available keeps 2 GiB OS reserve.
    let laptop = compute_dynamic_limit(512 << 20, 256 << 20, max_cap, 8 << 30, 3584 << 20);
    assert_eq!(laptop, 2048 << 20);

    // Under host RAM pressure (only 1.5 GiB free vs 4 GiB reserve on 32 GiB host), shrinks.
    let pressured = compute_dynamic_limit(6 << 30, floor, max_cap, 32 << 30, 1536 << 20);
    assert_eq!(pressured, 3584 << 20);

    // Never drops below soft floor.
    let min_clamped = compute_dynamic_limit(600 << 20, floor, max_cap, 32 << 30, 512 << 20);
    assert_eq!(min_clamped, floor);
}

#[test]
fn eviction_protects_latent_and_coarse_over_init_and_residual() -> Result<()> {
    // Budget fits 1 Coarse (96K) + 4 Latents (320K) + 2 Residuals (2048K) = ~2.5 MiB.
    let limit = 3usize << 20;
    let mut cache = Cache::new(limit);
    cache.put(Layer::Coarse, (0, 0), vec![1.0; Layer::Coarse.len()])?;
    for i in 0..4 {
        cache.put(Layer::Latent, (i, 0), vec![2.0; Layer::Latent.len()])?;
    }
    for i in 0..6 {
        cache.put(Layer::Init, (i, 0), vec![3.0; Layer::Init.len()])?;
    }
    // Flood with 1 MiB Residual tiles; Init & older Residuals should evict while Latent & Coarse survive.
    for i in 0..5 {
        cache.put(Layer::Residual, (i, 0), vec![4.0; Layer::Residual.len()])?;
    }
    assert!(cache.get(Layer::Coarse, (0, 0))?.is_some());
    for i in 0..4 {
        assert!(cache.get(Layer::Latent, (i, 0))?.is_some(), "latent {i} should stay hot");
    }
    let stats = cache.stats();
    assert!(stats.bytes <= limit);
    assert!(stats.residual.evictions > 0);
    assert_eq!(stats.latent.evictions, 0);
    assert_eq!(stats.coarse.evictions, 0);
    Ok(())
}

#[test]
fn disk_layer_persists_coarse_and_latent_across_eviction_and_restart() -> Result<()> {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("oxi-win-disk-test-{stamp}"));
    let one_latent = Layer::Latent.len() * 4;
    let mut cache = Cache::new(one_latent);
    cache.set_disk_dir(dir.clone());

    let latent_a: Vec<f32> = (0..Layer::Latent.len()).map(|i| (i as f32) * 0.25 - 10.0).collect();
    let latent_b = vec![42.5_f32; Layer::Latent.len()];
    let coarse_a = vec![-3.25_f32; Layer::Coarse.len()];

    cache.put(Layer::Coarse, (-5, 7), coarse_a.clone())?;
    cache.put(Layer::Latent, (-17, 33), latent_a.clone())?;
    // Putting a second latent evicts (-17, 33) and coarse (-5, 7) from the tiny RAM cache.
    cache.put(Layer::Latent, (0, 0), latent_b)?;
    // Init and Residual use anonymous spill, never persistent recipe files.
    cache.put(Layer::Init, (1, 2), vec![1.0; Layer::Init.len()])?;
    cache.put(Layer::Residual, (1, 2), vec![2.0; Layer::Residual.len()])?;
    assert!(!dir.join("init").exists());
    assert!(!dir.join("residual").exists());

    // Evicted Latent and Coarse reload bit-exact from disk and count as disk_hits.
    let reloaded_lat = cache.get(Layer::Latent, (-17, 33))?.expect("latent disk hit");
    assert_eq!(&*reloaded_lat, &latent_a);
    let reloaded_coarse = cache.get(Layer::Coarse, (-5, 7))?.expect("coarse disk hit");
    assert_eq!(&*reloaded_coarse, &coarse_a);
    assert_eq!(cache.stats().latent.disk_hits, 1);
    assert_eq!(cache.stats().coarse.disk_hits, 1);

    // Brand-new Cache (simulating server restart) also gets disk hits.
    let mut restarted = Cache::new(one_latent * 4);
    restarted.set_disk_dir(dir.clone());
    assert_eq!(
        &*restarted.get(Layer::Latent, (-17, 33))?.expect("restart latent disk hit"),
        &latent_a
    );
    assert_eq!(restarted.stats().latent.disk_hits, 1);

    // Truncated / corrupt file is safely ignored as a miss.
    let (_, bad_path) = Cache::disk_path(&dir, Layer::Latent, (9, 9)).unwrap();
    std::fs::create_dir_all(bad_path.parent().unwrap()).unwrap();
    std::fs::write(&bad_path, b"short").unwrap();
    assert!(restarted.get(Layer::Latent, (9, 9))?.is_none());
    assert_eq!(restarted.stats().latent.misses, 1);

    // A previously seen grid must never become a miss, even if the file disappears.
    std::fs::remove_dir_all(&dir)?;
    assert!(cache.get(Layer::Latent, (-17, 33)).is_err());
    Ok(())
}

#[test]
fn pressure_never_recomputes_a_decoder_key_or_appends_twice() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut cache = Cache::new(1); // every put and every promotion immediately evicts
    let layer = Layer::Residual;
    let mut produced = 0;
    for pass in 0..4 {
        if pass == 1 {
            // Managed warm-up precedes attachment of the persistent directory.
            cache.set_disk_dir(dir.path().to_owned());
        }
        for i in -2..2 {
            let key = (i, -i);
            let data = match cache.get(layer, key)? {
                Some(hit) => hit,
                None => {
                    produced += 1;
                    cache.put(layer, key, vec![i as f32; layer.len()])?
                }
            };
            assert!(data.iter().all(|&v| v == i as f32));
            assert_eq!(cache.stats().bytes, 0);
        }
    }
    let stats = cache.stats();
    assert_eq!(produced, 4);
    assert_eq!(stats.decoder_unique, 4);
    assert_eq!(stats.residual.disk_hits, 12);
    assert_eq!(stats.residual.evictions, 16);
    assert_eq!(stats.spill_bytes, 4 << 20);
    Ok(())
}

#[test]
fn failed_batch_eviction_blocks_retry_as_cold() -> Result<()> {
    let file = tempfile::NamedTempFile::new()?;
    let mut cache = Cache::new(1);
    cache.set_disk_dir(file.path().to_owned());
    let layer = Layer::Residual;
    assert!(cache.put(layer, (0, 0), vec![0.0; layer.len()]).is_err());
    assert!(cache.get(layer, (0, 1)).is_err());
    Ok(())
}
