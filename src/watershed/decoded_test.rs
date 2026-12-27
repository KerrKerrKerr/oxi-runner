#[test]
fn reconstructed_tiles_survive_repeated_eviction_and_reset_with_seed() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut tiles = DecodedTileCache::new(5.5);
    tiles.cache = TileLru::new(1, DECODE_PX as usize);
    let len = (DECODE_PX * DECODE_PX) as usize;
    for pass in 0..3 {
        for i in [-1, 0, 1] {
            let key = (i, -i);
            if tiles.cache.lookup(key, Some(dir.path()))?.is_none() {
                assert_eq!(pass, 0, "reconstructed an evicted elevation tile");
                tiles
                    .cache
                    .insert(key, Arc::new(vec![i as f32; len]), Some(dir.path()))?;
            }
            assert!(tiles.cache.peek(key).iter().all(|&x| x == i as f32));
        }
    }
    let (stats, bytes) = tiles.stats();
    assert_eq!(stats.misses, 3);
    assert_eq!(stats.disk_hits, 6);
    assert_eq!(bytes, (3 * len * 4) as u64);
    tiles.clear();
    assert_eq!(tiles.stats(), (LayerCacheStats::default(), 0));
    tiles
        .cache
        .insert((0, 0), Arc::new(vec![42.0; len]), Some(dir.path()))?;
    assert_eq!(tiles.cache.peek((0, 0))[0], 42.0);
    Ok(())
}
