#[test]
fn first_eviction_writes_once_and_damage_is_fatal() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut spill = Spill::default();
    let key = (-3, 5);
    let data = [1.25, -0.0, -0.5, 654.0];
    assert!(spill.reload(key, data.len(), || None)?.is_none());
    spill.register(key, None)?;
    assert!(spill.register(key, None).is_err());
    assert!(spill.reload(key, data.len(), || None).is_err());
    for _ in 0..3 {
        spill.evict(key, &data, Some(dir.path()))?;
        let restored = spill.reload(key, data.len(), || None)?.unwrap();
        assert_eq!(
            bytemuck::cast_slice::<_, u8>(&restored),
            bytemuck::cast_slice::<_, u8>(&data)
        );
        assert_eq!(spill.bytes(), 16);
    }
    let file = spill.file.as_mut().unwrap();
    file.rewind()?;
    file.write_all(&[0x01])?;
    assert!(spill.reload(key, data.len(), || None).is_err());
    spill.file.as_mut().unwrap().set_len(0)?;
    assert!(spill.reload(key, data.len(), || None).is_err());
    Ok(())
}

#[test]
fn failed_spill_never_turns_a_known_key_into_a_miss() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let file = dir.path().join("not-a-directory");
    std::fs::write(&file, b"")?;
    let mut spill = Spill::default();
    spill.register((1, 2), None)?;
    assert!(spill.evict((1, 2), &[1.0], Some(&file)).is_err());
    assert!(spill.contains((1, 2)));
    assert_eq!(spill.bytes(), 0);
    assert!(spill.reload((1, 2), 1, || None).is_err());
    spill.evict((1, 2), &[1.0], Some(dir.path()))?;
    assert_eq!(spill.reload((1, 2), 1, || None)?.unwrap(), [1.0]);
    Ok(())
}

#[test]
fn noise_batch_pins_survive_lru_promotions() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = Some(dir.path());
    let mut tiles = TileLru::new(1, 2);
    tiles.insert((-1, 2), Arc::new(vec![1.0; 4]), root)?;
    let first = Arc::clone(tiles.lookup((-1, 2), root)?.unwrap());
    tiles.insert((3, -4), Arc::new(vec![2.0; 4]), root)?;
    let second = Arc::clone(tiles.lookup((3, -4), root)?.unwrap());
    assert_eq!(tiles.lookup((-1, 2), root)?.unwrap(), &first);
    assert_eq!(tiles.lookup((3, -4), root)?.unwrap(), &second);
    assert_eq!(first.as_slice(), [1.0; 4]);
    assert_eq!(second.as_slice(), [2.0; 4]);
    let (stats, bytes) = tiles.stats();
    assert_eq!(
        (stats.misses, stats.hits, stats.disk_hits, bytes),
        (2, 4, 2, 32)
    );
    Ok(())
}
