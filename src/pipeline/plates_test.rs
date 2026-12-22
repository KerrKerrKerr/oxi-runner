// diffusion_tectonics.sample(signed_seed, GAME_PLATES, np.float32([[i], [j]]), 256*bpp)
#[test]
fn raw_heights_match_game_plates() {
    for (seed, i, j, bpp, metres) in [
        (0_i64, 1, 42, 1., 1390.7959),
        (42, -23, 7, 1., -4058.7124),
        (42, 7, -23, 1., -2091.1362),
        (42, 3333, 534, 1.3, 353.76202),
        (-1, -23, 7, 1., -3.01361),
        (-1, -23, 7, 0.625, -394.20926),
        (-3216549870002321541, -23, 7, 2.5, 7.198284),
        (i64::MAX, 200, -80, 1., -120.),
        (i64::MIN, 0, 0, 1., 386.90143),
        (0, 0, 0, 1., -1432.0862),
    ] {
        let actual = elevation(seed as u64, i, j, bpp);
        assert!(
            (actual - metres).abs() < 0.001,
            "seed {seed} at ({i},{j}): {actual} vs {metres}"
        );
    }
}

#[test]
fn texture_seeds_wrap_between_octaves() {
    // The XOR masks make the coast and detail starting seeds i32::MAX, respectively.
    for (seed, metres) in [(-1822_i64, 1415.8029), (-6996, 985.5208)] {
        let actual = elevation(seed as u64, 3333, 534, 1.);
        assert!(
            (actual - metres).abs() < 0.001,
            "seed {seed}: {actual} vs {metres}"
        );
    }
}
