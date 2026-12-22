#[test]
fn gaussian_crosses_four_tiles_in_chw_order() {
    // world_pipeline.gaussian_noise_patch, tile_h=tile_w=3. The second
    // channel starts halfway through a Marsaglia pair.
    let patch = gaussian(u64::MAX, -1, 2, 3, 2);
    let expected = [
        -0.43156248,
        -0.44415632,
        0.43807423,
        2.4184742,
        0.769648,
        -1.3170619,
        -0.11212357,
        -0.08027531,
        -1.4279809,
        0.5693938,
        0.61713135,
        0.09385737,
        -1.544127,
        0.55646104,
        1.956081,
        2.3661087,
        -0.5364445,
        1.0691822,
    ];
    assert_eq!(patch.len(), expected.len());
    for (value, target) in patch.iter().zip(expected) {
        assert!((value - target).abs() < 2e-7);
    }
    let tile = gaussian(u64::MAX, 0, 3, 3, 2);
    assert_eq!(patch[13..15], tile[9..11]);
}

#[test]
fn coarse_inputs_match_pinned_world_pipeline() {
    // tools/upstream.py coarse_inputs: ctx=(0,-1,0) and (0,-3,2).
    let model = Conditioning::load(Path::new(""), None).unwrap();
    for (seed, i, j, first_noise, at_12_32) in [
        (
            12345,
            -48,
            0,
            -0.09324712,
            [1.0557636, -0.58093536, 0.7910071, -0.06676623, -0.08873209],
        ),
        (
            u64::MAX - 1,
            -144,
            96,
            -0.65551865,
            [-0.706382, -0.65953684, 0.57520014, -1.1482248, -0.3210106],
        ),
    ] {
        let (noise, condition, labels) = model.inputs(seed, i, j);
        assert_eq!((noise.len(), condition.len()), (6 * 4096, 5 * 4096));
        assert!((noise[0] - first_noise).abs() < 1e-7);
        for (c, expected) in at_12_32.into_iter().enumerate() {
            assert!((condition[c * 4096 + 12 * 64 + 32] - expected).abs() < 2e-6);
            assert!((labels[c] + 2.7725887).abs() < 1e-6);
        }
    }
}

#[test]
fn malformed_quantiles_are_rejected_at_load() {
    let mut stats: serde_json::Value =
        serde_json::from_slice(include_bytes!("synthetic_map_stats.json")).unwrap();
    stats["noise_quantile_tables"][2][1] = stats["noise_quantile_tables"][2][0].clone();
    assert!(Stats::parse(&serde_json::to_vec(&stats).unwrap()).is_err());
}

#[test]
fn plains_matches_python_and_keeps_climate_and_protected_land() {
    // First row of a diffusion_plains.nudge_coarse fixture with unit weights.
    let mut padded = vec![0.; 6 * 3 * 8];
    for p in 0..24 {
        padded[p] = 18. + ((p / 8 * 7 + p % 8 * 3) % 11) as f32;
        padded[p + 24] = padded[p] - 4.;
        padded[p + 48] = p as f32;
    }
    let original = plains(12345, 0, -16, 48, 1, 6, &padded);
    assert_eq!(&original[..6], &[28., 20., 23., 26., 18., 21.]);
    let adjusted = plains(12345, 70, -16, 48, 1, 6, &padded);
    assert_eq!(&adjusted[12..], &original[12..]);
    let expected = [
        24.15, 23.85, 23., 26., 20.865236, 21.170614, 22.796, 22.496, 19., 22., 18.834435, 17.40513,
    ];
    for (value, target) in adjusted.iter().zip(expected) {
        assert!((value - target).abs() < 5e-6);
    }

    padded[24 + 9] = -1.;
    padded[10] = 50.;
    let protected = plains(12345, 100, -16, 48, 1, 6, &padded);
    assert_eq!(&protected[..2], &[28., 50.]);
    assert_eq!(&protected[6..8], &[-1., 16.]);
}
