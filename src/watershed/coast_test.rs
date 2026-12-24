mod beach_tests {
    use super::*;
    use crate::watershed::drainage::{aggregate, drainage};

    // Two islands separated by a one-cell-wide causeway across a coarse tile seam.
    fn elevation(x: i32, z: i32, bridge_sqrt_m: f32) -> f32 {
        if (19..21).contains(&x) && z == 20 {
            bridge_sqrt_m
        } else if (14..26).contains(&x) && (17..24).contains(&z) && !(19..21).contains(&x) {
            20.0
        } else {
            -5.0
        }
    }

    fn discover_side(x: i32, bridge_sqrt_m: f32, vmpb: f32) -> Coast {
        let key = tile_key(x, 20);
        let (sx, sz) = tile_start(key);
        discover(
            |k| {
                let (i, j) = tile_start(k);
                let mut field = Vec::new();
                for x in i..i + SIDE {
                    for z in j..j + SIDE {
                        field.push(elevation(x, z, bridge_sqrt_m));
                    }
                }
                Ok(CoarseTile {
                    field,
                    temperature: vec![],
                    rain: vec![],
                })
            },
            key,
            (x - sx, 20 - sz),
            vmpb,
        )
        .unwrap()
    }

    #[test]
    fn coarse_beach_split_uses_blocks_and_keeps_inland_plains() {
        // 12² metres is 18 blocks at 8 m/block, exactly 24 at 6 m/block.
        let left = discover_side(16, 12.0, 8.0);
        let right = discover_side(23, 12.0, 8.0);
        assert_eq!(left.land.iter().filter(|&&b| b).count(), 35);
        assert_eq!(right.land.iter().filter(|&&b| b).count(), 35);
        assert!(left.base.0 < right.base.0);
        let joined = discover_side(16, 12.0, 6.0);
        assert_eq!(joined.land.iter().filter(|&&b| b).count(), 72);
        assert!(continent_cell(0, 0, 5.5, |_, _| Ok(1.0)).unwrap());
        assert!(!continent_cell(0, 0, 5.5, |_, z| Ok(if z == 1 { -1.0 } else { 1.0 })).unwrap());
    }

    #[test]
    fn independent_surveys_agree_on_beach_ownership() {
        let survey = |anchor, coarse_bridge| {
            let mut coast = discover_side(anchor, coarse_bridge, 5.5);
            let (_, land, size, _) = latent_terrain(&mut coast, 5.5, |keys| {
                let mut tiles = Vec::new();
                for &(a, b) in keys {
                    let mut tile = Vec::new();
                    for di in -STENCIL_PAD..STRIDE + STENCIL_PAD {
                        let x = (a * STRIDE + di).div_euclid(CELL);
                        for dj in -STENCIL_PAD..STRIDE + STENCIL_PAD {
                            let z = (b * STRIDE + dj).div_euclid(CELL);
                            tile.push(elevation(x, z, 4.0));
                        }
                    }
                    tiles.push(tile);
                }
                Ok(tiles)
            })
            .unwrap();
            let base = coast.base;
            for x in [16, 23] {
                let i = x - base.0;
                let j = 20 - base.1;
                let owns = (0..coast.size as i32).contains(&i)
                    && coast.land[i as usize * coast.size + j as usize];
                assert_eq!(owns, x == anchor);
            }
            move |x: i32| {
                let i = x - base.0 * CELL;
                let j = (20 - base.1) * CELL + CELL / 2;
                (0..size as i32).contains(&i) && land[i as usize * size + j as usize]
            }
        };
        // Also check a coarse ridge that resolves to a low bridge only in
        // the latent survey. Both sides must remain independently discoverable.
        for coarse_bridge in [4.0, 20.0] {
            let left = survey(16, coarse_bridge);
            let right = survey(23, coarse_bridge);
            for x in 16 * CELL..24 * CELL {
                assert_ne!(left(x), right(x), "gap or overlap at {x}");
            }
            assert!(left(16 * CELL) && right(23 * CELL));
        }
    }

    #[test]
    fn a_single_high_beach_cell_does_not_trigger_a_second_survey() {
        let c = CELL as usize;
        let n = 10 * c;
        let mut field = vec![-5.0; n * n];
        for i in 2 * c..6 * c {
            field[i * n + 2 * c..i * n + 6 * c].fill(40.0);
        }
        for i in 6 * c..8 * c {
            field[i * n + 3 * c..i * n + 4 * c].fill(if i < 7 * c { 1.0 } else { 40.0 });
        }
        let mut coarse = vec![false; 100];
        for i in 2..6 {
            coarse[i * 10 + 2..i * 10 + 6].fill(true);
        }
        coarse[63] = true;
        coarse[73] = true;
        let original = coarse.clone();
        let land = connected_land(&field, n, &mut coarse, 10, Some(73));
        assert_eq!(coarse, original);
        assert!(land[3 * c * n + 3 * c]);
    }

    #[test]
    fn split_beach_stays_dry_and_both_rivers_cross_low_shore_to_real_sea() {
        let c = CELL as usize;
        let n = 16 * c;
        let mut field = vec![-15.0; n * n];
        for i in 2 * c..14 * c {
            for j in 2 * c..14 * c {
                if !(7 * c..9 * c).contains(&i) {
                    // The last three drainage cells slope down to the sea.
                    field[i * n + j] = (14 * c - j) as f32 * 0.5;
                } else if (7 * c..8 * c).contains(&j) {
                    field[i * n + j] = 2.0;
                }
            }
        }
        let select = |i: usize, heights: &[f32]| {
            let mut coarse = vec![false; 16 * 16];
            coarse[i * 16 + 6] = true;
            connected_land(heights, n, &mut coarse, 16, Some(i * 16 + 6))
        };
        let left = select(4, &field);
        let right = select(11, &field);
        let ocean = connected_ocean(&field, n, n);
        for p in 0..n * n {
            assert_eq!(left[p] ^ right[p], field[p] >= 0.0);
            assert_eq!(ocean[p], field[p] < 0.0);
        }
        assert_ne!(land_key([0, 0], &left, n), land_key([0, 0], &right, n));
        for (i, land) in [(4, left), (11, right)] {
            let reg = aggregate(77, [0, 0], 30.0 / 11.0, 5.5, &field, &land, n, None, 1.0);
            let graph = drainage(&reg, 16.0);
            let mut p = 2 * i * reg.n + 18;
            let mut crossed_beach = false;
            for _ in 0..reg.n {
                if graph.ocean[p] {
                    break;
                }
                crossed_beach |= (0.0..BEACH_HEIGHT).contains(&reg.field[p]);
                assert!(graph.receiver[p] >= 0);
                p = graph.receiver[p] as usize;
            }
            assert!(crossed_beach);
            assert!(graph.ocean[p] && reg.field[p] < 0.0 && graph.runoff[p] > 0.0);
        }
        // A genuine high connection still aliases both lookups to one projection.
        for i in 7 * c..9 * c {
            field[i * n + 7 * c..i * n + 8 * c].fill(BEACH_HEIGHT);
        }
        assert_eq!(select(4, &field), select(11, &field));
    }
}
