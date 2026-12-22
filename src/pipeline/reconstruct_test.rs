mod tests {
    use super::*;

    fn rect(i: i32, j: i32, h: usize, w: usize) -> Rect {
        Rect { i, j, h, w }
    }

    fn coords(r: Rect) -> (i32, i32, usize, usize) {
        (r.i, r.j, r.h, r.w)
    }

    #[test]
    fn bounds_round_outward_before_padding() {
        let r = rect(-9, 245, 21, 35);
        let (residual, low) = elev_bounds(r);
        assert_eq!(coords(residual), (-72, 184, 144, 152));
        assert_eq!(coords(low), (-9, 23, 18, 19));
        assert_eq!(coords(climate_bounds(r)), (-9, -8, 18, 18));
        assert_eq!(coords(scale_bounds(r, 1)), coords(r));
        assert_eq!(coords(scale_bounds(r, 3)), (-4, 80, 9, 15));
    }

    fn fields(r: Rect, channels: usize, f: impl Fn(i32, i32, usize) -> f32) -> Grid {
        let mut g = zeros(r, channels);
        for (p, value) in g.data.iter_mut().enumerate() {
            let i = r.i + (p / r.w % r.h) as i32;
            let j = r.j + (p % r.w) as i32;
            *value = f(i, j, p / (r.h * r.w));
        }
        g
    }

    fn terrain(r: Rect) -> (Grid, Grid) {
        let (high, low) = elev_bounds(r);
        let residual = fields(high, 1, |i, j, _| {
            ((29 * i + 13 * j).rem_euclid(251) - 125) as f32 / 49.
        });
        let latent = fields(low, 5, |i, j, c| {
            if c == 4 {
                ((11 * i + 37 * j).rem_euclid(509) - 200) as f32 / 193.
            } else {
                0.
            }
        });
        let coarse = fields(climate_bounds(r), 6, |i, j, c| {
            let h = ((3 * i - 7 * j).rem_euclid(29) - 8) as f32;
            match c {
                0 => h,
                1 => h - 19.,
                2 => 20. - h.max(0.).powi(2) * 0.004 + i.rem_euclid(5) as f32 / 8.,
                3 => (19 * i + 8 * j) as f32,
                4 => 900. + (32 * i - 27 * j).rem_euclid(231) as f32,
                _ => 27. + (13 * j + 19 * i).rem_euclid(72) as f32,
            }
        });
        let elev = elevation(r, &residual, &latent);
        let weather = climate(&elev, &coarse);
        (elev, weather)
    }

    #[test]
    fn reconstruction_matches_world_pipeline_cpu() {
        // PyTorch 2.5.1: _compute_elev on a larger square, cropped to the
        // native request, then _compute_climate and _get_terrain.
        let r = rect(-9, 245, 21, 35);
        for (scale, expected) in [
            (
                1,
                [
                    -319.29904,
                    20.226534,
                    -3.9121094,
                    1049.0757,
                    58.8125,
                    -0.0039936407,
                ],
            ),
            (
                3,
                [
                    -186.76117,
                    20.242338,
                    -10.304036,
                    1_000.194,
                    55.98263,
                    -0.003995952,
                ],
            ),
        ] {
            let (elev, weather) = terrain(scale_bounds(r, scale));
            let elev = resample(r, scale, &elev);
            let weather = resample(r, scale, &weather);
            assert_eq!(weather.data.len(), r.h * r.w * 5);
            let actual = elev
                .data
                .iter()
                .chain(&weather.data)
                .skip(r.h * r.w - 1)
                .step_by(r.h * r.w);
            let tolerances = [0.002, 1e-5, 1e-5, 0.0003, 2e-5, 1e-8];
            for ((x, target), tol) in actual.zip(expected).zip(tolerances) {
                assert!((x - target).abs() < tol, "scale {scale}: {x} vs {target}");
            }
        }
    }

    #[test]
    fn independent_wide_crop_agrees_with_larger_square_to_the_edges() {
        let large = rect(-128, -128, 256, 256);
        let small = rect(-16, -80, 32, 160);
        let (h, c) = terrain(large);
        let (crop_h, crop_c) = terrain(small);
        assert_eq!(crop_h.data, resample(small, 1, &h).data);
        assert_eq!(crop_c.data, resample(small, 1, &c).data);
    }

    #[test]
    fn constant_relief_in_oversized_inputs_includes_residual_on_both_decodes() {
        let r = rect(-24, 11, 1, 1);
        let (high, low) = elev_bounds(rect(-50, -9, 60, 60));
        let residual = fields(high, 1, |_, _, _| 1.);
        let latents = fields(low, 5, |_, _, c| if c == 4 { 1. } else { 0. });
        let h = elevation(r, &residual, &latents);
        let expected = (38.6_f32 - 31.4 + 0.7 + 0.7).powi(2);
        assert!((h.data[0] - expected).abs() < 0.0002);
    }

    #[test]
    fn water_and_flat_land_use_default_lapse_rate() {
        let r = rect(-1, -1, 1, 2);
        let mut elev = zeros(r, 1);
        elev.data.copy_from_slice(&[-500., 1000.]);
        for root in [-20., 10.] {
            let coarse = fields(climate_bounds(r), 6, |_, _, c| {
                [root, 0., 10., 3., 724., 4.][c]
            });
            let result = climate(&elev, &coarse);
            let sea = 10. + 0.0065 * root.max(0.).powi(2);
            assert!((result.data[0] - sea).abs() < 1e-5);
            assert!((result.data[1] - (sea - 6.5)).abs() < 1e-5);
            assert_eq!(&result.data[2..8], &[3., 3., 724., 724., 4., 4.]);
            assert!((result.data[8] + 0.0065).abs() < 1e-8);
        }
    }

    #[test]
    fn local_regression_uses_two_percent_land_cutoff_and_clips_both_ends() {
        let mut coarse = zeros(rect(0, 0, 15, 15), 6);
        for p in 0..5 {
            coarse.data[p] = p as f32 + 1.;
            coarse.data[450 + p] = -coarse.data[p].powi(2);
        }
        assert_eq!(lapse_rate(&coarse, 0), -0.012);
        coarse.data[4] = -5.;
        assert_eq!(lapse_rate(&coarse, 0), -0.0065);
        coarse.data[4] = 5.;
        for t in &mut coarse.data[450..455] {
            *t = -*t;
        }
        assert_eq!(lapse_rate(&coarse, 0), 0.);
    }

    #[test]
    fn half_pixel_weights_survive_large_negative_coordinates_and_singletons() {
        let r = rect(-1_900_000_000, -1_900_000_001, 1, 1);
        let input = fields(scale_bounds(r, 64), 2, |i, j, c| {
            if c == 0 {
                (i + 29_687_500) as f32
            } else {
                (j + 29_687_500) as f32
            }
        });
        assert_eq!(resample(r, 64, &input).data, [-0.4921875, -0.5078125]);
    }
}
