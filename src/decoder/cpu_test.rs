fn tensor(data: Vec<f32>, shape: [usize; 4]) -> Tensor<4> {
    Tensor::from_data(TensorData::new(data, shape), &Device::flex())
}

#[test]
fn input_pack_and_biased_pixel_shuffle_match_tensor_path_across_batches() {
    let z: Vec<_> = (0..2 * Z_LEN).map(|i| -(i as f32)).collect();
    let noise: Vec<_> = (0..2 * PIXELS).map(|i| i as f32).collect();
    let actual = pack(&z, &noise).to_nchw();
    let expected = Tensor::cat(
        vec![
            tensor(z, [2, 4, 64, 64]),
            super::pack(tensor(noise, [2, 1, 512, 512])),
        ],
        1,
    );
    assert_eq!(actual, expected.try_into_vec_as::<f32>().unwrap());

    for c in [4, 128, 256] {
        let src = CpuNhwc {
            b: 2,
            h: 3,
            w: 5,
            c,
            data: (0..2 * 3 * 5 * c).map(|i| i as f32).collect(),
        };
        let bias: Vec<_> = (0..c).map(|i| i as f32 * -0.5).collect();
        let expected =
            super::expand(tensor(src.to_nchw(), [2, c, 3, 5]) + tensor(bias.clone(), [1, c, 1, 1]));
        assert_eq!(
            expand(src, &bias).to_nchw(),
            expected.try_into_vec_as::<f32>().unwrap()
        );
    }
}

#[test]
fn convolutions_match_flex_at_edges_tails_and_batch_boundaries() {
    let mut state = 12345_u32;
    let mut samples = |len, scale| -> Vec<f32> {
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state as i32 as f32 / i32::MAX as f32) * scale
            })
            .collect()
    };
    let mut kernels = vec![CpuKernel::Matmul];
    if CpuKernel::preferred() == CpuKernel::Direct {
        kernels.push(CpuKernel::Direct);
    }
    for kernel in kernels {
        let mut padding = Vec::new();
        // Change width and channel count without discarding the padding workspace.
        for (c, out, w) in [
            (68, 128, 7),
            (128, 256, 10),
            (64, 128, 8),
            (32, 32, 6),
            (32, 4, 11),
            (32, 4, 1),
        ] {
            let x = CpuNhwc {
                b: 2,
                h: 3,
                w,
                c,
                data: samples(2 * 3 * w * c, 1.0),
            };
            let weights = samples(9 * c * out, 0.02);
            let reference = super::Conv {
                weight: tensor(weights.clone(), [out, c, 3, 3]),
                bias: Tensor::zeros([out], &Device::flex()),
            };
            let expected = reference
                .apply(tensor(x.to_nchw(), [2, c, 3, w]))
                .try_into_vec_as::<f32>()
                .unwrap();
            let conv = Conv::new(weights, vec![0.0; out], c, out, kernel);
            let actual = conv.apply(&x, &mut padding).unwrap().to_nchw();
            assert_eq!(actual.len(), expected.len());
            for (i, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
                assert!(
                    (a - b).abs() < 5e-6,
                    "{kernel:?} {c}->{out} w={w} at {i}: {a} vs {b}"
                );
            }
        }
    }
}

#[test]
fn fused_bias_silu_and_residual_follow_flex_including_negative_tail() {
    let mut x = CpuNhwc {
        b: 1,
        h: 1,
        w: 2,
        c: 4,
        data: vec![-100., -0.5, 0., 0.5, 2., -2., 100., -5.],
    };
    let bias = vec![0.5, -0.3, -1.5, 3.0];
    let input = tensor(x.data.clone(), [1, 1, 2, 4]);
    let b = tensor(bias.clone(), [1, 1, 1, 4]);
    let activated = burn::tensor::activation::silu(input.clone() + b.clone());
    let mut hidden = x.clone();
    activate(&mut hidden, &bias);
    assert_eq!(
        hidden.data,
        activated.clone().try_into_vec_as::<f32>().unwrap()
    );
    add_residual(&mut x, hidden, &bias);
    let expected = input + (activated + b) * 0.2;
    assert_eq!(x.data, expected.try_into_vec_as::<f32>().unwrap());
}
