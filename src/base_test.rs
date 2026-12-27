#[test]
fn resample_down_and_up_match_pytorch() {
    let vals: Vec<f32> = (0..16).map(|i| i as f32).collect();
    let x = Tensor::<4>::from_data(TensorData::new(vals.clone(), [1, 1, 4, 4]), &Device::flex());
    let down = resample_gpu(x, Resample::Down)
        .try_into_vec_as::<f32>()
        .unwrap();
    assert_eq!(down, vec![0., 2., 8., 10.]);

    let nhwc = CpuNhwc {
        data: vals,
        b: 1,
        h: 4,
        w: 4,
        c: 1,
    };
    assert_eq!(nhwc.resample_down().data, vec![0., 2., 8., 10.]);

    let small = Tensor::<4>::from_data(
        TensorData::new(vec![1., 2., 3., 4.], [1, 1, 2, 2]),
        &Device::flex(),
    );
    let up = resample_gpu(small, Resample::Up)
        .try_into_vec_as::<f32>()
        .unwrap();
    let expected_up = vec![
        1., 1., 2., 2.,
        1., 1., 2., 2.,
        3., 3., 4., 4.,
        3., 3., 4., 4.,
    ];
    assert_eq!(up, expected_up);
    let small_cpu = CpuNhwc {
        data: vec![1., 2., 3., 4.],
        b: 1,
        h: 2,
        w: 2,
        c: 1,
    };
    assert_eq!(small_cpu.resample_up().data, expected_up);
}

#[test]
fn mp_concat_scales_unequal_channels_identically_to_mp_layers() {
    let (sa, sb) = mp_concat_scales(2, 6);
    assert!((sa - 2_f32.sqrt()).abs() < 1e-6);
    assert!((sb - (2_f32 / 3.).sqrt()).abs() < 1e-6);
    assert_eq!(mp_concat_scales(64, 64), (1., 1.));
}

#[test]
fn attention_channel_interleave_and_norm_match_unet_block() {
    let qkv_w = vec![
        1., 0., // ch 0: d0,q
        0., 1., // ch 1: d0,k
        1., 0., // ch 2: d0,v
        0., 1., // ch 3: d1,q
        1., 0., // ch 4: d1,k
        0., 1., // ch 5: d1,v
    ];
    let proj_w = vec![1., 0., 0., 1.];
    let conv = |w, cout| {
        Conv::from_oihw(
            w,
            cout,
            2,
            1,
            &Device::flex(),
            FloatDType::F32,
            EdmKernel::Matmul,
        )
    };
    let attn = Attention {
        num_heads: 1,
        qkv: conv(qkv_w, 6),
        proj: conv(proj_w, 2),
    };
    // NCHW [1,2,1,2] = [3, 0, 0, 4] -> NHWC [1,1,2,2] = [3, 0, 0, 4]
    let x = CpuNhwc {
        data: vec![3., 0., 0., 4.],
        b: 1,
        h: 1,
        w: 2,
        c: 2,
    };
    let out = attn.apply_cpu(&x, &mut Vec::new()).unwrap().to_nchw();
    assert_eq!(out.len(), 4);
    assert!(out.iter().all(|v| v.is_finite()));
    let w_hi = (2_f32.sqrt()).exp() / (1. + (2_f32.sqrt()).exp());
    let w_lo = 1. - w_hi;
    let s2 = 2_f32.sqrt();
    assert!((out[0] - w_lo * s2).abs() < 1e-3, "got {:?}", out);
    assert!((out[2] - w_hi * s2).abs() < 1e-3, "got {:?}", out);
}
