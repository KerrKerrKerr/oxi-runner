#[test]
fn karras_matches_world_pipeline() {
    let s = sigmas();
    assert!(s.windows(2).all(|pair| pair[0] > pair[1]));
    for (index, expected) in [
        (0, 79.999985),
        (9, 3.1708412),
        (15, 0.098973416),
        (19, 0.002),
    ] {
        assert!((s[index] / expected - 1.).abs() < 3e-6);
    }
    assert_eq!(s[20], 0.);
}

#[test]
fn mpconv_uses_global_rms_and_per_filter_fan_in() {
    use safetensors::{Dtype, tensor::TensorView};
    let raw = file::encode(&[3., 4., 0., 0.]);
    let view = TensorView::new(Dtype::F32, vec![2, 2], &raw).unwrap();
    let bytes = safetensors::tensor::serialize([("w", view)], None).unwrap();
    let weights = Weights {
        file: SafeTensors::deserialize(&bytes).unwrap(),
        device: Device::flex(),
        dtype: FloatDType::F32,
        kernel: EdmKernel::Matmul,
    };
    let w = weights.normalized("w", &[2, 2], -2.).unwrap();
    let scale = -2. / (2_f32.sqrt() * 2.5001);
    assert!((w[0] - 3. * scale).abs() < 1e-6);
    assert!((w[1] - 4. * scale).abs() < 1e-6);
    assert_eq!(w[2..], [0., 0.]);
    assert!(weights.normalized("w", &[1, 4], 1.).is_err());
}
