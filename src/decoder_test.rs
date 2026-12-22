#[test]
fn subpixel_order_matches_pytorch() {
    let input = |dims: [usize; 4]| {
        let values = (0..dims.iter().product::<usize>())
            .map(|i| i as f32)
            .collect::<Vec<_>>();
        Tensor::from_data(TensorData::new(values, dims), &Device::flex())
    };
    let packed = pack(input([2, 1, 16, 24]))
        .try_into_vec_as::<f32>()
        .unwrap();
    for (i, v) in packed.iter().enumerate() {
        let k = i / 6 % 64;
        assert_eq!(
            *v,
            (i / 384 * 384 + (i / 3 % 2 * 8 + k / 8) * 24 + i % 3 * 8 + k % 8) as f32
        );
    }
    let pixels = expand(input([2, 8, 2, 3]))
        .try_into_vec_as::<f32>()
        .unwrap();
    for (i, v) in pixels.iter().enumerate() {
        let (y, x) = (i / 6 % 4, i % 6);
        assert_eq!(
            *v,
            (i / 24 * 24 + (y % 2 * 2 + x % 2) * 6 + y / 2 * 3 + x / 2) as f32
        );
    }
}
