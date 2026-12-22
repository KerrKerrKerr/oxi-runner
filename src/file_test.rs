#[test]
fn validate_safetensors_inputs() {
    let values = [0.125, -0.5];
    let bytes = encode(&values);
    let view = TensorView::new(Dtype::F32, vec![1, 2], &bytes).unwrap();
    let raw = safetensors::tensor::serialize([("z", view)], None).unwrap();
    let f = SafeTensors::deserialize(&raw).unwrap();
    assert_eq!(floats(&f, "z", &[1, 2]).unwrap(), values);
    assert!(floats(&f, "z", &[2, 1]).is_err());
    assert!(floats(&f, "noise", &[1, 2]).is_err());
    assert!(decode(&bytes[1..]).is_err());
    assert!(decode(&encode(&[f32::NAN])).is_err());
}
