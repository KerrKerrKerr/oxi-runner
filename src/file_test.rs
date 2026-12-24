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

#[test]
fn decode_f16_safetensors_inputs() {
    // 0.0, -0.0, 1.0, -2.0, 65504.0, smallest positive subnormal (2^-24), largest subnormal
    let bits: [u16; 7] = [0x0000, 0x8000, 0x3c00, 0xc000, 0x7bff, 0x0001, 0x03ff];
    let expected: [f32; 7] = [
        0.0,
        -0.0,
        1.0,
        -2.0,
        65504.0,
        2.0_f32.powi(-24),
        1023.0 * 2.0_f32.powi(-24),
    ];
    let bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
    let view = TensorView::new(Dtype::F16, vec![7], &bytes).unwrap();
    let raw = safetensors::tensor::serialize([("w", view)], None).unwrap();
    let f = SafeTensors::deserialize(&raw).unwrap();
    let got = floats(&f, "w", &[7]).unwrap();
    assert_eq!(got.len(), expected.len());
    for (g, e) in got.iter().zip(expected.iter()) {
        assert_eq!(g.to_bits(), e.to_bits(), "got {g} vs expected {e}");
    }
    assert!(decode_f16(&bytes[1..]).is_err());
    // +Inf (0x7c00) and NaN (0x7e00) must be rejected.
    assert!(decode_f16(&0x7c00_u16.to_le_bytes()).is_err());
    assert!(decode_f16(&0x7e00_u16.to_le_bytes()).is_err());
}
