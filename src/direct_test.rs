#[test]
fn only_the_short_final_strip_uses_fixed_reductions() {
    let mut x = CpuNhwc {
        b: 4,
        h: 64,
        w: 64,
        c: 128,
        data: Vec::new(),
    };
    assert_eq!(im2col_strip_rows(&x), 17);
    assert_eq!(small_gemm_start(&x, 64), 255);
    assert_eq!(small_gemm_start(&x, 128), 256);
    x.b = 1;
    assert_eq!(small_gemm_start(&x, 64), 64);
    x.w = 8;
    x.h = 8;
    assert_eq!(small_gemm_start(&x, 64), 0);
}

#[test]
fn short_matrix_reductions_preserve_the_low_order_term() {
    if !crate::EdmKernel::direct_available() {
        return;
    }
    // At an interior pixel these taps are terms 0, 384 and 512. The 512-wide
    // reduction cancels the large terms before adding 1. Balanced 384-wide
    // strips round the 1 away. Exercise both full panels and a narrow output.
    for cout in [64, 6] {
        let mut weights = vec![0.0; cout * 128 * 9];
        weights[0] = 1e8;
        weights[3] = -1e8;
        weights[4] = 1.0;
        let conv = Conv::new(&weights, 128, cout);
        for (w, expected) in [(3, 1.0), (22, 0.0)] {
            let x = CpuNhwc {
                b: 1,
                h: 3,
                w,
                c: 128,
                data: vec![1.0; 3 * w * 128],
            };
            let y = conv.apply(&x, &mut Vec::new());
            assert_eq!(y.data[(w + 1) * cout], expected);
        }
    }
}
