#[test]
fn prefer_direct_only_on_supported_cpu_fp32() {
    let cpu = Device::flex();
    assert_eq!(
        EdmKernels::preferred(&cpu, FloatDType::F16),
        EdmKernels::both(EdmKernel::Matmul)
    );
    for threads in [1, 2, 8] {
        let kernels = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| EdmKernels::preferred(&Device::flex(), FloatDType::F32));
        assert_eq!(
            kernels.coarse == EdmKernel::Direct,
            EdmKernel::direct_available()
        );
        assert_eq!(
            kernels.base == EdmKernel::Direct,
            EdmKernel::direct_available() && threads > 1
        );
    }
    assert!(EdmKernel::Matmul.validate(&cpu, FloatDType::F32).is_ok());
    assert!(EdmKernel::Direct.validate(&cpu, FloatDType::F16).is_err());
    assert_eq!(
        EdmKernel::Direct.validate(&cpu, FloatDType::F32).is_ok(),
        EdmKernel::direct_available()
    );
}

#[cfg(target_arch = "x86_64")]
#[test]
fn edm_direct_matches_matmul_across_levels_and_reused_padding() {
    if !EdmKernel::direct_available() {
        return;
    }
    let mut pad = vec![f32::NAN; 4096];
    let mut state = 0x1345_6412_u32;
    let mut values = |n: usize| -> Vec<f32> {
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                state as i32 as f32 / i32::MAX as f32 * 0.1
            })
            .collect()
    };
    for (cin, cout, width, k, direct) in [
        (6, 128, 13, 3, true),
        (128, 128, 11, 3, true),
        (128, 64, 8, 3, true),
        (128, 6, 11, 3, true),
        (64, 5, 9, 3, true),
        (96, 5, 10, 3, true),
        (192, 128, 16, 3, true),
        (256, 192, 8, 3, true),
        (288, 96, 8, 3, true),
        (384, 288, 8, 3, true),
        (96, 192, 8, 1, false),
        (80, 80, 7, 3, false),
    ] {
        let x = CpuNhwc {
            b: 2,
            h: 3,
            w: width,
            c: cin,
            data: values(2 * 3 * width * cin),
        };
        let weights = values(cin * cout * k * k);
        let conv = |kernel| {
            Conv::from_oihw(
                weights.clone(),
                cout,
                cin,
                k,
                &Device::flex(),
                FloatDType::F32,
                kernel,
            )
        };
        let reference = conv(EdmKernel::Matmul)
            .apply_cpu(&x, &mut Vec::new())
            .unwrap();
        let candidate = conv(EdmKernel::Direct);
        assert_eq!(matches!(candidate.0, ConvImpl::Direct(_)), direct);
        assert_eq!(candidate.dtype(), DType::F32);
        let result = candidate.apply_cpu(&x, &mut pad).unwrap();
        assert_eq!(result.data.len(), reference.data.len());
        for (i, (a, b)) in reference.data.iter().zip(result.data).enumerate() {
            assert!((a - b).abs() < 5e-6, "{cin}->{cout} at {i}: {a} vs {b}");
        }
    }
}
