#[test]
fn edm_kernel_switch_isolates_cpu_cache_recipes() {
    use oxi_runner::{EdmKernel::*, EdmKernels};
    let cache = |coarse, base, device: &str| {
        let mut spec = test_spec(PathBuf::from("cache"));
        spec.device = device.to_owned();
        spec.edm_kernels = EdmKernels { coarse, base };
        TileCache::new(spec)
    };
    let matmul = cache(Matmul, Matmul, "cpu");
    let direct = cache(Direct, Direct, "cpu");
    let serial = cache(Direct, Matmul, "cpu");
    assert_ne!(serial.dir(), direct.dir());
    assert_ne!(serial.dir(), matmul.dir());
    assert_ne!(matmul.dir(), direct.dir());
    assert_ne!(matmul.windows_dir(), direct.windows_dir());
    assert_ne!(matmul.plan_dir(), direct.plan_dir());
    assert_eq!(
        cache(Matmul, Matmul, "cuda").dir(),
        cache(Direct, Direct, "cuda").dir()
    );
}
