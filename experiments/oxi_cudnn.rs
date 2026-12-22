//! Benchmark-only, single host thread, one CUDA device. Included inside burn-cubecl.
use crate::{
    kernel::into_contiguous, ops::numeric::empty_device_contiguous_dtype, tensor::CubeTensor,
};
use burn_std::DType;
use cubecl::cuda::CudaServer;
use std::{cell::RefCell, collections::HashMap, ffi::c_void, ptr::null_mut};

type Ptr = *mut c_void;

// cuDNN 9 legacy forward API. Tensor and filter storage are NHWC, computation
// is FP32, with tensor ops for FP16 and FMA (no TF32) for FP32.
const NHWC: i32 = 1;
const PRECOMP_GEMM: i32 = 1;

#[link(name = "cudnn")]
unsafe extern "C" {
    fn cudnnGetVersion() -> usize;
    fn cudnnCreate(d: *mut Ptr) -> i32;
    fn cudnnDestroy(d: Ptr) -> i32;
    fn cudnnSetStream(d: Ptr, stream: Ptr) -> i32;
    fn cudnnCreateTensorDescriptor(d: *mut Ptr) -> i32;
    fn cudnnDestroyTensorDescriptor(d: Ptr) -> i32;
    fn cudnnCreateFilterDescriptor(d: *mut Ptr) -> i32;
    fn cudnnDestroyFilterDescriptor(d: Ptr) -> i32;
    fn cudnnCreateConvolutionDescriptor(d: *mut Ptr) -> i32;
    fn cudnnDestroyConvolutionDescriptor(d: Ptr) -> i32;
    fn cudnnSetTensor4dDescriptor(
        d: Ptr,
        layout: i32,
        ty: i32,
        n: i32,
        c: i32,
        h: i32,
        w: i32,
    ) -> i32;
    fn cudnnSetFilter4dDescriptor(
        d: Ptr,
        ty: i32,
        layout: i32,
        n: i32,
        c: i32,
        h: i32,
        w: i32,
    ) -> i32;
    fn cudnnSetConvolution2dDescriptor(
        d: Ptr,
        ph: i32,
        pw: i32,
        sh: i32,
        sw: i32,
        dh: i32,
        dw: i32,
        mode: i32,
        ty: i32,
    ) -> i32;
    fn cudnnSetConvolutionMathType(d: Ptr, math: i32) -> i32;
    fn cudnnGetConvolutionForwardWorkspaceSize(
        handle: Ptr,
        x: Ptr,
        w: Ptr,
        conv: Ptr,
        y: Ptr,
        algo: i32,
        bytes: *mut usize,
    ) -> i32;
    fn cudnnConvolutionForward(
        handle: Ptr,
        alpha: &f32,
        x: Ptr,
        xp: Ptr,
        w: Ptr,
        wp: Ptr,
        conv: Ptr,
        algo: i32,
        scratch: Ptr,
        bytes: usize,
        beta: &f32,
        y: Ptr,
        yp: Ptr,
    ) -> i32;
    fn cudnnAddTensor(
        handle: Ptr,
        alpha: &f32,
        b: Ptr,
        bp: Ptr,
        beta: &f32,
        y: Ptr,
        yp: Ptr,
    ) -> i32;
}

#[track_caller]
fn check(status: i32) {
    assert_eq!(status, 0, "cuDNN operation failed");
}

struct Descriptors {
    handle: Ptr,
    conv: Ptr,
    x: Ptr,
    w: Ptr,
    b: Ptr,
    y: Ptr,
    workspaces: RefCell<HashMap<[i32; 6], usize>>,
}

impl Descriptors {
    fn new() -> Self {
        let mut d = Self {
            handle: null_mut(),
            conv: null_mut(),
            x: null_mut(),
            w: null_mut(),
            b: null_mut(),
            y: null_mut(),
            workspaces: RefCell::default(),
        };
        // SAFETY: the CUDA context is current after resolving the resources.
        unsafe {
            eprintln!("cuDNN version: {}", cudnnGetVersion());
            check(cudnnCreate(&mut d.handle));
            check(cudnnCreateTensorDescriptor(&mut d.x));
            check(cudnnCreateTensorDescriptor(&mut d.b));
            check(cudnnCreateTensorDescriptor(&mut d.y));
            check(cudnnCreateFilterDescriptor(&mut d.w));
            check(cudnnCreateConvolutionDescriptor(&mut d.conv));
            check(cudnnSetConvolution2dDescriptor(
                d.conv, 1, 1, 1, 1, 1, 1, 1, 0,
            ));
        }
        d
    }
}

impl Drop for Descriptors {
    fn drop(&mut self) {
        // SAFETY: all non-null handles belong to this thread's descriptor set.
        unsafe {
            for d in [self.x, self.b, self.y] {
                if !d.is_null() {
                    cudnnDestroyTensorDescriptor(d);
                }
            }
            if !self.w.is_null() {
                cudnnDestroyFilterDescriptor(self.w);
            }
            if !self.conv.is_null() {
                cudnnDestroyConvolutionDescriptor(self.conv);
            }
            if !self.handle.is_null() {
                cudnnDestroy(self.handle);
            }
        }
    }
}

thread_local! { static DESC: Descriptors = Descriptors::new(); }

pub(super) fn run(x: CubeTensor, w: CubeTensor, b: CubeTensor) -> CubeTensor {
    let [x, w, b] = [x, w, b].map(into_contiguous);
    x.assert_is_on_same_device(&w);
    x.assert_is_on_same_device(&b);
    assert!(x.dtype == w.dtype && b.dtype == x.dtype);
    let ty = match x.dtype {
        DType::F16 => 2,
        DType::F32 => 0,
        _ => panic!("unsupported dtype"),
    };
    let [n, h, width, c] = x.meta.shape().dims::<4>();
    let k = w.meta.shape()[0];
    assert_eq!(w.meta.shape().dims::<4>(), [k, 3, 3, c]);
    assert_eq!(b.meta.shape().dims::<1>(), [k]);
    let client = &x.client;
    let y = empty_device_contiguous_dtype(
        client.clone(),
        x.device.clone(),
        [n, h, width, k].into(),
        x.dtype,
    );
    let [n, h, width, c, k] = [n, h, width, c, k].map(|v| i32::try_from(v).unwrap());
    let [xr, wr, br, yr] =
        [&x, &w, &b, &y].map(|t| client.get_resource::<CudaServer>(t.handle.clone()).unwrap());
    let stream = xr.resource().command_stream;
    assert_ne!(stream, 0);
    assert!(
        [&wr, &br, &yr]
            .iter()
            .all(|r| r.resource().command_stream == stream)
    );
    DESC.with(|d| {
        // SAFETY: shape, contiguous storage and type checked above. Managed
        // resources pin the buffers through enqueue. Future reads and reuse
        // are ordered on this same CubeCL stream; no host round trip.
        unsafe {
            check(cudnnSetStream(d.handle, stream as Ptr));
            check(cudnnSetConvolutionMathType(
                d.conv,
                if ty == 2 { 1 } else { 3 },
            ));
            check(cudnnSetTensor4dDescriptor(d.x, NHWC, ty, n, c, h, width));
            check(cudnnSetFilter4dDescriptor(d.w, ty, NHWC, k, c, 3, 3));
            check(cudnnSetTensor4dDescriptor(d.y, NHWC, ty, n, k, h, width));
            check(cudnnSetTensor4dDescriptor(d.b, NHWC, ty, 1, k, 1, 1));
            let size = *d
                .workspaces
                .borrow_mut()
                .entry([ty, n, h, width, c, k])
                .or_insert_with(|| {
                    let mut size = 0;
                    check(cudnnGetConvolutionForwardWorkspaceSize(
                        d.handle,
                        d.x,
                        d.w,
                        d.conv,
                        d.y,
                        PRECOMP_GEMM,
                        &mut size,
                    ));
                    size
                });
            let scratch = client
                .get_resource::<CudaServer>(client.empty(size.max(1)))
                .unwrap();
            assert_eq!(scratch.resource().command_stream, stream);
            let yp = yr.resource().ptr as Ptr;
            check(cudnnConvolutionForward(
                d.handle,
                &1.,
                d.x,
                xr.resource().ptr as Ptr,
                d.w,
                wr.resource().ptr as Ptr,
                d.conv,
                PRECOMP_GEMM,
                scratch.resource().ptr as Ptr,
                size,
                &0.,
                d.y,
                yp,
            ));
            check(cudnnAddTensor(
                d.handle,
                &1.,
                d.b,
                br.resource().ptr as Ptr,
                &1.,
                d.y,
                yp,
            ));
        }
    });
    y
}
