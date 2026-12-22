use anyhow::{Context, Result, ensure};
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use std::path::Path;

pub fn floats(file: &SafeTensors<'_>, key: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let view = file.tensor(key).with_context(|| format!("missing {key}"))?;
    ensure!(
        view.dtype() == Dtype::F32 && view.shape() == shape,
        "{key}: expected F32 {shape:?}, got {:?} {:?}",
        view.dtype(),
        view.shape()
    );
    decode(view.data())
}

pub fn decode(bytes: &[u8]) -> Result<Vec<f32>> {
    let (words, tail) = bytes.as_chunks::<4>();
    ensure!(tail.is_empty(), "truncated f32 buffer");
    let values: Vec<_> = words.iter().copied().map(f32::from_le_bytes).collect();
    ensure!(values.iter().all(|v| v.is_finite()), "non-finite data");
    Ok(values)
}

pub fn encode(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub fn save(path: &Path, shape: &[usize], values: &[f32]) -> Result<()> {
    save_named(path, "residual", shape, values)
}

pub fn save_named(path: &Path, name: &str, shape: &[usize], values: &[f32]) -> Result<()> {
    let bytes = encode(values);
    let view = TensorView::new(Dtype::F32, shape.to_vec(), &bytes)?;
    safetensors::tensor::serialize_to_file([(name, view)], None, path)?;
    Ok(())
}

#[cfg(test)]
include!("file_test.rs");
