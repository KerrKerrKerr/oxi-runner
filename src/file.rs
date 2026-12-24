use anyhow::{Context, Result, ensure};
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use std::path::Path;

pub fn floats(file: &SafeTensors<'_>, key: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let view = file.tensor(key).with_context(|| format!("missing {key}"))?;
    ensure!(
        view.shape() == shape,
        "{key}: expected shape {shape:?}, got {:?}",
        view.shape()
    );
    match view.dtype() {
        Dtype::F32 => decode(view.data()),
        Dtype::F16 => decode_f16(view.data()),
        other => anyhow::bail!("{key}: expected F32 or F16 {shape:?}, got {other:?}"),
    }
}

pub fn decode(bytes: &[u8]) -> Result<Vec<f32>> {
    let (words, tail) = bytes.as_chunks::<4>();
    ensure!(tail.is_empty(), "truncated f32 buffer");
    let values: Vec<_> = words.iter().copied().map(f32::from_le_bytes).collect();
    ensure!(values.iter().all(|v| v.is_finite()), "non-finite data");
    Ok(values)
}

#[inline]
fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x03ff) as u32;
    let out = match exp {
        0 => {
            if mant == 0 {
                sign
            } else {
                let mut m = mant;
                let mut e: u32 = 127 - 14;
                while (m & 0x0400) == 0 {
                    m <<= 1;
                    e -= 1;
                }
                sign | (e << 23) | ((m & 0x03ff) << 13)
            }
        }
        31 => sign | (0xff << 23) | (mant << 13),
        _ => sign | ((exp + 112) << 23) | (mant << 13),
    };
    f32::from_bits(out)
}

pub fn decode_f16(bytes: &[u8]) -> Result<Vec<f32>> {
    let (words, tail) = bytes.as_chunks::<2>();
    ensure!(tail.is_empty(), "truncated f16 buffer");
    let values: Vec<_> = words
        .iter()
        .copied()
        .map(|w| f16_bits_to_f32(u16::from_le_bytes(w)))
        .collect();
    ensure!(values.iter().all(|v| v.is_finite()), "non-finite f16 data");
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
