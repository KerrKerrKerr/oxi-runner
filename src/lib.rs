//! Terrain Diffusion inference, independent of transport and the game server.
pub mod base;
pub mod coarse;
pub mod decoder;
#[cfg(target_arch = "x86_64")]
mod direct;
mod edm;
pub use edm::{EdmKernel, EdmKernels};
pub mod file;
#[cfg(feature = "http")]
pub mod overview;
#[cfg(feature = "http")]
pub mod pipeline;
#[cfg(feature = "http")]
pub mod tile_log;
#[cfg(feature = "http")]
pub mod watershed;

use anyhow::Result;

/// One resident model. Stages can pass device tensors directly between them;
/// their input and output types need not match the decoder's tile geometry.
pub trait Stage {
    type Input;
    type Output;
    fn forward(&self, input: Self::Input) -> Result<Self::Output>;
}
