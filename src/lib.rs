//! Terrain Diffusion inference, independent of transport and the game server.
pub mod coarse;
pub mod decoder;
pub mod file;
#[cfg(feature = "http")]
pub mod pipeline;

use anyhow::Result;

/// One resident model. Stages can pass device tensors directly between them;
/// their input and output types need not match the decoder's tile geometry.
pub trait Stage {
    type Input;
    type Output;
    fn forward(&self, input: Self::Input) -> Result<Self::Output>;
}
