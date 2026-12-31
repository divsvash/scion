//! scion reads and edits GGUF model files.

pub mod cli;
pub mod ggml;
pub mod gguf;

#[cfg(test)]
mod testgguf;
