#![allow(dead_code)]
//! A small GGUF writer used by the tests, so none of them need a model file on
//! disk. It writes the same layout a real writer does: header, metadata,
//! tensor table, alignment padding, tensor data.

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::gguf::file::align_up;
use crate::gguf::value::{
    TYPE_ARRAY, TYPE_BOOL, TYPE_FLOAT32, TYPE_INT32, TYPE_STRING, TYPE_UINT32, TYPE_UINT64,
};

pub struct Builder {
    version: u32,
    alignment: u64,
    metadata: Vec<(String, u32, Vec<u8>)>,
    tensors: Vec<Tensor>,
}

struct Tensor {
    name: String,
    dims: Vec<u64>,
    type_id: u32,
    data: Vec<u8>,
}

fn encode_string(out: &mut Vec<u8>, text: &str) {
    out.extend_from_slice(&(text.len() as u64).to_le_bytes());
    out.extend_from_slice(text.as_bytes());
}

impl Default for Builder {
    fn default() -> Self {
        Self::new()
    }
}

impl Builder {
    pub fn new() -> Self {
        Self {
            version: 3,
            alignment: 32,
            metadata: Vec::new(),
            tensors: Vec::new(),
        }
    }

    pub fn version(mut self, version: u32) -> Self {
        self.version = version;
        self
    }

    pub fn alignment(mut self, alignment: u64) -> Self {
        self.alignment = alignment;
        self
    }

    pub fn raw_value(mut self, key: &str, type_id: u32, bytes: Vec<u8>) -> Self {
        self.metadata.push((key.to_string(), type_id, bytes));
        self
    }

    pub fn u32(self, key: &str, value: u32) -> Self {
        self.raw_value(key, TYPE_UINT32, value.to_le_bytes().to_vec())
    }

    pub fn u64(self, key: &str, value: u64) -> Self {
        self.raw_value(key, TYPE_UINT64, value.to_le_bytes().to_vec())
    }

    pub fn i32(self, key: &str, value: i32) -> Self {
        self.raw_value(key, TYPE_INT32, value.to_le_bytes().to_vec())
    }

    pub fn f32(self, key: &str, value: f32) -> Self {
        self.raw_value(key, TYPE_FLOAT32, value.to_le_bytes().to_vec())
    }

    pub fn bool(self, key: &str, value: bool) -> Self {
        self.raw_value(key, TYPE_BOOL, vec![u8::from(value)])
    }

    pub fn string(self, key: &str, value: &str) -> Self {
        let mut bytes = Vec::new();
        encode_string(&mut bytes, value);
        self.raw_value(key, TYPE_STRING, bytes)
    }

    pub fn string_array(self, key: &str, values: &[&str]) -> Self {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&TYPE_STRING.to_le_bytes());
        bytes.extend_from_slice(&(values.len() as u64).to_le_bytes());
        for value in values {
            encode_string(&mut bytes, value);
        }
        self.raw_value(key, TYPE_ARRAY, bytes)
    }

    pub fn tensor_raw(mut self, name: &str, dims: &[u64], type_id: u32, data: Vec<u8>) -> Self {
        self.tensors.push(Tensor {
            name: name.to_string(),
            dims: dims.to_vec(),
            type_id,
            data,
        });
        self
    }

    pub fn tensor_f32(self, name: &str, dims: &[u64], values: &[f32]) -> Self {
        let mut data = Vec::with_capacity(values.len() * 4);
        for value in values {
            data.extend_from_slice(&value.to_le_bytes());
        }
        self.tensor_raw(name, dims, 0, data)
    }

    pub fn tensor_f16(self, name: &str, dims: &[u64], values: &[u16]) -> Self {
        let mut data = Vec::with_capacity(values.len() * 2);
        for value in values {
            data.extend_from_slice(&value.to_le_bytes());
        }
        self.tensor_raw(name, dims, 1, data)
    }

    pub fn build(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&self.version.to_le_bytes());
        if self.version >= 2 {
            out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
            out.extend_from_slice(&(self.metadata.len() as u64).to_le_bytes());
        } else {
            out.extend_from_slice(&(self.tensors.len() as u32).to_le_bytes());
            out.extend_from_slice(&(self.metadata.len() as u32).to_le_bytes());
        }

        for (key, type_id, bytes) in &self.metadata {
            encode_string(&mut out, key);
            out.extend_from_slice(&type_id.to_le_bytes());
            out.extend_from_slice(bytes);
        }

        let mut offsets = Vec::with_capacity(self.tensors.len());
        let mut running: u64 = 0;
        for tensor in &self.tensors {
            offsets.push(running);
            running = align_up(running + tensor.data.len() as u64, self.alignment);
        }

        for (tensor, offset) in self.tensors.iter().zip(&offsets) {
            encode_string(&mut out, &tensor.name);
            out.extend_from_slice(&(tensor.dims.len() as u32).to_le_bytes());
            for dim in &tensor.dims {
                out.extend_from_slice(&dim.to_le_bytes());
            }
            out.extend_from_slice(&tensor.type_id.to_le_bytes());
            out.extend_from_slice(&offset.to_le_bytes());
        }

        let data_start = align_up(out.len() as u64, self.alignment);
        out.resize(data_start as usize, 0);
        for (tensor, offset) in self.tensors.iter().zip(&offsets) {
            out.resize((data_start + offset) as usize, 0);
            out.extend_from_slice(&tensor.data);
        }
        out
    }
}

/// A file in the temporary directory that deletes itself when the test ends.
pub struct TempFile {
    pub path: PathBuf,
}

impl TempFile {
    pub fn new(stem: &str, bytes: &[u8]) -> Self {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let unique = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "scion-test-{}-{}-{}.gguf",
            std::process::id(),
            unique,
            stem
        ));
        std::fs::write(&path, bytes).expect("write temporary file");
        Self { path }
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// A small but realistic model: three tensors, several metadata types.
pub fn sample() -> Builder {
    let embd: Vec<f32> = (0..64 * 8).map(|index| index as f32 * 0.01).collect();
    let norm: Vec<u16> = (0..64).map(|index| f16_bits(index as f32 * 0.5)).collect();

    Builder::new()
        .string("general.architecture", "llama")
        .string("general.name", "stories15M")
        .u32("general.alignment", 32)
        .u32("llama.context_length", 2048)
        .u32("llama.embedding_length", 64)
        .u32("llama.attention.head_count", 4)
        .f32("llama.rope.freq_base", 10000.0)
        .bool("llama.use_parallel_residual", true)
        .i32("test.signed", -7)
        .u64("test.big", 9_000_000_000)
        .string_array("tokenizer.ggml.tokens", &["<unk>", "a", "bc", "def"])
        .tensor_f32("token_embd.weight", &[64, 8], &embd)
        .tensor_raw("blk.0.attn_q.weight", &[64, 64], 2, q4_0_data(128))
        .tensor_f16("blk.0.attn_norm.weight", &[64], &norm)
}

/// Quantized blocks with a real scale and packed values, so an edit has
/// something to change.
pub fn q4_0_data(blocks: usize) -> Vec<u8> {
    let mut data = Vec::with_capacity(blocks * 18);
    for block in 0..blocks {
        data.extend_from_slice(&f16_bits(0.5).to_le_bytes());
        for byte in 0..16 {
            data.push(((block + byte) % 251) as u8);
        }
    }
    data
}

/// Q4_K super-blocks with a super-block scale, eight sub-block scales and mins
/// packed into their twelve byte field, and a different quant in every nibble.
pub fn q4_k_data(blocks: usize) -> Vec<u8> {
    let mut data = Vec::with_capacity(blocks * 144);
    for block in 0..blocks {
        data.extend_from_slice(&f16_bits(0.5).to_le_bytes());
        data.extend_from_slice(&f16_bits(0.25).to_le_bytes());
        for byte in 4..16 {
            data.push((byte as u8).wrapping_mul(0x11));
        }
        for byte in 16..144 {
            data.push((byte as u8).wrapping_mul(7).wrapping_add(block as u8));
        }
    }
    data
}

pub fn f16_bits(value: f32) -> u16 {
    crate::quant::f32_to_f16(value)
}
