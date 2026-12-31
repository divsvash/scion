//! Tensor table entries: where a tensor's data starts and how to read its
//! shape.

use std::io::Read;

use crate::ggml::ElementType;
use crate::gguf::cursor::Cursor;
use crate::gguf::error::{Error, Result};

/// More dimensions than this means the file is wrong, not that the model is
/// exotic.
const MAX_DIMS: u32 = 8;

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// Sizes as stored in the file: `dims[0]` varies fastest.
    pub dims: Vec<u64>,
    pub element_type: ElementType,
    /// Byte offset relative to the start of the tensor data section.
    pub offset: u64,
}

impl TensorInfo {
    pub fn parse<R: Read>(cursor: &mut Cursor<R>) -> Result<Self> {
        let name = cursor.string()?;
        let n_dims = cursor.u32()?;
        if n_dims > MAX_DIMS {
            return Err(Error::BadTensorDims {
                name,
                reason: "too many dimensions",
            });
        }
        let mut dims = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            dims.push(cursor.u64()?);
        }
        let element_type = ElementType::from_id(cursor.u32()?);
        let offset = cursor.u64()?;
        Ok(Self {
            name,
            dims,
            element_type,
            offset,
        })
    }

    /// Total number of values in the tensor, or `None` when the shape is
    /// degenerate or its product overflows.
    pub fn n_elements(&self) -> Option<u64> {
        let mut total: u64 = 1;
        for dim in &self.dims {
            total = total.checked_mul(*dim)?;
        }
        Some(total)
    }

    /// Bytes this tensor occupies in the file, or `None` when the element type
    /// is unknown or the shape is not a whole number of blocks.
    pub fn byte_size(&self) -> Option<u64> {
        self.element_type.byte_size(self.n_elements()?)
    }

    pub fn dims_display(&self) -> String {
        if self.dims.is_empty() {
            return "scalar".to_string();
        }
        let parts: Vec<String> = self.dims.iter().map(|dim| dim.to_string()).collect();
        format!("[{}]", parts.join(", "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(name: &str, dims: &[u64], type_id: u32, offset: u64) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(name.len() as u64).to_le_bytes());
        bytes.extend_from_slice(name.as_bytes());
        bytes.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for dim in dims {
            bytes.extend_from_slice(&dim.to_le_bytes());
        }
        bytes.extend_from_slice(&type_id.to_le_bytes());
        bytes.extend_from_slice(&offset.to_le_bytes());
        bytes
    }

    #[test]
    fn reads_a_name_shape_type_and_offset() {
        let bytes = entry("blk.0.attn_q.weight", &[64, 8], 0, 4096);
        let mut cursor = Cursor::new(&bytes[..]);
        let tensor = TensorInfo::parse(&mut cursor).unwrap();
        assert_eq!(tensor.name, "blk.0.attn_q.weight");
        assert_eq!(tensor.dims, vec![64, 8]);
        assert_eq!(tensor.element_type.id(), 0);
        assert_eq!(tensor.offset, 4096);
        assert_eq!(tensor.n_elements(), Some(512));
        assert_eq!(tensor.byte_size(), Some(2048));
        assert_eq!(tensor.dims_display(), "[64, 8]");
    }

    #[test]
    fn a_quantized_tensor_counts_blocks() {
        let bytes = entry("t", &[256, 2], 12, 0);
        let mut cursor = Cursor::new(&bytes[..]);
        let tensor = TensorInfo::parse(&mut cursor).unwrap();
        assert_eq!(tensor.n_elements(), Some(512));
        assert_eq!(tensor.byte_size(), Some(288));
    }

    #[test]
    fn refuses_a_shape_that_is_not_a_whole_number_of_blocks() {
        let bytes = entry("t", &[100], 12, 0);
        let mut cursor = Cursor::new(&bytes[..]);
        let tensor = TensorInfo::parse(&mut cursor).unwrap();
        assert_eq!(tensor.byte_size(), None);
    }

    #[test]
    fn refuses_too_many_dimensions() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.extend_from_slice(b"t");
        bytes.extend_from_slice(&9u32.to_le_bytes());
        let mut cursor = Cursor::new(&bytes[..]);
        assert!(matches!(
            TensorInfo::parse(&mut cursor),
            Err(Error::BadTensorDims { .. })
        ));
    }
}
