//! A whole GGUF file: header, metadata block, tensor table, and where the
//! tensor data starts.

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

use crate::gguf::cursor::Cursor;
use crate::gguf::error::{Error, Result};
use crate::gguf::tensor::TensorInfo;
use crate::gguf::value::Value;

pub const MAGIC: [u8; 4] = *b"GGUF";
pub const MIN_VERSION: u32 = 1;
pub const MAX_VERSION: u32 = 3;
/// The spec says to assume 32 when `general.alignment` is absent.
pub const DEFAULT_ALIGNMENT: u64 = 32;

const ALIGNMENT_KEY: &str = "general.alignment";

/// Round `value` up to the next multiple of `alignment`.
pub fn align_up(value: u64, alignment: u64) -> u64 {
    if alignment == 0 {
        return value;
    }
    let rest = value % alignment;
    if rest == 0 {
        value
    } else {
        value + alignment - rest
    }
}

#[derive(Debug)]
pub struct GgufFile {
    pub path: PathBuf,
    pub file_size: u64,
    pub version: u32,
    /// Key/value pairs in the order the file stores them.
    pub metadata: Vec<(String, Value)>,
    pub tensors: Vec<TensorInfo>,
    pub alignment: u64,
    /// Byte just past the last tensor table entry.
    pub header_end: u64,
    /// Byte where the tensor data section begins, after alignment padding.
    pub data_offset: u64,
}

impl GgufFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path)?;
        let file_size = file.metadata()?.len();
        let mut cursor = Cursor::new(BufReader::with_capacity(64 * 1024, file));
        Self::read(path, &mut cursor, file_size)
    }

    fn read(path: PathBuf, cursor: &mut Cursor<impl Read>, file_size: u64) -> Result<Self> {
        let mut magic = [0u8; 4];
        magic.copy_from_slice(&cursor.bytes(4)?);
        if magic != MAGIC {
            return Err(Error::BadMagic { found: magic });
        }

        let version = cursor.u32()?;
        if !(MIN_VERSION..=MAX_VERSION).contains(&version) {
            return Err(Error::UnsupportedVersion { version });
        }

        // Version 1 counted with 32 bit fields; versions 2 and 3 use 64.
        let (tensor_count, metadata_count) = if version == 1 {
            (cursor.u32()? as u64, cursor.u32()? as u64)
        } else {
            (cursor.u64()?, cursor.u64()?)
        };

        let mut metadata = Vec::with_capacity(metadata_count.min(1024) as usize);
        for _ in 0..metadata_count {
            let key = cursor.string()?;
            let value_type = cursor.u32()?;
            let value = Value::parse(cursor, value_type, 0)?;
            metadata.push((key, value));
        }

        let mut tensors = Vec::with_capacity(tensor_count.min(4096) as usize);
        for _ in 0..tensor_count {
            tensors.push(TensorInfo::parse(cursor)?);
        }

        let header_end = cursor.position();
        let alignment = alignment_of(&metadata);
        let data_offset = align_up(header_end, alignment);

        for tensor in &tensors {
            // A type this version does not know has no size to check against.
            // The file is still listed, with the type named by its number, so
            // a newer format can be inspected instead of refused outright.
            if tensor.element_type.layout().is_none() {
                continue;
            }
            let size = tensor.byte_size().ok_or_else(|| Error::BadTensorDims {
                name: tensor.name.clone(),
                reason: "its shape is not a whole number of blocks for its type",
            })?;
            let start = data_offset
                .checked_add(tensor.offset)
                .and_then(|start| start.checked_add(size));
            match start {
                Some(end) if end <= file_size => {}
                _ => {
                    return Err(Error::TensorSizeMismatch {
                        name: tensor.name.clone(),
                        declared: file_size.saturating_sub(data_offset + tensor.offset),
                        expected: size,
                    })
                }
            }
        }

        Ok(Self {
            path,
            file_size,
            version,
            metadata,
            tensors,
            alignment,
            header_end,
            data_offset,
        })
    }

    pub fn metadata_value(&self, key: &str) -> Option<&Value> {
        self.metadata
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value)
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|tensor| tensor.name == name)
    }

    /// Byte offset of a tensor's data from the start of the file.
    pub fn tensor_offset(&self, tensor: &TensorInfo) -> u64 {
        self.data_offset + tensor.offset
    }

    pub fn total_params(&self) -> u64 {
        self.tensors
            .iter()
            .map(|tensor| tensor.n_elements().unwrap_or(0))
            .fold(0u64, |total, count| total.saturating_add(count))
    }

    pub fn tensor_bytes(&self) -> u64 {
        self.tensors
            .iter()
            .map(|tensor| tensor.byte_size().unwrap_or(0))
            .fold(0u64, |total, size| total.saturating_add(size))
    }
}

fn alignment_of(metadata: &[(String, Value)]) -> u64 {
    let found =
        metadata
            .iter()
            .find(|(key, _)| key == ALIGNMENT_KEY)
            .map(|(_, value)| match value {
                Value::U32(alignment) => *alignment as u64,
                Value::U64(alignment) => *alignment,
                _ => DEFAULT_ALIGNMENT,
            });
    match found {
        Some(0) | None => DEFAULT_ALIGNMENT,
        Some(alignment) => alignment,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testgguf::{sample, TempFile};

    fn open_sample() -> (TempFile, GgufFile) {
        let file = TempFile::new("sample", &sample().build());
        let parsed = GgufFile::open(&file.path).unwrap();
        (file, parsed)
    }

    #[test]
    fn reads_the_header_and_counts() {
        let (_file, gguf) = open_sample();
        assert_eq!(gguf.version, 3);
        assert_eq!(gguf.tensors.len(), 3);
        assert_eq!(gguf.metadata.len(), 11);
        assert_eq!(gguf.alignment, 32);
        assert_eq!(gguf.data_offset % 32, 0);
        assert!(gguf.data_offset >= gguf.header_end);
    }

    #[test]
    fn reads_metadata_values_by_key() {
        let (_file, gguf) = open_sample();
        assert_eq!(
            gguf.metadata_value("general.architecture"),
            Some(&Value::Str("llama".to_string()))
        );
        assert_eq!(
            gguf.metadata_value("llama.attention.head_count"),
            Some(&Value::U32(4))
        );
        assert_eq!(gguf.metadata_value("nope"), None);
    }

    #[test]
    fn tensor_offsets_and_sizes_add_up_to_the_file() {
        let (_file, gguf) = open_sample();
        let embedding = gguf.tensor("token_embd.weight").unwrap();
        assert_eq!(gguf.tensor_offset(embedding), gguf.data_offset);
        assert_eq!(embedding.byte_size(), Some(2048));

        let q4 = gguf.tensor("blk.0.attn_q.weight").unwrap();
        assert_eq!(q4.byte_size(), Some(2304));
        assert_eq!(gguf.tensor_offset(q4) % 32, 0);

        assert_eq!(gguf.total_params(), 512 + 4096 + 64);
        assert_eq!(gguf.tensor_bytes(), 2048 + 2304 + 128);
        let last = gguf.tensor("blk.0.attn_norm.weight").unwrap();
        assert_eq!(
            gguf.tensor_offset(last) + last.byte_size().unwrap(),
            gguf.file_size
        );
    }

    #[test]
    fn honours_a_custom_alignment() {
        let bytes = crate::testgguf::Builder::new()
            .string("general.architecture", "llama")
            .alignment(64)
            .u32("general.alignment", 64)
            .tensor_f32("t", &[8], &[0.0; 8])
            .build();
        let file = TempFile::new("aligned", &bytes);
        let gguf = GgufFile::open(&file.path).unwrap();
        assert_eq!(gguf.alignment, 64);
        assert_eq!(gguf.data_offset % 64, 0);
    }

    #[test]
    fn reads_version_one_counts() {
        let bytes = sample().version(1).build();
        let file = TempFile::new("v1", &bytes);
        let gguf = GgufFile::open(&file.path).unwrap();
        assert_eq!(gguf.version, 1);
        assert_eq!(gguf.tensors.len(), 3);
    }

    #[test]
    fn a_tensor_of_an_unknown_type_is_listed_not_fatal() {
        let bytes = sample()
            .tensor_raw("future.weight", &[64, 4], 250, vec![0u8; 100])
            .build();
        let file = TempFile::new("unknowntype", &bytes);
        let gguf = GgufFile::open(&file.path).unwrap();
        let tensor = gguf.tensor("future.weight").unwrap();
        assert_eq!(tensor.element_type.name(), "UNKNOWN(250)");
        assert_eq!(tensor.byte_size(), None);
        // The known tensors next to it are still read and counted.
        assert_eq!(gguf.tensors.len(), 4);
        assert_eq!(gguf.tensor_bytes(), 2048 + 2304 + 128);
    }

    #[test]
    fn a_known_type_with_a_bad_shape_is_still_refused() {
        let bytes = sample().tensor_raw("odd.weight", &[100], 2, vec![0u8; 64]).build();
        let file = TempFile::new("oddshape", &bytes);
        assert!(matches!(
            GgufFile::open(&file.path),
            Err(Error::BadTensorDims { .. })
        ));
    }

    #[test]
    fn rejects_a_file_that_is_not_gguf() {
        let file = TempFile::new("magic", b"NOPE and then some padding bytes here");
        match GgufFile::open(&file.path) {
            Err(Error::BadMagic { found }) => assert_eq!(&found, b"NOPE"),
            other => panic!("expected a magic error, got {other:?}"),
        }
    }

    #[test]
    fn rejects_a_version_it_does_not_know() {
        let bytes = sample().version(9).build();
        let file = TempFile::new("v9", &bytes);
        assert!(matches!(
            GgufFile::open(&file.path),
            Err(Error::UnsupportedVersion { version: 9 })
        ));
    }

    #[test]
    fn rejects_an_unknown_metadata_type() {
        let bytes = sample().raw_value("bad.type", 99, vec![0, 0]).build();
        let file = TempFile::new("badtype", &bytes);
        assert!(matches!(
            GgufFile::open(&file.path),
            Err(Error::UnknownValueType { type_id: 99, .. })
        ));
    }

    #[test]
    fn rejects_a_truncated_file_instead_of_panicking() {
        let mut bytes = sample().build();
        bytes.truncate(bytes.len() - 100);
        let file = TempFile::new("short", &bytes);
        assert!(GgufFile::open(&file.path).is_err());
    }

    #[test]
    fn rejects_a_file_cut_off_inside_the_metadata() {
        let bytes = sample().build();
        let file = TempFile::new("shortmeta", &bytes[..40]);
        assert!(matches!(
            GgufFile::open(&file.path),
            Err(Error::UnexpectedEof { .. })
        ));
    }
}
