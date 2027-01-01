//! Turning "change these values" into byte patches, and writing them out.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::ops::Range;
use std::path::PathBuf;

use crate::ggml::Layout;
use crate::gguf::error::{Error, Result};
use crate::gguf::file::GgufFile;
use crate::gguf::tensor::TensorInfo;
use crate::gguf::write::{self, Destination, Patch};
use crate::quant;

#[derive(Debug)]
pub struct WriteReport {
    pub path: PathBuf,
    pub blocks: usize,
    pub backup: Option<PathBuf>,
}

/// The element range covering one attention head of a weight matrix.
///
/// `dims[0]` is the input width and `dims[1]` the output width, so each output
/// row belongs to one head: head `h` owns `dims[1] / heads` consecutive rows.
pub fn head_span(tensor: &TensorInfo, head: u64, heads: u64) -> Result<Range<u64>> {
    if heads == 0 {
        return Err(Error::Cli("--heads must be at least 1".to_string()));
    }
    if head >= heads {
        return Err(Error::Cli(format!(
            "--head {head} is out of range: this tensor has {heads} heads, numbered from 0"
        )));
    }
    let width = *tensor
        .dims
        .first()
        .ok_or_else(|| Error::Cli(format!("tensor \"{}\" has no shape", tensor.name)))?;
    let rows = *tensor.dims.get(1).ok_or_else(|| {
        Error::Cli(format!(
            "tensor \"{}\" is one dimensional, so it has no attention heads",
            tensor.name
        ))
    })?;
    if rows % heads != 0 {
        return Err(Error::Cli(format!(
            "tensor \"{}\" has {rows} output rows, which does not divide into {heads} heads",
            tensor.name
        )));
    }
    let head_dim = rows / heads;
    let start = head * head_dim * width;
    Ok(start..start + head_dim * width)
}

/// Read the blocks a span touches, rewrite the values inside them, and return
/// patches for the ones that actually changed.
pub fn patch_span(
    file: &GgufFile,
    tensor: &TensorInfo,
    span: Range<u64>,
    value: f32,
) -> Result<Vec<Patch>> {
    let layout: Layout = tensor
        .element_type
        .layout()
        .ok_or_else(|| Error::UnsupportedEdit {
            type_name: tensor.element_type.name(),
        })?;
    let elements = tensor
        .n_elements()
        .ok_or_else(|| Error::Cli(format!("tensor \"{}\" has an unusable shape", tensor.name)))?;
    if span.end > elements {
        return Err(Error::IndexOutOfRange {
            index: span.end.saturating_sub(1),
            elements,
        });
    }
    if span.start >= span.end {
        return Ok(Vec::new());
    }

    let mut handle = File::open(&file.path)?;
    let base = file.tensor_offset(tensor);
    let mut patches = Vec::new();
    let mut index = span.start;
    while index < span.end {
        let block_index = index / layout.block_size;
        let first = index - block_index * layout.block_size;
        let count = (layout.block_size - first).min(span.end - index);
        let offset = base + block_index * layout.block_bytes;

        let mut block = vec![0u8; layout.block_bytes as usize];
        handle.seek(SeekFrom::Start(offset))?;
        handle.read_exact(&mut block)?;

        let before = block.clone();
        for step in 0..count {
            quant::set_in_block(&mut block, layout, first + step, value)?;
        }
        if block != before {
            patches.push(Patch {
                offset,
                bytes: block,
            });
        }
        index += count;
    }
    Ok(patches)
}

/// Apply a span edit to a new file, or in place after writing a backup.
pub fn write_span(
    file: &GgufFile,
    tensor: &TensorInfo,
    span: Range<u64>,
    value: f32,
    destination: Destination,
    force: bool,
) -> Result<WriteReport> {
    let patches = patch_span(file, tensor, span, value)?;
    let blocks = patches.len();
    match destination {
        Destination::NewFile(target) => {
            write::copy_with_patches(&file.path, &target, &patches, force)?;
            Ok(WriteReport {
                path: target,
                blocks,
                backup: None,
            })
        }
        Destination::InPlace => {
            let backup = write::write_backup(&file.path)?;
            write::apply_in_place(&file.path, &patches)?;
            Ok(WriteReport {
                path: file.path.clone(),
                blocks,
                backup: Some(backup),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testgguf::{q4_k_data, sample, Builder, TempFile};

    #[test]
    fn setting_a_value_writes_a_new_file_and_leaves_the_input_alone() {
        let file = TempFile::new("set", &sample().build());
        let gguf = GgufFile::open(&file.path).unwrap();
        let tensor = gguf.tensor("token_embd.weight").unwrap().clone();
        let before = std::fs::read(&file.path).unwrap();

        let output = std::env::temp_dir().join(format!("scion-set-{}.gguf", std::process::id()));
        let report = write_span(
            &gguf,
            &tensor,
            5..6,
            42.5,
            Destination::NewFile(output.clone()),
            true,
        )
        .unwrap();
        assert_eq!(report.blocks, 1);
        assert!(report.backup.is_none());
        assert_eq!(std::fs::read(&file.path).unwrap(), before);

        let edited = GgufFile::open(&output).unwrap();
        let edited_tensor = edited.tensor("token_embd.weight").unwrap().clone();
        let offset = edited.tensor_offset(&edited_tensor) + 5 * 4;
        let mut bytes = [0u8; 4];
        let mut handle = File::open(&output).unwrap();
        handle.seek(SeekFrom::Start(offset)).unwrap();
        handle.read_exact(&mut bytes).unwrap();
        assert_eq!(f32::from_le_bytes(bytes), 42.5);

        // Every other value is untouched.
        assert_eq!(edited.total_params(), gguf.total_params());
        assert_eq!(edited.tensor_bytes(), gguf.tensor_bytes());
        let _ = std::fs::remove_file(&output);
    }

    #[test]
    fn an_in_place_edit_writes_a_backup_first() {
        let file = TempFile::new("inplace", &sample().build());
        let original = std::fs::read(&file.path).unwrap();
        let gguf = GgufFile::open(&file.path).unwrap();
        let tensor = gguf.tensor("token_embd.weight").unwrap().clone();

        let report = write_span(&gguf, &tensor, 0..1, -1.0, Destination::InPlace, false).unwrap();
        let backup = report.backup.unwrap();
        assert_eq!(std::fs::read(&backup).unwrap(), original);
        assert_ne!(std::fs::read(&file.path).unwrap(), original);
        let _ = std::fs::remove_file(&backup);
    }

    #[test]
    fn a_quantized_value_can_be_zeroed_and_read_back() {
        let file = TempFile::new("q", &sample().build());
        let gguf = GgufFile::open(&file.path).unwrap();
        let tensor = gguf.tensor("blk.0.attn_q.weight").unwrap().clone();
        let output = std::env::temp_dir().join(format!("scion-q-{}.gguf", std::process::id()));
        write_span(
            &gguf,
            &tensor,
            33..34,
            0.0,
            Destination::NewFile(output.clone()),
            true,
        )
        .unwrap();

        let edited = GgufFile::open(&output).unwrap();
        let edited_tensor = edited.tensor("blk.0.attn_q.weight").unwrap();
        let block_index = 33 / 32;
        let offset = edited.tensor_offset(edited_tensor) + block_index * 18;
        let mut block = vec![0u8; 18];
        let mut handle = File::open(&output).unwrap();
        handle.seek(SeekFrom::Start(offset)).unwrap();
        handle.read_exact(&mut block).unwrap();
        let layout = crate::ggml::ElementType::from_id(2).layout().unwrap();
        assert_eq!(
            quant::get_in_block(&block, layout, 33 - block_index * 32).unwrap(),
            0.0
        );
        let _ = std::fs::remove_file(&output);
    }

    #[test]
    fn a_head_span_covers_its_own_rows() {
        let file = TempFile::new("head", &sample().build());
        let gguf = GgufFile::open(&file.path).unwrap();
        let tensor = gguf.tensor("blk.0.attn_q.weight").unwrap();
        // 64 wide, 64 rows, 4 heads: head 1 is rows 16..32.
        assert_eq!(head_span(tensor, 1, 4).unwrap(), 16 * 64..32 * 64);
        assert!(head_span(tensor, 4, 4).is_err());
        assert!(head_span(tensor, 0, 0).is_err());
    }

    #[test]
    fn ablating_a_head_zeroes_only_that_head() {
        let file = TempFile::new("ablate", &sample().build());
        let gguf = GgufFile::open(&file.path).unwrap();
        let tensor = gguf.tensor("blk.0.attn_q.weight").unwrap().clone();
        let span = head_span(&tensor, 1, 4).unwrap();
        let output = std::env::temp_dir().join(format!("scion-ab-{}.gguf", std::process::id()));
        write_span(
            &gguf,
            &tensor,
            span.clone(),
            0.0,
            Destination::NewFile(output.clone()),
            true,
        )
        .unwrap();

        let edited = GgufFile::open(&output).unwrap();
        let edited_tensor = edited.tensor("blk.0.attn_q.weight").unwrap();
        let layout = crate::ggml::ElementType::from_id(2).layout().unwrap();
        let base = edited.tensor_offset(edited_tensor);
        let mut handle = File::open(&output).unwrap();
        let mut read_block = |index: u64| {
            let block_index = index / 32;
            let mut block = vec![0u8; 18];
            handle
                .seek(SeekFrom::Start(base + block_index * 18))
                .unwrap();
            handle.read_exact(&mut block).unwrap();
            quant::get_in_block(&block, layout, index - block_index * 32).unwrap()
        };
        assert_eq!(read_block(16 * 64), 0.0);
        assert_eq!(read_block(16 * 64 + 31), 0.0);
        assert_ne!(read_block(15 * 64), 0.0);
        let _ = std::fs::remove_file(&output);
    }

    #[test]
    fn an_index_past_the_end_is_refused() {
        let file = TempFile::new("range", &sample().build());
        let gguf = GgufFile::open(&file.path).unwrap();
        let tensor = gguf.tensor("blk.0.attn_norm.weight").unwrap();
        assert!(matches!(
            patch_span(&gguf, tensor, 64..65, 0.0),
            Err(Error::IndexOutOfRange { .. })
        ));
    }

    #[test]
    fn editing_a_type_that_is_not_supported_says_so() {
        let file = TempFile::new("iquant", &sample().build());
        let gguf = GgufFile::open(&file.path).unwrap();
        let tensor = gguf.tensor("token_embd.weight").unwrap();
        let mut i_tensor = tensor.clone();
        i_tensor.element_type = crate::ggml::ElementType::from_id(17);
        let err = patch_span(&gguf, &i_tensor, 0..1, 0.0).unwrap_err();
        assert!(err.to_string().contains("IQ2_XS"));
        let _ = Builder::new();
    }

    #[test]
    fn a_k_quant_block_is_patched_where_the_tensor_puts_it() {
        let file = TempFile::new(
            "kquant",
            &sample()
                .tensor_raw("blk.0.ffn_down.weight", &[256], 12, q4_k_data(1))
                .build(),
        );
        let gguf = GgufFile::open(&file.path).unwrap();
        let tensor = gguf.tensor("blk.0.ffn_down.weight").unwrap().clone();
        let patches = patch_span(&gguf, &tensor, 40..41, 0.0).unwrap();

        assert_eq!(patches.len(), 1);
        assert_eq!(patches[0].offset, gguf.tensor_offset(&tensor));
        assert_eq!(patches[0].bytes.len(), 144);
        let original = std::fs::read(&file.path).unwrap();
        let start = patches[0].offset as usize;
        let changed: Vec<usize> = (0..144)
            .filter(|at| original[start + at] != patches[0].bytes[*at])
            .collect();
        assert_eq!(changed.len(), 1, "one packed byte, not the whole block");
        assert!(changed[0] >= 16, "the scales and mins are left alone");
    }
}
