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
    /// What the file holds for the worst of the values written. For a
    /// quantized tensor this can differ from what was asked for, because the
    /// block keeps its scale and the value has to land on one of the steps that
    /// scale allows. With one value asked for, this is that value.
    pub stored: f32,
    /// The largest gap between a value asked for and the value stored.
    pub worst_miss: f32,
}

/// Which way a head is laid out inside a weight matrix.
///
/// `dims[0]` is the input width and `dims[1]` the output width. The query, key
/// and value weights produce one head per run of output rows. The attention
/// output weight is the other way round: it consumes the heads side by side,
/// so a head is a run of input columns inside every row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Axis {
    Rows,
    Cols,
}

impl Axis {
    pub fn parse(text: &str) -> Result<Axis> {
        match text {
            "rows" => Ok(Axis::Rows),
            "cols" => Ok(Axis::Cols),
            other => Err(Error::Cli(format!(
                "--axis {other} is not understood: use rows or cols"
            ))),
        }
    }

    /// The axis a head lives on for the tensor with this name.
    pub fn default_for(tensor_name: &str) -> Axis {
        if tensor_name.contains("attn_output") {
            Axis::Cols
        } else {
            Axis::Rows
        }
    }
}

/// The element ranges covering one attention head of a weight matrix, in
/// ascending order.
pub fn head_spans(
    tensor: &TensorInfo,
    head: u64,
    heads: u64,
    axis: Axis,
) -> Result<Vec<Range<u64>>> {
    if heads == 0 {
        return Err(Error::Cli("--heads must be at least 1".to_string()));
    }
    if head >= heads {
        return Err(Error::Cli(format!(
            "--head {head} is out of range: this tensor has {heads} heads, numbered from 0"
        )));
    }
    if tensor.dims.len() != 2 {
        return Err(Error::Cli(format!(
            "tensor \"{}\" has {} dimension(s); head ablation needs a 2-D weight matrix",
            tensor.name,
            tensor.dims.len()
        )));
    }
    // An unknown type cannot be edited, and refusing here also stops a corrupt
    // shape from asking for an absurd number of ranges.
    if tensor.element_type.layout().is_none() {
        return Err(Error::UnsupportedEdit {
            type_name: tensor.element_type.name(),
        });
    }
    tensor
        .n_elements()
        .ok_or_else(|| Error::Cli(format!("tensor \"{}\" has an unusable shape", tensor.name)))?;
    let (width, rows) = (tensor.dims[0], tensor.dims[1]);
    match axis {
        Axis::Rows => {
            if rows % heads != 0 {
                return Err(Error::Cli(format!(
                    "tensor \"{}\" has {rows} output rows, which does not divide into {heads} heads",
                    tensor.name
                )));
            }
            let head_dim = rows / heads;
            let start = head * head_dim * width;
            Ok(std::iter::once(start..start + head_dim * width).collect())
        }
        Axis::Cols => {
            if width % heads != 0 {
                return Err(Error::Cli(format!(
                    "tensor \"{}\" has {width} input columns, which does not divide into {heads} heads",
                    tensor.name
                )));
            }
            let head_dim = width / heads;
            Ok((0..rows)
                .map(|row| {
                    let start = row * width + head * head_dim;
                    start..start + head_dim
                })
                .collect())
        }
    }
}

/// The single range covering one head along the output rows.
pub fn head_span(tensor: &TensorInfo, head: u64, heads: u64) -> Result<Range<u64>> {
    Ok(head_spans(tensor, head, heads, Axis::Rows)?.remove(0))
}

/// Byte patches for an edit, plus what the edit really stores.
#[derive(Debug)]
pub struct Planned {
    pub patches: Vec<Patch>,
    pub stored: f32,
    pub worst_miss: f32,
}

/// A block being rewritten: its position, how it began, and how it looks now.
struct OpenBlock {
    index: u64,
    offset: u64,
    before: Vec<u8>,
    block: Vec<u8>,
}

fn close(open: Option<OpenBlock>, patches: &mut Vec<Patch>) {
    if let Some(open) = open {
        if open.block != open.before {
            patches.push(Patch {
                offset: open.offset,
                bytes: open.block,
            });
        }
    }
}

/// How far `stored` is from `asked`; infinite when one is NaN and the other not.
fn miss(asked: f32, stored: f32) -> f32 {
    if asked == stored || (asked.is_nan() && stored.is_nan()) {
        0.0
    } else if asked.is_nan() || stored.is_nan() {
        f32::INFINITY
    } else {
        (asked - stored).abs()
    }
}

/// Rewrite the values in `spans` (ascending, not overlapping) and return a
/// patch for every block that actually changed.
///
/// Each block is read once and rewritten once, even when several spans touch
/// it, so two ranges that share a block cannot undo each other.
pub fn plan_spans(
    file: &GgufFile,
    tensor: &TensorInfo,
    spans: &[Range<u64>],
    value: f32,
) -> Result<Planned> {
    let layout: Layout = tensor
        .element_type
        .layout()
        .ok_or_else(|| Error::UnsupportedEdit {
            type_name: tensor.element_type.name(),
        })?;
    let elements = tensor
        .n_elements()
        .ok_or_else(|| Error::Cli(format!("tensor \"{}\" has an unusable shape", tensor.name)))?;
    let mut previous_end = 0;
    for span in spans {
        if span.end > elements {
            return Err(Error::IndexOutOfRange {
                index: span.end.saturating_sub(1),
                elements,
            });
        }
        if span.start >= span.end {
            continue;
        }
        if span.start < previous_end {
            return Err(Error::Cli(
                "internal error: edit ranges must be ascending and not overlap".to_string(),
            ));
        }
        previous_end = span.end;
    }

    let mut handle = File::open(&file.path)?;
    let base = file.tensor_offset(tensor);
    let mut patches = Vec::new();
    let mut open: Option<OpenBlock> = None;
    let mut stored = value;
    let mut worst_miss = 0.0f32;
    for span in spans {
        let mut index = span.start;
        while index < span.end {
            let block_index = index / layout.block_size;
            if open.as_ref().map(|block| block.index) != Some(block_index) {
                close(open.take(), &mut patches);
                let offset = base + block_index * layout.block_bytes;
                let mut block = vec![0u8; layout.block_bytes as usize];
                handle.seek(SeekFrom::Start(offset))?;
                handle.read_exact(&mut block)?;
                open = Some(OpenBlock {
                    index: block_index,
                    offset,
                    before: block.clone(),
                    block,
                });
            }
            let current = open.as_mut().expect("a block was just opened");
            let first = index - block_index * layout.block_size;
            let count = (layout.block_size - first).min(span.end - index);
            for step in 0..count {
                quant::set_in_block(&mut current.block, layout, first + step, value)?;
                let back = quant::get_in_block(&current.block, layout, first + step)?;
                // Keep the value with the largest miss, so a report names the
                // one that came out worst rather than whichever was last.
                let step_miss = miss(value, back);
                if step_miss >= worst_miss {
                    worst_miss = step_miss;
                    stored = back;
                }
            }
            index += count;
        }
    }
    close(open.take(), &mut patches);
    Ok(Planned {
        patches,
        stored,
        worst_miss,
    })
}

/// Read the blocks a span touches, rewrite the values inside them, and return
/// patches for the ones that actually changed.
pub fn patch_span(
    file: &GgufFile,
    tensor: &TensorInfo,
    span: Range<u64>,
    value: f32,
) -> Result<Vec<Patch>> {
    Ok(plan_spans(file, tensor, &[span], value)?.patches)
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
    write_spans(file, tensor, &[span], value, destination, force)
}

/// Like `write_span`, for several ranges at once.
pub fn write_spans(
    file: &GgufFile,
    tensor: &TensorInfo,
    spans: &[Range<u64>],
    value: f32,
    destination: Destination,
    force: bool,
) -> Result<WriteReport> {
    let planned = plan_spans(file, tensor, spans, value)?;
    let blocks = planned.patches.len();
    let (stored, worst_miss) = (planned.stored, planned.worst_miss);
    match destination {
        Destination::NewFile(target) => {
            write::copy_with_patches(&file.path, &target, &planned.patches, force)?;
            Ok(WriteReport {
                path: target,
                blocks,
                backup: None,
                stored,
                worst_miss,
            })
        }
        Destination::InPlace => {
            let backup = write::write_backup(&file.path)?;
            write::apply_in_place(&file.path, &planned.patches)?;
            Ok(WriteReport {
                path: file.path.clone(),
                blocks,
                backup: Some(backup),
                stored,
                worst_miss,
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

    fn scratch(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("scion-{name}-{}.gguf", std::process::id()))
    }

    /// Every value of a tensor, read back through the block layout.
    fn read_values(path: &std::path::Path, tensor_name: &str) -> Vec<f32> {
        let gguf = GgufFile::open(path).unwrap();
        let tensor = gguf.tensor(tensor_name).unwrap();
        let layout = tensor.element_type.layout().unwrap();
        let base = gguf.tensor_offset(tensor);
        let mut handle = File::open(path).unwrap();
        let mut block = vec![0u8; layout.block_bytes as usize];
        let mut values = Vec::new();
        for index in 0..tensor.n_elements().unwrap() {
            if index % layout.block_size == 0 {
                let offset = base + index / layout.block_size * layout.block_bytes;
                handle.seek(SeekFrom::Start(offset)).unwrap();
                handle.read_exact(&mut block).unwrap();
            }
            values.push(quant::get_in_block(&block, layout, index % layout.block_size).unwrap());
        }
        values
    }

    #[test]
    fn an_attention_output_head_is_a_run_of_columns_in_every_row() {
        let file = TempFile::new("cols", &sample().build());
        let gguf = GgufFile::open(&file.path).unwrap();
        let tensor = gguf.tensor("blk.0.attn_q.weight").unwrap(); // 64 wide, 64 rows
        let spans = head_spans(tensor, 1, 4, Axis::Cols).unwrap();
        assert_eq!(spans.len(), 64);
        assert_eq!(spans[0], 16..32);
        assert_eq!(spans[1], 64 + 16..64 + 32);
        assert_eq!(Axis::default_for("blk.3.attn_output.weight"), Axis::Cols);
        assert_eq!(Axis::default_for("blk.3.attn_v.weight"), Axis::Rows);
        assert_eq!(Axis::default_for("blk.3.attn_q.weight"), Axis::Rows);
    }

    #[test]
    fn ablating_columns_zeroes_that_head_in_every_row_and_nothing_else() {
        let file = TempFile::new("colzero", &sample().build());
        let gguf = GgufFile::open(&file.path).unwrap();
        let tensor = gguf.tensor("blk.0.attn_q.weight").unwrap().clone();
        let before = read_values(&file.path, "blk.0.attn_q.weight");
        // Eight heads of 8 columns: head 3 owns columns 24..32 of each row.
        let spans = head_spans(&tensor, 3, 8, Axis::Cols).unwrap();
        let output = scratch("colzero");
        write_spans(
            &gguf,
            &tensor,
            &spans,
            0.0,
            Destination::NewFile(output.clone()),
            true,
        )
        .unwrap();
        let after = read_values(&output, "blk.0.attn_q.weight");
        for (index, (was, now)) in before.iter().zip(&after).enumerate() {
            if (24..32).contains(&(index % 64)) {
                assert_eq!(*now, 0.0, "index {index}");
            } else {
                assert_eq!(now, was, "index {index}");
            }
        }
        let _ = std::fs::remove_file(&output);
    }

    #[test]
    fn a_k_quant_block_is_patched_where_the_tensor_puts_it() {
        let file = TempFile::new(
            "kpatch",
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

    #[test]
    fn several_ranges_in_one_block_all_land() {
        let file = TempFile::new("shared", &sample().build());
        let gguf = GgufFile::open(&file.path).unwrap();
        let tensor = gguf.tensor("blk.0.attn_q.weight").unwrap().clone();
        let before = read_values(&file.path, "blk.0.attn_q.weight");
        // 0..4 and 8..12 share the first block, 40..44 is in the second.
        let spans = [0..4, 8..12, 40..44];
        let output = scratch("shared");
        write_spans(
            &gguf,
            &tensor,
            &spans,
            0.0,
            Destination::NewFile(output.clone()),
            true,
        )
        .unwrap();
        let after = read_values(&output, "blk.0.attn_q.weight");
        for index in 0..before.len() {
            if spans.iter().any(|span| span.contains(&(index as u64))) {
                assert_eq!(after[index], 0.0, "index {index}");
            } else {
                assert_eq!(after[index], before[index], "index {index}");
            }
        }
        let _ = std::fs::remove_file(&output);
    }

    #[test]
    fn ranges_that_are_out_of_order_or_overlap_are_refused() {
        let file = TempFile::new("order", &sample().build());
        let gguf = GgufFile::open(&file.path).unwrap();
        let tensor = gguf.tensor("blk.0.attn_q.weight").unwrap();
        assert!(plan_spans(&gguf, tensor, &[8..12, 0..4], 0.0).is_err());
        assert!(plan_spans(&gguf, tensor, &[0..8, 4..12], 0.0).is_err());
        assert!(plan_spans(&gguf, tensor, &[0..4, 8..12], 0.0).is_ok());
    }

    #[test]
    fn the_report_says_what_was_really_stored() {
        let file = TempFile::new("stored", &sample().build());
        let gguf = GgufFile::open(&file.path).unwrap();
        let output = scratch("stored");

        // Q4_0 with scale 0.5 tops out at 3.5, whatever is asked for.
        let q4 = gguf.tensor("blk.0.attn_q.weight").unwrap().clone();
        let report = write_span(
            &gguf,
            &q4,
            0..1,
            100.0,
            Destination::NewFile(output.clone()),
            true,
        )
        .unwrap();
        assert_eq!(report.stored, 3.5);
        assert_eq!(report.worst_miss, 96.5);

        // A value an F32 tensor can hold is stored exactly.
        let f32_tensor = gguf.tensor("token_embd.weight").unwrap().clone();
        let report = write_span(
            &gguf,
            &f32_tensor,
            5..6,
            42.5,
            Destination::NewFile(output.clone()),
            true,
        )
        .unwrap();
        assert_eq!(report.stored, 42.5);
        assert_eq!(report.worst_miss, 0.0);
        let _ = std::fs::remove_file(&output);
    }

    #[test]
    fn zero_is_not_always_reachable_in_an_offset_block() {
        // Q4_1 values are d * q + m. With d near 0.3 and m = -1 the steps next
        // to zero are about -0.1 and 0.2, so 0 itself cannot be stored.
        let mut data = Vec::new();
        data.extend_from_slice(&crate::testgguf::f16_bits(0.3).to_le_bytes());
        data.extend_from_slice(&crate::testgguf::f16_bits(-1.0).to_le_bytes());
        data.extend_from_slice(&[0x55u8; 16]);
        let bytes = Builder::new()
            .string("general.architecture", "llama")
            .tensor_raw("t.weight", &[32], 3, data)
            .build();
        let file = TempFile::new("q41", &bytes);
        let gguf = GgufFile::open(&file.path).unwrap();
        let tensor = gguf.tensor("t.weight").unwrap().clone();
        let first_value = 0..1;
        let planned = plan_spans(&gguf, &tensor, &[first_value], 0.0).unwrap();
        assert_ne!(planned.stored, 0.0);
        assert!(planned.worst_miss > 0.05 && planned.worst_miss < 0.2);
    }

    #[test]
    fn head_ablation_refuses_what_it_cannot_do_right() {
        let bytes = Builder::new()
            .string("general.architecture", "llama")
            .tensor_f32("experts.weight", &[32, 2, 2], &[0.0; 128])
            .tensor_raw("future.weight", &[32, 2], 250, vec![0u8; 64])
            .tensor_f32("norm.weight", &[32], &[0.0; 32])
            .build();
        let file = TempFile::new("refuse", &bytes);
        let gguf = GgufFile::open(&file.path).unwrap();
        let experts = gguf.tensor("experts.weight").unwrap();
        let future = gguf.tensor("future.weight").unwrap();
        let norm = gguf.tensor("norm.weight").unwrap();
        // Three dimensions: only the first matrix would have been touched.
        assert!(head_spans(experts, 0, 2, Axis::Rows).is_err());
        assert!(matches!(
            head_spans(future, 0, 2, Axis::Rows),
            Err(Error::UnsupportedEdit { .. })
        ));
        assert!(head_spans(norm, 0, 2, Axis::Rows).is_err());
    }

    #[test]
    fn a_second_in_place_edit_is_refused_and_changes_nothing() {
        let file = TempFile::new("twice", &sample().build());
        let backup = write::backup_path(&file.path);
        let _ = std::fs::remove_file(&backup);
        let original = std::fs::read(&file.path).unwrap();
        let gguf = GgufFile::open(&file.path).unwrap();
        let tensor = gguf.tensor("token_embd.weight").unwrap().clone();

        write_span(&gguf, &tensor, 0..1, -1.0, Destination::InPlace, false).unwrap();
        let after_first = std::fs::read(&file.path).unwrap();
        assert_ne!(after_first, original);

        let err = write_span(&gguf, &tensor, 1..2, -2.0, Destination::InPlace, false).unwrap_err();
        assert!(err.to_string().contains("already exists"), "{err}");
        assert_eq!(std::fs::read(&file.path).unwrap(), after_first);
        assert_eq!(std::fs::read(&backup).unwrap(), original);
        let _ = std::fs::remove_file(&backup);
    }
}
