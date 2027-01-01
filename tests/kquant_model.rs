//! A whole file check against a real model.
//!
//! These tests need a GGUF on disk that has a Q4_K and a Q6_K tensor in it,
//! which a test run should not have to download, so they are ignored by
//! default:
//!
//!     SCION_KQUANT_MODEL=SmolLM2-135M-Instruct-Q4_K_M.gguf \
//!         cargo test --test kquant_model -- --ignored
//!
//! What they prove, for one edited value: the file keeps its size, every byte
//! outside that value's super-block is unchanged, the block changes only in the
//! bytes that value occupies and not in its scales, and every other value in
//! the tensor reads back bit for bit the same.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::ops::RangeInclusive;
use std::path::{Path, PathBuf};

use scion::edit;
use scion::ggml::Layout;
use scion::gguf::file::GgufFile;
use scion::gguf::tensor::TensorInfo;
use scion::gguf::write::Destination;
use scion::quant::get_in_block;

#[test]
#[ignore = "needs a real model: set SCION_KQUANT_MODEL to a Q4_K_M GGUF"]
fn a_q4_k_value_edit_touches_only_its_own_byte() {
    edit_one_value(&model(), "Q4_K", 1..=1);
}

#[test]
#[ignore = "needs a real model: set SCION_KQUANT_MODEL to a Q4_K_M GGUF"]
fn a_q6_k_value_edit_touches_only_its_own_bytes() {
    edit_one_value(&model(), "Q6_K", 1..=2);
}

fn model() -> PathBuf {
    let path = std::env::var("SCION_KQUANT_MODEL").unwrap_or_default();
    assert!(
        !path.is_empty(),
        "set SCION_KQUANT_MODEL to a Q4_K_M GGUF file"
    );
    PathBuf::from(path)
}

fn edit_one_value(path: &Path, type_name: &str, changed_bytes: RangeInclusive<usize>) {
    let gguf = GgufFile::open(path).unwrap();
    let tensor = gguf
        .tensors
        .iter()
        .find(|tensor| tensor.element_type.name() == type_name)
        .unwrap_or_else(|| panic!("this model has no {type_name} tensor"))
        .clone();
    let layout = tensor.element_type.layout().unwrap();
    let before = values(path, &tensor);

    // The value furthest from zero, so that writing zero has to move its bits.
    let index = (0..before.len())
        .max_by(|a, b| before[*a].abs().partial_cmp(&before[*b].abs()).unwrap())
        .unwrap() as u64;
    assert!(before[index as usize] != 0.0, "the tensor is all zeros");

    let output =
        std::env::temp_dir().join(format!("scion-{type_name}-{}.gguf", std::process::id()));
    let report = edit::write_span(
        &gguf,
        &tensor,
        index..index + 1,
        0.0,
        Destination::NewFile(output.clone()),
        true,
    )
    .unwrap();
    assert_eq!(report.blocks, 1);

    let original = std::fs::read(path).unwrap();
    let edited = std::fs::read(&output).unwrap();
    assert_eq!(original.len(), edited.len(), "file size");

    let block = index / layout.block_size;
    let start = (gguf.tensor_offset(&tensor) + block * layout.block_bytes) as usize;
    let end = start + layout.block_bytes as usize;
    assert_eq!(original[..start], edited[..start], "bytes before the block");
    assert_eq!(original[end..], edited[end..], "bytes after the block");

    let changed: Vec<usize> = (start..end)
        .filter(|at| original[*at] != edited[*at])
        .collect();
    assert!(
        changed_bytes.contains(&changed.len()),
        "a {type_name} value lives in {changed_bytes:?} bytes, {} changed",
        changed.len()
    );
    let packed = value_bytes(layout);
    for at in &changed {
        assert!(
            packed.contains(&(at - start)),
            "byte {} of the block is not part of a packed value",
            at - start
        );
    }

    let after = values(&output, &tensor);
    let moved: Vec<usize> = (0..before.len())
        .filter(|i| before[*i] != after[*i])
        .collect();
    assert_eq!(moved, vec![index as usize], "only the edited value moved");
    let _ = std::fs::remove_file(&output);
}

/// Every value in a tensor, block by block.
fn values(path: &Path, tensor: &TensorInfo) -> Vec<f32> {
    let layout = tensor.element_type.layout().unwrap();
    let file = GgufFile::open(path).unwrap();
    let base = file.tensor_offset(tensor);
    let elements = tensor.n_elements().unwrap();
    let mut handle = File::open(path).unwrap();
    let mut block = vec![0u8; layout.block_bytes as usize];
    let mut out = Vec::with_capacity(elements as usize);
    for block_index in 0..elements / layout.block_size {
        handle
            .seek(SeekFrom::Start(base + block_index * layout.block_bytes))
            .unwrap();
        handle.read_exact(&mut block).unwrap();
        for index in 0..layout.block_size {
            out.push(get_in_block(&block, layout, index).unwrap());
        }
    }
    out
}

/// The bytes of a block that carry values or their group sums, as opposed to
/// the scale and min fields.
fn value_bytes(layout: Layout) -> std::ops::Range<usize> {
    match layout.name {
        "Q4_K" => 16..144,
        "Q5_K" => 16..176,
        "Q6_K" => 0..192,
        "Q8_K" => 4..292,
        _ => 0..layout.block_bytes as usize,
    }
}
