//! `scion diff`: what changed between two files.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::process::ExitCode;

use crate::cli::args::Args;
use crate::format;
use crate::gguf::error::Result;
use crate::gguf::file::GgufFile;
use crate::gguf::tensor::TensorInfo;

pub const USAGE: &str = "\
scion diff <a> <b>

Compares two GGUF files: metadata keys that were added, removed or changed,
tensor table entries that differ in shape, type or size, and the totals for
parameters, tensor bytes and file size. Values are compared by content, so a
tokenizer array counts as changed when any of its entries changed.
";

pub fn run(raw: &[OsString]) -> Result<ExitCode> {
    let args = Args::parse(raw)?;
    args.allow(&[])?;
    let (left, right) = args.two_paths("diff")?;
    let left = GgufFile::open(&left)?;
    let right = GgufFile::open(&right)?;
    print!("{}", report(&left, &right));
    Ok(ExitCode::SUCCESS)
}

pub fn report(left: &GgufFile, right: &GgufFile) -> String {
    let mut out = String::new();
    let mut metadata_changes = 0;
    let mut tensor_changes = 0;

    out.push_str(&format!(
        "{}  ->  {}\n\n",
        left.path.display(),
        right.path.display()
    ));

    out.push_str("metadata\n");
    let left_metadata: BTreeMap<&str, String> = left
        .metadata
        .iter()
        .map(|(key, value)| (key.as_str(), value.fingerprint()))
        .collect();
    let right_metadata: BTreeMap<&str, String> = right
        .metadata
        .iter()
        .map(|(key, value)| (key.as_str(), value.fingerprint()))
        .collect();

    for (key, value) in &left_metadata {
        match right_metadata.get(key) {
            None => {
                metadata_changes += 1;
                out.push_str(&format!("  - {key}: only in a\n"));
            }
            Some(other) if other != value => {
                metadata_changes += 1;
                out.push_str(&format!(
                    "  ~ {key}: {} -> {}\n",
                    describe(left, key),
                    describe(right, key)
                ));
            }
            Some(_) => {}
        }
    }
    for key in right_metadata.keys() {
        if !left_metadata.contains_key(key) {
            metadata_changes += 1;
            out.push_str(&format!("  + {key}: only in b\n"));
        }
    }
    if metadata_changes == 0 {
        out.push_str("  no differences\n");
    }

    out.push_str("\ntensors\n");
    for tensor in &left.tensors {
        match right.tensor(&tensor.name) {
            None => {
                tensor_changes += 1;
                out.push_str(&format!(
                    "  - {}: {} {} {} only in a\n",
                    tensor.name,
                    tensor.element_type.name(),
                    tensor.dims_display(),
                    size_text(tensor)
                ));
            }
            Some(other) => {
                if tensor.element_type.id() != other.element_type.id()
                    || tensor.dims != other.dims
                    || tensor.byte_size() != other.byte_size()
                {
                    tensor_changes += 1;
                    out.push_str(&format!(
                        "  ~ {}: {} {} {} -> {} {} {}\n",
                        tensor.name,
                        tensor.element_type.name(),
                        tensor.dims_display(),
                        size_text(tensor),
                        other.element_type.name(),
                        other.dims_display(),
                        size_text(other)
                    ));
                }
            }
        }
    }
    for tensor in &right.tensors {
        if left.tensor(&tensor.name).is_none() {
            tensor_changes += 1;
            out.push_str(&format!(
                "  + {}: {} {} {} only in b\n",
                tensor.name,
                tensor.element_type.name(),
                tensor.dims_display(),
                size_text(tensor)
            ));
        }
    }
    if tensor_changes == 0 {
        out.push_str("  no differences\n");
    }

    out.push_str("\ntotals\n");
    out.push_str(&format!(
        "  parameters   {} -> {}\n",
        format::count(left.total_params()),
        format::count(right.total_params())
    ));
    out.push_str(&format!(
        "  tensor data  {} -> {}\n",
        format::bytes(left.tensor_bytes()),
        format::bytes(right.tensor_bytes())
    ));
    out.push_str(&format!(
        "  file size    {} -> {}\n",
        format::bytes_exact(left.file_size),
        format::bytes_exact(right.file_size)
    ));
    out.push_str(&format!(
        "\n{} metadata changes, {} tensor changes\n",
        metadata_changes, tensor_changes
    ));
    out
}

fn describe(file: &GgufFile, key: &str) -> String {
    file.metadata_value(key)
        .map(|value| value.summary())
        .unwrap_or_default()
}

fn size_text(tensor: &TensorInfo) -> String {
    match tensor.byte_size() {
        Some(size) => format::bytes(size),
        None => "unknown size".to_string(),
    }
}
