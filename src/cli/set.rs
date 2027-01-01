//! `scion set`: change one value inside a tensor.

use std::ffi::OsString;
use std::process::ExitCode;

use crate::cli::args::Args;
use crate::edit;
use crate::format;
use crate::gguf::error::{Error, Result};
use crate::gguf::file::GgufFile;
use crate::gguf::write;

pub const USAGE: &str = "\
scion set <file> --tensor NAME --index I --value V [--out PATH | --in-place] [--force]

Rewrites one value inside a tensor and writes the result to a new file, which
is named <file>.edited.gguf unless --out says otherwise. --in-place edits the
file itself and writes <file>.bak first. The index counts values from 0 in the
order the tensor stores them.

A quantized block keeps its scale, so a value that does not fit is stored as
the nearest one that does. The line printed afterwards shows what the file
really holds, and a warning says when that is not the value you asked for.
";

pub fn run(raw: &[OsString]) -> Result<ExitCode> {
    let args = Args::parse(raw)?;
    args.allow(&["tensor", "index", "value", "out", "in-place", "force"])?;
    let path = args.one_path("set")?;
    let tensor_name = args.require("tensor")?;
    let index: u64 = args
        .number("index")?
        .ok_or_else(|| Error::Cli("--index is required".to_string()))?;
    let value: f32 = args
        .number("value")?
        .ok_or_else(|| Error::Cli("--value is required".to_string()))?;

    let gguf = GgufFile::open(&path)?;
    let tensor = gguf
        .tensor(tensor_name)
        .ok_or_else(|| Error::UnknownTensor {
            name: tensor_name.to_string(),
        })?
        .clone();
    let elements = tensor.n_elements().unwrap_or(0);
    if index >= elements {
        return Err(Error::IndexOutOfRange { index, elements });
    }

    let destination = write::resolve(
        &path,
        args.value("out").map(std::path::Path::new),
        args.has("in-place"),
    )?;
    let report = edit::write_span(
        &gguf,
        &tensor,
        index..index + 1,
        value,
        destination,
        args.has("force"),
    )?;

    // Report what the file now holds. A quantized block keeps its scale, so a
    // value that does not fit is stored as the nearest one that does.
    println!(
        "{}[{}] = {} ({}), {} block(s) changed",
        tensor.name,
        format::count(index),
        report.stored,
        tensor.element_type.name(),
        format::count(report.blocks as u64)
    );
    // A float type losing the last bits is ordinary rounding, and the stored
    // value above already shows it. Say something only when the loss is
    // bigger than that: a quantized block's grid, or a clamp.
    if report.worst_miss > 0.0
        && (tensor.element_type.is_quantized() || report.worst_miss > 0.5)
    {
        eprintln!(
            "warning: you asked for {value} but the file holds {}; {} cannot store that exactly",
            report.stored,
            tensor.element_type.name()
        );
    }
    println!("wrote {}", report.path.display());
    if let Some(backup) = report.backup {
        println!("backup at {}", backup.display());
    }
    Ok(ExitCode::SUCCESS)
}
