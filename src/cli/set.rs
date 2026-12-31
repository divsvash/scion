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

    println!(
        "{}[{}] = {} ({}) in {}",
        tensor.name,
        format::count(index),
        value,
        tensor.element_type.name(),
        format::count(report.blocks as u64)
    );
    println!("wrote {}", report.path.display());
    if let Some(backup) = report.backup {
        println!("backup at {}", backup.display());
    }
    Ok(ExitCode::SUCCESS)
}
