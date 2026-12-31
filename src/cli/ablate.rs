//! `scion ablate`: zero out a tensor, or one attention head inside it.

use std::ffi::OsString;
use std::process::ExitCode;

use crate::cli::args::Args;
use crate::edit;
use crate::format;
use crate::gguf::error::{Error, Result};
use crate::gguf::file::GgufFile;
use crate::gguf::write;

pub const USAGE: &str = "\
scion ablate <file> --tensor NAME [--head H --heads N] [--out PATH | --in-place] [--force]

Sets every value in the tensor to 0, or only the values belonging to one
attention head. Heads are numbered from 0 across the output rows of the
weight, so a tensor with 64 output rows and 4 heads gives each head 16 rows.
Writes a new file by default; --in-place writes <file>.bak first.
";

pub fn run(raw: &[OsString]) -> Result<ExitCode> {
    let args = Args::parse(raw)?;
    args.allow(&["tensor", "head", "heads", "out", "in-place", "force"])?;
    let path = args.one_path("ablate")?;
    let tensor_name = args.require("tensor")?;

    let gguf = GgufFile::open(&path)?;
    let tensor = gguf
        .tensor(tensor_name)
        .ok_or_else(|| Error::UnknownTensor {
            name: tensor_name.to_string(),
        })?
        .clone();

    let span = match (args.number::<u64>("head")?, args.number::<u64>("heads")?) {
        (Some(head), Some(heads)) => edit::head_span(&tensor, head, heads)?,
        (Some(_), None) => {
            return Err(Error::Cli(
                "--head needs --heads as well, so scion knows how many heads the tensor has".to_string(),
            ))
        }
        (None, Some(_)) => {
            return Err(Error::Cli(
                "--heads without --head would zero every head; drop both flags to ablate the whole tensor".to_string(),
            ))
        }
        (None, None) => 0..tensor.n_elements().unwrap_or(0),
    };

    let destination = write::resolve(
        &path,
        args.value("out").map(std::path::Path::new),
        args.has("in-place"),
    )?;
    let report = edit::write_span(
        &gguf,
        &tensor,
        span.clone(),
        0.0,
        destination,
        args.has("force"),
    )?;

    println!(
        "zeroed {} values of {} ({} blocks) in {}",
        format::count(span.end - span.start),
        tensor.name,
        format::count(report.blocks as u64),
        tensor.element_type.name()
    );
    println!("wrote {}", report.path.display());
    if let Some(backup) = report.backup {
        println!("backup at {}", backup.display());
    }
    Ok(ExitCode::SUCCESS)
}
