//! `scion info`: what the file is, in one block.

use std::ffi::OsString;
use std::process::ExitCode;

use crate::cli::args::Args;
use crate::format;
use crate::gguf::error::Result;
use crate::gguf::file::GgufFile;

pub const USAGE: &str = "\
scion info <file>

Prints the magic number, format version, tensor and metadata counts, the
alignment, and how much of the file is weights. A file that does not parse is
reported as an error, never guessed at.
";

const LABEL_WIDTH: usize = 13;

pub fn run(raw: &[OsString]) -> Result<ExitCode> {
    let args = Args::parse(raw)?;
    args.allow(&[])?;
    let path = args.one_path("info")?;
    let gguf = GgufFile::open(&path)?;
    print!("{}", report(&gguf));
    Ok(ExitCode::SUCCESS)
}

pub fn report(gguf: &GgufFile) -> String {
    let mut out = String::new();
    let mut line = |label: &str, value: String| {
        out.push_str(&format!("{label:<LABEL_WIDTH$}{value}\n"));
    };

    line("file", gguf.path.display().to_string());
    line("magic", "GGUF".to_string());
    line("version", gguf.version.to_string());
    line("tensors", format::count(gguf.tensors.len() as u64));
    line("metadata", format::count(gguf.metadata.len() as u64));
    line("alignment", gguf.alignment.to_string());
    line("data offset", format::count(gguf.data_offset));
    line(
        "tensor data",
        format::bytes_exact(gguf.file_size.saturating_sub(gguf.data_offset)),
    );
    line("file size", format::bytes_exact(gguf.file_size));
    if let Some(architecture) = gguf.metadata_value("general.architecture") {
        line("architecture", architecture.summary());
    }
    out
}
