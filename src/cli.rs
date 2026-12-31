//! Command line parsing and dispatch.

use std::ffi::OsString;
use std::process::ExitCode;

use crate::gguf::error::{Error, Result};

pub const USAGE: &str = "\
scion reads and edits GGUF model files.

usage:
  scion <file>                       same as scion info <file>
  scion info <file>                  header, version, counts and file size
  scion ls <file>                    tensor table and parameter count
  scion show <file> [--values]       metadata key/value block
  scion set <file> --tensor NAME --index I --value V [--out PATH | --in-place]
  scion ablate <file> --tensor NAME [--head H --heads N] [--out PATH | --in-place]
  scion diff <a> <b>                 metadata and tensor differences between two files

run scion help <command> for the flags a command takes.
";

pub fn run<I>(args: I) -> Result<ExitCode>
where
    I: IntoIterator<Item = OsString>,
{
    let args: Vec<OsString> = args.into_iter().collect();
    match args.first().and_then(|arg| arg.to_str()) {
        None | Some("help") | Some("-h") | Some("--help") => {
            print!("{USAGE}");
            Ok(ExitCode::SUCCESS)
        }
        Some("-V") | Some("--version") => {
            println!("scion {}", env!("CARGO_PKG_VERSION"));
            Ok(ExitCode::SUCCESS)
        }
        Some(other) => Err(Error::Cli(format!(
            "unknown command \"{other}\"\n\n{USAGE}"
        ))),
    }
}
