//! Command line parsing and dispatch.

pub mod ablate;
pub mod args;
pub mod diff;
pub mod info;
pub mod ls;
pub mod set;
pub mod show;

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
  scion diff <a> <b>                 metadata and tensor differences

run scion help <command> for the details of one command.
";

fn command_usage(name: &str) -> Option<&'static str> {
    match name {
        "info" => Some(info::USAGE),
        "ls" => Some(ls::USAGE),
        "show" => Some(show::USAGE),
        "set" => Some(set::USAGE),
        "ablate" => Some(ablate::USAGE),
        "diff" => Some(diff::USAGE),
        _ => None,
    }
}

pub fn run<I>(raw: I) -> Result<ExitCode>
where
    I: IntoIterator<Item = OsString>,
{
    let args: Vec<OsString> = raw.into_iter().collect();
    let (first, rest) = match args.split_first() {
        Some((first, rest)) => (first, rest),
        None => {
            print!("{USAGE}");
            return Ok(ExitCode::SUCCESS);
        }
    };
    let name = first
        .to_str()
        .ok_or_else(|| Error::Cli("the command must be valid UTF-8".to_string()))?;

    match name {
        "-h" | "--help" | "help" => {
            match rest.first().and_then(|topic| topic.to_str()) {
                Some(topic) => match command_usage(topic) {
                    Some(usage) => print!("{usage}"),
                    None => print!("{USAGE}"),
                },
                None => print!("{USAGE}"),
            }
            Ok(ExitCode::SUCCESS)
        }
        "-V" | "--version" => {
            println!("scion {}", env!("CARGO_PKG_VERSION"));
            Ok(ExitCode::SUCCESS)
        }
        "info" => info::run(rest),
        "ls" => ls::run(rest),
        "show" => show::run(rest),
        "set" => set::run(rest),
        "ablate" => ablate::run(rest),
        "diff" => diff::run(rest),
        other => {
            // `scion model.gguf` is the same as `scion info model.gguf`.
            if std::path::Path::new(other).exists() {
                let mut all = vec![first.clone()];
                all.extend_from_slice(rest);
                info::run(&all)
            } else {
                Err(Error::Cli(format!(
                    "unknown command \"{other}\"\n\nrun scion help for the list of commands"
                )))
            }
        }
    }
}
