//! `scion show`: the metadata block.

use std::ffi::OsString;
use std::process::ExitCode;

use crate::cli::args::Args;
use crate::gguf::error::Result;
use crate::gguf::file::GgufFile;
use crate::gguf::value::Value;

pub const USAGE: &str = "\
scion show <file> [--values] [--limit N]

Prints every metadata key with its type and value. Arrays print as a count and
element type, because a tokenizer array can hold a hundred thousand strings;
--values prints their contents instead, and --limit caps how many items of each
array are printed.
";

const KEY_WIDTH: usize = 34;

pub fn run(raw: &[OsString]) -> Result<ExitCode> {
    let args = Args::parse(raw)?;
    args.allow(&["values", "limit"])?;
    let path = args.one_path("show")?;
    let show_values = args.has("values");
    let limit = args.number::<usize>("limit")?;
    let gguf = GgufFile::open(&path)?;
    print!("{}", listing(&gguf, show_values, limit));
    Ok(ExitCode::SUCCESS)
}

pub fn listing(gguf: &GgufFile, show_values: bool, limit: Option<usize>) -> String {
    let mut out = String::new();
    for (key, value) in &gguf.metadata {
        let type_name = value.type_name();
        // Arrays always print as a count on the key line; their contents go
        // below, and only when asked for.
        let text = value.summary();
        out.push_str(&format!("{key:<KEY_WIDTH$}  {type_name:<8} {text}\n"));

        if show_values {
            if let Value::Array(array) = value {
                let shown = limit.map_or(array.len(), |limit| limit.min(array.len()));
                for (index, item) in array.items.iter().take(shown).enumerate() {
                    let text = item.render(true).unwrap_or_else(|| item.summary());
                    out.push_str(&format!("  [{index}] {text}\n"));
                }
                if shown < array.len() {
                    out.push_str(&format!("  ... {} more\n", array.len() - shown));
                }
            }
        }
    }
    out
}
