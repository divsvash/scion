//! `scion ls`: the tensor table.

use std::ffi::OsString;
use std::process::ExitCode;

use crate::cli::args::Args;
use crate::format;
use crate::gguf::error::Result;
use crate::gguf::file::GgufFile;

pub const USAGE: &str = "\
scion ls <file>

Lists one row per tensor: name, dimensions, element type, the byte offset of
its data in the file, and the bytes it occupies. The last line totals the
parameters and the weight bytes.
";

pub fn run(raw: &[OsString]) -> Result<ExitCode> {
    let args = Args::parse(raw)?;
    args.allow(&[])?;
    let path = args.one_path("ls")?;
    let gguf = GgufFile::open(&path)?;
    print!("{}", table(&gguf));
    Ok(ExitCode::SUCCESS)
}

pub fn table(gguf: &GgufFile) -> String {
    struct Row {
        name: String,
        dims: String,
        element_type: String,
        offset: u64,
        size: Option<u64>,
    }

    let rows: Vec<Row> = gguf
        .tensors
        .iter()
        .map(|tensor| Row {
            name: tensor.name.clone(),
            dims: tensor.dims_display(),
            element_type: tensor.element_type.name(),
            offset: gguf.tensor_offset(tensor),
            size: tensor.byte_size(),
        })
        .collect();

    let name_width = rows
        .iter()
        .map(|row| row.name.len())
        .max()
        .unwrap_or(4)
        .max(4);
    let dims_width = rows
        .iter()
        .map(|row| row.dims.len())
        .max()
        .unwrap_or(4)
        .max(4);
    let type_width = rows
        .iter()
        .map(|row| row.element_type.len())
        .max()
        .unwrap_or(4)
        .max(4);
    let offset_width = rows
        .iter()
        .map(|row| format::count(row.offset).len())
        .max()
        .unwrap_or(6)
        .max(6);

    let mut out = String::new();
    out.push_str(&format!(
        "{:<name_width$}  {:<dims_width$}  {:<type_width$}  {:>offset_width$}  {:>10}\n",
        "name", "dims", "type", "offset", "size"
    ));
    for row in &rows {
        let size = match row.size {
            Some(size) => format::bytes(size),
            None => "unknown".to_string(),
        };
        out.push_str(&format!(
            "{:<name_width$}  {:<dims_width$}  {:<type_width$}  {:>offset_width$}  {:>10}\n",
            row.name,
            row.dims,
            row.element_type,
            format::count(row.offset),
            size
        ));
    }

    let params = gguf.total_params();
    out.push_str(&format!(
        "\n{} tensors, {} parameters ({}) in {} of tensor data\n",
        format::count(rows.len() as u64),
        format::count(params),
        format::short_count(params),
        format::bytes(gguf.tensor_bytes())
    ));
    out.push_str(&format!(
        "tensor data starts at byte {}; alignment {}\n",
        format::count(gguf.data_offset),
        gguf.alignment
    ));
    let unknown = gguf
        .tensors
        .iter()
        .filter(|tensor| tensor.element_type.layout().is_none())
        .count();
    if unknown > 0 {
        out.push_str(&format!(
            "note: {} {} a type this version of scion does not know, \
so {} size{} left out of the byte total above (the parameters are counted)\n",
            format::count(unknown as u64),
            if unknown == 1 { "tensor uses" } else { "tensors use" },
            if unknown == 1 { "its" } else { "their" },
            if unknown == 1 { " is" } else { "s are" },
        ));
    }
    out
}
