//! `scion ablate`: zero out a tensor, or one attention head inside it.

use std::ffi::OsString;
use std::process::ExitCode;

use crate::cli::args::Args;
use crate::edit::{self, Axis};
use crate::format;
use crate::gguf::error::{Error, Result};
use crate::gguf::file::GgufFile;
use crate::gguf::write;

pub const USAGE: &str = "\
scion ablate <file> --tensor NAME [--head H --heads N [--axis rows|cols]] [--out PATH | --in-place] [--force]

Sets every value in the tensor to 0, or only the values belonging to one
attention head. Writes a new file by default; --in-place writes <file>.bak
first.

Where a head lives depends on the tensor:
  attn_v, attn_q, attn_k   a run of output rows (axis rows, the default)
  attn_output              a run of input columns inside every row (axis cols,
                           chosen automatically for names containing attn_output)
--axis overrides the choice. Heads are numbered from 0.

What zeroing does to a head:
  attn_output  removes the head exactly, even with grouped-query attention
  attn_v       removes the head's values; with grouped-query attention one
               key/value head serves several query heads, so pass the number
               of key/value heads as --heads and expect all of them to go
  attn_q/k     does NOT remove the head: its scores all become equal, so it
               attends uniformly and still passes on the average of the values
";

pub fn run(raw: &[OsString]) -> Result<ExitCode> {
    let args = Args::parse(raw)?;
    args.allow(&[
        "tensor", "head", "heads", "axis", "out", "in-place", "force",
    ])?;
    let path = args.one_path("ablate")?;
    let tensor_name = args.require("tensor")?;

    let gguf = GgufFile::open(&path)?;
    let tensor = gguf
        .tensor(tensor_name)
        .ok_or_else(|| Error::UnknownTensor {
            name: tensor_name.to_string(),
        })?
        .clone();

    let explicit_axis = args.value("axis").map(Axis::parse).transpose()?;
    let spans = match (args.number::<u64>("head")?, args.number::<u64>("heads")?) {
        (Some(head), Some(heads)) => {
            let axis = axis_for(&tensor.name, explicit_axis)?;
            let spans = edit::head_spans(&tensor, head, heads, axis)?;
            // Only once the ranges are known to be usable: a note about a head
            // that is then refused would be noise in front of the error.
            eprintln!("{}", head_note(&tensor.name, axis));
            spans
        }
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
        (None, None) => {
            if explicit_axis.is_some() {
                return Err(Error::Cli(
                    "--axis only means something together with --head and --heads".to_string(),
                ));
            }
            std::iter::once(0..tensor.n_elements().unwrap_or(0)).collect()
        }
    };
    let total: u64 = spans.iter().map(|span| span.end - span.start).sum();

    let destination = write::resolve(
        &path,
        args.value("out").map(std::path::Path::new),
        args.has("in-place"),
    )?;
    let report = edit::write_spans(
        &gguf,
        &tensor,
        &spans,
        0.0,
        destination,
        args.has("force"),
    )?;

    println!(
        "zeroed {} values of {} ({} blocks changed) in {}",
        format::count(total),
        tensor.name,
        format::count(report.blocks as u64),
        tensor.element_type.name()
    );
    if report.worst_miss != 0.0 {
        eprintln!(
            "warning: a {} block can only hold values on its own grid, and 0 is not one of them; \
the worst stored value is {} (error {}), so those values are not exactly zero",
            tensor.element_type.name(),
            report.stored,
            report.worst_miss
        );
    }
    println!("wrote {}", report.path.display());
    if let Some(backup) = report.backup {
        println!("backup at {}", backup.display());
    }
    Ok(ExitCode::SUCCESS)
}

/// The axis a head lives on for this tensor, refusing a fused weight whose
/// head order differs between architectures.
fn axis_for(name: &str, explicit: Option<Axis>) -> Result<Axis> {
    if name.contains("qkv") && explicit.is_none() {
        return Err(Error::Cli(format!(
            "\"{name}\" is a fused query/key/value weight, where the rows of one head are not together; \
ablate attn_output for this head instead, or pass --axis if you know the layout"
        )));
    }
    Ok(explicit.unwrap_or_else(|| Axis::default_for(name)))
}

/// One line on stderr saying what zeroing this tensor does to the head.
fn head_note(name: &str, axis: Axis) -> String {
    let where_it_lives = match axis {
        Axis::Rows => "output rows",
        Axis::Cols => "input columns of every row",
    };
    let effect = if name.contains("attn_output") && axis == Axis::Cols {
        "the head is removed"
    } else if name.contains("attn_v") && axis == Axis::Rows {
        "the head's values are removed (with grouped-query attention, every query head sharing this key/value head loses them)"
    } else if (name.contains("attn_q") || name.contains("attn_k")) && axis == Axis::Rows {
        "this does NOT remove the head: its attention scores all become equal, so it attends uniformly \
and still passes on the average of the values; ablate attn_output to remove a head"
    } else {
        "check that this is the axis your model uses for heads"
    };
    format!("note: head ablation zeroes the head's {where_it_lives}: {effect}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fused_weight_needs_an_explicit_axis() {
        assert!(axis_for("blk.1.attn_qkv.weight", None).is_err());
        assert!(axis_for("blk.1.attn_qkv.weight", Some(Axis::Rows)).is_ok());
        assert_eq!(axis_for("blk.1.attn_output.weight", None).unwrap(), Axis::Cols);
        assert_eq!(axis_for("blk.1.attn_v.weight", None).unwrap(), Axis::Rows);
    }

    #[test]
    fn the_note_tells_the_truth_about_each_tensor() {
        let out = head_note("blk.0.attn_output.weight", Axis::Cols);
        assert!(out.contains("input columns") && out.contains("removed"));
        let value = head_note("blk.0.attn_v.weight", Axis::Rows);
        assert!(value.contains("grouped-query"));
        let query = head_note("blk.0.attn_q.weight", Axis::Rows);
        assert!(query.contains("does NOT remove"));
        let key = head_note("blk.0.attn_k.weight", Axis::Rows);
        assert!(key.contains("does NOT remove"));
        let other = head_note("blk.0.ffn_up.weight", Axis::Rows);
        assert!(other.contains("check that"));
    }
}
