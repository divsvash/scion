# scion

A small command line tool for GGUF files, the format llama.cpp and ollama use
to store models. It reads a model file and tells you what is inside it, and it
can edit values in the weights without touching anything else.

Written in Rust with no dependencies outside the standard library, so it builds
with a plain `cargo build` and nothing to download.

## What it does

```
scion <file>                 what the file is: version, counts, sizes
scion info <file>            same thing
scion ls <file>              the tensor table and the parameter count
scion show <file>            the metadata key/value block
scion set <file> ...         change one value inside a tensor
scion ablate <file> ...      zero a tensor, or one attention head inside it
scion diff <a> <b>           compare two files
```

A real run on a small model:

```
$ scion info stories15M-q4_0.gguf
file         stories15M-q4_0.gguf
magic        GGUF
version      3
tensors      57
metadata     20
alignment    32
data offset  727,136
tensor data  17.5 MiB (18,350,208 bytes)
file size    18.2 MiB (19,077,344 bytes)
architecture "llama"

$ scion ls stories15M-q4_0.gguf | head -4
name                dims          type     offset       size
token_embd.weight   [288, 32000]  Q4_0    727,136    4.9 MiB
output_norm.weight  [288]         F32   5,911,136    1.1 KiB
output.weight       [288, 32000]  Q8_0  5,912,288    9.3 MiB
```

`scion show` prints arrays as `[32000 x string]` rather than dumping every
tokenizer entry. Pass `--values` when you do want the contents, and `--limit N`
to cap how many entries of each array are printed.

## Editing

Two commands write. Both write a new file and leave the input alone:

```
scion set model.gguf --tensor blk.0.attn_q.weight --index 512 --value 0
scion ablate model.gguf --tensor blk.0.attn_output.weight --head 3 --heads 32
scion ablate model.gguf --tensor blk.0.attn_v.weight
```

The default output is `<name>.edited.gguf` next to the input. `--out path` puts
it somewhere else, and `--force` allows replacing a file that is already there.
`--in-place` edits the input itself, and only after copying it to
`<name>.gguf.bak`. If that backup already exists, the edit stops before
touching anything, because it may be the only copy of the original. Move the
backup aside first if you really do want to edit the same file again.

A quantized block keeps its scale, so a value that does not fit is stored as
the nearest one that does. `set` prints what the file really holds and warns
when that is not what you asked for: putting 100 into a Q4_0 block whose scale
is 0.5 stores 3.5.

### Head ablation

Where a head lives depends on the tensor, so `ablate --head` picks the axis
from its name (override it with `--axis rows|cols`):

| tensor | a head is | zeroing it |
|---|---|---|
| `attn_output` | a run of input columns inside every row | removes the head exactly, even with grouped-query attention |
| `attn_v` | a run of output rows | removes the head's values; with grouped-query attention one key/value head serves several query heads, so pass the number of key/value heads as `--heads` and every query head in the group is affected |
| `attn_q`, `attn_k` | a run of output rows | does **not** remove the head: all its attention scores become equal, so it attends uniformly and still passes on the average of the values |

Fused `attn_qkv` weights are refused unless `--axis` is given, because how heads
are interleaved in them differs between architectures. Tensors that are not 2-D
(such as stacked expert weights) are refused too. A note on stderr says which
of the three cases you are in.

A quantized block can only hold values on its own grid, so zero is not always
one of them (Q4_1 and Q5_1, which store an offset, are the common case). The
nearest value is stored and a warning gives the worst error.

Edits are surgical. A quantized block keeps its scale, so only the packed value
being changed gets new bits and every other value in that block stays bit for
bit the same. Nothing is re-quantized and the tensor layout does not move.

That holds for the K-quants too, which is where it takes more care. A K-quant
super-block holds 256 values that share one or two half precision scales, a
small scale and min for each group of 16 or 32 of them, and the values
themselves at four, five or six bits each. Q4_K and Q5_K pack eight six bit
scales and eight six bit mins into twelve bytes, splitting the top two bits of
the last four of each across the high bits of earlier bytes. Editing one value
means unpacking the field it lives in, replacing only its bits, and leaving the
scales and every other byte of the block alone.

A value that the block's scale cannot reach is refused rather than clamped:

```
$ scion set model.gguf --tensor blk.11.ffn_down.weight --index 1000 --value 1000000
scion: cannot store 1000000 in a Q4_K block: this block's scale and min only
reach -0.2104187 to 0.3128624, and moving them would change every other value
in the block
```

`set` and `ablate` handle F32, F16, BF16, F64, I8, I16, I32, I64, Q4_0, Q4_1,
Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K and Q8_K. i-quants are refused with a message
naming the type instead of writing something wrong.

## How it is put together

```
src/main.rs          entry point, nothing else
src/cli/             one module per command, plus a small flag parser
src/gguf/file.rs     header, metadata block, tensor table, data offset
src/gguf/value.rs    the thirteen metadata value types, arrays included
src/gguf/tensor.rs   tensor table entries and their byte size
src/gguf/cursor.rs   little endian reads that report where they ran out
src/gguf/write.rs    output paths, streamed copies, patches, backups
src/ggml.rs          element types and their block sizes
src/quant.rs         values inside blocks, including quantized ones
src/quant/k.rs       K-quant super-blocks, one file per block layout
src/edit.rs          a value range becomes patches on disk
```

A few decisions worth knowing about:

- **The whole file is never loaded.** Parsing reads the header, the metadata and
  the tensor table, then stops. Editing reads only the blocks a change touches
  and streams a copy of everything else in 1 MiB chunks, so a 40 GB model costs
  the same memory as a 40 MB one.
- **Bad input is an error, not a guess.** Wrong magic, an unknown version, a
  value type that is not in the spec, a string length that cannot be real, an
  array nested more than eight deep, a tensor whose data runs past the end of
  the file: each one stops with a message that says what was found and where in
  the file it was found.
- **Unknown element types are named, not assumed.** `ls` prints the numeric
  code for a type this version does not know (`UNKNOWN(250)`) and leaves its
  size out of the byte total, so a file with a newer format can still be opened
  and inspected. Nothing can be edited in such a tensor, and a known type with
  an impossible shape is still an error.
- **Patches are sorted and applied once.** A change that straddles a read chunk
  is written once, not twice, which matters when a single edit touches a block
  at a boundary.

## Format notes

- Header: magic `GGUF`, a 32 bit version, then the tensor and metadata counts.
  Version 1 stores those counts as 32 bit values, versions 2 and 3 as 64 bit.
- Metadata is a list of key/value pairs. Strings are a 64 bit length followed by
  UTF-8 bytes, arrays carry an element type and a count, and arrays may nest.
- The tensor table gives each tensor a name, up to 8 dimensions, an element type
  and an offset from the start of the tensor data.
- `general.alignment` sets the padding used between tensor data blocks. When it
  is missing the spec says to assume 32, and this tool does that.
- Tensor dimensions are stored innermost first, so `[288, 32000]` is 288 values
  per row and 32000 rows.

## Limits

- No writing of new metadata keys, no merging, no splitting, no conversion
  between formats. Reading metadata is all `show` does.
- i-quants can be read, listed and compared, but not edited. Their block
  layouts are more involved than the K-quants and getting them subtly wrong is
  worse than not trying.
- A K-quant edit keeps the block's scales, so it cannot move a value outside
  the range its sub-block scale and min cover. Changing the scales is a
  requantization and this tool does not do that.
- `set` takes one value at a time. There is no range or bulk edit.
- Head ablation assumes attention weights laid out the way llama.cpp writes
  them, with each head's rows (or, for `attn_output`, columns) together. A model
  with a different head layout will zero the wrong values. It works on one
  layer's tensor at a time.
- Big endian GGUF files are not handled. The spec says they exist; almost
  nothing writes them.
- `diff` compares metadata and the tensor table, not the weights themselves.
  Two files with identical tables but different values show no difference.
- No mmap and no memory ceiling check. Editing a 40 GB file needs 40 GB of free
  space next to it for the output.

## Building and testing

```
cargo build --release
cargo test
```

The tests build GGUF files in memory, so they need no model on disk. They cover
every metadata value type, nested arrays, a truncated file, a wrong magic
number, an unsupported version, tensor sizes and alignment, a write and read
back round trip, an in place edit with its backup (and a second one being
refused), unknown tensor types, every one of the 63,488 finite half precision
values converted and round-tripped, rounding to nearest even, head ablation on
both axes, and the quantized block layouts that can be edited. The K-quant
tests check every block layout against values from llama.cpp's own
dequantizer, and assert that an edit changes only the bits of the value it was
given.

One test needs a real model, since it edits a real Q4_K_M file and compares the
bytes:

```
SCION_KQUANT_MODEL=some-model-Q4_K_M.gguf cargo test --test kquant_model -- --ignored
```
