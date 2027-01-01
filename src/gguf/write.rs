//! Getting edits onto disk.
//!
//! Edits never touch the input file unless the caller asked for it. The
//! default is a new file next to the input; in place editing writes a backup
//! first.

use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::gguf::error::{Error, Result};

const COPY_CHUNK: usize = 1 << 20;

/// A run of bytes to write at an absolute file offset.
#[derive(Debug, Clone)]
pub struct Patch {
    pub offset: u64,
    pub bytes: Vec<u8>,
}

#[derive(Debug)]
pub enum Destination {
    NewFile(PathBuf),
    InPlace,
}

/// Where an edit lands when the caller did not say.
pub fn default_output(input: &Path) -> PathBuf {
    let stem = input
        .file_stem()
        .map(|stem| stem.to_string_lossy().to_string())
        .unwrap_or_else(|| "model".to_string());
    input.with_file_name(format!("{stem}.edited.gguf"))
}

pub fn backup_path(input: &Path) -> PathBuf {
    let mut name = input.as_os_str().to_os_string();
    name.push(".bak");
    PathBuf::from(name)
}

pub fn resolve(input: &Path, out: Option<&Path>, in_place: bool) -> Result<Destination> {
    if in_place {
        if out.is_some() {
            return Err(Error::Cli(
                "--out and --in-place cannot be used together".to_string(),
            ));
        }
        return Ok(Destination::InPlace);
    }
    let target = match out {
        Some(path) => path.to_path_buf(),
        None => default_output(input),
    };
    if same_file(&target, input) {
        return Err(Error::Cli(
            "refusing to write over the input file: give a different --out, or --in-place to edit it in place (that writes a backup first)"
                .to_string(),
        ));
    }
    Ok(Destination::NewFile(target))
}

fn same_file(left: &Path, right: &Path) -> bool {
    match (fs::canonicalize(left), fs::canonicalize(right)) {
        (Ok(left), Ok(right)) => left == right,
        _ => left == right,
    }
}

/// Copy `input` to `output`, applying `patches` (sorted by offset) on the way.
/// The copy is streamed, so a 40 GB model never sits in memory.
pub fn copy_with_patches(
    input: &Path,
    output: &Path,
    patches: &[Patch],
    force: bool,
) -> Result<()> {
    let mut source = BufReader::new(File::open(input)?);
    let mut options = OpenOptions::new();
    options.write(true);
    if force {
        options.create(true).truncate(true);
    } else {
        options.create_new(true);
    }
    let mut target = BufWriter::new(options.open(output).map_err(|err| {
        if err.kind() == std::io::ErrorKind::AlreadyExists {
            Error::Cli(format!(
                "{} already exists; pick another --out or pass --force",
                output.display()
            ))
        } else {
            Error::Io(err)
        }
    })?);

    let mut buffer = vec![0u8; COPY_CHUNK];
    let mut position: u64 = 0;
    let mut next_patch = 0;
    loop {
        let read = source.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        let chunk_start = position;
        let chunk_end = chunk_start + read as u64;
        while next_patch < patches.len() && patches[next_patch].offset < chunk_end {
            let patch = &patches[next_patch];
            let patch_end = patch.offset + patch.bytes.len() as u64;
            let from = patch.offset.max(chunk_start);
            let to = patch_end.min(chunk_end);
            if from < to {
                let target_range = (from - chunk_start) as usize..(to - chunk_start) as usize;
                let source_range = (from - patch.offset) as usize..(to - patch.offset) as usize;
                buffer[target_range].copy_from_slice(&patch.bytes[source_range]);
            }
            if patch_end <= chunk_end {
                next_patch += 1;
            } else {
                break;
            }
        }
        target.write_all(&buffer[..read])?;
        position = chunk_end;
    }
    target.flush()?;
    Ok(())
}

/// Write the patches into `path` itself. Offsets never shift, so this only
/// overwrites bytes that are already there.
pub fn apply_in_place(path: &Path, patches: &[Patch]) -> Result<()> {
    let mut file = OpenOptions::new().write(true).open(path)?;
    for patch in patches {
        file.seek(SeekFrom::Start(patch.offset))?;
        file.write_all(&patch.bytes)?;
    }
    file.flush()?;
    Ok(())
}

/// Copy the input next to itself before an in place edit. An existing backup
/// is never overwritten: it may be the last good copy.
///
/// `fs::copy` silently replaces its destination, so the backup is created
/// with `create_new`, which fails if the file is already there. A copy that
/// stops half way is removed again, so it cannot pass for a good backup.
pub fn write_backup(input: &Path) -> Result<PathBuf> {
    let target = backup_path(input);
    let mut backup = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&target)
        .map_err(|err| {
            if err.kind() == std::io::ErrorKind::AlreadyExists {
                Error::Cli(format!(
                    "{} already exists; move it aside before editing in place again",
                    target.display()
                ))
            } else {
                Error::Io(err)
            }
        })?;
    let copied = File::open(input)
        .and_then(|mut source| std::io::copy(&mut source, &mut backup))
        .and_then(|bytes| backup.sync_all().map(|()| bytes));
    match copied {
        Ok(bytes) if bytes == fs::metadata(input)?.len() => {
            // fs::copy used to carry the input's mode over; create_new makes the
            // file with the process default, so give the backup the same mode as
            // the file it protects rather than a looser one.
            if let Err(err) = fs::set_permissions(&target, fs::metadata(input)?.permissions()) {
                let _ = fs::remove_file(&target);
                return Err(Error::Io(err));
            }
            Ok(target)
        }
        Ok(_) => {
            let _ = fs::remove_file(&target);
            Err(Error::Cli(format!(
                "the input changed while it was being backed up; nothing was edited ({} was removed)",
                target.display()
            )))
        }
        Err(err) => {
            let _ = fs::remove_file(&target);
            Err(Error::Io(err))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testgguf::TempFile;

    #[test]
    fn patches_land_at_their_offsets_in_a_new_file() {
        let input = TempFile::new("src", &[0u8; 100]);
        let output = std::env::temp_dir().join(format!("scion-out-{}.bin", std::process::id()));
        let patches = vec![
            Patch {
                offset: 0,
                bytes: vec![1, 2, 3],
            },
            Patch {
                offset: 97,
                bytes: vec![9, 9, 9],
            },
        ];
        copy_with_patches(&input.path, &output, &patches, true).unwrap();
        let written = std::fs::read(&output).unwrap();
        assert_eq!(written.len(), 100);
        assert_eq!(&written[..3], &[1, 2, 3]);
        assert_eq!(&written[97..], &[9, 9, 9]);
        assert_eq!(std::fs::read(&input.path).unwrap(), vec![0u8; 100]);
        let _ = std::fs::remove_file(&output);
    }

    #[test]
    fn a_patch_that_spans_two_read_chunks_is_written_once() {
        let size = COPY_CHUNK + 512;
        let input = TempFile::new("big", &vec![0u8; size]);
        let output = std::env::temp_dir().join(format!("scion-big-{}.bin", std::process::id()));
        let start = COPY_CHUNK as u64 - 4;
        let patches = vec![Patch {
            offset: start,
            bytes: vec![7u8; 16],
        }];
        copy_with_patches(&input.path, &output, &patches, true).unwrap();
        let written = std::fs::read(&output).unwrap();
        assert_eq!(written.len(), size);
        assert_eq!(&written[start as usize..start as usize + 16], &[7u8; 16]);
        assert_eq!(written[start as usize - 1], 0);
        assert_eq!(written[start as usize + 16], 0);
        let _ = std::fs::remove_file(&output);
    }

    #[test]
    fn an_existing_output_is_not_overwritten_by_accident() {
        let input = TempFile::new("in", &[1u8; 8]);
        let output = TempFile::new("out", &[2u8; 8]);
        let err = copy_with_patches(&input.path, &output.path, &[], false).unwrap_err();
        assert!(err.to_string().contains("already exists"));
    }

    #[test]
    fn an_existing_backup_is_never_overwritten() {
        let input = TempFile::new("keep", &[1u8; 16]);
        let backup = backup_path(&input.path);
        let _ = fs::remove_file(&backup);

        // The first backup is a copy of the input.
        write_backup(&input.path).unwrap();
        assert_eq!(fs::read(&backup).unwrap(), vec![1u8; 16]);

        // The input has since been edited. A second backup must refuse, and
        // the first one, the only copy of the original, must survive.
        fs::write(&input.path, [2u8; 16]).unwrap();
        let err = write_backup(&input.path).unwrap_err();
        assert!(err.to_string().contains("already exists"), "{err}");
        assert_eq!(fs::read(&backup).unwrap(), vec![1u8; 16]);
        assert_eq!(fs::read(&input.path).unwrap(), vec![2u8; 16]);
        let _ = fs::remove_file(&backup);
    }

    #[cfg(unix)]
    #[test]
    fn the_backup_keeps_the_inputs_permissions() {
        use std::os::unix::fs::PermissionsExt;
        let input = TempFile::new("perms", &[1u8; 16]);
        let backup = backup_path(&input.path);
        let _ = fs::remove_file(&backup);
        fs::set_permissions(&input.path, fs::Permissions::from_mode(0o600)).unwrap();

        write_backup(&input.path).unwrap();

        let mode = fs::metadata(&backup).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "the backup is as private as the input");
        let _ = fs::remove_file(&backup);
    }

    #[test]
    fn the_input_is_refused_as_an_output() {
        let input = TempFile::new("same", &[1u8; 8]);
        assert!(resolve(&input.path, Some(&input.path), false).is_err());
        assert!(matches!(
            resolve(&input.path, None, true).unwrap(),
            Destination::InPlace
        ));
        assert!(resolve(&input.path, Some(&input.path), true).is_err());
    }

    #[test]
    fn the_default_output_sits_next_to_the_input() {
        let path = Path::new("/models/stories15M.gguf");
        assert_eq!(
            default_output(path),
            PathBuf::from("/models/stories15M.edited.gguf")
        );
        assert_eq!(
            backup_path(path),
            PathBuf::from("/models/stories15M.gguf.bak")
        );
    }
}
