//! Errors carry enough context to tell a person what went wrong and where.

use std::fmt;
use std::io;

pub type Result<T> = std::result::Result<T, Error>;

/// What `set` and `ablate` can write, named in the message that refuses the
/// rest.
const EDITABLE: &str = "F32, F16, BF16, F64, I8, I16, I32, I64, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K and Q8_K";

#[derive(Debug)]
pub enum Error {
    Io(io::Error),
    BadMagic {
        found: [u8; 4],
    },
    UnsupportedVersion {
        version: u32,
    },
    UnexpectedEof {
        offset: u64,
        needed: u64,
    },
    UnknownValueType {
        offset: u64,
        type_id: u32,
    },
    BadBool {
        offset: u64,
        byte: u8,
    },
    InvalidUtf8 {
        offset: u64,
    },
    StringTooLong {
        offset: u64,
        len: u64,
    },
    ArrayTooDeep {
        offset: u64,
    },
    BadTensorDims {
        name: String,
        reason: &'static str,
    },
    TensorSizeMismatch {
        name: String,
        declared: u64,
        expected: u64,
    },
    UnknownTensor {
        name: String,
    },
    IndexOutOfRange {
        index: u64,
        elements: u64,
    },
    UnsupportedEdit {
        type_name: String,
    },
    OutOfReach {
        type_name: String,
        value: f32,
        low: f32,
        high: f32,
    },
    CantStore {
        type_name: String,
        value: f32,
    },
    Cli(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(err) => write!(f, "{err}"),
            Error::BadMagic { found } => write!(
                f,
                "not a GGUF file: expected magic \"GGUF\", found {:?}",
                String::from_utf8_lossy(found)
            ),
            Error::UnsupportedVersion { version } => write!(
                f,
                "unsupported GGUF version {version}: scion reads versions 1, 2 and 3"
            ),
            Error::UnexpectedEof { offset, needed } => write!(
                f,
                "file ended at byte {offset}, {needed} more bytes were needed (truncated file?)"
            ),
            Error::UnknownValueType { offset, type_id } => write!(
                f,
                "unknown metadata value type {type_id} at byte {offset}: the file is corrupt or uses a newer format"
            ),
            Error::BadBool { offset, byte } => write!(
                f,
                "bad boolean at byte {offset}: expected 0 or 1, found {byte}"
            ),
            Error::InvalidUtf8 { offset } => write!(f, "invalid UTF-8 in string at byte {offset}"),
            Error::StringTooLong { offset, len } => {
                write!(f, "string at byte {offset} claims {len} bytes, which is too long to be real")
            }
            Error::ArrayTooDeep { offset } => write!(
                f,
                "arrays nested too deeply at byte {offset}: the file is corrupt"
            ),
            Error::BadTensorDims { name, reason } => {
                write!(f, "tensor \"{name}\" has unusable dimensions: {reason}")
            }
            Error::TensorSizeMismatch {
                name,
                declared,
                expected,
            } => write!(
                f,
                "tensor \"{name}\" is {declared} bytes in the file but its dimensions and type need {expected}"
            ),
            Error::UnknownTensor { name } => write!(f, "no tensor named \"{name}\" in this file"),
            Error::IndexOutOfRange { index, elements } => write!(
                f,
                "index {index} is outside the tensor, which has {elements} elements"
            ),
            Error::UnsupportedEdit { type_name } => {
                if type_name.starts_with("IQ") {
                    write!(
                        f,
                        "cannot edit {type_name} blocks: i-quant blocks are not supported yet. scion edits {EDITABLE}"
                    )
                } else {
                    write!(f, "cannot edit {type_name} blocks: scion edits {EDITABLE}")
                }
            }
            Error::OutOfReach {
                type_name,
                value,
                low,
                high,
            } => write!(
                f,
                "cannot store {value} in a {type_name} block: this block's scale and min only reach {low} to {high}, and moving them would change every other value in the block"
            ),
            Error::CantStore { type_name, value } => write!(
                f,
                "cannot store {value} in a {type_name} block: the block scale is zero, so only 0 fits"
            ),
            Error::Cli(message) => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<io::Error> for Error {
    fn from(err: io::Error) -> Self {
        Error::Io(err)
    }
}
