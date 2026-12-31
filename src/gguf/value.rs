//! The typed values GGUF stores in its metadata block.
//!
//! Every value carries its own type code, and arrays carry a second one for
//! their elements. Arrays may nest, so parsing is depth limited: a file that
//! nests deeper than this is treated as corrupt instead of recursing forever.

use std::fmt::Write as _;
use std::io::Read;

use crate::gguf::cursor::Cursor;
use crate::gguf::error::{Error, Result};

const MAX_ARRAY_DEPTH: u32 = 8;

pub const TYPE_UINT8: u32 = 0;
pub const TYPE_INT8: u32 = 1;
pub const TYPE_UINT16: u32 = 2;
pub const TYPE_INT16: u32 = 3;
pub const TYPE_UINT32: u32 = 4;
pub const TYPE_INT32: u32 = 5;
pub const TYPE_FLOAT32: u32 = 6;
pub const TYPE_BOOL: u32 = 7;
pub const TYPE_STRING: u32 = 8;
pub const TYPE_ARRAY: u32 = 9;
pub const TYPE_UINT64: u32 = 10;
pub const TYPE_INT64: u32 = 11;
pub const TYPE_FLOAT64: u32 = 12;

pub fn type_name(type_id: u32) -> &'static str {
    match type_id {
        TYPE_UINT8 => "uint8",
        TYPE_INT8 => "int8",
        TYPE_UINT16 => "uint16",
        TYPE_INT16 => "int16",
        TYPE_UINT32 => "uint32",
        TYPE_INT32 => "int32",
        TYPE_FLOAT32 => "float32",
        TYPE_BOOL => "bool",
        TYPE_STRING => "string",
        TYPE_ARRAY => "array",
        TYPE_UINT64 => "uint64",
        TYPE_INT64 => "int64",
        TYPE_FLOAT64 => "float64",
        _ => "unknown",
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Array {
    pub element_type: u32,
    pub items: Vec<Value>,
}

impl Array {
    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Array(Array),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl Value {
    pub fn parse<R: Read>(cursor: &mut Cursor<R>, value_type: u32, depth: u32) -> Result<Self> {
        let offset = cursor.position();
        match value_type {
            TYPE_UINT8 => Ok(Value::U8(cursor.u8()?)),
            TYPE_INT8 => Ok(Value::I8(cursor.i8()?)),
            TYPE_UINT16 => Ok(Value::U16(cursor.u16()?)),
            TYPE_INT16 => Ok(Value::I16(cursor.i16()?)),
            TYPE_UINT32 => Ok(Value::U32(cursor.u32()?)),
            TYPE_INT32 => Ok(Value::I32(cursor.i32()?)),
            TYPE_FLOAT32 => Ok(Value::F32(cursor.f32()?)),
            TYPE_BOOL => Ok(Value::Bool(cursor.bool()?)),
            TYPE_STRING => Ok(Value::Str(cursor.string()?)),
            TYPE_UINT64 => Ok(Value::U64(cursor.u64()?)),
            TYPE_INT64 => Ok(Value::I64(cursor.i64()?)),
            TYPE_FLOAT64 => Ok(Value::F64(cursor.f64()?)),
            TYPE_ARRAY => {
                if depth >= MAX_ARRAY_DEPTH {
                    return Err(Error::ArrayTooDeep { offset });
                }
                let element_type = cursor.u32()?;
                let len = cursor.u64()?;
                let mut items = Vec::new();
                for _ in 0..len {
                    items.push(Value::parse(cursor, element_type, depth + 1)?);
                }
                Ok(Value::Array(Array {
                    element_type,
                    items,
                }))
            }
            other => Err(Error::UnknownValueType {
                offset,
                type_id: other,
            }),
        }
    }

    pub fn type_name(&self) -> &'static str {
        match self {
            Value::U8(_) => "uint8",
            Value::I8(_) => "int8",
            Value::U16(_) => "uint16",
            Value::I16(_) => "int16",
            Value::U32(_) => "uint32",
            Value::I32(_) => "int32",
            Value::F32(_) => "float32",
            Value::Bool(_) => "bool",
            Value::Str(_) => "string",
            Value::Array(_) => "array",
            Value::U64(_) => "uint64",
            Value::I64(_) => "int64",
            Value::F64(_) => "float64",
        }
    }

    pub fn as_array(&self) -> Option<&Array> {
        match self {
            Value::Array(array) => Some(array),
            _ => None,
        }
    }

    /// The value as text, or `None` for an array unless its contents were asked
    /// for. A 150k entry tokenizer array should not be dumped by accident.
    pub fn render(&self, show_array_contents: bool) -> Option<String> {
        Some(match self {
            Value::U8(v) => v.to_string(),
            Value::I8(v) => v.to_string(),
            Value::U16(v) => v.to_string(),
            Value::I16(v) => v.to_string(),
            Value::U32(v) => v.to_string(),
            Value::I32(v) => v.to_string(),
            Value::F32(v) => v.to_string(),
            Value::Bool(v) => v.to_string(),
            Value::Str(v) => format!("{v:?}"),
            Value::U64(v) => v.to_string(),
            Value::I64(v) => v.to_string(),
            Value::F64(v) => v.to_string(),
            Value::Array(array) => {
                if !show_array_contents {
                    return None;
                }
                let mut out = String::new();
                out.push('[');
                for (index, item) in array.items.iter().enumerate() {
                    if index > 0 {
                        out.push_str(", ");
                    }
                    match item.render(true) {
                        Some(text) => out.push_str(&text),
                        None => out.push_str("[]"),
                    }
                }
                out.push(']');
                out
            }
        })
    }

    /// A short description used when a value cannot be shown inline, such as
    /// the shape of an array.
    pub fn summary(&self) -> String {
        match self {
            Value::Array(array) => format!("[{} x {}]", array.len(), type_name(array.element_type)),
            other => other.render(true).unwrap_or_default(),
        }
    }

    /// Text of a single scalar, used to compare two metadata blocks.
    pub fn fingerprint(&self) -> String {
        let mut out = String::new();
        self.write_fingerprint(&mut out);
        out
    }

    fn write_fingerprint(&self, out: &mut String) {
        match self {
            Value::Array(array) => {
                let _ = write!(
                    out,
                    "array<{}>[{}]",
                    type_name(array.element_type),
                    array.len()
                );
                for item in &array.items {
                    out.push(',');
                    item.write_fingerprint(out);
                }
            }
            other => {
                out.push_str(other.type_name());
                out.push('=');
                out.push_str(&other.render(true).unwrap_or_default());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(value_type: u32, bytes: &[u8]) -> Result<Value> {
        let mut cursor = Cursor::new(bytes);
        Value::parse(&mut cursor, value_type, 0)
    }

    #[test]
    fn parses_every_scalar_type() {
        assert_eq!(parse(TYPE_UINT8, &[7]).unwrap(), Value::U8(7));
        assert_eq!(parse(TYPE_INT8, &[0xff]).unwrap(), Value::I8(-1));
        assert_eq!(parse(TYPE_UINT16, &[1, 0]).unwrap(), Value::U16(1));
        assert_eq!(parse(TYPE_INT16, &[0xfe, 0xff]).unwrap(), Value::I16(-2));
        assert_eq!(parse(TYPE_UINT32, &[4, 0, 0, 0]).unwrap(), Value::U32(4));
        assert_eq!(
            parse(TYPE_INT32, &[0xff, 0xff, 0xff, 0xff]).unwrap(),
            Value::I32(-1)
        );
        assert_eq!(
            parse(TYPE_FLOAT32, &0.5f32.to_le_bytes()).unwrap(),
            Value::F32(0.5)
        );
        assert_eq!(parse(TYPE_BOOL, &[1]).unwrap(), Value::Bool(true));
        assert_eq!(
            parse(TYPE_UINT64, &9u64.to_le_bytes()).unwrap(),
            Value::U64(9)
        );
        assert_eq!(
            parse(TYPE_INT64, &(-9i64).to_le_bytes()).unwrap(),
            Value::I64(-9)
        );
        assert_eq!(
            parse(TYPE_FLOAT64, &2.25f64.to_le_bytes()).unwrap(),
            Value::F64(2.25)
        );
    }

    #[test]
    fn parses_a_string_with_its_length_prefix() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&5u64.to_le_bytes());
        bytes.extend_from_slice(b"hello");
        assert_eq!(
            parse(TYPE_STRING, &bytes).unwrap(),
            Value::Str("hello".to_string())
        );
    }

    #[test]
    fn parses_an_array_of_strings() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&TYPE_STRING.to_le_bytes());
        bytes.extend_from_slice(&2u64.to_le_bytes());
        for word in ["a", "bc"] {
            bytes.extend_from_slice(&(word.len() as u64).to_le_bytes());
            bytes.extend_from_slice(word.as_bytes());
        }
        let value = parse(TYPE_ARRAY, &bytes).unwrap();
        let array = value.as_array().unwrap();
        assert_eq!(array.len(), 2);
        assert_eq!(array.element_type, TYPE_STRING);
        assert_eq!(array.items[1], Value::Str("bc".to_string()));
    }

    #[test]
    fn parses_a_nested_array() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&TYPE_ARRAY.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.extend_from_slice(&TYPE_INT32.to_le_bytes());
        bytes.extend_from_slice(&2u64.to_le_bytes());
        bytes.extend_from_slice(&3i32.to_le_bytes());
        bytes.extend_from_slice(&4i32.to_le_bytes());

        let value = parse(TYPE_ARRAY, &bytes).unwrap();
        let inner = value.as_array().unwrap().items[0].as_array().unwrap();
        assert_eq!(inner.items, vec![Value::I32(3), Value::I32(4)]);
    }

    #[test]
    fn refuses_an_unknown_value_type_with_its_offset() {
        match parse(13, &[0, 0, 0, 0]) {
            Err(Error::UnknownValueType { type_id, offset }) => {
                assert_eq!(type_id, 13);
                assert_eq!(offset, 0);
            }
            other => panic!("expected an unknown value type, got {other:?}"),
        }
    }

    #[test]
    fn stops_at_the_depth_limit() {
        let mut bytes = Vec::new();
        for _ in 0..10 {
            bytes.extend_from_slice(&TYPE_ARRAY.to_le_bytes());
            bytes.extend_from_slice(&1u64.to_le_bytes());
        }
        bytes.extend_from_slice(&TYPE_UINT8.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        assert!(matches!(
            parse(TYPE_ARRAY, &bytes),
            Err(Error::ArrayTooDeep { .. })
        ));
    }

    #[test]
    fn arrays_are_summarised_until_their_contents_are_asked_for() {
        let array = Value::Array(Array {
            element_type: TYPE_STRING,
            items: vec![Value::Str("a".into()), Value::Str("b".into())],
        });
        assert_eq!(array.render(false), None);
        assert_eq!(array.summary(), "[2 x string]");
        assert_eq!(array.render(true).unwrap(), "[\"a\", \"b\"]");
    }
}
