//! A little-endian reader that tracks its own position and reports where a
//! read ran out of bytes.

use std::io::{self, Read};

use crate::gguf::error::{Error, Result};

/// Anything longer than this is a corrupt length field, not real data.
const MAX_STRING: u64 = 1 << 24;

pub struct Cursor<R> {
    inner: R,
    pos: u64,
}

impl<R: Read> Cursor<R> {
    pub fn new(inner: R) -> Self {
        Self { inner, pos: 0 }
    }

    pub fn position(&self) -> u64 {
        self.pos
    }

    fn take(&mut self, buf: &mut [u8]) -> Result<()> {
        let start = self.pos;
        let mut filled = 0;
        while filled < buf.len() {
            match self.inner.read(&mut buf[filled..]) {
                Ok(0) => {
                    return Err(Error::UnexpectedEof {
                        offset: start + filled as u64,
                        needed: (buf.len() - filled) as u64,
                    })
                }
                Ok(n) => filled += n,
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) => return Err(Error::Io(err)),
            }
        }
        self.pos += buf.len() as u64;
        Ok(())
    }

    fn fixed<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut buf = [0u8; N];
        self.take(&mut buf)?;
        Ok(buf)
    }

    pub fn bytes(&mut self, len: u64) -> Result<Vec<u8>> {
        if len > MAX_STRING {
            return Err(Error::StringTooLong {
                offset: self.pos,
                len,
            });
        }
        let mut buf = vec![0u8; len as usize];
        self.take(&mut buf)?;
        Ok(buf)
    }

    pub fn u8(&mut self) -> Result<u8> {
        Ok(self.fixed::<1>()?[0])
    }

    pub fn i8(&mut self) -> Result<i8> {
        Ok(self.u8()? as i8)
    }

    pub fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.fixed::<2>()?))
    }

    pub fn i16(&mut self) -> Result<i16> {
        Ok(i16::from_le_bytes(self.fixed::<2>()?))
    }

    pub fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.fixed::<4>()?))
    }

    pub fn i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.fixed::<4>()?))
    }

    pub fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.u32()?))
    }

    pub fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.fixed::<8>()?))
    }

    pub fn i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.fixed::<8>()?))
    }

    pub fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_bits(self.u64()?))
    }

    pub fn bool(&mut self) -> Result<bool> {
        let offset = self.pos;
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            byte => Err(Error::BadBool { offset, byte }),
        }
    }

    /// A GGUF string: a 64-bit byte length followed by that many bytes of UTF-8.
    pub fn string(&mut self) -> Result<String> {
        let offset = self.pos;
        let len = self.u64()?;
        let bytes = self.bytes(len)?;
        String::from_utf8(bytes).map_err(|_| Error::InvalidUtf8 { offset })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_scalars_in_order() {
        let mut data = Vec::new();
        data.extend_from_slice(&7u16.to_le_bytes());
        data.extend_from_slice(&(-2i32).to_le_bytes());
        data.extend_from_slice(&0.5f32.to_le_bytes());

        let mut cursor = Cursor::new(&data[..]);
        assert_eq!(cursor.u16().unwrap(), 7);
        assert_eq!(cursor.i32().unwrap(), -2);
        assert_eq!(cursor.f32().unwrap(), 0.5);
        assert_eq!(cursor.position(), data.len() as u64);
    }

    #[test]
    fn reports_where_a_truncated_read_stopped() {
        let data = [1u8, 0, 0, 0, 2];
        let mut cursor = Cursor::new(&data[..]);
        assert_eq!(cursor.u32().unwrap(), 1);
        let err = cursor.u32().unwrap_err();
        match err {
            Error::UnexpectedEof { offset, needed } => {
                assert_eq!(offset, 5);
                assert_eq!(needed, 3);
            }
            other => panic!("expected end of file, got {other}"),
        }
    }

    #[test]
    fn rejects_an_absurd_string_length() {
        let mut data = Vec::new();
        data.extend_from_slice(&u64::MAX.to_le_bytes());
        let mut cursor = Cursor::new(&data[..]);
        assert!(matches!(
            cursor.string(),
            Err(Error::StringTooLong { .. })
        ));
    }

    #[test]
    fn rejects_a_boolean_that_is_not_zero_or_one() {
        let data = [9u8];
        let mut cursor = Cursor::new(&data[..]);
        assert!(matches!(cursor.bool(), Err(Error::BadBool { .. })));
    }
}
