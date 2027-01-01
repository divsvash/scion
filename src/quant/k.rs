//! K-quant super-blocks: 256 values that share a few scales.
//!
//! Every K-quant type packs 256 values into one super-block. The block carries
//! one or two half precision numbers for the whole 256, then a small scale for
//! each group of 16 or 32 values, and the values themselves at four, five or
//! six bits each. Q4_K and Q5_K squeeze eight six bit scales and eight six bit
//! mins into twelve bytes by splitting the top two bits of the last four of
//! each across the high bits of the first eight bytes.
//!
//! Editing one value means unpacking the field that holds it, replacing only
//! its bits, and leaving every other bit of the block alone. The scales are
//! read and never rewritten: they fix the grid the value has to land on, and a
//! value that the grid cannot reach is refused instead of clamped, because
//! moving a scale would move the other 255 values with it.

mod q4_k;
mod q5_k;
mod q6_k;
mod q8_k;

use crate::gguf::error::{Error, Result};

/// The K-quant block layouts this crate can edit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Q4K,
    Q5K,
    Q6K,
    Q8K,
}

impl Kind {
    /// The kind a GGML type name names, or `None` for a type that is not a
    /// K-quant.
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "Q4_K" => Kind::Q4K,
            "Q5_K" => Kind::Q5K,
            "Q6_K" => Kind::Q6K,
            "Q8_K" => Kind::Q8K,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Kind::Q4K => "Q4_K",
            Kind::Q5K => "Q5_K",
            Kind::Q6K => "Q6_K",
            Kind::Q8K => "Q8_K",
        }
    }
}

/// The value at `index` inside one super-block.
pub fn get(block: &[u8], kind: Kind, index: usize) -> f32 {
    match kind {
        Kind::Q4K => q4_k::get(block, index),
        Kind::Q5K => q5_k::get(block, index),
        Kind::Q6K => q6_k::get(block, index),
        Kind::Q8K => q8_k::get(block, index),
    }
}

/// Store `value` at `index` inside one super-block, keeping the block's scales.
pub fn set(block: &mut [u8], kind: Kind, index: usize, value: f32) -> Result<()> {
    match kind {
        Kind::Q4K => q4_k::set(block, index, value),
        Kind::Q5K => q5_k::set(block, index, value),
        Kind::Q6K => q6_k::set(block, index, value),
        Kind::Q8K => q8_k::set(block, index, value),
    }
}

/// A half precision number stored at `at`.
fn half(block: &[u8], at: usize) -> f32 {
    super::f16_to_f32(u16::from_le_bytes([block[at], block[at + 1]]))
}

/// The twelve byte field that Q4_K and Q5_K use for eight six bit scales
/// followed by eight six bit mins. The first four of each sit in a byte of
/// their own; the last four share a byte with the top two bits of an earlier
/// one.
fn scale_min(field: &[u8], index: usize) -> (u8, u8) {
    if index < 4 {
        (field[index] & 0x3f, field[index + 4] & 0x3f)
    } else {
        let top = index - 4;
        (
            (field[index + 4] & 0x0f) | ((field[top] >> 6) << 4),
            (field[index + 4] >> 4) | ((field[top + 4] >> 6) << 4),
        )
    }
}

/// The quantized level nearest `value` on the grid `step * level + offset`,
/// where level runs from 0 to `max`. A value whose nearest level falls outside
/// that range cannot be stored without moving the block's scale, so it is
/// refused rather than clamped.
fn level(value: f32, step: f32, offset: f32, max: u8, kind: Kind) -> Result<u8> {
    let far = step * max as f32 + offset;
    let out_of_reach = || Error::OutOfReach {
        type_name: kind.name().to_string(),
        value,
        low: offset.min(far),
        high: offset.max(far),
    };
    if step == 0.0 {
        return if value == offset {
            Ok(0)
        } else {
            Err(out_of_reach())
        };
    }
    let nearest = ((value - offset) / step).round();
    if !(0.0..=max as f32).contains(&nearest) {
        return Err(out_of_reach());
    }
    Ok(nearest as u8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn six_bit_scales_and_mins_come_back_out_of_the_shared_field() {
        let field = [
            0x45, 0x0a, 0x3f, 0x81, 0x0b, 0x14, 0x1f, 0xc2, 0x7e, 0x23, 0x31, 0x55,
        ];
        let want = [
            (5, 11),
            (10, 20),
            (63, 31),
            (1, 2),
            (30, 7),
            (3, 2),
            (1, 3),
            (37, 53),
        ];
        for (index, (scale, min)) in want.iter().enumerate() {
            assert_eq!(scale_min(&field, index), (*scale, *min), "index {index}");
        }
    }

    #[test]
    fn a_value_off_the_grid_is_refused_instead_of_moved_to_the_edge() {
        // steps of 2 from -1: 15 levels reach -1 to 29.
        assert_eq!(level(-1.0, 2.0, -1.0, 15, Kind::Q4K).unwrap(), 0);
        assert_eq!(level(29.0, 2.0, -1.0, 15, Kind::Q4K).unwrap(), 15);
        assert_eq!(level(4.2, 2.0, -1.0, 15, Kind::Q4K).unwrap(), 3);
        for value in [30.5, 1000.0, f32::NAN, f32::INFINITY] {
            let err = level(value, 2.0, -1.0, 15, Kind::Q4K).unwrap_err();
            assert!(matches!(err, Error::OutOfReach { .. }), "{value}");
        }
    }

    #[test]
    fn a_zero_step_only_holds_the_offset() {
        assert_eq!(level(-1.0, 0.0, -1.0, 15, Kind::Q4K).unwrap(), 0);
        assert!(level(0.0, 0.0, -1.0, 15, Kind::Q4K).is_err());
    }
}
