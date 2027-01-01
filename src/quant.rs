//! Values inside tensor data, including inside quantized blocks.
//!
//! A quantized block stores a scale (and sometimes an offset) next to packed
//! low bit values. Writing one value back means quantizing it with the block's
//! existing scale, so every other value in the block keeps the exact bits it
//! had. That is what makes editing a quantized file a surgical change rather
//! than a requantization.
//!
//! The 32 value blocks of the older types live in this module. The 256 value
//! K-quant super-blocks, whose scales are packed into bit fields of their own,
//! live in [`k`].

pub mod k;

use crate::ggml::Layout;
use crate::gguf::error::{Error, Result};

pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exponent = ((bits >> 10) & 0x1f) as u32;
    let mantissa = (bits & 0x03ff) as u32;
    let bits32 = if exponent == 0 {
        if mantissa == 0 {
            sign
        } else {
            // A subnormal is mantissa * 2^-24. Shift the top set bit up to bit
            // 10 (the implicit one of a normal number); each shift lowers the
            // exponent by one, starting from 2^-14.
            let shift = mantissa.leading_zeros() - 21;
            let mantissa = (mantissa << shift) & 0x03ff;
            let exponent = 127 - 14 - shift;
            sign | (exponent << 23) | (mantissa << 13)
        }
    } else if exponent == 0x1f {
        sign | 0x7f80_0000 | (mantissa << 13)
    } else {
        sign | ((exponent + 127 - 15) << 23) | (mantissa << 13)
    };
    f32::from_bits(bits32)
}

pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x7f_ffff;
    if exponent == 0xff {
        let payload = if mantissa != 0 { 0x0200 } else { 0 };
        return sign | 0x7c00 | payload;
    }
    let half_exponent = exponent - 127 + 15;
    if half_exponent >= 0x1f {
        return sign | 0x7c00;
    }
    // Rounding is to nearest, ties to even, like the hardware conversion. A
    // round up that carries out of the mantissa lands in the next exponent,
    // and past the largest finite value that carry becomes infinity (0x7c00).
    if half_exponent <= 0 {
        // Zero or a subnormal half: fewer mantissa bits survive.
        if half_exponent < -10 {
            return sign;
        }
        let full = mantissa | 0x80_0000;
        let shift = (14 - half_exponent) as u32;
        let half = full >> shift;
        let rest = full & ((1 << shift) - 1);
        let halfway = 1 << (shift - 1);
        let up = rest > halfway || (rest == halfway && half & 1 == 1);
        return sign | (half + u32::from(up)) as u16;
    }
    let half = ((half_exponent as u32) << 10) | (mantissa >> 13);
    let rest = mantissa & 0x1fff;
    let up = rest > 0x1000 || (rest == 0x1000 && half & 1 == 1);
    sign | (half + u32::from(up)) as u16
}

fn read_u16(block: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([block[at], block[at + 1]])
}

fn write_u16(block: &mut [u8], at: usize, value: u16) {
    block[at..at + 2].copy_from_slice(&value.to_le_bytes());
}

/// The value stored at `index` inside one block.
pub fn get_in_block(block: &[u8], layout: Layout, index: u64) -> Result<f32> {
    let at = index as usize;
    Ok(match layout.name {
        "F32" => f32::from_le_bytes(block[at * 4..at * 4 + 4].try_into().unwrap()),
        "F16" => f16_to_f32(read_u16(block, at * 2)),
        "BF16" => f32::from_bits((read_u16(block, at * 2) as u32) << 16),
        "F64" => f64::from_le_bytes(block[at * 8..at * 8 + 8].try_into().unwrap()) as f32,
        "I8" => block[at] as i8 as f32,
        "I16" => i16::from_le_bytes(block[at * 2..at * 2 + 2].try_into().unwrap()) as f32,
        "I32" => i32::from_le_bytes(block[at * 4..at * 4 + 4].try_into().unwrap()) as f32,
        "I64" => i64::from_le_bytes(block[at * 8..at * 8 + 8].try_into().unwrap()) as f32,
        "Q8_0" => {
            let d = f16_to_f32(read_u16(block, 0));
            d * (block[2 + at] as i8 as f32)
        }
        "Q4_0" => {
            let d = f16_to_f32(read_u16(block, 0));
            d * (nibble(block, 2, at) as f32 - 8.0)
        }
        "Q4_1" => {
            let d = f16_to_f32(read_u16(block, 0));
            let m = f16_to_f32(read_u16(block, 2));
            d * nibble(block, 4, at) as f32 + m
        }
        "Q5_0" => {
            let d = f16_to_f32(read_u16(block, 0));
            d * (five_bits(block, 6, 2, at) as f32 - 16.0)
        }
        "Q5_1" => {
            let d = f16_to_f32(read_u16(block, 0));
            let m = f16_to_f32(read_u16(block, 2));
            d * five_bits(block, 8, 4, at) as f32 + m
        }
        other => match k::Kind::from_name(other) {
            Some(kind) => return Ok(k::get(block, kind, at)),
            None => {
                return Err(Error::UnsupportedEdit {
                    type_name: other.to_string(),
                })
            }
        },
    })
}

fn nibble(block: &[u8], data_start: usize, index: usize) -> u8 {
    let byte = block[data_start + index % 16];
    if index < 16 {
        byte & 0x0f
    } else {
        byte >> 4
    }
}

/// Four low bits from the nibble plane plus the fifth bit from the high bit
/// plane, which is packed 8 bits to a byte.
fn five_bits(block: &[u8], data_start: usize, high_start: usize, index: usize) -> u8 {
    let low = nibble(block, data_start, index);
    let high = (block[high_start + index / 8] >> (index % 8)) & 1;
    low | (high << 4)
}

/// Store `value` at `index` inside one block, keeping the block's scale.
pub fn set_in_block(block: &mut [u8], layout: Layout, index: u64, value: f32) -> Result<()> {
    let at = index as usize;
    match layout.name {
        "F32" => block[at * 4..at * 4 + 4].copy_from_slice(&value.to_le_bytes()),
        "F16" => write_u16(block, at * 2, f32_to_f16(value)),
        "BF16" => write_u16(block, at * 2, (value.to_bits() >> 16) as u16),
        "F64" => block[at * 8..at * 8 + 8].copy_from_slice(&(value as f64).to_le_bytes()),
        "I8" => block[at] = value.round().clamp(-128.0, 127.0) as i8 as u8,
        "I16" => block[at * 2..at * 2 + 2]
            .copy_from_slice(&(value.round().clamp(-32768.0, 32767.0) as i16).to_le_bytes()),
        "I32" => block[at * 4..at * 4 + 4].copy_from_slice(
            &(value.round().clamp(i32::MIN as f32, i32::MAX as f32) as i32).to_le_bytes(),
        ),
        "I64" => block[at * 8..at * 8 + 8].copy_from_slice(&(value.round() as i64).to_le_bytes()),
        "Q8_0" => {
            let d = f16_to_f32(read_u16(block, 0));
            let q = quantize(value, d, 0.0, -127.0, 127.0)?;
            block[2 + at] = q as i8 as u8;
        }
        "Q4_0" => {
            let d = f16_to_f32(read_u16(block, 0));
            let q = (quantize(value, d, 0.0, -8.0, 7.0)? + 8.0) as u8;
            set_nibble(block, 2, at, q);
        }
        "Q4_1" => {
            let d = f16_to_f32(read_u16(block, 0));
            let m = f16_to_f32(read_u16(block, 2));
            let q = quantize(value, d, m, 0.0, 15.0)? as u8;
            set_nibble(block, 4, at, q);
        }
        "Q5_0" => {
            let d = f16_to_f32(read_u16(block, 0));
            let q = (quantize(value, d, 0.0, -16.0, 15.0)? + 16.0) as u8;
            set_nibble(block, 6, at, q & 0x0f);
            let bit = (q >> 4) & 1;
            let at_byte = 2 + at / 8;
            let mask = 1u8 << (at % 8);
            block[at_byte] = (block[at_byte] & !mask) | (bit << (at % 8));
        }
        "Q5_1" => {
            let d = f16_to_f32(read_u16(block, 0));
            let m = f16_to_f32(read_u16(block, 2));
            let q = quantize(value, d, m, 0.0, 31.0)? as u8;
            set_nibble(block, 8, at, q & 0x0f);
            let bit = (q >> 4) & 1;
            let at_byte = 4 + at / 8;
            let mask = 1u8 << (at % 8);
            block[at_byte] = (block[at_byte] & !mask) | (bit << (at % 8));
        }
        other => match k::Kind::from_name(other) {
            Some(kind) => return k::set(block, kind, at, value),
            None => {
                return Err(Error::UnsupportedEdit {
                    type_name: other.to_string(),
                })
            }
        },
    }
    Ok(())
}

fn set_nibble(block: &mut [u8], data_start: usize, index: usize, value: u8) {
    let at = data_start + index % 16;
    if index < 16 {
        block[at] = (block[at] & 0xf0) | (value & 0x0f);
    } else {
        block[at] = (block[at] & 0x0f) | ((value & 0x0f) << 4);
    }
}

fn quantize(value: f32, scale: f32, offset: f32, low: f32, high: f32) -> Result<f32> {
    if scale == 0.0 {
        if (value - offset).abs() < f32::EPSILON {
            return Ok(low.min(high).max(low));
        }
        return Err(Error::CantStore {
            type_name: "quantized".to_string(),
            value,
        });
    }
    Ok(((value - offset) / scale).round().clamp(low, high))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout(name: &str) -> Layout {
        for id in 0..64 {
            let element = crate::ggml::ElementType::from_id(id);
            if let Some(layout) = element.layout() {
                if layout.name == name {
                    return layout;
                }
            }
        }
        panic!("no layout named {name}");
    }

    #[test]
    fn half_precision_round_trips() {
        for value in [0.0f32, 1.0, -1.0, 0.5, 2.25, 1000.0, -0.0625] {
            let bits = f32_to_f16(value);
            assert_eq!(f16_to_f32(bits), value, "value {value}");
        }
    }

    /// What a half precision bit pattern means, worked out the long way from
    /// the format definition, in f64 so nothing rounds.
    fn half_reference(bits: u16) -> f64 {
        let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
        let exponent = ((bits >> 10) & 0x1f) as i32;
        let mantissa = (bits & 0x03ff) as f64;
        if exponent == 0 {
            sign * mantissa * 2f64.powi(-24)
        } else {
            sign * (1.0 + mantissa / 1024.0) * 2f64.powi(exponent - 15)
        }
    }

    #[test]
    fn every_finite_half_converts_to_the_right_f32() {
        for bits in 0..=u16::MAX {
            if (bits >> 10) & 0x1f == 0x1f {
                continue; // infinity and NaN
            }
            assert_eq!(
                f16_to_f32(bits) as f64,
                half_reference(bits),
                "bits 0x{bits:04x}"
            );
        }
    }

    #[test]
    fn every_finite_half_survives_a_round_trip() {
        for bits in 0..=u16::MAX {
            if (bits >> 10) & 0x1f == 0x1f {
                continue;
            }
            assert_eq!(f32_to_f16(f16_to_f32(bits)), bits, "bits 0x{bits:04x}");
        }
    }

    #[test]
    fn f32_to_half_rounds_to_nearest_even() {
        // The non-negative finite halves in increasing order, 0x0000..=0x7bff.
        let table: Vec<f64> = (0..=0x7bffu16).map(half_reference).collect();
        // Every value between neighbours, the exact midpoints (ties), and a
        // little either side of them, plus values past both ends.
        let mut probes: Vec<f32> = Vec::new();
        for pair in table.windows(2) {
            let (low, high) = (pair[0], pair[1]);
            let mid = (low + high) / 2.0;
            probes.push(mid as f32);
            probes.push(((low + mid) / 2.0) as f32);
            probes.push(((mid + high) / 2.0) as f32);
        }
        probes.extend([65504.0, 65519.0, 65520.0, 1e9, 2f32.powi(-25), 2f32.powi(-26), 1e-30]);
        for probe in probes {
            let value = probe as f64;
            // Nearest half by search; on an exact tie the even bit pattern.
            let mut best = 0usize;
            let mut best_error = f64::INFINITY;
            let near = table.partition_point(|entry| *entry < value);
            for (candidate, entry) in table.iter().enumerate().skip(near.saturating_sub(2)).take(4) {
                let error = (entry - value).abs();
                if error < best_error || (error == best_error && candidate % 2 == 0) {
                    best = candidate;
                    best_error = error;
                }
            }
            // Beyond the largest finite half, 65520 and up round to infinity.
            let want: u16 = if value >= 65520.0 { 0x7c00 } else { best as u16 };
            assert_eq!(f32_to_f16(probe), want, "value {probe:e}");
            assert_eq!(f32_to_f16(-probe), want | 0x8000, "value -{probe:e}");
        }
    }

    #[test]
    fn scalar_types_hold_what_was_written() {
        let f32_layout = layout("F32");
        let mut block = vec![0u8; 4];
        set_in_block(&mut block, f32_layout, 0, 1.25).unwrap();
        assert_eq!(get_in_block(&block, f32_layout, 0).unwrap(), 1.25);

        let f16_layout = layout("F16");
        let mut block = vec![0u8; 2];
        set_in_block(&mut block, f16_layout, 0, -3.5).unwrap();
        assert_eq!(get_in_block(&block, f16_layout, 0).unwrap(), -3.5);

        let i8_layout = layout("I8");
        let mut block = vec![0u8; 1];
        set_in_block(&mut block, i8_layout, 0, 300.0).unwrap();
        assert_eq!(get_in_block(&block, i8_layout, 0).unwrap(), 127.0);
    }

    #[test]
    fn q8_0_values_come_back_close() {
        let q8 = layout("Q8_0");
        let mut block = vec![0u8; 34];
        write_u16(&mut block, 0, f32_to_f16(0.5));
        for index in 0..32u64 {
            set_in_block(&mut block, q8, index, index as f32 * 0.25).unwrap();
            let got = get_in_block(&block, q8, index).unwrap();
            let want = (index as f32 * 0.25 / 0.5).round() * 0.5;
            assert_eq!(got, want);
        }
    }

    #[test]
    fn q4_0_zeroing_a_value_keeps_the_other_nibbles() {
        let q4 = layout("Q4_0");
        let mut block = vec![0u8; 18];
        write_u16(&mut block, 0, f32_to_f16(0.5));
        for index in 0..32u64 {
            set_in_block(&mut block, q4, index, 1.0).unwrap();
        }
        let before: Vec<u8> = block[2..].to_vec();
        set_in_block(&mut block, q4, 3, 0.0).unwrap();
        assert_eq!(get_in_block(&block, q4, 3).unwrap(), 0.0);
        assert_eq!(get_in_block(&block, q4, 19).unwrap(), 1.0);
        assert_eq!(block[2 + 3] & 0x0f, 8);
        assert_ne!(block[2..].to_vec(), before);
    }

    #[test]
    fn q5_0_uses_the_high_bit_plane() {
        let q5 = layout("Q5_0");
        let mut block = vec![0u8; 22];
        write_u16(&mut block, 0, f32_to_f16(1.0));
        set_in_block(&mut block, q5, 0, 15.0).unwrap();
        assert_eq!(get_in_block(&block, q5, 0).unwrap(), 15.0);
        set_in_block(&mut block, q5, 0, -16.0).unwrap();
        assert_eq!(get_in_block(&block, q5, 0).unwrap(), -16.0);
    }

    #[test]
    fn i_quants_are_refused_with_a_clear_message() {
        let iq2 = layout("IQ2_XS");
        let mut block = vec![0u8; 74];
        let err = set_in_block(&mut block, iq2, 0, 1.0).unwrap_err();
        let message = err.to_string();
        assert!(message.contains("cannot edit IQ2_XS"), "{message}");
        assert!(message.contains("not supported yet"), "{message}");
        assert!(get_in_block(&block, iq2, 0).is_err());
    }

    #[test]
    fn k_quant_values_go_through_the_super_block_layout() {
        let q4_k = layout("Q4_K");
        let mut block = vec![0u8; 144];
        write_u16(&mut block, 0, f32_to_f16(1.0));
        write_u16(&mut block, 2, f32_to_f16(0.0));
        // Every sub-block scale is 17, so one level of the grid is 17.
        for byte in block.iter_mut().take(16).skip(4) {
            *byte = 0x11;
        }
        set_in_block(&mut block, q4_k, 33, 34.0).unwrap();
        assert_eq!(get_in_block(&block, q4_k, 33).unwrap(), 34.0);
        assert_eq!(get_in_block(&block, q4_k, 32).unwrap(), 0.0);
    }
}
