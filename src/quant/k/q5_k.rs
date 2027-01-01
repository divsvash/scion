//! Q5_K: 176 bytes, eight sub-blocks of 32 values at five bits each.
//!
//! The first 16 bytes are laid out like Q4_K: the super-block scale and min,
//! then the twelve byte field of sub-block scales and mins. Bytes 16 to 48 are
//! the fifth bit of every value, and bytes 48 to 176 the low four bits, packed
//! as in Q4_K. A value is `d * scale * q - dmin * min`, with q from 0 to 31.

use super::{half, level, scale_min, Kind};
use crate::gguf::error::Result;

const D: usize = 0;
const DMIN: usize = 2;
const SCALES: usize = 4;
const QH: usize = 16;
const QS: usize = 48;

pub fn get(block: &[u8], index: usize) -> f32 {
    let (sub, byte, high) = parts(index);
    let (scale, min) = scale_min(&block[SCALES..QH], sub);
    let low = block[QS + byte];
    let low = if high { low >> 4 } else { low & 0x0f };
    let top = (block[QH + index % 32] >> sub) & 1;
    let step = half(block, D) * scale as f32;
    let offset = half(block, DMIN) * min as f32;
    step * (low | (top << 4)) as f32 - offset
}

pub fn set(block: &mut [u8], index: usize, value: f32) -> Result<()> {
    let (sub, byte, high) = parts(index);
    let (scale, min) = scale_min(&block[SCALES..QH], sub);
    let step = half(block, D) * scale as f32;
    let offset = -(half(block, DMIN) * min as f32);
    let q = level(value, step, offset, 31, Kind::Q5K)?;

    let at = QS + byte;
    block[at] = if high {
        (block[at] & 0x0f) | ((q & 0x0f) << 4)
    } else {
        (block[at] & 0xf0) | (q & 0x0f)
    };

    let bit = QH + index % 32;
    let mask = 1u8 << sub;
    block[bit] = (block[bit] & !mask) | (((q >> 4) & 1) << sub);
    Ok(())
}

/// The sub-block a value belongs to, the byte of `qs` that holds its low four
/// bits, and whether that is the high nibble of the byte.
fn parts(index: usize) -> (usize, usize, bool) {
    let sub = index / 32;
    (sub, (sub / 2) * 32 + index % 32, sub % 2 == 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::f32_to_f16;

    fn block() -> Vec<u8> {
        let mut block = vec![0u8; 176];
        block[D..DMIN].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
        block[DMIN..SCALES].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        for (at, byte) in block.iter_mut().enumerate().skip(SCALES).take(QH - SCALES) {
            *byte = (at as u8).wrapping_mul(0x11);
        }
        for (at, byte) in block.iter_mut().enumerate().skip(QH).take(QS - QH) {
            *byte = (at as u8).wrapping_mul(3);
        }
        for (at, byte) in block.iter_mut().enumerate().skip(QS) {
            *byte = (at as u8).wrapping_mul(11);
        }
        block
    }

    fn grid(block: &[u8], index: usize) -> (f32, f32) {
        let (sub, _, _) = parts(index);
        let (scale, min) = scale_min(&block[SCALES..QH], sub);
        (
            half(block, D) * scale as f32,
            -(half(block, DMIN) * min as f32),
        )
    }

    #[test]
    fn a_level_below_sixteen_leaves_the_fifth_bit_plane_alone() {
        let mut block = block();
        let before = block.clone();
        let index = 40;
        let (step, offset) = grid(&block, index);
        let target = step * 9.0 + offset;
        set(&mut block, index, target).unwrap();

        assert_eq!(get(&block, index), target);
        let (_, byte, _) = parts(index);
        let changed: Vec<usize> = (0..block.len())
            .filter(|at| before[*at] != block[*at])
            .collect();
        assert_eq!(changed, vec![QS + byte]);
        assert_eq!(&block[QH..QS], &before[QH..QS], "fifth bit plane");
        assert_eq!(&block[SCALES..QH], &before[SCALES..QH], "scales and mins");
    }

    #[test]
    fn a_level_above_fifteen_sets_its_bit_in_the_fifth_bit_plane() {
        let mut block = block();
        let before = block.clone();
        let index = 40;
        let (step, offset) = grid(&block, index);
        let target = step * 21.0 + offset;
        set(&mut block, index, target).unwrap();

        assert_eq!(get(&block, index), target);
        let (sub, byte, _) = parts(index);
        assert_eq!((block[QH + index % 32] >> sub) & 1, 1);
        let changed: Vec<usize> = (0..block.len())
            .filter(|at| before[*at] != block[*at])
            .collect();
        assert_eq!(changed, vec![QH + index % 32, QS + byte]);
        for other in 0..256 {
            if other != index {
                assert_eq!(get(&block, other), get(&before, other), "index {other}");
            }
        }
    }

    #[test]
    fn values_match_the_reference_dequantizer() {
        // Expected values from dequantize_row_q5_K in ggml-quants.c, run over
        // this exact block, at indices that cross sub-block and nibble edges.
        let block = block();
        let want = [
            (0, -4.0f32),
            (1, 23.0),
            (5, 19.0),
            (31, 17.0),
            (32, -7.25),
            (33, 76.75),
            (63, 19.0),
            (64, -21.0),
            (127, 355.5),
            (128, 90.0),
            (200, 157.0),
            (255, 162.5),
        ];
        for (index, value) in want {
            assert_eq!(get(&block, index), value, "index {index}");
        }
    }

    #[test]
    fn a_value_the_block_cannot_reach_is_refused() {
        let mut block = block();
        let before = block.clone();
        let err = set(&mut block, 40, -1000.0).unwrap_err();
        assert!(err.to_string().contains("Q5_K"), "{err}");
        assert_eq!(block, before);
    }
}
