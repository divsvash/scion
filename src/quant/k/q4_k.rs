//! Q4_K: 144 bytes, eight sub-blocks of 32 values at four bits each.
//!
//! Bytes 0 and 2 are the half precision super-block scale `d` and min `dmin`,
//! bytes 4 to 16 hold the eight sub-block scales and mins, and the values fill
//! bytes 16 to 144. Two sub-blocks share a 32 byte run: the first in the low
//! nibbles, the second in the high nibbles. A value is
//! `d * scale * q - dmin * min`, with q from 0 to 15.

use super::{half, level, scale_min, Kind};
use crate::gguf::error::Result;

const D: usize = 0;
const DMIN: usize = 2;
const SCALES: usize = 4;
const QS: usize = 16;

pub fn get(block: &[u8], index: usize) -> f32 {
    let (sub, byte, high) = parts(index);
    let (scale, min) = scale_min(&block[SCALES..QS], sub);
    let byte = block[QS + byte];
    let q = if high { byte >> 4 } else { byte & 0x0f };
    let step = half(block, D) * scale as f32;
    let offset = half(block, DMIN) * min as f32;
    step * q as f32 - offset
}

pub fn set(block: &mut [u8], index: usize, value: f32) -> Result<()> {
    let (sub, byte, high) = parts(index);
    let (scale, min) = scale_min(&block[SCALES..QS], sub);
    let step = half(block, D) * scale as f32;
    let offset = -(half(block, DMIN) * min as f32);
    let q = level(value, step, offset, 15, Kind::Q4K)?;
    let at = QS + byte;
    block[at] = if high {
        (block[at] & 0x0f) | (q << 4)
    } else {
        (block[at] & 0xf0) | q
    };
    Ok(())
}

/// The sub-block a value belongs to, the byte of `qs` that holds it, and
/// whether it is the high nibble of that byte.
fn parts(index: usize) -> (usize, usize, bool) {
    let sub = index / 32;
    (sub, (sub / 2) * 32 + index % 32, sub % 2 == 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::f32_to_f16;

    /// A block with a different scale and min in every sub-block and a
    /// different quant in every nibble, so an edit has neighbours to protect.
    pub fn block() -> Vec<u8> {
        let mut block = vec![0u8; 144];
        block[D..DMIN].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        block[DMIN..SCALES].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
        for (at, byte) in block.iter_mut().enumerate().skip(SCALES).take(QS - SCALES) {
            *byte = (at as u8).wrapping_mul(0x11);
        }
        for (at, byte) in block.iter_mut().enumerate().skip(QS) {
            *byte = (at as u8).wrapping_mul(7);
        }
        block
    }

    fn grid(block: &[u8], index: usize) -> (f32, f32) {
        let (sub, _, _) = parts(index);
        let (scale, min) = scale_min(&block[SCALES..QS], sub);
        (
            half(block, D) * scale as f32,
            -(half(block, DMIN) * min as f32),
        )
    }

    #[test]
    fn editing_one_value_keeps_every_other_byte_in_the_block() {
        let mut block = block();
        let before = block.clone();
        let index = 5;
        let (step, offset) = grid(&block, index);
        let target = step * 9.0 + offset;
        set(&mut block, index, target).unwrap();

        assert_eq!(get(&block, index), target);
        let (_, byte, high) = parts(index);
        let stored = block[QS + byte];
        assert_eq!(if high { stored >> 4 } else { stored & 0x0f }, 9);

        let changed: Vec<usize> = (0..block.len())
            .filter(|at| before[*at] != block[*at])
            .collect();
        assert_eq!(changed, vec![QS + byte], "only the byte holding the value");
        assert_eq!(&block[SCALES..QS], &before[SCALES..QS], "scales and mins");

        for other in 0..256 {
            if other != index {
                assert_eq!(get(&block, other), get(&before, other), "index {other}");
            }
        }
    }

    #[test]
    fn every_sub_block_holds_the_levels_its_own_scale_allows() {
        let mut block = block();
        for sub in 0..8 {
            let index = sub * 32 + 3;
            let (step, offset) = grid(&block, index);
            for q in [0u8, 7, 15] {
                let target = step * q as f32 + offset;
                set(&mut block, index, target).unwrap();
                assert_eq!(get(&block, index), target, "sub-block {sub} level {q}");
            }
        }
    }

    #[test]
    fn values_match_the_reference_dequantizer() {
        // Expected values from dequantize_row_q4_K in ggml-quants.c, run over
        // this exact block, at indices that cross sub-block and nibble edges.
        let block = block();
        let want = [
            (0, -2.0f32),
            (1, 12.0),
            (5, 4.0),
            (31, 16.0),
            (32, 67.25),
            (33, 67.25),
            (63, 35.75),
            (64, -10.5),
            (127, 40.25),
            (128, -11.0),
            (200, 108.5),
            (255, 205.25),
        ];
        for (index, value) in want {
            assert_eq!(get(&block, index), value, "index {index}");
        }
    }

    #[test]
    fn a_value_the_block_cannot_reach_is_refused_and_nothing_is_written() {
        let mut block = block();
        let before = block.clone();
        let err = set(&mut block, 5, 1000.0).unwrap_err();
        let message = err.to_string();
        assert!(message.contains("Q4_K"), "{message}");
        assert!(message.contains("1000"), "{message}");
        assert_eq!(block, before);
    }
}
