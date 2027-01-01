//! Q8_K: 292 bytes, 256 values at eight bits each.
//!
//! The scale is a full f32, so a value is just `d * q` with q a signed byte.
//! Bytes 4 to 260 are those bytes, and the last 32 bytes repeat the sum of each
//! group of 16 quants, which dot products read. An edit rewrites the one byte
//! and the sum of the group it belongs to, so the block stays consistent.

use super::{level, Kind};
use crate::gguf::error::Result;

const D: usize = 0;
const QS: usize = 4;
const BSUMS: usize = 260;
const GROUP: usize = 16;

pub fn get(block: &[u8], index: usize) -> f32 {
    scale(block) * block[QS + index] as i8 as f32
}

pub fn set(block: &mut [u8], index: usize, value: f32) -> Result<()> {
    let d = scale(block);
    let q = level(value, d, -128.0 * d, 255, Kind::Q8K)? as i32 - 128;
    block[QS + index] = q as i8 as u8;

    let group = index / GROUP;
    let first = QS + group * GROUP;
    let sum: i32 = block[first..first + GROUP]
        .iter()
        .map(|byte| *byte as i8 as i32)
        .sum();
    block[BSUMS + group * 2..BSUMS + group * 2 + 2].copy_from_slice(&(sum as i16).to_le_bytes());
    Ok(())
}

fn scale(block: &[u8]) -> f32 {
    f32::from_le_bytes(block[D..D + 4].try_into().unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block() -> Vec<u8> {
        let mut block = vec![0u8; 292];
        block[D..QS].copy_from_slice(&0.5f32.to_le_bytes());
        for index in 0..256 {
            block[QS + index] = (index as i8).wrapping_mul(3) as u8;
        }
        for group in 0..16 {
            let first = QS + group * GROUP;
            let sum: i32 = block[first..first + GROUP]
                .iter()
                .map(|byte| *byte as i8 as i32)
                .sum();
            block[BSUMS + group * 2..BSUMS + group * 2 + 2]
                .copy_from_slice(&(sum as i16).to_le_bytes());
        }
        block
    }

    fn sums(block: &[u8]) -> Vec<i16> {
        (0..16)
            .map(|group| {
                i16::from_le_bytes([block[BSUMS + group * 2], block[BSUMS + group * 2 + 1]])
            })
            .collect()
    }

    #[test]
    fn editing_one_value_keeps_every_other_byte_and_group_sum_in_step() {
        let mut block = block();
        let before = block.clone();
        let index = 20;
        set(&mut block, index, 0.0).unwrap();

        assert_eq!(get(&block, index), 0.0);
        let changed: Vec<usize> = (0..block.len())
            .filter(|at| before[*at] != block[*at])
            .collect();
        assert_eq!(changed, vec![QS + index, BSUMS + 2]);

        let mut want = sums(&before);
        want[1] -= before[QS + index] as i8 as i32 as i16;
        assert_eq!(sums(&block), want);
        for other in 0..256 {
            if other != index {
                assert_eq!(get(&block, other), get(&before, other), "index {other}");
            }
        }
    }

    #[test]
    fn values_match_the_reference_dequantizer() {
        // Expected values from dequantize_row_q8_K in ggml-quants.c, run over
        // this exact block.
        let block = block();
        let want = [
            (0, 0.0f32),
            (1, 1.5),
            (5, 7.5),
            (31, 46.5),
            (32, 48.0),
            (33, 49.5),
            (63, -33.5),
            (64, -32.0),
            (127, 62.5),
            (128, -64.0),
            (200, 44.0),
            (255, -1.5),
        ];
        for (index, value) in want {
            assert_eq!(get(&block, index), value, "index {index}");
        }
    }

    #[test]
    fn a_value_the_block_cannot_reach_is_refused() {
        let mut block = block();
        let before = block.clone();
        let err = set(&mut block, 20, 1000.0).unwrap_err();
        assert!(err.to_string().contains("Q8_K"), "{err}");
        assert_eq!(block, before);
    }
}
