//! Q6_K: 210 bytes, sixteen sub-blocks of 16 values at six bits each.
//!
//! The values are split over three planes: bytes 0 to 128 hold the low nibble
//! of every value, bytes 128 to 192 hold its top two bits, bytes 192 to 208 are
//! the sixteen signed byte sub-block scales, and the half precision
//! super-block scale comes last. A value is `d * scale * (q - 32)`, with q
//! from 0 to 63.

use super::{half, level, Kind};
use crate::gguf::error::Result;

const QL: usize = 0;
const QH: usize = 128;
const SCALES: usize = 192;
const D: usize = 208;

pub fn get(block: &[u8], index: usize) -> f32 {
    let place = place(index);
    let low = block[place.ql];
    let low = if place.high { low >> 4 } else { low & 0x0f };
    let top = (block[place.qh] >> place.shift) & 3;
    let q = low | (top << 4);
    let step = half(block, D) * block[SCALES + place.scale] as i8 as f32;
    step * (q as f32 - 32.0)
}

pub fn set(block: &mut [u8], index: usize, value: f32) -> Result<()> {
    let place = place(index);
    let step = half(block, D) * block[SCALES + place.scale] as i8 as f32;
    let q = level(value, step, -32.0 * step, 63, Kind::Q6K)?;

    let low = block[place.ql];
    block[place.ql] = if place.high {
        (low & 0x0f) | ((q & 0x0f) << 4)
    } else {
        (low & 0xf0) | (q & 0x0f)
    };

    let mask = 3u8 << place.shift;
    block[place.qh] = (block[place.qh] & !mask) | (((q >> 4) & 3) << place.shift);
    Ok(())
}

/// Where one value's bits live.
struct Place {
    /// Byte of `ql` holding its low nibble.
    ql: usize,
    /// Whether that is the high nibble of the byte.
    high: bool,
    /// Byte of `qh` holding its top two bits.
    qh: usize,
    /// How far those two bits sit from the low end of that byte.
    shift: usize,
    /// Which of the sixteen sub-block scales applies.
    scale: usize,
}

fn place(index: usize) -> Place {
    let half = index / 128;
    let local = index % 128;
    let group = local / 32;
    let within = local % 32;
    Place {
        ql: QL + half * 64 + within + if group % 2 == 1 { 32 } else { 0 },
        high: group >= 2,
        qh: QH + half * 32 + within,
        shift: 2 * group,
        scale: half * 8 + 2 * group + within / 16,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::f32_to_f16;

    fn block() -> Vec<u8> {
        let mut block = vec![0u8; 210];
        for (at, byte) in block.iter_mut().enumerate().take(QH) {
            *byte = (at as u8).wrapping_mul(5);
        }
        for (at, byte) in block[SCALES..D].iter_mut().enumerate() {
            *byte = (at as u8) + 1;
        }
        block[D..].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        block
    }

    fn step(block: &[u8], index: usize) -> f32 {
        half(block, D) * block[SCALES + place(index).scale] as i8 as f32
    }

    #[test]
    fn editing_one_value_keeps_every_other_byte_in_the_block() {
        let mut block = block();
        let before = block.clone();
        let index = 5;
        let target = step(&block, index) * (40.0 - 32.0);
        set(&mut block, index, target).unwrap();

        assert_eq!(get(&block, index), target);
        let place = place(index);
        assert_eq!(block[place.ql] & 0x0f, 40 & 0x0f);
        assert_eq!((block[place.qh] >> place.shift) & 3, 40 >> 4);

        let changed: Vec<usize> = (0..block.len())
            .filter(|at| before[*at] != block[*at])
            .collect();
        assert_eq!(changed, vec![place.ql, place.qh]);
        assert_eq!(&block[SCALES..D], &before[SCALES..D], "scales");

        for other in 0..256 {
            if other != index {
                assert_eq!(get(&block, other), get(&before, other), "index {other}");
            }
        }
    }

    #[test]
    fn the_second_half_and_the_high_nibbles_use_their_own_planes() {
        let mut block = block();
        let before = block.clone();
        let index = 200;
        let target = step(&block, index) * (45.0 - 32.0);
        set(&mut block, index, target).unwrap();

        assert_eq!(get(&block, index), target);
        let place = place(index);
        assert_eq!(place.ql, 72);
        assert_eq!(place.qh, 168);
        assert_eq!(place.shift, 4);
        let changed: Vec<usize> = (0..block.len())
            .filter(|at| before[*at] != block[*at])
            .collect();
        assert_eq!(changed, vec![place.ql, place.qh]);
    }

    #[test]
    fn values_match_the_reference_dequantizer() {
        // Expected values from dequantize_row_q6_K in ggml-quants.c, run over
        // this exact block, at indices that cross the two halves and the four
        // planes each half uses.
        let block = block();
        let want = [
            (0, -16.0f32),
            (1, -13.5),
            (5, -11.5),
            (31, -21.0),
            (32, -48.0),
            (33, -40.5),
            (63, -42.0),
            (64, -80.0),
            (127, -116.0),
            (128, -144.0),
            (200, -169.0),
            (255, -200.0),
        ];
        for (index, value) in want {
            assert_eq!(get(&block, index), value, "index {index}");
        }
    }

    #[test]
    fn a_value_the_block_cannot_reach_is_refused() {
        let mut block = block();
        let before = block.clone();
        let err = set(&mut block, 5, 1000.0).unwrap_err();
        assert!(err.to_string().contains("Q6_K"), "{err}");
        assert_eq!(block, before);
    }
}
