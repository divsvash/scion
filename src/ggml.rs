//! GGML tensor element types: what a tensor's bytes mean and how many of them
//! make up one value.
//!
//! Quantized types store a block of values at a time, so a tensor's size is a
//! whole number of blocks. The codes and block sizes mirror `enum ggml_type`
//! in ggml.h, which gains new entries over time; anything this table does not
//! know is reported as an unknown type rather than guessed at.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ElementType(u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    pub name: &'static str,
    /// Values packed into one block.
    pub block_size: u64,
    /// Bytes one block occupies.
    pub block_bytes: u64,
}

impl ElementType {
    pub fn from_id(id: u32) -> Self {
        ElementType(id)
    }

    pub fn id(self) -> u32 {
        self.0
    }

    pub fn layout(self) -> Option<Layout> {
        let (name, block_size, block_bytes) = match self.0 {
            0 => ("F32", 1, 4),
            1 => ("F16", 1, 2),
            2 => ("Q4_0", 32, 18),
            3 => ("Q4_1", 32, 20),
            6 => ("Q5_0", 32, 22),
            7 => ("Q5_1", 32, 24),
            8 => ("Q8_0", 32, 34),
            9 => ("Q8_1", 32, 40),
            10 => ("Q2_K", 256, 84),
            11 => ("Q3_K", 256, 110),
            12 => ("Q4_K", 256, 144),
            13 => ("Q5_K", 256, 176),
            14 => ("Q6_K", 256, 210),
            15 => ("Q8_K", 256, 292),
            16 => ("IQ2_XXS", 256, 66),
            17 => ("IQ2_XS", 256, 74),
            18 => ("IQ3_XXS", 256, 98),
            19 => ("IQ1_S", 256, 50),
            20 => ("IQ4_NL", 32, 18),
            21 => ("IQ3_S", 256, 110),
            22 => ("IQ2_S", 256, 82),
            23 => ("IQ4_XS", 256, 136),
            24 => ("I8", 1, 1),
            25 => ("I16", 1, 2),
            26 => ("I32", 1, 4),
            27 => ("I64", 1, 8),
            28 => ("F64", 1, 8),
            29 => ("IQ1_M", 256, 56),
            30 => ("BF16", 1, 2),
            34 => ("TQ1_0", 256, 54),
            35 => ("TQ2_0", 256, 66),
            39 => ("MXFP4", 32, 17),
            40 => ("NVFP4", 64, 36),
            41 => ("Q1_0", 128, 18),
            _ => return None,
        };
        Some(Layout {
            name,
            block_size,
            block_bytes,
        })
    }

    pub fn name(self) -> String {
        match self.layout() {
            Some(layout) => layout.name.to_string(),
            None => format!("UNKNOWN({})", self.0),
        }
    }

    pub fn is_quantized(self) -> bool {
        match self.layout() {
            Some(layout) => layout.block_size > 1,
            None => false,
        }
    }

    /// Bytes needed for `elements` values, or `None` when the type is unknown
    /// or the count does not divide into whole blocks.
    pub fn byte_size(self, elements: u64) -> Option<u64> {
        let layout = self.layout()?;
        if elements % layout.block_size != 0 {
            return None;
        }
        (elements / layout.block_size).checked_mul(layout.block_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_types_are_one_byte_per_value() {
        let f32_type = ElementType::from_id(0);
        assert_eq!(f32_type.name(), "F32");
        assert_eq!(f32_type.byte_size(1024), Some(4096));
        assert!(!f32_type.is_quantized());
    }

    #[test]
    fn quantized_types_count_whole_blocks() {
        let q4_k = ElementType::from_id(12);
        assert_eq!(q4_k.name(), "Q4_K");
        assert_eq!(q4_k.byte_size(256), Some(144));
        assert_eq!(q4_k.byte_size(256 * 4), Some(144 * 4));
        assert_eq!(q4_k.byte_size(255), None);
        assert!(q4_k.is_quantized());
    }

    #[test]
    fn unknown_types_are_named_not_guessed() {
        let unknown = ElementType::from_id(250);
        assert_eq!(unknown.name(), "UNKNOWN(250)");
        assert_eq!(unknown.byte_size(256), None);
        assert!(unknown.layout().is_none());
    }
}
