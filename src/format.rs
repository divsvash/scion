//! Turning numbers into text a person can read at a glance.

const BINARY_UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];

/// A byte count with a binary unit: `18.2 MiB`.
pub fn bytes(value: u64) -> String {
    let mut size = value as f64;
    let mut unit = 0;
    while size >= 1024.0 && unit + 1 < BINARY_UNITS.len() {
        size /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{value} B")
    } else {
        format!("{size:.1} {}", BINARY_UNITS[unit])
    }
}

/// A byte count with the exact number too: `18.2 MiB (19,077,344 bytes)`.
pub fn bytes_exact(value: u64) -> String {
    format!("{} ({} bytes)", bytes(value), count(value))
}

/// Thousands separators: `15000000` becomes `15,000,000`.
pub fn count(value: u64) -> String {
    let digits = value.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index) % 3 == 0 {
            out.push(',');
        }
        out.push(digit);
    }
    out
}

/// A short scale label for large counts: `15.0M`, `7.1B`.
pub fn short_count(value: u64) -> String {
    match value {
        value if value >= 1_000_000_000_000 => format!("{:.1}T", value as f64 / 1e12),
        value if value >= 1_000_000_000 => format!("{:.1}B", value as f64 / 1e9),
        value if value >= 1_000_000 => format!("{:.1}M", value as f64 / 1e6),
        value if value >= 10_000 => format!("{:.1}K", value as f64 / 1e3),
        value => count(value),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytes_switch_units_at_a_thousand_and_twenty_four() {
        assert_eq!(bytes(0), "0 B");
        assert_eq!(bytes(1023), "1023 B");
        assert_eq!(bytes(1024), "1.0 KiB");
        assert_eq!(bytes(2048), "2.0 KiB");
        assert_eq!(bytes(19_077_344), "18.2 MiB");
    }

    #[test]
    fn exact_bytes_show_both_forms() {
        assert_eq!(bytes_exact(2048), "2.0 KiB (2,048 bytes)");
    }

    #[test]
    fn counts_get_separators() {
        assert_eq!(count(0), "0");
        assert_eq!(count(999), "999");
        assert_eq!(count(1000), "1,000");
        assert_eq!(count(15_000_000), "15,000,000");
    }

    #[test]
    fn short_counts_use_scale_letters() {
        assert_eq!(short_count(4672), "4,672");
        assert_eq!(short_count(12_500), "12.5K");
        assert_eq!(short_count(15_000_000), "15.0M");
        assert_eq!(short_count(7_100_000_000), "7.1B");
    }
}
