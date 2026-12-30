//! What one image may cost. A file's header can claim any size, and a failed
//! allocation aborts the process, so sizes are checked before decoding.

/// The largest film worth scanning whole is a 4x5 inch sheet: its 95x120 mm
/// image area at 4000 dpi is 283 megapixels. It also keeps width * height * 4
/// within u32.
pub(crate) const MAX_PIXELS: u64 = 300_000_000;

/// Decoded size as stored in the file, extra samples included. 300 megapixels
/// of 16-bit RGB take 1.8 GB; with a fourth sample the limit is 268 megapixels.
pub(crate) const MAX_DECODED_BYTES: u64 = 2 * 1024 * 1024 * 1024;

pub(crate) fn check_size(width: u32, height: u32, bytes_per_pixel: u64) -> Result<(), String> {
    let pixels = u64::from(width) * u64::from(height);
    if pixels > MAX_PIXELS || pixels * bytes_per_pixel > MAX_DECODED_BYTES {
        return Err(format!(
            "{width}x{height} is too large (the limit is {} megapixels and {} GB decoded)",
            MAX_PIXELS / 1_000_000,
            MAX_DECODED_BYTES >> 30
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_scans_fit_and_absurd_ones_do_not() {
        assert!(check_size(15_938, 10_667, 6).is_ok()); // 170 MP, 16-bit RGB
        assert!(check_size(15_938, 10_667, 8).is_ok()); // the same with infrared
        assert!(check_size(20_000, 15_000, 6).is_ok());
        assert!(check_size(20_000, 15_001, 1).is_err());
        assert!(check_size(20_000, 15_000, 8).is_err());
        assert!(check_size(u32::MAX, u32::MAX, 8).is_err());
    }
}
