//! What one image may cost. A file's header can claim any size, and a failed
//! allocation aborts the process, so sizes are checked before decoding.

/// The largest film worth scanning whole is a 4x5 inch sheet: its 95x120 mm
/// image area at 4000 dpi is 283 megapixels. It also keeps width * height * 4
/// within u32.
pub(crate) const MAX_PIXELS: u64 = 300_000_000;

/// Decoded size as stored in the file, extra samples included. 300 megapixels
/// of 16-bit RGB take 1.8 GB; with a fourth sample the limit is 268 megapixels.
pub(crate) const MAX_DECODED_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// No supported compression shrinks even a blank image further than this:
/// LZW reaches about 1400 to 1, JPEG 1536 to 1 and Deflate 1032 to 1.
const MAX_EXPANSION: u64 = 2048;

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

/// `file_len` is the size of the file on disk. A small file that claims a big
/// image is lying or cut short, and must not get a big allocation. Takes the
/// bits per pixel before compression, which for a PNG can be fewer than
/// decoding returns. Call it after `check_size`, which rules out overflow.
pub(crate) fn check_file_len(
    width: u32,
    height: u32,
    bits_per_pixel: u64,
    file_len: u64,
) -> Result<(), String> {
    let bytes = u64::from(width) * u64::from(height) * bits_per_pixel / 8;
    if bytes > file_len.saturating_mul(MAX_EXPANSION) {
        return Err(format!(
            "the file is cut short: {file_len} bytes cannot hold {width}x{height} pixels"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_scans_fit_and_absurd_ones_do_not() {
        let fits = |w, h, bytes| check_size(w, h, bytes).is_ok();
        assert!(fits(15_938, 10_667, 6)); // 170 MP, 16-bit RGB
        assert!(fits(15_938, 10_667, 8)); // the same with infrared
        assert!(fits(20_000, 15_000, 6));
        assert!(!fits(20_000, 15_001, 1));
        assert!(!fits(20_000, 15_000, 8));
        assert!(!fits(u32::MAX, u32::MAX, 8));
    }

    #[test]
    fn a_small_file_cannot_claim_a_big_image() {
        assert!(check_file_len(1000, 1000, 8, 500).is_ok());
        assert!(check_file_len(1000, 1000, 48, 500).is_err());
        assert!(check_file_len(1000, 1000, 48, u64::MAX).is_ok());
    }
}
