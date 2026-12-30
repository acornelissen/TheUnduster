//! Converts a scan's samples from its own colour profile to sRGB, for the
//! screen only: detection, healing and export work on the native samples.
//!
//! sRGB because the viewer's canvas is an untagged one, which browsers treat
//! as sRGB. The profile is untrusted input: it is capped in size, and any
//! error or panic while using it means "no conversion", never a failure to
//! show the scan.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

use fd_io::{ImageBuf, PixelData};
use moxcms::{
    ColorProfile, DataColorSpace, Layout, RenderingIntent, Transform16BitExecutor, TransformOptions,
};

use crate::bands::fill_rows;

/// Matrix profiles take a few KB, a scanner's lookup tables up to a few MB.
const MAX_PROFILE_BYTES: usize = 4 * 1024 * 1024;

/// `img` as opaque sRGB RGBA, or None when `icc` cannot be used for it.
pub(crate) fn srgb_rgba(img: &ImageBuf, icc: &[u8]) -> Option<Vec<u8>> {
    if icc.len() > MAX_PROFILE_BYTES {
        return None;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let transform = to_srgb(icc, img.channels)?;
        Some(convert(img, transform.as_ref()))
    }))
    .ok()
    .flatten()
}

/// Matrix and grey profiles come out within one 8-bit value of LittleCMS.
/// Profiles made of tables are less exact in moxcms 0.8: about two values,
/// and too dark in the shadows (19 for 33) if the scan's data is linear.
fn to_srgb(icc: &[u8], channels: u8) -> Option<Arc<Transform16BitExecutor>> {
    let profile = ColorProfile::new_from_slice(icc).ok()?;
    let (space, layout) = match channels {
        1 => (DataColorSpace::Gray, Layout::Gray),
        _ => (DataColorSpace::Rgb, Layout::Rgb),
    };
    if profile.color_space != space {
        return None;
    }
    // A profile made of tables may carry them for one intent only.
    [
        RenderingIntent::Perceptual,
        RenderingIntent::RelativeColorimetric,
    ]
    .into_iter()
    .find_map(|rendering_intent| {
        let options = TransformOptions {
            rendering_intent,
            // Fixed point is up to two 8-bit values off.
            prefer_fixed_point: false,
            ..Default::default()
        };
        let srgb = ColorProfile::new_srgb();
        profile
            .create_transform_16bit(layout, &srgb, Layout::Rgb, options)
            .ok()
    })
}

/// Converts in 16 bits and only then drops to 8: a linear profile packs its
/// shadows into a few 8-bit steps, which would show as bands.
fn convert(img: &ImageBuf, transform: &Transform16BitExecutor) -> Vec<u8> {
    let w = img.width as usize;
    let row_len = w * img.channels as usize;
    let mut out = vec![0u8; w * img.height as usize * 4];
    fill_rows(&mut out, w * 4, |first_row, band| {
        let mut widened = vec![0u16; row_len];
        let mut srgb = vec![0u16; w * 3];
        for (i, out_row) in band.chunks_exact_mut(w * 4).enumerate() {
            let start = (first_row + i) * row_len;
            let samples = match &img.data {
                PixelData::U16(v) => &v[start..start + row_len],
                PixelData::U8(v) => {
                    for (wide, &x) in widened.iter_mut().zip(&v[start..start + row_len]) {
                        *wide = x as u16 * 257;
                    }
                    &widened
                }
            };
            transform
                .transform(samples, &mut srgb)
                .expect("both rows are as long as their layouts say");
            for (px, rgb) in out_row.chunks_exact_mut(4).zip(srgb.chunks_exact(3)) {
                px.copy_from_slice(&[to_u8(rgb[0]), to_u8(rgb[1]), to_u8(rgb[2]), 255]);
            }
        }
    });
    out
}

/// Nearest 8-bit value, so that 8-bit samples widened by 257 come back.
pub(crate) fn to_u8(x: u16) -> u8 {
    ((x as u32 + 128) / 257) as u8
}
