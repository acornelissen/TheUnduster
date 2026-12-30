use fd_io::{ImageBuf, PixelData};

use crate::bands::fill_rows;
use crate::color::{srgb_rgba, to_u8};

pub const TILE_SIZE: u32 = 512;

pub struct Level {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

pub struct Tile {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// Not `Clone`: a full pyramid is hundreds of megabytes. Share an `Arc`.
pub struct Pyramid {
    pub levels: Vec<Level>,
    /// The scan has a colour profile that could not be used, so its colours
    /// are shown as if they were sRGB and may look wrong.
    pub profile_ignored: bool,
}

/// Samples taken to be sRGB already, which is what no profile means.
fn plain_rgba(img: &ImageBuf) -> Vec<u8> {
    let (w, ch) = (img.width as usize, img.channels as usize);
    let mut out = vec![0u8; w * img.height as usize * 4];
    fill_rows(&mut out, w * 4, |first_row, band| {
        let samples = first_row * w * ch..(first_row * w + band.len() / 4) * ch;
        match &img.data {
            PixelData::U8(v) => write_rgba(band, &v[samples], ch, |x| x),
            PixelData::U16(v) => write_rgba(band, &v[samples], ch, to_u8),
        }
    });
    out
}

/// Interleaved grey or RGB samples to opaque RGBA.
fn write_rgba<T: Copy>(out: &mut [u8], samples: &[T], channels: usize, to_u8: impl Fn(T) -> u8) {
    for (px, src) in out.chunks_exact_mut(4).zip(samples.chunks_exact(channels)) {
        let rgb = if channels == 1 {
            [src[0]; 3]
        } else {
            [src[0], src[1], src[2]]
        };
        px[..3].copy_from_slice(&rgb.map(&to_u8));
        px[3] = 255;
    }
}

/// Output dims of one 2x downsample step. THE halving rule: `Pyramid::build`
/// levels follow exactly this, and `downsample_2x` derives its output size
/// from it, so any dims-only consumer (e.g. the disk cache's header-level
/// shape validation, which must not touch pixels) shares the single source
/// of truth instead of reimplementing the rounding.
pub fn downsample_dims(width: u32, height: u32) -> (u32, u32) {
    (width.div_ceil(2).max(1), height.div_ceil(2).max(1))
}

/// 2x2 box-average downsample of an RGBA buffer, rounded to nearest: rounding
/// down would darken the picture a little more at every level. Returns
/// (rgba, w, h).
pub fn downsample_2x(rgba: &[u8], width: u32, height: u32) -> (Vec<u8>, u32, u32) {
    let (out_width, out_height) = downsample_dims(width, height);
    // Indices are usize: width * height * 4 can pass u32::MAX.
    let (w, h) = (width as usize, height as usize);
    let (nw, nh) = (out_width as usize, out_height as usize);
    let mut out = vec![0u8; nw * nh * 4];
    fill_rows(&mut out, nw * 4, |first_row, band| {
        for (i, out_row) in band.chunks_exact_mut(nw * 4).enumerate() {
            // An odd last row or column averages with itself, which gives
            // the mean of the pixels that are there.
            let y = (first_row + i) * 2;
            let row = |y: usize| &rgba[y * w * 4..(y + 1) * w * 4];
            let (top, bottom) = (row(y), row((y + 1).min(h - 1)));
            for ((px, t), b) in out_row
                .chunks_exact_mut(4)
                .zip(top.chunks_exact(8))
                .zip(bottom.chunks_exact(8))
            {
                for c in 0..4 {
                    let sum = t[c] as u16 + t[c + 4] as u16 + b[c] as u16 + b[c + 4] as u16;
                    px[c] = ((sum + 2) / 4) as u8;
                }
            }
            if w % 2 == 1 {
                let last = (w - 1) * 4;
                for c in last..last + 4 {
                    let sum = top[c] as u16 + bottom[c] as u16;
                    out_row[(nw - 1) * 4 + c - last] = sum.div_ceil(2) as u8;
                }
            }
        }
    });
    (out, out_width, out_height)
}

impl Pyramid {
    /// Colours are converted to sRGB for the screen; `img` stays as it is.
    pub fn build(img: &ImageBuf) -> Pyramid {
        // Some programs write the tag with nothing in it.
        let icc = img.icc.as_deref().filter(|icc| !icc.is_empty());
        let converted = icc.and_then(|icc| srgb_rgba(img, icc));
        let profile_ignored = icc.is_some() && converted.is_none();
        let mut levels = vec![Level {
            width: img.width,
            height: img.height,
            rgba: converted.unwrap_or_else(|| plain_rgba(img)),
        }];
        while levels
            .last()
            .unwrap()
            .width
            .max(levels.last().unwrap().height)
            > TILE_SIZE
        {
            let last = levels.last().unwrap();
            let (rgba, w, h) = downsample_2x(&last.rgba, last.width, last.height);
            levels.push(Level {
                width: w,
                height: h,
                rgba,
            });
        }
        Pyramid {
            levels,
            profile_ignored,
        }
    }

    pub fn tiles_at(&self, level: u8) -> (u32, u32) {
        let l = &self.levels[level as usize];
        (l.width.div_ceil(TILE_SIZE), l.height.div_ceil(TILE_SIZE))
    }

    pub fn tile(&self, level: u8, tx: u32, ty: u32) -> Option<Tile> {
        let l = self.levels.get(level as usize)?;
        let (gx, gy) = (l.width.div_ceil(TILE_SIZE), l.height.div_ceil(TILE_SIZE));
        if tx >= gx || ty >= gy {
            return None;
        }
        let x0 = tx * TILE_SIZE;
        let y0 = ty * TILE_SIZE;
        let w = (l.width - x0).min(TILE_SIZE);
        let h = (l.height - y0).min(TILE_SIZE);
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for row in 0..h {
            let src = ((y0 + row) as usize * l.width as usize + x0 as usize) * 4;
            let dst = (row * w * 4) as usize;
            rgba[dst..dst + (w * 4) as usize].copy_from_slice(&l.rgba[src..src + (w * 4) as usize]);
        }
        Some(Tile {
            width: w,
            height: h,
            rgba,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn downsample_dims_matches_downsample_2x_output_dims() {
        // Pin the pure dims rule against the real downsample's returned
        // dims across odd/even/edge sizes, so a change to either that
        // breaks their agreement fails here instead of silently letting
        // dims-only consumers (the disk cache's shape validation) drift.
        let sizes = [1u32, 2, 3, 4, 5, 7, 8, 511, 512, 513, 1000, 1001];
        for &w in &sizes {
            for &h in &sizes {
                let rgba = vec![0u8; (w * h * 4) as usize];
                let (_, real_w, real_h) = downsample_2x(&rgba, w, h);
                assert_eq!(
                    downsample_dims(w, h),
                    (real_w, real_h),
                    "dims rule disagrees with downsample_2x at {w}x{h}"
                );
            }
        }
    }
}
