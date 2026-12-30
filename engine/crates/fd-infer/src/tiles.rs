//! Where the tiles lie, how they are cut from the scan, and how much each one
//! counts where they overlap. Mirrors `OnnxDetector` in
//! training/src/unduster_training/detectors.py; change both together.

use fd_io::{ImageBuf, PixelData};
use ndarray::Array4;

use crate::{OVERLAP, TILE};

/// Where the tiles start along an axis of `len` pixels. The last tile is moved
/// back to end on the edge, so only an axis shorter than a tile needs padding.
pub(crate) fn tile_starts(len: usize) -> Vec<usize> {
    if len <= TILE {
        return vec![0];
    }
    let last = len - TILE;
    let mut starts: Vec<usize> = (0..last).step_by(TILE - OVERLAP).collect();
    starts.push(last);
    starts
}

/// The share every tile has in the pixels it covers along one axis. The shares
/// at any pixel add up to 1. A tile fades out over OVERLAP pixels toward a side
/// it shares, because the model knows least about the pixels at a tile's edge.
pub(crate) fn blend_weights(starts: &[usize]) -> Vec<Vec<f32>> {
    let ramp = |d: usize| ((d + 1) as f32 / (OVERLAP + 1) as f32).min(1.0);
    let last = starts.len() - 1;
    let mut weights: Vec<Vec<f32>> = (0..=last)
        .map(|i| {
            (0..TILE)
                .map(|t| {
                    let before = if i > 0 { ramp(t) } else { 1.0 };
                    let after = if i < last { ramp(TILE - 1 - t) } else { 1.0 };
                    before.min(after)
                })
                .collect()
        })
        .collect();
    let mut sums = vec![0f32; starts[last] + TILE];
    for (&start, tile) in starts.iter().zip(&weights) {
        for (sum, w) in sums[start..].iter_mut().zip(tile) {
            *sum += w;
        }
    }
    for (&start, tile) in starts.iter().zip(&mut weights) {
        for (w, sum) in tile.iter_mut().zip(&sums[start..]) {
            *w /= sum;
        }
    }
    weights
}

/// What the model should see for every value a sample can have.
pub(crate) fn sample_table(img: &ImageBuf) -> Vec<f32> {
    let max = match img.data {
        PixelData::U8(_) => u8::MAX as u32,
        PixelData::U16(_) => u16::MAX as u32,
    };
    (0..=max).map(|v| v as f32 / max as f32).collect()
}

/// Fills `tile` from the scan's own samples at column `x0`, row `y0`, adapting
/// the channel count to the model. Past the scan's edge its last column and
/// row repeat.
///
/// Reading the native samples tile by tile is what keeps memory flat: a float
/// copy of a 168 MP RGB scan is 2 GB.
pub(crate) fn cut_tile(
    img: &ImageBuf,
    table: &[f32],
    x0: usize,
    y0: usize,
    tile: &mut Array4<f32>,
) {
    match &img.data {
        PixelData::U8(v) => cut(v, img, table, x0, y0, tile),
        PixelData::U16(v) => cut(v, img, table, x0, y0, tile),
    }
}

fn cut<T: Copy + Into<usize>>(
    samples: &[T],
    img: &ImageBuf,
    table: &[f32],
    x0: usize,
    y0: usize,
    tile: &mut Array4<f32>,
) {
    let (w, h) = (img.width as usize, img.height as usize);
    let channels = img.channels as usize;
    let grey_model = tile.dim().1 == 1;
    for ty in 0..TILE {
        let row = (y0 + ty).min(h - 1) * w;
        for tx in 0..TILE {
            let at = (row + (x0 + tx).min(w - 1)) * channels;
            let value = |c: usize| table[samples[at + c.min(channels - 1)].into()];
            if !grey_model {
                for c in 0..3 {
                    tile[[0, c, ty, tx]] = value(c);
                }
            } else if channels == 1 {
                tile[[0, 0, ty, tx]] = value(0);
            } else {
                // Rec.709 grey, matching unduster_training.io.to_gray.
                tile[[0, 0, ty, tx]] = 0.2126 * value(0) + 0.7152 * value(1) + 0.0722 * value(2);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiles_cover_the_axis_and_overlap_by_at_least_64() {
        for len in [1, 80, 512, 513, 600, 960, 961, 1408, 5000] {
            let starts = tile_starts(len);
            assert_eq!(starts[0], 0, "{len}");
            assert_eq!(starts[starts.len() - 1], len.saturating_sub(TILE), "{len}");
            for pair in starts.windows(2) {
                assert!(pair[0] < pair[1], "{len}: {starts:?}");
                assert!(pair[1] + OVERLAP <= pair[0] + TILE, "{len}: {starts:?}");
            }
        }
        assert_eq!(tile_starts(960), [0, 448]);
        assert_eq!(tile_starts(961), [0, 448, 449]);
    }

    /// The shares add up to 1 everywhere, and no tile starts or stops counting
    /// from one pixel to the next: that step is what a seam is.
    #[test]
    fn tiles_fade_into_each_other() {
        for len in [300, 512, 600, 961, 1408, 5000] {
            let starts = tile_starts(len);
            let weights = blend_weights(&starts);
            let mut sums = vec![0f32; len.max(TILE)];
            for (i, (&start, tile)) in starts.iter().zip(&weights).enumerate() {
                for (t, &w) in tile.iter().enumerate() {
                    sums[start + t] += w;
                }
                let steps = tile.windows(2).map(|p| (p[0] - p[1]).abs());
                let first = if i > 0 { tile[0] } else { 0.0 };
                let last = if i + 1 < starts.len() {
                    tile[TILE - 1]
                } else {
                    0.0
                };
                let step = steps.fold(first.max(last), f32::max);
                // 2 / 65 where three tiles meet, 1 / 65 elsewhere.
                assert!(step < 0.04, "{len}: tile {i} steps by {step}");
            }
            assert!(sums.iter().all(|s| (s - 1.0).abs() < 1e-6), "{len}");
        }
    }

    fn noise(n: usize) -> Vec<u8> {
        let mut s = 7u32;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 24) as u8
            })
            .collect()
    }

    fn image(w: u32, h: u32, channels: u8, data: PixelData) -> ImageBuf {
        ImageBuf::new(w, h, channels, data, None, None).unwrap()
    }

    /// A tile holds the scan's values as `to_f32` gives them, bit for bit, for
    /// every depth and channel count, with the last pixels repeated past the
    /// edge.
    #[test]
    fn a_tile_holds_the_scans_own_values() {
        let (w, h) = (37usize, 23usize);
        for channels in [1usize, 3] {
            let bytes = noise(w * h * channels);
            let words = bytes.iter().map(|&b| (b as u16) << 8 | 0x2f).collect();
            for data in [PixelData::U8(bytes), PixelData::U16(words)] {
                let img = image(w as u32, h as u32, channels as u8, data);
                let floats = img.to_f32();
                let table = sample_table(&img);
                let mut grey = Array4::zeros((1, 1, TILE, TILE));
                let mut rgb = Array4::zeros((1, 3, TILE, TILE));
                cut_tile(&img, &table, 5, 3, &mut grey);
                cut_tile(&img, &table, 5, 3, &mut rgb);
                for (ty, tx) in [(0, 0), (7, 11), (19, 31), (20, 32), (511, 511)] {
                    let i = (3 + ty).min(h - 1) * w + (5 + tx).min(w - 1);
                    let p = &floats[i * channels..][..channels];
                    let want_grey = match p {
                        [v] => *v,
                        p => 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2],
                    };
                    assert_eq!(grey[[0, 0, ty, tx]], want_grey);
                    for c in 0..3 {
                        assert_eq!(rgb[[0, c, ty, tx]], p[c % channels]);
                    }
                }
            }
        }
    }
}
