//! Turns down detections that hardly stand out of the film grain.
//!
//! The model takes some clumps of grain for dust. The contrast of a pixel says
//! how far it lies below its surroundings, measured in local grain:
//!
//! ```text
//! background = median of the 15 x 15 window around the pixel
//! residual   = x - gaussian(x, 3)
//! grain      = sqrt(gaussian(residual^2, 8)) + 1e-9
//! contrast   = (background - x) / grain
//! ```
//!
//! This is the operating point of film-dust (<https://github.com/gradusnikov/film-dust>,
//! MIT, Copyright 2026 Wojciech Gradkowski and contributors). Mirrors
//! `demote_faint` in training/src/unduster_training/detectors.py.

use std::ops::ControlFlow;

use fd_io::{ImageBuf, PixelData};

const BACKGROUND_RADIUS: usize = 7;
const GRAIN_SMOOTH: f32 = 3.0;
const GRAIN_WINDOW: f32 = 8.0;
/// Rows worked on at a time.
const BAND: usize = 256;

/// Lowers every detection in `map` whose strongest pixel has less than
/// `min_contrast` to `demoted`. A detection is a group of touching pixels
/// (diagonally too) above `threshold`. `table` gives the light that passed the
/// film for every sample value, with dust dark.
///
/// The scan is read a band of rows at a time, and `go_on` is asked after each.
pub(crate) fn demote_faint(
    map: &mut [u8],
    img: &ImageBuf,
    table: &[f32],
    threshold: u8,
    demoted: u8,
    min_contrast: f32,
    go_on: &mut dyn FnMut() -> ControlFlow<()>,
) -> ControlFlow<()> {
    let (w, h) = (img.width as usize, img.height as usize);
    let mut kept = Marks::new(map.len());
    for y0 in (0..h).step_by(BAND) {
        let rows = y0..(y0 + BAND).min(h);
        if map[rows.start * w..rows.end * w]
            .iter()
            .any(|&p| p > threshold)
        {
            for i in strong_pixels(map, img, table, threshold, min_contrast, rows) {
                keep_detection(map, w, threshold, i, &mut kept);
            }
        }
        go_on()?;
    }
    for (i, p) in map.iter_mut().enumerate() {
        if *p > threshold && !kept.has(i) {
            *p = demoted;
        }
    }
    ControlFlow::Continue(())
}

/// The detected pixels in `rows` whose contrast is at least `min_contrast`.
fn strong_pixels(
    map: &[u8],
    img: &ImageBuf,
    table: &[f32],
    threshold: u8,
    min_contrast: f32,
    rows: std::ops::Range<usize>,
) -> Vec<usize> {
    let w = img.width as usize;
    let (smooth, window) = (gaussian_kernel(GRAIN_SMOOTH), gaussian_kernel(GRAIN_WINDOW));
    // Each blur eats its radius off the top and bottom of the band.
    let (smooth_radius, margin) = (smooth.len() - 1, smooth.len() + window.len() - 2);
    let light = light_rows(img, table, rows.start, rows.len(), margin);
    let mut grain = blur(&light, w, &smooth);
    for (v, x) in grain.iter_mut().zip(&light[smooth_radius * w..]) {
        *v = (x - *v) * (x - *v);
    }
    let grain = blur(&grain, w, &window);

    let columns: Vec<usize> = (0..w + 2 * BACKGROUND_RADIUS)
        .map(|x| reflect(x as isize - BACKGROUND_RADIUS as isize, w))
        .collect();
    let side = 2 * BACKGROUND_RADIUS + 1;
    let mut strong = Vec::new();
    for (row, y) in rows.enumerate() {
        for x in (0..w).filter(|x| map[y * w + x] > threshold) {
            let here = light[(margin + row) * w + x];
            let least = min_contrast * (grain[row * w + x].sqrt() + 1e-9);
            // The median is `least` above this pixel when more than half of the
            // window is. Counting is far cheaper than sorting.
            let mut above = 0;
            for line in light[(margin + row - BACKGROUND_RADIUS) * w..]
                .chunks_exact(w)
                .take(side)
            {
                let window = &columns[x..x + side];
                above += window.iter().filter(|&&c| line[c] - here >= least).count();
            }
            if above > side * side / 2 {
                strong.push(y * w + x);
            }
        }
    }
    strong
}

/// The light of `count` rows from `start` with `margin` more on either side,
/// mirrored at the edge of the scan.
fn light_rows(
    img: &ImageBuf,
    table: &[f32],
    start: usize,
    count: usize,
    margin: usize,
) -> Vec<f32> {
    let (w, h) = (img.width as usize, img.height as usize);
    let channels = img.channels as usize;
    let mut out = Vec::with_capacity((count + 2 * margin) * w);
    for i in 0..count + 2 * margin {
        let y = reflect((start + i) as isize - margin as isize, h);
        let range = y * w * channels..(y + 1) * w * channels;
        match &img.data {
            PixelData::U8(v) => push_light(&v[range], channels, table, &mut out),
            PixelData::U16(v) => push_light(&v[range], channels, table, &mut out),
        }
    }
    out
}

fn push_light<T: Copy + Into<usize>>(
    row: &[T],
    channels: usize,
    table: &[f32],
    out: &mut Vec<f32>,
) {
    if channels == 1 {
        out.extend(row.iter().map(|&v| table[v.into()]));
    } else {
        let light = |p: &[T]| table[p[0].into()] + table[p[1].into()] + table[p[2].into()];
        out.extend(row.chunks_exact(3).map(|p| light(p) / 3.0));
    }
}

/// Where position `i` of an axis of `n` pixels reads, mirrored at the edges with
/// the edge pixel repeated (d c b a | a b c d | d c b a).
fn reflect(i: isize, n: usize) -> usize {
    let n = n as isize;
    let m = i.rem_euclid(2 * n);
    m.min(2 * n - 1 - m) as usize
}

/// A normalized Gaussian from its centre out, cut at four sigma.
fn gaussian_kernel(sigma: f32) -> Vec<f32> {
    let radius = (4.0 * sigma + 0.5) as usize;
    let half: Vec<f32> = (0..=radius)
        .map(|x| (-0.5 * (x as f32 / sigma).powi(2)).exp())
        .collect();
    let sum = half[0] + 2.0 * half[1..].iter().sum::<f32>();
    half.iter().map(|v| v / sum).collect()
}

/// Blurs rows of `w` pixels. The result has a kernel radius fewer rows at the
/// top and at the bottom; left and right are mirrored.
fn blur(rows: &[f32], w: usize, kernel: &[f32]) -> Vec<f32> {
    let radius = kernel.len() - 1;
    let mut out = vec![0f32; rows.len() - 2 * radius * w];
    let mut line = vec![0f32; w + 2 * radius];
    for (y, out) in out.chunks_exact_mut(w).enumerate() {
        let row = |i: usize| &rows[(y + i) * w..][..w];
        weigh(&mut line[radius..][..w], kernel, |k| {
            (row(radius - k), row(radius + k))
        });
        for i in 0..radius {
            line[i] = line[radius + reflect(i as isize - radius as isize, w)];
            line[radius + w + i] = line[radius + reflect((w + i) as isize, w)];
        }
        weigh(out, kernel, |k| {
            (&line[radius - k..][..w], &line[radius + k..][..w])
        });
    }
    out
}

/// The weighted sum of the lines at distance k on either side, for every k.
fn weigh<'a>(out: &mut [f32], kernel: &[f32], pair: impl Fn(usize) -> (&'a [f32], &'a [f32])) {
    for (o, c) in out.iter_mut().zip(pair(0).0) {
        *o = c * kernel[0];
    }
    for (k, &weight) in kernel.iter().enumerate().skip(1) {
        let (before, after) = pair(k);
        for ((o, a), b) in out.iter_mut().zip(before).zip(after) {
            *o += (a + b) * weight;
        }
    }
}

/// Marks the whole detection that pixel `start` belongs to, run by run.
fn keep_detection(map: &[u8], w: usize, threshold: u8, start: usize, kept: &mut Marks) {
    let detected = |i: usize| map[i] > threshold;
    let mut open = vec![start];
    while let Some(i) = open.pop() {
        if kept.has(i) {
            continue;
        }
        let row = i - i % w;
        let (mut from, mut to) = (i, i + 1);
        while from > row && detected(from - 1) {
            from -= 1;
        }
        while to < row + w && detected(to) {
            to += 1;
        }
        (from..to).for_each(|i| kept.set(i));
        // The runs that touch this one from the rows above and below.
        let (left, right) = (from.max(row + 1) - 1, (to + 1).min(row + w));
        let above = (row > 0).then(|| left - w..right - w);
        let below = (row + w < map.len()).then(|| left + w..right + w);
        for touching in [above, below].into_iter().flatten() {
            let mut in_run = false;
            for i in touching {
                if detected(i) && !in_run {
                    open.push(i);
                }
                in_run = detected(i);
            }
        }
    }
}

/// One bit per pixel.
struct Marks(Vec<u64>);

impl Marks {
    fn new(len: usize) -> Marks {
        Marks(vec![0; len.div_ceil(64)])
    }
    fn has(&self, i: usize) -> bool {
        self.0[i / 64] >> (i % 64) & 1 == 1
    }
    fn set(&mut self, i: usize) {
        self.0[i / 64] |= 1 << (i % 64);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Dust, InputMapping};

    const FILM: InputMapping = InputMapping::FilmTransmission { floor: 0.03 };

    fn noise(seed: u32) -> impl FnMut() -> u32 {
        let mut s = seed;
        move || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            s >> 16
        }
    }

    fn grainy(w: usize, h: usize) -> ImageBuf {
        let mut next = noise(w as u32);
        let data = (0..w * h * 3).map(|_| 90 + (next() % 60) as u8).collect();
        ImageBuf::new(w as u32, h as u32, 3, PixelData::U8(data), None, None).unwrap()
    }

    /// The formula at the top of this file, written the plain way.
    fn contrast(x: &[f64], w: usize, h: usize) -> Vec<f64> {
        let gaussian = |x: &[f64], sigma: f64| -> Vec<f64> {
            let r = (4.0 * sigma + 0.5) as isize;
            let weight = |d: isize| (-0.5 * (d as f64 / sigma).powi(2)).exp();
            let sum: f64 = (-r..=r).map(weight).sum();
            let blur = |at: &dyn Fn(isize) -> f64| -> f64 {
                (-r..=r).map(|d| at(d) * weight(d) / sum).sum()
            };
            let down: Vec<f64> = (0..w * h)
                .map(|i| blur(&|d| x[reflect((i / w) as isize + d, h) * w + i % w]))
                .collect();
            (0..w * h)
                .map(|i| blur(&|d| down[i - i % w + reflect((i % w) as isize + d, w)]))
                .collect()
        };
        let smooth = gaussian(x, 3.0);
        let squares: Vec<f64> = x
            .iter()
            .zip(&smooth)
            .map(|(a, b)| (a - b).powi(2))
            .collect();
        let grain = gaussian(&squares, 8.0);
        (0..w * h)
            .map(|i| {
                let mut window: Vec<f64> = (0..225)
                    .map(|k| {
                        let y = reflect((i / w) as isize + k / 15 - 7, h);
                        x[y * w + reflect((i % w) as isize + k % 15 - 7, w)]
                    })
                    .collect();
                window.sort_by(f64::total_cmp);
                (window[112] - x[i]) / (grain[i].sqrt() + 1e-9)
            })
            .collect()
    }

    /// Against the plain version, at the edges and for scans smaller than the
    /// windows too, and the same however the rows are split.
    #[test]
    fn strong_pixels_are_those_the_formula_gives() {
        for (w, h) in [(120, 90), (20, 33), (5, 1), (1, 60)] {
            let img = grainy(w, h);
            let table = FILM.table(&img, Dust::Light);
            let map = vec![255u8; w * h];
            let strong = |rows| strong_pixels(&map, &img, &table, 128, 1.0, rows);
            let whole = strong(0..h);
            let split: Vec<usize> = (0..h)
                .step_by(13)
                .flat_map(|y| strong(y..(y + 13).min(h)))
                .collect();
            assert_eq!(whole, split, "{w}x{h}");

            let light = light_rows(&img, &table, 0, h, 0);
            let light: Vec<f64> = light.into_iter().map(f64::from).collect();
            for (i, c) in contrast(&light, w, h).into_iter().enumerate() {
                if (c - 1.0).abs() > 1e-4 {
                    assert_eq!(whole.binary_search(&i).is_ok(), c > 1.0, "{w}x{h} {i}: {c}");
                }
            }
        }
    }

    /// Against a plain flood fill, on maps from sparse to nearly full.
    #[test]
    fn a_detection_is_kept_whole_and_alone() {
        let (w, h) = (31usize, 17usize);
        for share in 1..10 {
            let mut next = noise(share);
            let map: Vec<u8> = (0..w * h)
                .map(|_| if next() % 10 < share { 200 } else { 9 })
                .collect();
            for start in (0..w * h).filter(|&i| map[i] > 128).step_by(7) {
                let mut plain = vec![false; w * h];
                let mut open = vec![start];
                while let Some(i) = open.pop() {
                    if map[i] <= 128 || std::mem::replace(&mut plain[i], true) {
                        continue;
                    }
                    let (x, y) = (i % w, i / w);
                    for ny in y.saturating_sub(1)..(y + 2).min(h) {
                        open.extend((x.saturating_sub(1)..(x + 2).min(w)).map(|nx| ny * w + nx));
                    }
                }
                let mut kept = Marks::new(w * h);
                keep_detection(&map, w, 128, start, &mut kept);
                assert!(
                    (0..w * h).all(|i| kept.has(i) == plain[i]),
                    "{share} {start}"
                );
            }
        }
    }

    /// A clean blown-out area has no contrast at all, whatever the model says.
    #[test]
    fn a_detection_on_an_even_area_is_demoted() {
        let data = PixelData::U16(vec![65535; 80 * 300]);
        let img = ImageBuf::new(80, 300, 1, data, None, None).unwrap();
        let table = FILM.table(&img, Dust::Light);
        let mut map = vec![0u8; 80 * 300];
        map[5000..5030].fill(250);
        map[6000] = 128;
        let done = demote_faint(&mut map, &img, &table, 128, 125, 2.5, &mut || {
            ControlFlow::Continue(())
        });
        assert!(done.is_continue());
        assert_eq!(map.iter().filter(|&&p| p == 125).count(), 30);
        assert_eq!(map[6000], 128, "not a detection, so not touched");
    }

    #[test]
    fn it_stops_when_told_to() {
        let img = grainy(60, 600);
        let table = FILM.table(&img, Dust::Light);
        let mut map = vec![200u8; 60 * 600];
        let mut asked = 0;
        let done = demote_faint(&mut map, &img, &table, 128, 125, 2.5, &mut || {
            asked += 1;
            ControlFlow::Break(())
        });
        assert!(done.is_break());
        assert_eq!(asked, 1);
    }
}
