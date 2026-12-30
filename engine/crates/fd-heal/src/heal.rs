use std::collections::HashMap;
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;

use fd_io::{ImageBuf, PixelData};

use crate::grain::add_missing_grain;
use crate::source::{Rgb, Source};
use crate::texture::{in_row_order, Texture};
use crate::windows::{plan_windows, Window};
use crate::{components, Defect, HealError, Inpainter};

/// Defects up to this wide can take the texture tier. Wider ones hide too
/// much of the picture to be guessed from grain alone.
const TEXTURE_MAX_WIDTH: i64 = 12;

#[derive(Debug, Default)]
pub struct HealReport {
    pub defects: usize,
    /// Defects filled from the film around them, without the model.
    pub tiny: usize,
    pub inpainted: usize,
}

/// Write healed values back into native depth, ONLY at masked pixels.
/// Everything else in img.data is untouched, which makes the bit-exactness
/// guarantee structural rather than aspirational.
fn write_back(img: &mut ImageBuf, patch: &[(usize, Rgb)], mask: &[bool]) {
    let ch = img.channels as usize;
    for &(i, v) in patch.iter().filter(|&&(i, _)| mask[i]) {
        for c in 0..ch {
            match &mut img.data {
                PixelData::U8(d) => {
                    d[i * ch + c] = (v[c] * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                }
                PixelData::U16(d) => {
                    d[i * ch + c] = (v[c] * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16;
                }
            }
        }
    }
}

/// Runs the model on a `w` by `h` crop at (x0, y0) and returns its output for
/// `pixels`, which must lie inside the crop. Past the image's edge the crop
/// repeats the last pixel, mirroring the detector's tile padding.
fn inpaint_crop(
    src: Source,
    (x0, y0, w, h): (usize, usize, usize, usize),
    pixels: &[(u32, u32)],
    inpainter: &mut Inpainter,
) -> Result<Vec<Rgb>, HealError> {
    let mut crop = [vec![0f32; w * h], vec![0f32; w * h], vec![0f32; w * h]];
    let mut crop_mask = vec![false; w * h];
    for y in 0..h {
        let sy = (y0 + y).min(src.height() - 1);
        for x in 0..w {
            let sx = (x0 + x).min(src.width() - 1);
            let i = sy * src.width() + sx;
            let v = src.rgb(i);
            for c in 0..3 {
                crop[c][y * w + x] = v[c];
            }
            crop_mask[y * w + x] = src.mask[i];
        }
    }
    let filled = inpainter.inpaint(&crop, &crop_mask, w, h)?;
    Ok(pixels
        .iter()
        .map(|&(x, y)| {
            let at = (y as usize - y0) * w + (x as usize - x0);
            [filled[0][at], filled[1][at], filled[2][at]]
        })
        .collect())
}

/// The crop (x0, y0, width, height) that shows a window with context around.
fn crop_around(window: &Window, size: Option<usize>, src: Source) -> (usize, usize, usize, usize) {
    let b = &window.bbox;
    match size {
        Some(n) => (
            window_start(b.x0, b.x1, n, src.width()),
            window_start(b.y0, b.y1, n, src.height()),
            n,
            n,
        ),
        // A dynamic model takes any multiple of 8. Pad by twice the defect.
        None => {
            let pad = ((b.x1 - b.x0).max(b.y1 - b.y0) * 2).max(24);
            let span = |lo: u32, hi: u32, limit: usize| {
                let start = lo.saturating_sub(pad) as usize;
                let end = (hi as usize + pad as usize).min(limit);
                (start, (end - start).next_multiple_of(8))
            };
            let (x0, w) = span(b.x0, b.x1, src.width());
            let (y0, h) = span(b.y0, b.y1, src.height());
            (x0, y0, w, h)
        }
    }
}

/// Centres an `n`-wide window on [lo, hi) for even context on both sides,
/// then shifts it to stay inside the image. An image narrower than the
/// window gets it at 0.
fn window_start(lo: u32, hi: u32, n: usize, limit: usize) -> usize {
    let centred = ((lo + hi) as usize / 2).saturating_sub(n / 2);
    centred.min(limit.saturating_sub(n))
}

/// Whether every pixel of the defect has clean film within half of
/// `TEXTURE_MAX_WIDTH`. A long thin scratch is narrow, whatever its box.
fn is_narrow(defect: &Defect, src: Source) -> bool {
    let r = TEXTURE_MAX_WIDTH / 2;
    let mut disc: Vec<(i64, i64)> = (-r..=r)
        .flat_map(|dy| (-r..=r).map(move |dx| (dx, dy)))
        .filter(|(dx, dy)| dx * dx + dy * dy <= r * r)
        .collect();
    disc.sort_by_key(|(dx, dy)| dx * dx + dy * dy);
    defect.pixels.iter().all(|&(x, y)| {
        disc.iter()
            .any(|(dx, dy)| src.is_clean(x as i64 + dx, y as i64 + dy))
    })
}

/// A defect's pixels and their healed values.
type Fill = Vec<((u32, u32), Rgb)>;

/// Fills a defect from the film around it, or returns `None` to leave it to
/// the model. Without a model nothing is turned down.
fn texture_fill(defect: &Defect, src: Source, has_model: bool) -> Option<Fill> {
    if has_model && !is_narrow(defect, src) {
        return None;
    }
    let texture = Texture::new(defect, src);
    if has_model && !texture.fits() {
        return None;
    }
    let fill = texture.fill(src).unwrap_or_default();
    Some(texture.pixels().iter().copied().zip(fill).collect())
}

/// `texture_fill` for each defect, in the same order, on up to `threads`
/// threads. They cannot get in each other's way: a fill is read from the
/// original image, which nothing writes to before all of them are done, and
/// only from its unmasked pixels, so no defect sees another one's fill either
/// way. `progress` gets the number of filled defects after each of them.
fn texture_fills(
    defects: &[Defect],
    src: Source,
    has_model: bool,
    threads: usize,
    progress: &mut dyn FnMut(usize) -> ControlFlow<()>,
) -> Result<Vec<Option<Fill>>, HealError> {
    let next = AtomicUsize::new(0);
    let mut fills: Vec<Option<Fill>> = vec![None; defects.len()];
    let mut done = 0;
    std::thread::scope(|scope| {
        let (sender, results) = mpsc::channel();
        for _ in 0..threads.clamp(1, defects.len().max(1)) {
            let (sender, next) = (sender.clone(), &next);
            scope.spawn(move || loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(defect) = defects.get(i) else { break };
                if sender
                    .send((i, texture_fill(defect, src, has_model)))
                    .is_err()
                {
                    break; // nobody is waiting for it: cancelled
                }
            });
        }
        drop(sender); // or `results` would never end
        for (i, fill) in results {
            if fill.is_some() {
                done += 1;
                if progress(done).is_break() {
                    return Err(HealError::Cancelled);
                }
            }
            fills[i] = fill;
        }
        Ok(())
    })?;
    Ok(fills)
}

pub fn heal(
    img: &mut ImageBuf,
    mask: &[bool],
    inpainter: Option<&mut Inpainter>,
) -> Result<HealReport, HealError> {
    heal_with_progress(img, mask, inpainter, &mut |_, _| ControlFlow::Continue(()))
}

/// `heal` with a progress callback `(done, total)`. It counts the defects
/// healed on their own, then starts again and counts inpainter windows. A
/// window of a real model takes about a second, as long as thousands of
/// specks: in one count the windows would all be the last percent. And one
/// long scratch takes many, so counting its windows is a sign of life.
///
/// The callback's return value is a cooperative stop signal: `Break` aborts
/// the heal with `HealError::Cancelled` before anything is written back to
/// `img`, so a cancelled heal leaves the image bit-identical -- there is no
/// partially-healed state to reason about.
pub fn heal_with_progress(
    img: &mut ImageBuf,
    mask: &[bool],
    inpainter: Option<&mut Inpainter>,
    progress: &mut dyn FnMut(usize, usize) -> ControlFlow<()>,
) -> Result<HealReport, HealError> {
    let (width, height) = (img.width as usize, img.height as usize);
    if mask.len() != width * height {
        return Err(HealError::MaskSize {
            got: mask.len(),
            want: width * height,
        });
    }
    let defects = components(mask, img.width, img.height);
    let mut report = HealReport {
        defects: defects.len(),
        ..Default::default()
    };
    if defects.is_empty() {
        return Ok(report);
    }
    let src = Source { img, mask };
    let index = |(x, y): (u32, u32)| y as usize * src.width() + x as usize;
    // Healed values by pixel index, kept apart from the image until the
    // whole heal is done, so a cancelled one leaves no trace.
    let mut patch: Vec<(usize, Rgb)> = Vec::new();

    let has_model = inpainter.is_some();
    let mut for_model: Vec<&Defect> = Vec::new();
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let fills = texture_fills(&defects, src, has_model, threads, &mut |done| {
        progress(done, defects.len())
    })?;
    for (d, fill) in defects.iter().zip(fills) {
        let Some(fill) = fill else {
            for_model.push(d);
            continue;
        };
        patch.extend(fill.into_iter().map(|(p, v)| (index(p), v)));
        report.tiny += 1;
    }

    if let Some(inpainter) = inpainter {
        let size = inpainter.window_size();
        let windows = match size {
            // An eighth of the window on each side stays free as context.
            Some(n) => plan_windows(&for_model, (n - n / 8 * 2) as u32),
            None => for_model.iter().map(|d| Window::whole(d)).collect(),
        };
        let mut filled: HashMap<usize, Rgb> = HashMap::new();
        for (i, window) in windows.iter().enumerate() {
            let crop = crop_around(window, size, src);
            let values = inpaint_crop(src, crop, &window.pixels, inpainter)?;
            filled.extend(window.pixels.iter().map(|&p| index(p)).zip(values));
            if progress(i + 1, windows.len()).is_break() {
                return Err(HealError::Cancelled);
            }
        }
        for d in &for_model {
            let pixels: Vec<usize> = in_row_order(d).into_iter().map(index).collect();
            let mut fill: Vec<Rgb> = pixels.iter().map(|i| filled[i]).collect();
            add_missing_grain(&mut fill, d, src);
            patch.extend(pixels.into_iter().zip(fill));
        }
        report.inpainted = for_model.len();
    }
    write_back(img, &patch, mask);
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Grainy film with many marks, some a pixel apart and some wide.
    fn dusty() -> (ImageBuf, Vec<bool>) {
        let (w, h) = (400usize, 300usize);
        let mut seed = 5u32;
        let mut random = |below: usize| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as usize % below
        };
        let data = (0..w * h * 3)
            .map(|i| (20_000 + i / 3 % w * 20 + random(2500)) as u16)
            .collect();
        let mut mask = vec![false; w * h];
        for i in 0..400 {
            let size = if i % 40 == 0 { 30 } else { 1 + random(6) };
            let (x, y) = (random(w - size), random(h - size));
            for row in y..y + size {
                mask[row * w + x..][..size].fill(true);
            }
        }
        let img = ImageBuf {
            width: w as u32,
            height: h as u32,
            channels: 3,
            data: PixelData::U16(data),
            icc: None,
            exif: None,
        };
        (img, mask)
    }

    #[test]
    fn many_threads_fill_bit_for_bit_what_one_does() {
        let (img, mask) = dusty();
        let src = Source {
            img: &img,
            mask: &mask,
        };
        let defects = components(&mask, img.width, img.height);
        assert!(defects.len() > 200);
        for has_model in [false, true] {
            let run = |threads| {
                let mut counted = Vec::new();
                let fills = texture_fills(&defects, src, has_model, threads, &mut |done| {
                    counted.push(done);
                    ControlFlow::Continue(())
                })
                .unwrap();
                let filled = fills.iter().flatten().count();
                assert_eq!(counted, (1..=filled).collect::<Vec<_>>());
                fills
            };
            let one_by_one: Vec<_> = defects
                .iter()
                .map(|d| texture_fill(d, src, has_model))
                .collect();
            assert_eq!(
                has_model,
                one_by_one.contains(&None),
                "some are for the model"
            );
            for threads in [1, 3, 16] {
                assert!(run(threads) == one_by_one, "{threads} threads");
            }
        }
    }

    #[test]
    fn a_cancelled_fill_reports_nothing_more() {
        let (img, mask) = dusty();
        let src = Source {
            img: &img,
            mask: &mask,
        };
        let defects = components(&mask, img.width, img.height);
        let mut calls = 0;
        let result = texture_fills(&defects, src, false, 4, &mut |_| {
            calls += 1;
            ControlFlow::Break(())
        });
        assert!(matches!(result, Err(HealError::Cancelled)));
        assert_eq!(calls, 1);
    }
}
