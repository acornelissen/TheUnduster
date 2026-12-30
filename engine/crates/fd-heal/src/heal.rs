use std::ops::ControlFlow;

use fd_io::{ImageBuf, PixelData};

use crate::windows::{plan_windows, Window};
use crate::{add_grain, classical_fill, components, Defect, HealError, Inpainter};

pub const TINY_MAX_DIM: u32 = 5;

#[derive(Debug, Default)]
pub struct HealReport {
    pub defects: usize,
    pub tiny: usize,
    pub inpainted: usize,
}

fn to_planes(img: &ImageBuf) -> Vec<Vec<f32>> {
    let f = img.to_f32();
    let n = (img.width * img.height) as usize;
    let ch = img.channels as usize;
    let mut planes = vec![vec![0f32; n]; ch];
    for i in 0..n {
        for (c, plane) in planes.iter_mut().enumerate() {
            plane[i] = f[i * ch + c];
        }
    }
    planes
}

/// Write healed values back into native depth, ONLY at masked pixels.
/// Everything else in img.data is untouched, which makes the bit-exactness
/// guarantee structural rather than aspirational.
fn write_back(img: &mut ImageBuf, planes: &[Vec<f32>], mask: &[bool]) {
    let ch = img.channels as usize;
    match &mut img.data {
        PixelData::U8(v) => {
            for (i, &m) in mask.iter().enumerate() {
                if m {
                    for c in 0..ch {
                        v[i * ch + c] = (planes[c][i] * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                    }
                }
            }
        }
        PixelData::U16(v) => {
            for (i, &m) in mask.iter().enumerate() {
                if m {
                    for c in 0..ch {
                        v[i * ch + c] = (planes[c][i] * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16;
                    }
                }
            }
        }
    }
}

fn inpaint_defect(
    planes: &mut [Vec<f32>],
    width: usize,
    height: usize,
    defect: &Defect,
    mask: &[bool],
    inpainter: &mut Inpainter,
) -> Result<(), HealError> {
    // Crop: bbox padded by 2x its max dim (min 24), clamped, multiple of 8.
    let pad = (defect.max_dim() * 2).max(24) as usize;
    let cx0 = (defect.bbox.x0 as usize).saturating_sub(pad);
    let cy0 = (defect.bbox.y0 as usize).saturating_sub(pad);
    let cx1 = (defect.bbox.x1 as usize + pad).min(width);
    let cy1 = (defect.bbox.y1 as usize + pad).min(height);
    // Round the crop span UP to a multiple of 8 so the crop contains the
    // padded bbox whenever the image allows it (rounding DOWN shipped a
    // field panic: an edge-hugging defect stuck out past the shrunken crop
    // and the write-back below indexed beyond the crop buffer). Capped at
    // the largest multiple of 8 that fits the image; when even that cannot
    // cover the defect (a full-span defect on a non-multiple-of-8 image),
    // the write-back's bounds guard degrades gracefully instead.
    let round8 = |a: usize, b: usize, limit: usize| -> (usize, usize) {
        let mut lo = a;
        let mut hi = b;
        let wanted = (hi - lo).max(8).div_ceil(8) * 8;
        let dim = wanted.min(((limit / 8) * 8).max(8.min(limit)));
        if lo + dim <= limit {
            hi = lo + dim;
        } else {
            hi = limit;
            lo = hi.saturating_sub(dim);
        }
        (lo, hi)
    };
    let (cx0, cx1) = round8(cx0, cx1, width);
    let (cy0, cy1) = round8(cy0, cy1, height);
    let (cw, chh) = (cx1 - cx0, cy1 - cy0);

    // Assemble RGB crop planes (grey images: replicate the single plane).
    let get_plane = |c: usize| -> Vec<f32> {
        let src = if planes.len() == 1 {
            &planes[0]
        } else {
            &planes[c]
        };
        let mut out = vec![0f32; cw * chh];
        for y in 0..chh {
            for x in 0..cw {
                out[y * cw + x] = src[(cy0 + y) * width + (cx0 + x)];
            }
        }
        out
    };
    let crop = [get_plane(0), get_plane(1), get_plane(2)];
    let mut crop_mask = vec![false; cw * chh];
    for y in 0..chh {
        for x in 0..cw {
            crop_mask[y * cw + x] = mask[(cy0 + y) * width + (cx0 + x)];
        }
    }
    let filled = inpainter.inpaint(&crop, &crop_mask, cw, chh)?;
    // Write filled values back into working planes at THIS defect's pixels
    // only. Pixels the crop could not cover (a full-span defect on an image
    // whose dimension is not a multiple of 8) stay untouched: an unhealed
    // sliver at the frame edge beats a panic or a wrapped read from the
    // wrong crop row.
    for &(px, py) in &defect.pixels {
        let (px, py) = (px as usize, py as usize);
        if px < cx0 || px >= cx1 || py < cy0 || py >= cy1 {
            continue;
        }
        let (lx, ly) = (px - cx0, py - cy0);
        for (c, plane) in planes.iter_mut().enumerate() {
            let src_c = if c < 3 { c } else { 0 };
            plane[py * width + px] = filled[src_c][ly * cw + lx];
        }
    }
    Ok(())
}

/// Runs the model on one planned window at native resolution, so grain scale
/// and sharpness survive, and writes back the window's own pixels only. When
/// the image is smaller than the window, edge-replicate padding fills the
/// remainder, mirroring the detector's tile padding.
fn inpaint_window(
    planes: &mut [Vec<f32>],
    width: usize,
    height: usize,
    window: &Window,
    mask: &[bool],
    inpainter: &mut Inpainter,
    n: usize,
) -> Result<(), HealError> {
    let wx0 = window_start(window.bbox.x0, window.bbox.x1, n, width);
    let wy0 = window_start(window.bbox.y0, window.bbox.y1, n, height);

    let mut crop = [vec![0f32; n * n], vec![0f32; n * n], vec![0f32; n * n]];
    let mut crop_mask = vec![false; n * n];
    for y in 0..n {
        let sy = (wy0 + y).min(height - 1);
        for x in 0..n {
            let sx = (wx0 + x).min(width - 1);
            for (c, plane) in crop.iter_mut().enumerate() {
                let src = if planes.len() == 1 {
                    &planes[0]
                } else {
                    &planes[c]
                };
                plane[y * n + x] = src[sy * width + sx];
            }
            crop_mask[y * n + x] = mask[sy * width + sx];
        }
    }
    let filled = inpainter.inpaint(&crop, &crop_mask, n, n)?;

    for &(px, py) in &window.pixels {
        let (px, py) = (px as usize, py as usize);
        let local = (py - wy0) * n + (px - wx0);
        for (c, plane) in planes.iter_mut().enumerate() {
            plane[py * width + px] = filled[c][local];
        }
    }
    Ok(())
}

/// Centres an `n`-wide window on [lo, hi) for even context on both sides,
/// then shifts it to stay inside the image. An image narrower than the
/// window gets it at 0.
fn window_start(lo: u32, hi: u32, n: usize, limit: usize) -> usize {
    let centred = ((lo + hi) as usize / 2).saturating_sub(n / 2);
    centred.min(limit.saturating_sub(n))
}

pub fn heal(
    img: &mut ImageBuf,
    mask: &[bool],
    inpainter: Option<&mut Inpainter>,
) -> Result<HealReport, HealError> {
    heal_with_progress(img, mask, inpainter, &mut |_, _| ControlFlow::Continue(()))
}

/// `heal` with a progress callback `(done, total)`, counted in steps of
/// work: one per defect healed on its own, one per inpainter window. A real
/// model costs over a second of CPU per window, so counting defects would
/// leave one long scratch without any sign of life for half a minute.
///
/// The callback's return value is a cooperative stop signal: `Break` aborts
/// the heal with `HealError::Cancelled` before anything is written back to
/// `img`, so a cancelled heal leaves the image bit-identical -- there is no
/// partially-healed state to reason about. All healing up to that point
/// happened only in the working planes, which are dropped.
pub fn heal_with_progress(
    img: &mut ImageBuf,
    mask: &[bool],
    mut inpainter: Option<&mut Inpainter>,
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
    let mut planes = to_planes(img);

    // Only a fixed-size model shares windows between defects; a dynamic one
    // takes a crop per defect below.
    let window_size = inpainter.as_deref().and_then(Inpainter::window_size);
    let (windowed, single): (Vec<&Defect>, Vec<&Defect>) = defects
        .iter()
        .partition(|d| window_size.is_some() && d.max_dim() > TINY_MAX_DIM);
    let windows = match window_size {
        // An eighth of the window on each side stays free as context.
        Some(n) => plan_windows(&windowed, (n - n / 8 * 2) as u32),
        None => Vec::new(),
    };

    let total = single.len() + windows.len();
    let mut done = 0;
    let mut step = || {
        done += 1;
        match progress(done, total) {
            ControlFlow::Break(()) => Err(HealError::Cancelled),
            ControlFlow::Continue(()) => Ok(()),
        }
    };

    for d in single {
        match inpainter.as_deref_mut() {
            Some(inp) if d.max_dim() > TINY_MAX_DIM => {
                inpaint_defect(&mut planes, width, height, d, mask, inp)?;
                add_grain(&mut planes, width, height, d, mask);
                report.inpainted += 1;
            }
            _ => {
                classical_fill(&mut planes, img.width, img.height, d, mask);
                report.tiny += 1;
            }
        }
        step()?;
    }
    if let (Some(inp), Some(n)) = (inpainter, window_size) {
        for window in &windows {
            inpaint_window(&mut planes, width, height, window, mask, inp, n)?;
            step()?;
        }
        for d in &windowed {
            add_grain(&mut planes, width, height, d, mask);
        }
        report.inpainted += windowed.len();
    }
    write_back(img, &planes, mask);
    Ok(report)
}
