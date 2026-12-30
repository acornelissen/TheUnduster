//! What the detector found, as marks an operator can go through one by one.
//! Works on the quantized probabilities themselves, never keeping a mark's
//! pixels: a frame has up to 168 megapixels and a bad threshold makes
//! hundreds of thousands of marks.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// One connected group of detected pixels. Connected the way `components`
/// connects them, so a mark on screen is a mark that heals.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Mark {
    /// x0, y0, x1, y1; the far edges are exclusive.
    pub bbox: [u32; 4],
    /// In pixels.
    pub area: u32,
    /// The highest quantized probability in it.
    pub peak: u8,
}

pub struct Marks {
    /// The most prominent marks, at most as many as asked for.
    pub top: Vec<Mark>,
    /// How many there are in all.
    pub total: usize,
}

/// The marks of at least `min_area` pixels whose probability is above
/// `threshold`, most prominent first: area times peak probability, so a big
/// scratch comes before a speck and a sure speck before a doubtful one. Equal
/// ones keep their order in the scan.
pub fn find_marks(
    probs: &[u8],
    width: u32,
    height: u32,
    threshold: u8,
    min_area: u32,
    limit: usize,
) -> Marks {
    let mut left: Vec<bool> = probs.iter().map(|&p| p > threshold).collect();
    let mut total = 0;
    // The least prominent of the best so far is on top, ready to be replaced.
    let mut best = BinaryHeap::new();
    let mut stack = Vec::new();
    for start in 0..left.len() {
        if !left[start] {
            continue;
        }
        let mut mark = Mark {
            bbox: [u32::MAX, u32::MAX, 0, 0],
            area: 0,
            peak: 0,
        };
        take_component(&mut left, width, height, start, &mut stack, |i| {
            let (x, y) = (i as u32 % width, i as u32 / width);
            let b = &mut mark.bbox;
            *b = [b[0].min(x), b[1].min(y), b[2].max(x + 1), b[3].max(y + 1)];
            mark.area += 1;
            mark.peak = mark.peak.max(probs[i]);
        });
        if mark.area < min_area {
            continue;
        }
        total += 1;
        let prominence = mark.area as u64 * mark.peak as u64;
        best.push(Reverse((prominence, Reverse(start), mark)));
        if best.len() > limit {
            best.pop();
        }
    }
    let top = best.into_sorted_vec();
    Marks {
        top: top.into_iter().map(|Reverse((_, _, mark))| mark).collect(),
        total,
    }
}

/// Unsets every connected group of fewer than `min_area` pixels: the marks
/// `find_marks` leaves out for the same `min_area`.
pub fn drop_small_marks(mask: &mut [bool], width: u32, height: u32, min_area: u32) {
    if min_area <= 1 {
        return;
    }
    let mut left = mask.to_vec();
    let mut stack = Vec::new();
    let mut small = Vec::new();
    for start in 0..left.len() {
        if !left[start] {
            continue;
        }
        let mut area = 0;
        small.clear();
        take_component(&mut left, width, height, start, &mut stack, |i| {
            area += 1;
            if area < min_area {
                small.push(i);
            }
        });
        if area < min_area {
            for &i in &small {
                mask[i] = false;
            }
        }
    }
}

/// Unsets the pixels connected to `start` (4-connectivity), handing each one
/// to `visit`. `stack` is only passed in to be reused.
fn take_component(
    left: &mut [bool],
    width: u32,
    height: u32,
    start: usize,
    stack: &mut Vec<usize>,
    mut visit: impl FnMut(usize),
) {
    let (w, h) = (width as usize, height as usize);
    left[start] = false;
    stack.push(start);
    while let Some(i) = stack.pop() {
        visit(i);
        let (x, y) = (i % w, i / w);
        let mut add = |inside: bool, n: usize| {
            if inside && left[n] {
                left[n] = false;
                stack.push(n);
            }
        };
        add(x > 0, i.wrapping_sub(1));
        add(x + 1 < w, i + 1);
        add(y > 0, i.wrapping_sub(w));
        add(y + 1 < h, i + w);
    }
}
