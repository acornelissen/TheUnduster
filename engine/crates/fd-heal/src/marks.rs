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

/// A line with round ends that holds every pixel of a long mark. The box of a
/// slanted scratch is nearly all clean picture; this is not.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Outline {
    /// The ends of the line, x and y.
    pub from: [f32; 2],
    pub to: [f32; 2],
    /// Half its thickness.
    pub radius: f32,
}

pub struct Marks {
    /// The most prominent marks, at most as many as asked for.
    pub top: Vec<Mark>,
    /// For each of `top`, unless the mark is about as wide as it is long.
    pub outlines: Vec<Option<Outline>>,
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
    find_marks_left(probs, width, height, threshold, min_area, limit, None)
}

/// Like `find_marks`, leaving out the marks with no pixel set in
/// `not_erased`.
pub fn find_marks_left(
    probs: &[u8],
    width: u32,
    height: u32,
    threshold: u8,
    min_area: u32,
    limit: usize,
    not_erased: Option<&[bool]>,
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
        let mut spread = Spread::default();
        let mut stays = not_erased.is_none();
        let take = |i: usize| std::mem::take(&mut left[i]);
        walk_component(width, height, start, &mut stack, take, |i| {
            let (x, y) = (i as u32 % width, i as u32 / width);
            spread.add(x, y);
            stays = stays || not_erased.is_some_and(|here| here[i]);
            let b = &mut mark.bbox;
            *b = [b[0].min(x), b[1].min(y), b[2].max(x + 1), b[3].max(y + 1)];
            mark.area += 1;
            mark.peak = mark.peak.max(probs[i]);
        });
        if mark.area < min_area || !stays {
            continue;
        }
        total += 1;
        let prominence = mark.area as u64 * mark.peak as u64;
        best.push(Reverse((prominence, Reverse(start), mark, spread)));
        if best.len() > limit {
            best.pop();
        }
    }
    let mut top = Vec::new();
    let mut outlines = Vec::new();
    for Reverse((_, Reverse(start), mark, spread)) in best.into_sorted_vec() {
        top.push(mark);
        outlines.push(spread.long_axis().map(|axis| {
            // Every mark is taken by now, so `left` can count the other way.
            let take = |i: usize| probs[i] > threshold && !std::mem::replace(&mut left[i], true);
            let mut reach = Reach::along(axis, &mark);
            walk_component(width, height, start, &mut stack, take, |i| {
                reach.add(i as u32 % width, i as u32 / width);
            });
            reach.outline()
        }));
    }
    Marks {
        top,
        outlines,
        total,
    }
}

/// The size in pixels of every mark whose probability is above `threshold`.
pub fn mark_areas(probs: &[u8], width: u32, height: u32, threshold: u8) -> Vec<u32> {
    let mut left: Vec<bool> = probs.iter().map(|&p| p > threshold).collect();
    let mut stack = Vec::new();
    let mut areas = Vec::new();
    for start in 0..left.len() {
        if !left[start] {
            continue;
        }
        let mut area = 0;
        let take = |i: usize| std::mem::take(&mut left[i]);
        walk_component(width, height, start, &mut stack, take, |_| area += 1);
        areas.push(area);
    }
    areas
}

/// How often a mark has to be as long as it is wide to get an outline.
const LONG: f64 = 2.0;

/// Sums over a mark's pixels that tell how far and which way it spreads.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
struct Spread {
    n: u64,
    x: u64,
    y: u64,
    xx: u64,
    yy: u64,
    xy: u64,
}

impl Spread {
    fn add(&mut self, x: u32, y: u32) {
        let (x, y) = (x as u64, y as u64);
        self.n += 1;
        self.x += x;
        self.y += y;
        self.xx += x * x;
        self.yy += y * y;
        self.xy += x * y;
    }

    /// The direction of a long mark, as a unit vector. None for one that is
    /// not `LONG` times as long as wide.
    fn long_axis(&self) -> Option<[f64; 2]> {
        let mean = |sum: u64| sum as f64 / self.n as f64;
        let (x, y) = (mean(self.x), mean(self.y));
        // A pixel is a square and not a point, or a one pixel line would
        // have no width.
        let own = 1.0 / 12.0;
        let xx = mean(self.xx) - x * x + own;
        let yy = mean(self.yy) - y * y + own;
        let xy = mean(self.xy) - x * y;
        // Variance along the long axis and across it.
        let middle = (xx + yy) / 2.0;
        let apart = ((xx - yy) / 2.0).hypot(xy);
        if middle + apart < LONG * LONG * (middle - apart) {
            return None;
        }
        let angle = (2.0 * xy).atan2(xx - yy) / 2.0;
        Some([angle.cos(), angle.sin()])
    }
}

/// How far a mark's pixels reach along an axis and across it, seen from a
/// point near the mark.
struct Reach {
    axis: [f64; 2],
    origin: [f64; 2],
    /// Least and greatest.
    along: [f64; 2],
    across: [f64; 2],
}

impl Reach {
    fn along(axis: [f64; 2], mark: &Mark) -> Reach {
        let nothing = [f64::INFINITY, f64::NEG_INFINITY];
        Reach {
            axis,
            origin: [mark.bbox[0] as f64, mark.bbox[1] as f64],
            along: nothing,
            across: nothing,
        }
    }

    fn add(&mut self, x: u32, y: u32) {
        let [cos, sin] = self.axis;
        let (x, y) = (
            x as f64 + 0.5 - self.origin[0],
            y as f64 + 0.5 - self.origin[1],
        );
        // From the middle of a pixel to its farthest corner, either way.
        let half = (cos.abs() + sin.abs()) / 2.0;
        for (range, at) in [
            (&mut self.along, x * cos + y * sin),
            (&mut self.across, y * cos - x * sin),
        ] {
            *range = [range[0].min(at - half), range[1].max(at + half)];
        }
    }

    fn outline(&self) -> Outline {
        let [cos, sin] = self.axis;
        let middle = (self.across[0] + self.across[1]) / 2.0;
        let end = |along: f64| {
            [
                (self.origin[0] + along * cos - middle * sin) as f32,
                (self.origin[1] + along * sin + middle * cos) as f32,
            ]
        };
        Outline {
            from: end(self.along[0]),
            to: end(self.along[1]),
            radius: ((self.across[1] - self.across[0]) / 2.0) as f32,
        }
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
        let take = |i: usize| std::mem::take(&mut left[i]);
        walk_component(width, height, start, &mut stack, take, |i| {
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

/// Hands the pixels connected to `start` (4-connectivity) to `visit`. `take`
/// says whether a pixel belongs to a mark, and has to say no when asked about
/// it again. `stack` is only passed in to be reused.
fn walk_component(
    width: u32,
    height: u32,
    start: usize,
    stack: &mut Vec<usize>,
    mut take: impl FnMut(usize) -> bool,
    mut visit: impl FnMut(usize),
) {
    let (w, h) = (width as usize, height as usize);
    take(start);
    stack.push(start);
    while let Some(i) = stack.pop() {
        visit(i);
        let (x, y) = (i % w, i / w);
        let mut add = |inside: bool, n: usize| {
            if inside && take(n) {
                stack.push(n);
            }
        };
        add(x > 0, i.wrapping_sub(1));
        add(x + 1 < w, i + 1);
        add(y > 0, i.wrapping_sub(w));
        add(y + 1 < h, i + w);
    }
}
