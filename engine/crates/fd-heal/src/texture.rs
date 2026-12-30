//! Fills a defect from the film around it: a smooth tone membrane stretched
//! across the hole, plus real grain copied from a nearby donor patch.
//!
//! The approach (membrane, donor minus the donor's own membrane, donors
//! ranked by how well their rim matches) follows film-dedust by Wojciech
//! Gradkowski and contributors; this is an independent implementation.

use std::collections::BTreeMap;

use crate::grain::{grain_around, GRAIN_LIMIT};
use crate::source::{add, Rgb, Source};
use crate::Defect;

/// Grain for a long scratch is copied in cells of this many pixels, each from
/// its own donor, because no single clean patch matches all of it.
const CELL: u32 = 64;
/// Donor grain fades to nothing at the rim of the patch it is taken from.
/// Cells take a patch this much larger, so the fade stays outside them.
const CELL_PAD: u32 = 16;

/// Donor offsets tried first, in multiples of the hole's width.
const DONOR_RADII: [f32; 7] = [0.6, 0.85, 1.2, 1.7, 2.4, 3.4, 4.8];
const DONOR_ANGLES: usize = 24;
/// How many of those are then nudged pixel by pixel into the best fit, which
/// is what lines an edge up across the hole.
const DONORS_REFINED: usize = 4;

/// Up to this mismatch a donor can be trusted, edges included. In the
/// benchmark, donors that continue the picture stay below 1.2 and those that
/// break it start at 1.6.
const GOOD_MATCH: f32 = 1.5;

/// Holes deeper than this are solved coarse to fine.
const DEEP: u32 = 24;

/// Everything needed to fill one defect without a model.
pub struct Texture {
    hole: Hole,
    /// Donor grain, parallel to `pixels`.
    grain: Vec<Rgb>,
    /// How badly the worst donor fits: the rim difference relative to what
    /// two patches of the same grain show, so around 1 is a perfect match.
    /// Infinite where no clean donor was found.
    mismatch: f32,
}

impl Texture {
    pub fn new(defect: &Defect, src: Source) -> Texture {
        let hole = Hole::new(in_row_order(defect), src.size());
        // One patch for a compact hole, so whatever the donor carries over
        // stays in one piece. If nothing that large is clean, small cells.
        let large = CELL.max(hole.width() as u32 * 2);
        let (mut grain, mut mismatch) = grain_in_cells(&hole, defect, large, src);
        if mismatch.is_infinite() && large > CELL {
            (grain, mismatch) = grain_in_cells(&hole, defect, CELL, src);
        }
        Texture {
            hole,
            grain,
            mismatch,
        }
    }

    /// Whether every donor continues the picture around the defect.
    pub fn fits(&self) -> bool {
        self.mismatch <= GOOD_MATCH
    }

    pub fn pixels(&self) -> &[(u32, u32)] {
        &self.hole.pixels
    }

    /// The finished fill: tone from the surroundings plus the donor grain.
    /// `None` when the defect covers the whole image and nothing surrounds it.
    pub fn fill(&self, src: Source) -> Option<Vec<Rgb>> {
        if self.hole.outer.is_empty() {
            return None;
        }
        let mut out = self.hole.membrane(&|x, y| src.clean(x, y));
        for (v, g) in out.iter_mut().zip(&self.grain) {
            add(v, *g);
        }
        Some(out)
    }
}

/// Donor grain for a whole defect, one donor per `cell` px square, and the
/// worst mismatch among them.
fn grain_in_cells(hole: &Hole, defect: &Defect, cell: u32, src: Source) -> (Vec<Rgb>, f32) {
    // A defect that one patch can cover is a single cell.
    let cell = match defect.max_dim() {
        d if d <= cell + 2 * CELL_PAD => d,
        _ => cell,
    };
    // Pixels of each cell and the pad around it, still in row order.
    let mut cells: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();
    for (i, &(x, y)) in hole.pixels.iter().enumerate() {
        let (x, y) = (x - defect.bbox.x0, y - defect.bbox.y0);
        for cy in y.saturating_sub(CELL_PAD) / cell..=(y + CELL_PAD) / cell {
            for cx in x.saturating_sub(CELL_PAD) / cell..=(x + CELL_PAD) / cell {
                cells.entry((cy, cx)).or_default().push(i);
            }
        }
    }
    let mut grain = vec![[0.0; 3]; hole.pixels.len()];
    let mut worst = 0f32;
    for ((cy, cx), members) in cells {
        let own = |i: usize| {
            let (x, y) = hole.pixels[i];
            (x - defect.bbox.x0) / cell == cx && (y - defect.bbox.y0) / cell == cy
        };
        if !members.iter().any(|&i| own(i)) {
            continue;
        }
        let part = Hole::new(
            members.iter().map(|&i| hole.pixels[i]).collect(),
            src.size(),
        );
        let (part_grain, mismatch) = donor_grain(&part, hole.width(), src);
        worst = worst.max(mismatch);
        for (&i, g) in members.iter().zip(part_grain) {
            if own(i) {
                grain[i] = g;
            }
        }
    }
    (grain, worst)
}

/// The defect's pixels sorted by row, then column, as `Hole` needs them.
pub fn in_row_order(defect: &Defect) -> Vec<(u32, u32)> {
    let mut pixels = defect.pixels.clone();
    pixels.sort_unstable_by_key(|&(x, y)| (y, x));
    pixels
}

/// Where (x, y) is in `pixels`, which are in row order.
fn find(pixels: &[(u32, u32)], x: i64, y: i64) -> Option<usize> {
    pixels
        .binary_search_by_key(&(y, x), |&(px, py)| (py as i64, px as i64))
        .ok()
}

/// A set of pixels to fill, and what lies around each of them.
pub struct Hole {
    pub pixels: Vec<(u32, u32)>,
    /// Per pixel: which of its four neighbours are in the hole too.
    inner: Vec<[Option<u32>; 4]>,
    /// (pixel, x, y) for every neighbour that is not, inside the image.
    pub outer: Vec<(u32, i64, i64)>,
    /// Pixels ordered from the rim inwards.
    inwards: Vec<u32>,
    /// Steps from the rim to the innermost pixel.
    depth: u32,
    image_size: (usize, usize),
}

impl Hole {
    /// `pixels` must be sorted by row, then column.
    pub fn new(pixels: Vec<(u32, u32)>, (width, height): (usize, usize)) -> Hole {
        let find = |x: i64, y: i64| find(&pixels, x, y);
        let mut inner = Vec::with_capacity(pixels.len());
        let mut outer = Vec::new();
        for (i, &(x, y)) in pixels.iter().enumerate() {
            let (x, y) = (x as i64, y as i64);
            let around = [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)];
            inner.push(around.map(|(nx, ny)| {
                let found = find(nx, ny);
                let in_image = nx >= 0 && ny >= 0 && nx < width as i64 && ny < height as i64;
                if found.is_none() && in_image {
                    outer.push((i as u32, nx, ny));
                }
                found.map(|n| n as u32)
            }));
        }

        let mut seen = vec![false; pixels.len()];
        let mut inwards: Vec<u32> = Vec::with_capacity(pixels.len());
        for &(i, _, _) in &outer {
            if !std::mem::replace(&mut seen[i as usize], true) {
                inwards.push(i);
            }
        }
        let (mut depth, mut layer) = (0, 0);
        while layer < inwards.len() {
            depth += 1;
            let end = inwards.len();
            for k in layer..end {
                for n in inner[inwards[k] as usize].into_iter().flatten() {
                    if !std::mem::replace(&mut seen[n as usize], true) {
                        inwards.push(n);
                    }
                }
            }
            layer = end;
        }
        Hole {
            pixels,
            inner,
            outer,
            inwards,
            depth,
            image_size: (width, height),
        }
    }

    fn find(&self, x: i64, y: i64) -> Option<usize> {
        find(&self.pixels, x, y)
    }

    fn contains(&self, x: i64, y: i64) -> bool {
        self.find(x, y).is_some()
    }

    pub fn width(&self) -> f32 {
        self.depth as f32 * 2.0
    }

    /// Solves Laplace's equation over the hole, held at `known` around it:
    /// the smoothest surface that meets the surroundings. `None` from
    /// `known` leaves that side free.
    fn membrane(&self, known: &dyn Fn(i64, i64) -> Option<Rgb>) -> Vec<Rgb> {
        let mut fixed = vec![([0.0; 3], 0.0); self.pixels.len()];
        for &(i, x, y) in &self.outer {
            if let Some(v) = known(x, y) {
                let (sum, count) = &mut fixed[i as usize];
                add(sum, v);
                *count += 1.0;
            }
        }

        // Tone creeps in from the rim by about a pixel per sweep. A deep
        // hole is solved at half size first, so only detail is left to do.
        let (mut value, omega, sweeps) = if self.depth > DEEP {
            (self.half_size_membrane(known), 1.5, 40)
        } else {
            // The best factor for a square of the hole's width.
            let span = self.width() + 1.0;
            let omega = 2.0 / (1.0 + (std::f32::consts::PI / span).sin());
            (self.first_guess(&fixed), omega, 40 + 3 * self.depth)
        };
        // Successive over-relaxation.
        for _ in 0..sweeps {
            let mut change = 0f32;
            for i in 0..value.len() {
                let (mut sum, mut count) = fixed[i];
                for j in self.inner[i].into_iter().flatten() {
                    add(&mut sum, value[j as usize]);
                    count += 1.0;
                }
                if count == 0.0 {
                    continue;
                }
                for c in 0..3 {
                    let step = omega * (sum[c] / count - value[i][c]);
                    value[i][c] += step;
                    change = change.max(step.abs());
                }
            }
            if change < 1e-5 {
                break;
            }
        }
        value
    }

    /// The average of what lies further out, layer by layer.
    fn first_guess(&self, fixed: &[(Rgb, f32)]) -> Vec<Rgb> {
        let mut value = vec![[0.0; 3]; fixed.len()];
        let mut set = vec![false; fixed.len()];
        for &i in &self.inwards {
            let i = i as usize;
            let (mut sum, mut count) = fixed[i];
            for j in self.inner[i].into_iter().flatten() {
                if set[j as usize] {
                    add(&mut sum, value[j as usize]);
                    count += 1.0;
                }
            }
            if count > 0.0 {
                value[i] = sum.map(|s| s / count);
                set[i] = true;
            }
        }
        value
    }

    /// The membrane solved on 2x2 blocks. A block with any film in it is
    /// held at that film's mean, so even a rim one pixel wide survives.
    fn half_size_membrane(&self, known: &dyn Fn(i64, i64) -> Option<Rgb>) -> Vec<Rgb> {
        let film_in_block = |x: i64, y: i64| {
            let (mut sum, mut n) = ([0.0; 3], 0.0);
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let (x, y) = (2 * x + dx, 2 * y + dy);
                // A donor has film where the hole is too. It is not the rim.
                if self.contains(x, y) {
                    continue;
                }
                if let Some(v) = known(x, y) {
                    add(&mut sum, v);
                    n += 1.0;
                }
            }
            (n > 0.0).then(|| sum.map(|s| s / n))
        };
        let half = |&(x, y): &(u32, u32)| (x / 2, y / 2);
        let mut blocks: Vec<(u32, u32)> = self.pixels.iter().map(half).collect();
        blocks.sort_unstable_by_key(|&(x, y)| (y, x));
        blocks.dedup();
        blocks.retain(|&(x, y)| film_in_block(x as i64, y as i64).is_none());
        let (width, height) = self.image_size;
        let hole = Hole::new(blocks, (width.div_ceil(2), height.div_ceil(2)));
        let value = hole.membrane(&film_in_block);
        self.pixels
            .iter()
            .map(|p| {
                let (x, y) = half(p);
                match hole.find(x as i64, y as i64) {
                    Some(i) => value[i],
                    None => film_in_block(x as i64, y as i64).unwrap_or_default(),
                }
            })
            .collect()
    }
}

/// Grain for every pixel of `hole` from the best donor near it, and how well
/// that donor fits. One offset serves all channels, so neutral film stays
/// neutral and colour grain keeps its correlation.
fn donor_grain(hole: &Hole, width: f32, src: Source) -> (Vec<Rgb>, f32) {
    let sigma = grain_around(&hole.outer, src);
    let noise: f32 = sigma.iter().map(|s| 2.0 * (s * s).max(NOISE_FLOOR)).sum();
    let Some((mismatch, dx, dy)) = best_donor(hole, width, noise, src) else {
        return (vec![[0.0; 3]; hole.pixels.len()], f32::INFINITY);
    };
    let base = hole.membrane(&|x, y| src.clean(x + dx, y + dy));
    let mut grain: Vec<Rgb> = hole
        .pixels
        .iter()
        .zip(base)
        .map(|(&(x, y), base)| {
            let v = src.clean(x as i64 + dx, y as i64 + dy).unwrap_or(base);
            std::array::from_fn(|c| v[c] - base[c])
        })
        .collect();
    // A patch of few grains happens to be lighter or darker overall. That
    // would shift the tone, so it goes, unless it is too much for chance and
    // must be something in the picture. Chance shrinks with the patch.
    let n = grain.len() as f32;
    let mut mean = [0.0; 3];
    for g in &grain {
        add(&mut mean, *g);
    }
    let mean = mean.map(|m| m / n);
    let by_chance = noise / 2.0 * GRAIN_AREA / n;
    if mean.iter().map(|m| m * m).sum::<f32>() < 2.0 * by_chance {
        for g in &mut grain {
            add(g, mean.map(|m| -m));
        }
    }
    if mismatch > GOOD_MATCH {
        for g in &mut grain {
            for c in 0..3 {
                g[c] = g[c].clamp(-GRAIN_LIMIT * sigma[c], GRAIN_LIMIT * sigma[c]);
            }
        }
    }
    (grain, mismatch)
}

/// Pixels in a coarse grain, 5 px across.
const GRAIN_AREA: f32 = 25.0;

/// Mismatch of a donor that has no rim to compare: not to be trusted.
const UNPROVEN: f32 = 1e6;

/// Variance of one 8-bit level. Rim differences below it cannot be seen,
/// however clean the film.
const NOISE_FLOOR: f32 = 1.5e-5;

/// Offsets worth trying for a hole `width` px across, nearest first.
pub fn donor_offsets(width: f32) -> impl Iterator<Item = (i64, i64)> {
    DONOR_RADII.into_iter().flat_map(move |radius| {
        let r = (radius * width).max(3.0);
        (0..DONOR_ANGLES).map(move |k| {
            let angle = k as f32 / DONOR_ANGLES as f32 * std::f32::consts::TAU;
            (
                (r * angle.cos()).round() as i64,
                (r * angle.sin()).round() as i64,
            )
        })
    })
}

/// Variance of `values` around their mean, summed over the channels. In
/// f64, because it is a small difference between large sums.
pub fn variance(values: impl Iterator<Item = Rgb>) -> f32 {
    let (mut sum, mut squares, mut n) = ([0f64; 3], 0f64, 0f64);
    for v in values {
        for c in 0..3 {
            sum[c] += v[c] as f64;
            squares += (v[c] as f64).powi(2);
        }
        n += 1.0;
    }
    (squares / n - sum.iter().map(|s| (s / n).powi(2)).sum::<f64>()).max(0.0) as f32
}

fn best_donor(hole: &Hole, width: f32, noise: f32, src: Source) -> Option<(f32, i64, i64)> {
    let rim: Vec<(i64, i64, Rgb)> = hole
        .outer
        .iter()
        .filter_map(|&(_, x, y)| src.clean(x, y).map(|v| (x, y, v)))
        .collect();
    let score = |dx: i64, dy: i64| -> Option<(f32, f32)> {
        let clear = hole
            .outer
            .iter()
            .all(|&(_, x, y)| src.is_clean(x + dx, y + dy))
            && hole
                .pixels
                .iter()
                .all(|&(x, y)| src.is_clean(x as i64 + dx, y as i64 + dy));
        if !clear {
            return None;
        }
        let distance = (dx as f32).hypot(dy as f32) / width;
        // The membranes absorb a constant difference in tone, so only its
        // variation along the rim counts as a mismatch.
        let (mut sum, mut squares) = ([0f32; 3], 0f32);
        for &(x, y, want) in &rim {
            let got = src.clean(x + dx, y + dy)?;
            for c in 0..3 {
                let d = got[c] - want[c];
                sum[c] += d;
                squares += d * d;
            }
        }
        if rim.is_empty() {
            // Deep inside a large hole nothing vouches for the donor.
            return Some((distance, UNPROVEN));
        }
        let n = rim.len() as f32;
        let bias: f32 = sum.iter().map(|s| (s / n) * (s / n)).sum();
        let mismatch = (squares / n - bias).max(0.0) / noise;
        // Flat film differs least from any rim, so on mismatch alone a
        // clipped highlight would beat real grain. Less than half the
        // variance of the grain, which `noise` counts twice, is no chance.
        let donor_variance = variance(
            rim.iter()
                .filter_map(|&(x, y, _)| src.clean(x + dx, y + dy)),
        );
        let too_flat = (noise / 4.0 - donor_variance).max(0.0) / noise;
        let score = mismatch + 4.0 * too_flat + 0.05 * distance + 0.02 * bias / noise;
        Some((score, mismatch))
    };

    let mut found: Vec<(f32, f32, i64, i64)> = donor_offsets(width)
        .filter_map(|(dx, dy)| score(dx, dy).map(|(s, m)| (s, m, dx, dy)))
        .collect();
    found.sort_by(|a, b| a.0.total_cmp(&b.0));
    found.truncate(DONORS_REFINED);
    for best in &mut found {
        for step in [2i64, 1] {
            loop {
                let (_, _, dx, dy) = *best;
                let mut moved = false;
                for (sx, sy) in [
                    (-1, 0),
                    (1, 0),
                    (0, -1),
                    (0, 1),
                    (-1, -1),
                    (1, 1),
                    (-1, 1),
                    (1, -1),
                ] {
                    let (nx, ny) = (dx + sx * step, dy + sy * step);
                    if let Some((s, m)) = score(nx, ny) {
                        if s < best.0 {
                            *best = (s, m, nx, ny);
                            moved = true;
                        }
                    }
                }
                if !moved {
                    break;
                }
            }
        }
    }
    found
        .into_iter()
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, m, dx, dy)| (m, dx, dy))
}
