//! Measures film grain, and tops up the grain of a model's fill with real
//! grain from nearby.

use std::collections::BTreeMap;

use crate::source::{add, Rgb, Source};
use crate::texture::{donor_offsets, in_row_order, Hole};
use crate::Defect;

/// Half the side of the box whose mean separates grain from tone.
const GRAIN_BOX: i64 = 6;
/// Enough pixels for a stable estimate, however large the defect.
const GRAIN_SAMPLES: usize = 1000;
/// Largest departure from the local tone that still passes for grain, in
/// standard deviations.
pub const GRAIN_LIMIT: f32 = 3.0;
/// Each square of this many pixels gets its own donor.
const CELL: u32 = 64;

/// Brings a model's fill up to the grain of the film around it. Models draw
/// some texture of their own, so only the missing part is added. `fill` runs
/// parallel to the defect's pixels in row order.
pub fn add_missing_grain(fill: &mut [Rgb], defect: &Defect, src: Source) {
    let hole = Hole::new(in_row_order(defect), src.size());
    // Models tint neutral film slightly. Around black and white, undo it.
    let neutral = |v: Rgb| v[0] == v[1] && v[1] == v[2];
    if hole
        .outer
        .iter()
        .all(|&(_, x, y)| src.clean(x, y).is_none_or(neutral))
    {
        for v in fill.iter_mut() {
            *v = [v.iter().sum::<f32>() / 3.0; 3];
        }
    }
    let want = grain_around(&hole.outer, src);

    let mut cells: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();
    for (i, &(x, y)) in hole.pixels.iter().enumerate() {
        cells.entry((y / CELL, x / CELL)).or_default().push(i);
    }
    let mut grain = vec![[0.0; 3]; fill.len()];
    for members in cells.into_values() {
        let part: Vec<(i64, i64)> = members.iter().map(|&i| signed(hole.pixels[i])).collect();
        let Some((dx, dy)) = flattest_donor(&part, hole.width(), src) else {
            continue;
        };
        for (&i, &(x, y)) in members.iter().zip(&part) {
            let deviation = deviation(x + dx, y + dy, |x, y| src.clean(x, y));
            grain[i] = deviation.unwrap_or_default();
        }
    }

    let spots: Vec<(i64, i64)> = hole.pixels.iter().map(|&p| signed(p)).collect();
    let strength = |values: &[Rgb]| {
        grain_strength(&spots, |x, y| {
            spots
                .binary_search_by_key(&(y, x), |&(sx, sy)| (sy, sx))
                .ok()
                .map(|i| values[i])
        })
    };
    let (have, donor) = (strength(fill), strength(&grain));
    for c in 0..3 {
        let missing = (want[c].powi(2) - have[c].powi(2)).max(0.0).sqrt();
        let scale = missing / donor[c].max(1e-6);
        let limit = GRAIN_LIMIT * missing;
        for (v, g) in fill.iter_mut().zip(&grain) {
            v[c] += (g[c] * scale).clamp(-limit, limit);
        }
    }
}

fn signed((x, y): (u32, u32)) -> (i64, i64) {
    (x as i64, y as i64)
}

/// The offset near `part` with the least picture in it. The model has drawn
/// the picture already, so unlike a texture donor this one must bring none.
fn flattest_donor(part: &[(i64, i64)], width: f32, src: Source) -> Option<(i64, i64)> {
    let mut best: Option<(f32, (i64, i64))> = None;
    for (dx, dy) in donor_offsets(width) {
        if !part.iter().all(|&(x, y)| src.is_clean(x + dx, y + dy)) {
            continue;
        }
        let (mut sum, mut squares, mut n) = ([0.0; 3], 0.0, 0.0);
        for &(x, y) in part.iter().step_by(part.len() / GRAIN_SAMPLES + 1) {
            let v = src.clean(x + dx, y + dy)?;
            add(&mut sum, v);
            squares += v.iter().map(|v| v * v).sum::<f32>();
            n += 1.0;
        }
        let spread = squares / n - sum.iter().map(|s| (s / n) * (s / n)).sum::<f32>();
        if best.is_none_or(|(least, _)| spread < least) {
            best = Some((spread, (dx, dy)));
        }
    }
    best.map(|(_, offset)| offset)
}

/// Strength of the grain in the clean film 5 to 15 px away from the rim of a
/// hole, given as `Hole::outer`.
pub fn grain_around(rim: &[(u32, i64, i64)], src: Source) -> Rgb {
    let directions = (-1..=1).flat_map(|dy| (-1..=1).map(move |dx| (dx, dy)));
    let steps: Vec<(i64, i64)> = directions
        .filter(|&step| step != (0, 0))
        .flat_map(|(dx, dy)| [5, 10, 15].map(|r| (dx * r, dy * r)))
        .collect();
    let spots: Vec<(i64, i64)> = rim
        .iter()
        .step_by(rim.len() / 100 + 1)
        .flat_map(|&(_, x, y)| steps.iter().map(move |(dx, dy)| (x + dx, y + dy)))
        .filter(|&(x, y)| src.is_clean(x, y))
        .collect();
    grain_strength(&spots, |x, y| src.clean(x, y))
}

/// Grain strength of `field` at `spots`: the median deviation from the local
/// mean, scaled to a standard deviation. The median keeps an edge in the
/// picture from passing for grain.
fn grain_strength(spots: &[(i64, i64)], field: impl Fn(i64, i64) -> Option<Rgb>) -> Rgb {
    let mut found: [Vec<f32>; 3] = Default::default();
    for &(x, y) in spots.iter().step_by(spots.len() / GRAIN_SAMPLES + 1) {
        for (all, d) in found
            .iter_mut()
            .zip(deviation(x, y, &field).unwrap_or_default())
        {
            all.push(d.abs());
        }
    }
    found.map(|mut d| {
        if d.is_empty() {
            return 0.0;
        }
        let middle = d.len() / 2;
        *d.select_nth_unstable_by(middle, f32::total_cmp).1 * 1.4826
    })
}

/// How far `field` at (x, y) is from its mean over the box around it.
fn deviation(x: i64, y: i64, field: impl Fn(i64, i64) -> Option<Rgb>) -> Option<Rgb> {
    let centre = field(x, y)?;
    let (mut sum, mut n) = ([0.0; 3], 0.0);
    for sy in y - GRAIN_BOX..=y + GRAIN_BOX {
        for sx in x - GRAIN_BOX..=x + GRAIN_BOX {
            if let Some(v) = field(sx, sy) {
                add(&mut sum, v);
                n += 1.0;
            }
        }
    }
    Some(std::array::from_fn(|c| centre[c] - sum[c] / n))
}
