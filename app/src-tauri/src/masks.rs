//! Manual heal-brush strokes: vector data (image-pixel coordinates), only
//! rasterized onto a mask at heal or export time. Strokes stay resolution-
//! independent, sidecar-friendly, and trivially undoable; the operator's
//! painted pixels are exactly what heals (no dilation on manual strokes).

use serde::{Deserialize, Serialize};

pub const MAX_STROKES: usize = 512;
pub const MAX_POINTS_PER_STROKE: usize = 4096;
pub const MIN_RADIUS: f32 = 1.0;
pub const MAX_RADIUS: f32 = 512.0;
const MAX_COORD: f32 = 1e7;

/// Ceiling on rasterization work, in units of about one pixel test (see
/// `segment_work`). The longest strokes the app records, all 512 of them, stay
/// just below it with a 24 px brush. Strokes also come from sidecars other
/// people wrote, and without a ceiling a crafted one could keep the only
/// worker busy for hours.
const MAX_RASTER_WORK: u64 = 2_000_000_000;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Stroke {
    pub erase: bool,
    pub radius: f32,
    pub points: Vec<[f32; 2]>,
    /// `points` are opposite corners of boxes, two by two, instead of a line:
    /// one stroke that removes many detected marks at once. `radius` means
    /// nothing then. Left out when false, so strokes from before there were
    /// boxes keep the provenance of their heals.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub boxes: bool,
    /// For a stroke of boxes, one number for each: 0, or else it is not a box
    /// but a line from corner to corner, this many pixels thick either side.
    /// A long slanted mark is removed with one, because its box is mostly
    /// picture. Empty when all are boxes, for the same reason as above.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub radii: Vec<f32>,
}

/// Boundary validation for stroke lists arriving over IPC or loaded from a
/// sidecar. Coordinates may exceed the image (drags can exit the canvas);
/// the rasterizer clamps. Non-finite values and absurd magnitudes are not
/// drawing, they are malformed input.
pub fn validate_strokes(strokes: &[Stroke]) -> Result<(), String> {
    if strokes.len() > MAX_STROKES {
        return Err(format!(
            "too many strokes ({} > {MAX_STROKES})",
            strokes.len()
        ));
    }
    for s in strokes {
        if !s.radius.is_finite() || !(MIN_RADIUS..=MAX_RADIUS).contains(&s.radius) {
            return Err(format!("stroke radius {} out of range", s.radius));
        }
        if s.points.is_empty() || s.points.len() > MAX_POINTS_PER_STROKE {
            return Err(format!(
                "stroke point count {} out of range",
                s.points.len()
            ));
        }
        if s.boxes && s.points.len() % 2 != 0 {
            return Err("a box is missing a corner".to_string());
        }
        if !s.radii.is_empty() && !(s.boxes && s.radii.len() * 2 == s.points.len()) {
            return Err("line widths do not match the boxes".to_string());
        }
        if !s.radii.iter().all(|r| (0.0..=MAX_RADIUS).contains(r)) {
            return Err("line width out of range".to_string());
        }
        for p in &s.points {
            if !p[0].is_finite()
                || !p[1].is_finite()
                || p[0].abs() > MAX_COORD
                || p[1].abs() > MAX_COORD
            {
                return Err("stroke coordinate out of range".to_string());
            }
        }
    }
    Ok(())
}

/// The one place mask composition order is defined: detector probs
/// thresholded, dilated (model masks under-cover; see fd_heal::dilate),
/// then manual strokes in chronological order, undilated.
pub fn compose_heal_mask(
    probs_mask: Vec<bool>,
    width: u32,
    height: u32,
    dilate_radius: u32,
    strokes: &[Stroke],
) -> Result<Vec<bool>, String> {
    let mut mask = fd_heal::dilate(&probs_mask, width, height, dilate_radius);
    apply_strokes(&mut mask, width, height, strokes)?;
    Ok(mask)
}

/// Rasterizes strokes onto `mask` in order. Paint sets pixels; erase clears
/// them -- including pixels the detector set, which is the point of `e`.
/// All strokes or an error: a dropped erase stroke would heal away detail the
/// operator protected.
fn apply_strokes(
    mask: &mut [bool],
    width: u32,
    height: u32,
    strokes: &[Stroke],
) -> Result<(), String> {
    if mask.len() != width as usize * height as usize {
        return Err("brush strokes do not fit the image".to_string());
    }
    if mask.is_empty() {
        return Ok(()); // no pixels to paint
    }

    // Before touching a pixel, so refusing costs next to nothing.
    let mut work: u64 = 0;
    for s in strokes {
        for part in parts(s) {
            work = work.saturating_add(match part {
                Part::Box(a, b) => {
                    let (columns, rows) = box_pixels(a, b, width, height);
                    (rows.len() * (8 + columns.len() / 64)) as u64
                }
                Part::Line(a, b, radius) => segment_work(a, b, radius, width, height),
            });
            if work > MAX_RASTER_WORK {
                return Err("too many large brush strokes to apply".to_string());
            }
        }
    }

    for s in strokes {
        for part in parts(s) {
            match part {
                Part::Box(a, b) => {
                    let (columns, rows) = box_pixels(a, b, width, height);
                    for y in rows {
                        mask[y * width as usize..][columns.clone()].fill(!s.erase);
                    }
                }
                Part::Line(a, b, radius) => {
                    stamp_capsule(mask, width, height, a, b, radius, !s.erase);
                }
            }
        }
    }
    Ok(())
}

/// Where something of a detected mark still heals: the pixels that no erase
/// stroke covers, and those within `reach` of one, which is how far healing
/// goes beyond a mark. Painted strokes do not count: what they add is not a
/// detected mark. None when nothing is erased.
pub fn not_erased(
    width: u32,
    height: u32,
    reach: u32,
    strokes: &[Stroke],
) -> Result<Option<Vec<bool>>, String> {
    let erases: Vec<Stroke> = strokes.iter().filter(|s| s.erase).cloned().collect();
    if erases.is_empty() {
        return Ok(None);
    }
    let mut left = vec![true; width as usize * height as usize];
    apply_strokes(&mut left, width, height, &erases)?;
    Ok(Some(fd_heal::dilate(&left, width, height, reach)))
}

/// One shape of a stroke.
enum Part {
    /// Opposite corners.
    Box([f32; 2], [f32; 2]),
    /// Both ends, and half the thickness.
    Line([f32; 2], [f32; 2], f32),
}

/// The stroke's boxes, or its line segments; a single-point dab is a segment
/// from the point to itself.
fn parts(s: &Stroke) -> impl Iterator<Item = Part> + '_ {
    let ends = if s.points.len() == 1 { 0 } else { 1 };
    let step = if s.boxes { 2 } else { 1 };
    s.points
        .iter()
        .zip(&s.points[ends..])
        .step_by(step)
        .enumerate()
        .map(|(i, (&a, &b))| match s.radii.get(i) {
            Some(&radius) if radius > 0.0 => Part::Line(a, b, radius),
            _ if s.boxes => Part::Box(a, b),
            _ => Part::Line(a, b, s.radius),
        })
}

/// The columns and rows whose pixel centres lie in the box with corners `a`
/// and `b`.
fn box_pixels(
    a: [f32; 2],
    b: [f32; 2],
    width: u32,
    height: u32,
) -> (std::ops::Range<usize>, std::ops::Range<usize>) {
    let range = |a: f32, b: f32, size: u32| {
        let first = |edge: f32| (edge - 0.5).ceil().clamp(0.0, size as f32) as usize;
        first(a.min(b))..first(a.max(b))
    };
    (range(a[0], b[0], width), range(a[1], b[1], height))
}

/// Upper estimate of what `stamp_capsule` does for a segment: some arithmetic
/// per row, plain fills inside, and one pixel test for each pixel too close
/// to the edge to call.
fn segment_work(a: [f32; 2], b: [f32; 2], radius: f32, width: u32, height: u32) -> u64 {
    let (x0, x1, y0, y1) = clamped_bbox(a, b, radius, width, height);
    let (cols, rows) = ((x1 - x0 + 1) as u64, (y1 - y0 + 1) as u64);
    let band = (4.0 * edge_slack(a, b, radius, width, height)) as u64 + 4;
    let area = cols * rows;
    rows * 8 + area / 64 + area.min((cols + rows) * band)
}

/// The segment's bbox (x0, x1, y0, y1), inclusive and clamped to the image.
/// Used both to estimate the work and to do it, so the two never drift.
fn clamped_bbox(
    a: [f32; 2],
    b: [f32; 2],
    radius: f32,
    width: u32,
    height: u32,
) -> (usize, usize, usize, usize) {
    let (w, h) = (width as f32, height as f32);
    let x0 = (a[0].min(b[0]) - radius).floor().clamp(0.0, w - 1.0) as usize;
    let x1 = (a[0].max(b[0]) + radius).ceil().clamp(0.0, w - 1.0) as usize;
    let y0 = (a[1].min(b[1]) - radius).floor().clamp(0.0, h - 1.0) as usize;
    let y1 = (a[1].max(b[1]) + radius).ceil().clamp(0.0, h - 1.0) as usize;
    (x0, x1, y0, y1)
}

/// How far, in pixels, f32 rounding in `covers` can move the edge it sees
/// from where it really is: a few dozen rounding steps at the size of the
/// numbers involved.
fn edge_slack(a: [f32; 2], b: [f32; 2], radius: f32, width: u32, height: u32) -> f64 {
    let largest = a[0].abs().max(a[1].abs()).max(b[0].abs()).max(b[1].abs());
    (largest as f64 + radius as f64 + width as f64 + height as f64) * 4e-6
}

/// Whether the centre of pixel (x, y) is within `radius` of segment ab. This
/// decides what a stroke covers, to the pixel: cached heals and recorded
/// exports were made with it, so any other answer needs a new
/// `cache::HEAL_ALGO_VERSION`.
fn covers(a: [f32; 2], b: [f32; 2], radius: f32, x: usize, y: usize) -> bool {
    let ab = [b[0] - a[0], b[1] - a[1]];
    let ab_len_sq = ab[0] * ab[0] + ab[1] * ab[1];
    let ap = [x as f32 + 0.5 - a[0], y as f32 + 0.5 - a[1]];
    let t = if ab_len_sq > 0.0 {
        ((ap[0] * ab[0] + ap[1] * ab[1]) / ab_len_sq).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let dx = ap[0] - t * ab[0];
    let dy = ap[1] - t * ab[1];
    dx * dx + dy * dy <= radius * radius
}

/// The x range within `radius` of segment ab at height `cy`. A capsule is
/// convex, so there is at most one. None when the row misses it.
fn row_span(a: [f64; 2], b: [f64; 2], radius: f64, cy: f64) -> Option<(f64, f64)> {
    if radius < 0.0 {
        return None;
    }
    let mut span: Option<(f64, f64)> = None;
    let mut add = |lo: f64, hi: f64| {
        if lo <= hi {
            let (l, h) = span.unwrap_or((lo, hi));
            span = Some((l.min(lo), h.max(hi)));
        }
    };
    // The round ends.
    for p in [a, b] {
        let half_sq = radius * radius - (cy - p[1]) * (cy - p[1]);
        if half_sq >= 0.0 {
            add(p[0] - half_sq.sqrt(), p[0] + half_sq.sqrt());
        }
    }
    // The straight part between them: alongside the segment, and no further
    // than `radius` from its line. Both are limits on c + k * (x - ax).
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let len_sq = dx * dx + dy * dy;
    if len_sq > 0.0 {
        let reach = radius * len_sq.sqrt();
        let ry = cy - a[1];
        let (mut lo, mut hi) = (f64::NEG_INFINITY, f64::INFINITY);
        for (c, k, min, max) in [(ry * dy, dx, 0.0, len_sq), (-ry * dx, dy, -reach, reach)] {
            if k != 0.0 {
                let (p, q) = ((min - c) / k, (max - c) / k);
                lo = lo.max(p.min(q));
                hi = hi.min(p.max(q));
            } else if c < min || c > max {
                return span;
            }
        }
        add(a[0] + lo, a[0] + hi);
    }
    span
}

/// Sets every pixel `covers` says yes to, asking it only near the edge: a
/// large brush covers a million pixels per segment, and nearly all of them
/// are plainly inside.
fn stamp_capsule(
    mask: &mut [bool],
    width: u32,
    height: u32,
    a: [f32; 2],
    b: [f32; 2],
    radius: f32,
    value: bool,
) {
    let (x0, x1, y0, y1) = clamped_bbox(a, b, radius, width, height);
    let slack = edge_slack(a, b, radius, width, height);
    let wide = |p: [f32; 2]| [p[0] as f64, p[1] as f64];
    for y in y0..=y1 {
        let row = &mut mask[y * width as usize..][..width as usize];
        // First and one-past-last pixel whose centre lies in the span.
        let pixels = |radius: f64| {
            let (lo, hi) = row_span(wide(a), wide(b), radius, y as f64 + 0.5)?;
            let first = (lo - 0.5).ceil().clamp(x0 as f64, x1 as f64 + 1.0) as usize;
            let end = ((hi - 0.5).floor() + 1.0).clamp(first as f64, x1 as f64 + 1.0) as usize;
            Some((first, end))
        };
        let Some((outer, outer_end)) = pixels(radius as f64 + slack) else {
            continue;
        };
        let (inner, inner_end) = pixels(radius as f64 - slack).unwrap_or((outer_end, outer_end));
        row[inner..inner_end].fill(value);
        for x in (outer..inner).chain(inner_end..outer_end) {
            if covers(a, b, radius, x, y) {
                row[x] = value;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dab(x: f32, y: f32, radius: f32, erase: bool) -> Stroke {
        Stroke {
            erase,
            radius,
            points: vec![[x, y]],
            boxes: false,
            radii: vec![],
        }
    }

    #[test]
    fn compose_paints_beyond_detection_and_erase_protects() {
        let (w, h) = (32u32, 32u32);
        let mut probs_mask = vec![false; (w * h) as usize];
        probs_mask[(10 * w + 10) as usize] = true; // one detected pixel
        let strokes = vec![
            Stroke {
                erase: false,
                radius: 2.0,
                points: vec![[25.0, 25.0]],
                boxes: false,
                radii: vec![],
            },
            Stroke {
                erase: true,
                radius: 4.0,
                points: vec![[10.0, 10.0]],
                boxes: false,
                radii: vec![],
            },
        ];
        let mask = compose_heal_mask(probs_mask, w, h, 2, &strokes).unwrap();
        assert!(mask[(25 * w + 25) as usize]); // painted region heals
        assert!(!mask[(10 * w + 10) as usize]); // erased detection protected
                                                // the erase covered the dilated ring too (radius 4 > dilate 2)
        assert!(!mask[(10 * w + 12) as usize]);
    }

    #[test]
    fn dab_fills_a_disc() {
        let mut mask = vec![false; 32 * 32];
        apply_strokes(&mut mask, 32, 32, &[dab(16.0, 16.0, 5.0, false)]).unwrap();
        let count = mask.iter().filter(|&&b| b).count();
        // area of a radius-5 disc is ~78.5; rasterized count is close
        assert!((70..=90).contains(&count), "disc had {count} px");
        assert!(mask[16 * 32 + 16]); // center set
        assert!(!mask[0]); // far corner untouched
    }

    #[test]
    fn segment_fills_a_capsule_not_two_discs() {
        let mut mask = vec![false; 64 * 16];
        let stroke = Stroke {
            erase: false,
            radius: 3.0,
            points: vec![[10.0, 8.0], [50.0, 8.0]],
            boxes: false,
            radii: vec![],
        };
        apply_strokes(&mut mask, 64, 16, &[stroke]).unwrap();
        // midpoint between the two points must be covered
        assert!(mask[8 * 64 + 30]);
    }

    #[test]
    fn erase_wins_when_later() {
        let mut mask = vec![false; 32 * 32];
        let paint = dab(16.0, 16.0, 6.0, false);
        let erase = Stroke {
            erase: true,
            radius: 3.0,
            points: vec![[16.0, 16.0]],
            boxes: false,
            radii: vec![],
        };
        apply_strokes(&mut mask, 32, 32, &[paint.clone(), erase.clone()]).unwrap();
        assert!(!mask[16 * 32 + 16]); // center erased
        assert!(mask[16 * 32 + 21]); // ring outside erase radius still painted

        // order flipped: paint over erase wins
        let mut mask2 = vec![false; 32 * 32];
        apply_strokes(&mut mask2, 32, 32, &[erase, paint]).unwrap();
        assert!(mask2[16 * 32 + 16]);
    }

    #[test]
    fn erase_removes_preexisting_mask() {
        // the detector-mask case: erase must clear pixels it never painted
        let mut mask = vec![true; 16 * 16];
        apply_strokes(&mut mask, 16, 16, &[dab(8.0, 8.0, 2.0, true)]).unwrap();
        assert!(!mask[8 * 16 + 8]);
        assert!(mask[0]);
    }

    #[test]
    fn out_of_bounds_points_clamp_instead_of_panicking() {
        let mut mask = vec![false; 8 * 8];
        let stroke = Stroke {
            erase: false,
            radius: 4.0,
            points: vec![[-3.0, -3.0], [12.0, 12.0]],
            boxes: false,
            radii: vec![],
        };
        apply_strokes(&mut mask, 8, 8, &[stroke]).unwrap();
        assert!(mask[0]); // corner covered by the capsule passing through
    }

    #[test]
    fn validation_rejects_bad_strokes() {
        assert!(validate_strokes(&[dab(1.0, 1.0, 5.0, false)]).is_ok());
        assert!(validate_strokes(&[dab(1.0, 1.0, 0.2, false)]).is_err()); // radius too small
        assert!(validate_strokes(&[dab(1.0, 1.0, 9999.0, false)]).is_err()); // too large
        assert!(validate_strokes(&[dab(f32::NAN, 1.0, 5.0, false)]).is_err());
        assert!(validate_strokes(&[Stroke {
            erase: false,
            radius: 5.0,
            points: vec![],
            boxes: false,
            radii: vec![],
        }])
        .is_err()); // empty stroke
        let too_many: Vec<Stroke> = (0..MAX_STROKES + 1)
            .map(|_| dab(1.0, 1.0, 5.0, false))
            .collect();
        assert!(validate_strokes(&too_many).is_err());
    }

    fn boxes(corners: &[[f32; 2]], erase: bool) -> Stroke {
        Stroke {
            erase,
            radius: 1.0,
            points: corners.to_vec(),
            boxes: true,
            radii: vec![],
        }
    }

    #[test]
    fn boxes_cover_their_pixels_and_nothing_between_them() {
        // The second one is given from the other corner and sticks out.
        let erase = boxes(&[[2.0, 1.0], [5.0, 3.0], [20.0, 9.0], [14.0, 6.0]], true);
        let mut mask = vec![true; 16 * 8];
        apply_strokes(&mut mask, 16, 8, &[erase]).unwrap();
        let cleared: Vec<_> = (0..16 * 8).filter(|&i| !mask[i]).collect();
        let expected = [18, 19, 20, 34, 35, 36, 110, 111, 126, 127];
        assert_eq!(cleared, expected);
    }

    #[test]
    fn a_long_mark_is_erased_along_a_line_and_not_as_a_box() {
        let along = Stroke {
            radii: vec![2.0, 0.0],
            ..boxes(&[[4.0, 4.0], [60.0, 60.0], [40.0, 2.0], [50.0, 8.0]], true)
        };
        validate_strokes(std::slice::from_ref(&along)).unwrap();
        let mut mask = vec![true; 64 * 64];
        apply_strokes(&mut mask, 64, 64, &[along]).unwrap();
        let on = |x: usize, y: usize| mask[y * 64 + x];
        assert!(!on(5, 5) && !on(32, 32) && !on(59, 59));
        assert!(!on(41, 3) && !on(49, 7), "the box beside it");
        assert!(on(32, 40) && on(10, 50), "inside the line's box");
    }

    #[test]
    fn what_is_left_of_a_mark_includes_the_rim_that_heals() {
        assert_eq!(not_erased(8, 8, 2, &[dab(4.0, 4.0, 3.0, false)]), Ok(None));
        // Columns 0 to 5 are erased; 6 is not, and heals 2 px further.
        let left = not_erased(8, 1, 2, &[boxes(&[[0.0, 0.0], [6.0, 1.0]], true)]);
        let expected = [false, false, false, false, true, true, true, true];
        assert_eq!(left.unwrap().unwrap(), expected);
        // Painting over an erased mark does not bring its outline back.
        let strokes = [dab(4.0, 4.0, 30.0, true), dab(4.0, 4.0, 30.0, false)];
        assert_eq!(not_erased(8, 8, 2, &strokes), Ok(Some(vec![false; 64])));
    }

    #[test]
    fn line_widths_are_checked() {
        let with = |radii: &[f32]| Stroke {
            radii: radii.to_vec(),
            ..boxes(&[[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]], true)
        };
        assert!(validate_strokes(&[with(&[0.0, MAX_RADIUS])]).is_ok());
        for bad in [
            &[1.0][..],
            &[1.0; 3],
            &[1.0, -1.0],
            &[1.0, f32::NAN],
            &[1.0, MAX_RADIUS + 1.0],
        ] {
            assert!(validate_strokes(&[with(bad)]).is_err(), "{bad:?}");
        }
        let line = Stroke {
            radii: vec![1.0],
            points: vec![[1.0, 1.0], [2.0, 2.0]],
            ..dab(0.0, 0.0, 5.0, true)
        };
        assert!(validate_strokes(&[line]).is_err(), "not a stroke of boxes");
    }

    #[test]
    fn a_bomb_of_lines_is_refused() {
        let corners = [[0.0, 0.0], [4096.0, 1024.0]].repeat(MAX_POINTS_PER_STROKE / 2);
        let lines = Stroke {
            radii: vec![MAX_RADIUS; MAX_POINTS_PER_STROKE / 2],
            ..boxes(&corners, true)
        };
        let bomb = vec![lines; MAX_STROKES];
        validate_strokes(&bomb).unwrap();
        assert!(not_erased(4096, 1024, 2, &bomb).is_err());
    }

    #[test]
    fn a_box_needs_both_corners() {
        assert!(validate_strokes(&[boxes(&[[1.0, 1.0], [2.0, 2.0]], true)]).is_ok());
        assert!(validate_strokes(&[boxes(&[[1.0, 1.0]; 3], true)]).is_err());
    }

    #[test]
    fn a_box_bomb_is_refused() {
        let corners = [[0.0, 0.0], [60_000.0, 60_000.0]].repeat(MAX_POINTS_PER_STROKE / 2);
        let bomb = vec![boxes(&corners, true); MAX_STROKES];
        validate_strokes(&bomb).unwrap();
        let mut mask = vec![false; 4096 * 1024];
        assert!(apply_strokes(&mut mask, 4096, 1024, &bomb).is_err());
    }

    #[test]
    fn only_a_box_stroke_says_so_in_the_sidecar() {
        // Provenance hashes this text; see `cache::heal_provenance`.
        let line = serde_json::to_string(&dab(1.0, 2.0, 5.0, true)).unwrap();
        assert_eq!(line, r#"{"erase":true,"radius":5.0,"points":[[1.0,2.0]]}"#);
        assert_eq!(
            serde_json::from_str::<Stroke>(&line).unwrap(),
            dab(1.0, 2.0, 5.0, true)
        );
        let boxed = serde_json::to_string(&boxes(&[[1.0, 1.0]; 2], true)).unwrap();
        assert!(boxed.ends_with(r#""boxes":true}"#));
    }

    #[test]
    fn zero_dimensions_are_a_no_op() {
        // width == 0 case: empty mask
        let mut mask = vec![];
        apply_strokes(&mut mask, 0, 0, &[dab(1.0, 1.0, 4.0, false)]).unwrap();
        assert!(mask.is_empty());

        // 0 x 8 case: empty mask
        let mut mask = vec![];
        apply_strokes(&mut mask, 0, 8, &[dab(1.0, 1.0, 4.0, false)]).unwrap();
        assert!(mask.is_empty());
    }

    #[test]
    fn a_mask_of_another_size_is_an_error() {
        let mut mask = vec![false; 10];
        assert!(apply_strokes(&mut mask, 8, 8, &[dab(4.0, 4.0, 2.0, false)]).is_err());
    }

    #[test]
    fn a_stroke_bomb_is_an_error_not_a_silent_no_op() {
        // As many strokes and points as validation lets through, every
        // segment across the whole image at full size.
        let corner = MAX_RADIUS;
        let points = [[0.0, 0.0], [corner, corner]].repeat(MAX_POINTS_PER_STROKE / 2);
        let bomb = Stroke {
            erase: false,
            radius: MAX_RADIUS,
            points,
            boxes: false,
            radii: vec![],
        };
        let strokes = vec![bomb; MAX_STROKES];
        validate_strokes(&strokes).unwrap();
        let side = MAX_RADIUS as u32;
        let empty = vec![false; (side * side) as usize];
        assert!(compose_heal_mask(empty, side, side, 0, &strokes).is_err());
    }

    #[test]
    fn a_long_stroke_with_the_largest_brush_is_applied() {
        // One scribble across a 24 MP scan covers its area many times over;
        // a limit on that sum used to drop every stroke of the frame.
        let (w, h) = (6000u32, 4000u32);
        let points = (0..1000)
            .map(|i| [i as f32 * 6.0, 2000.0 + (i % 7) as f32])
            .collect();
        let stroke = Stroke {
            erase: false,
            radius: MAX_RADIUS,
            points,
            boxes: false,
            radii: vec![],
        };
        let empty = vec![false; (w * h) as usize];
        let mask = compose_heal_mask(empty, w, h, 0, &[stroke]).unwrap();
        assert!(mask[(2000 * w + 3000) as usize]);
    }

    /// Deterministic values in 0..1 (the usual LCG constants).
    fn random(seed: &mut u32) -> f32 {
        *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (*seed >> 8) as f32 / (1u32 << 24) as f32
    }

    /// The rasterizer before row spans, kept word for word as the reference.
    fn stamp_every_pixel(
        mask: &mut [bool],
        width: u32,
        (x0, x1, y0, y1): (usize, usize, usize, usize),
        a: [f32; 2],
        b: [f32; 2],
        radius: f32,
        value: bool,
    ) {
        let ab = [b[0] - a[0], b[1] - a[1]];
        let ab_len_sq = ab[0] * ab[0] + ab[1] * ab[1];
        let r_sq = radius * radius;
        for y in y0..=y1 {
            for x in x0..=x1 {
                let p = [x as f32 + 0.5, y as f32 + 0.5];
                let ap = [p[0] - a[0], p[1] - a[1]];
                let t = if ab_len_sq > 0.0 {
                    ((ap[0] * ab[0] + ap[1] * ab[1]) / ab_len_sq).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let dx = ap[0] - t * ab[0];
                let dy = ap[1] - t * ab[1];
                if dx * dx + dy * dy <= r_sq {
                    mask[y * width as usize + x] = value;
                }
            }
        }
    }

    /// Heals cached and exports recorded with the old rasterizer must still
    /// match, pixel for pixel.
    #[test]
    fn row_spans_equal_testing_every_pixel() {
        let mut seed = 7;
        let mut painted = 0usize;
        for case in 0..3000 {
            let w = 1 + (random(&mut seed) * 90.0) as u32;
            let h = 1 + (random(&mut seed) * 90.0) as u32;
            let strokes: Vec<Stroke> = (0..1 + case % 3)
                .map(|_| {
                    let mut near = || {
                        let p = [0, 1].map(|_| random(&mut seed) * 140.0 - 25.0);
                        // Half of them on pixel centres, where whole radii
                        // put other centres exactly on the edge.
                        if p[0] < 45.0 {
                            p.map(|c| c.floor() + 0.5)
                        } else {
                            p
                        }
                    };
                    let (a, b) = (near(), near());
                    // Segments through the image that end far outside it, up
                    // to where f32 rounds to whole pixels.
                    let far = |by: f32| [a[0] + (b[0] - a[0]) * by, a[1] + (b[1] - a[1]) * by];
                    let points = match case % 8 {
                        0 => vec![a],
                        1 => vec![a, a, b],
                        2 => vec![a, [b[0], a[1]], b],
                        3 => vec![a, [a[0] + b[0] * 1e-6, a[1] - b[1] * 1e-6]],
                        4 => vec![far(-30.0), far(200.0)],
                        5 => vec![far(-3000.0), far(5000.0)],
                        6 => vec![far(-60000.0), far(60000.0), a],
                        _ => vec![a, b, near()],
                    };
                    let size = random(&mut seed);
                    Stroke {
                        erase: random(&mut seed) < 0.3,
                        radius: match case % 5 {
                            0 | 1 => (size * 30.0).round().max(MIN_RADIUS),
                            2 => MIN_RADIUS + size * (MAX_RADIUS - MIN_RADIUS),
                            _ => MIN_RADIUS + size * 30.0,
                        },
                        points,
                        boxes: false,
                        radii: vec![],
                    }
                })
                .collect();
            validate_strokes(&strokes).unwrap();

            let before: Vec<bool> = (0..w * h).map(|i| i % 11 == 0).collect();
            let mut expected = before.clone();
            for s in &strokes {
                for part in parts(s) {
                    let Part::Line(a, b, radius) = part else {
                        unreachable!("no boxes here");
                    };
                    let bbox = clamped_bbox(a, b, radius, w, h);
                    stamp_every_pixel(&mut expected, w, bbox, a, b, radius, !s.erase);
                }
            }
            let mut mask = before;
            apply_strokes(&mut mask, w, h, &strokes).unwrap();
            assert!(mask == expected, "case {case}: {w}x{h} {strokes:?}");
            painted += mask.iter().filter(|&&m| m).count();
        }
        assert!(painted > 1_000_000, "the cases must paint something");
    }

    #[test]
    fn honest_strokes_stay_under_the_area_cap() {
        // A generous real session: 100 dabs at radius 24 on a small image.
        let mut mask = vec![false; 256 * 256];
        let strokes: Vec<Stroke> = (0..100)
            .map(|i| Stroke {
                erase: false,
                radius: 24.0,
                points: vec![[(i % 16) as f32 * 16.0, (i / 16) as f32 * 16.0]],
                boxes: false,
                radii: vec![],
            })
            .collect();
        apply_strokes(&mut mask, 256, 256, &strokes).unwrap();
        assert!(mask.iter().any(|&b| b), "honest strokes must rasterize");
    }
}
