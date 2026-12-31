use fd_heal::{
    components, drop_small_marks, find_marks, find_marks_left, mark_areas, Mark, Outline,
};

const W: u32 = 12;
const H: u32 = 6;

/// A 1 px sure speck, a 1 px doubtful one, a 4 px one and a 5 px scratch.
fn probs() -> Vec<u8> {
    let mut probs = vec![0u8; (W * H) as usize];
    let mut set = |x: u32, y: u32, p: u8| probs[(y * W + x) as usize] = p;
    set(0, 0, 150);
    set(2, 0, 250);
    for (x, y) in [(4, 1), (5, 1), (4, 2), (5, 2)] {
        set(x, y, 140);
    }
    for x in 6..11 {
        set(x, 4, 200);
    }
    set(8, 4, 255);
    probs
}

#[test]
fn marks_come_largest_and_surest_first_with_their_size_and_peak() {
    let marks = find_marks(&probs(), W, H, 128, 0, 10);
    let mark = |bbox, area, peak| Mark { bbox, area, peak };
    assert_eq!(marks.total, 4);
    assert_eq!(
        marks.top,
        [
            mark([6, 4, 11, 5], 5, 255),
            mark([4, 1, 6, 3], 4, 140),
            mark([2, 0, 3, 1], 1, 250),
            mark([0, 0, 1, 1], 1, 150),
        ]
    );
}

#[test]
fn mark_areas_has_the_size_of_every_mark() {
    assert_eq!(mark_areas(&probs(), W, H, 128), [1, 1, 4, 5]);
    assert_eq!(mark_areas(&probs(), W, H, 145), [1, 1, 5]);
}

#[test]
fn a_limit_keeps_the_best_and_still_counts_all() {
    let all = find_marks(&probs(), W, H, 128, 0, 10);
    let some = find_marks(&probs(), W, H, 128, 0, 2);
    assert_eq!(some.total, 4);
    assert_eq!(some.top, all.top[..2]);
    let none = find_marks(&probs(), W, H, 128, 0, 0);
    assert!(none.top.is_empty() && none.total == 4);
}

#[test]
fn equal_marks_keep_their_order_in_the_scan() {
    let mut probs = vec![0u8; 36];
    for i in [1, 9, 20, 34] {
        probs[i] = 200;
    }
    let marks = find_marks(&probs, 6, 6, 128, 0, 3);
    let corners: Vec<_> = marks.top.iter().map(|m| (m.bbox[0], m.bbox[1])).collect();
    assert_eq!(corners, [(1, 0), (3, 1), (2, 3)]);
}

#[test]
fn small_marks_are_neither_listed_nor_healed() {
    let probs = probs();
    for min_area in 0..7 {
        let marks = find_marks(&probs, W, H, 128, min_area, 10);
        let mut mask: Vec<bool> = probs.iter().map(|&p| p > 128).collect();
        drop_small_marks(&mut mask, W, H, min_area);
        let healed = components(&mask, W, H);
        assert_eq!(marks.total, healed.len(), "at least {min_area} px");
        let mut listed: Vec<_> = marks.top.iter().map(|m| m.bbox).collect();
        let mut kept: Vec<_> = healed
            .iter()
            .map(|d| [d.bbox.x0, d.bbox.y0, d.bbox.x1, d.bbox.y1])
            .collect();
        listed.sort();
        kept.sort();
        assert_eq!(listed, kept, "at least {min_area} px");
    }
}

#[test]
fn an_empty_image_has_no_marks() {
    assert_eq!(find_marks(&[], 0, 0, 128, 0, 10).total, 0);
    drop_small_marks(&mut [], 0, 0, 5);
}

/// `width` x `height` probabilities, above 128 where `on` says so.
fn drawn(width: u32, height: u32, on: impl Fn(f32, f32) -> bool) -> Vec<u8> {
    (0..height)
        .flat_map(|y| (0..width).map(move |x| (x as f32 + 0.5, y as f32 + 0.5)))
        .map(|(x, y)| if on(x, y) { 200 } else { 0 })
        .collect()
}

/// How far a point is from the outline's line.
fn distance(o: &Outline, [x, y]: [f32; 2]) -> f32 {
    let (dx, dy) = (o.to[0] - o.from[0], o.to[1] - o.from[1]);
    let (px, py) = (x - o.from[0], y - o.from[1]);
    let t = ((px * dx + py * dy) / (dx * dx + dy * dy)).clamp(0.0, 1.0);
    (px - t * dx).hypot(py - t * dy)
}

#[test]
fn a_long_marks_outline_holds_it_tightly_at_any_slant() {
    let (w, h) = (240u32, 240u32);
    for degrees in (0..180).step_by(15) {
        let (sin, cos) = (degrees as f32).to_radians().sin_cos();
        let line = |x: f32, y: f32| {
            let (x, y) = (x - 120.0, y - 120.0);
            (x * cos + y * sin).abs() <= 100.0 && (y * cos - x * sin).abs() <= 2.0
        };
        let probs = drawn(w, h, line);
        let marks = find_marks(&probs, w, h, 128, 0, 10);
        assert_eq!(marks.total, 1);
        let outline = marks.outlines[0].expect("a line is long");
        for i in (0..probs.len()).filter(|&i| probs[i] > 0) {
            let (x, y) = ((i as u32 % w) as f32, (i as u32 / w) as f32);
            for corner in [[x, y], [x + 1.0, y], [x, y + 1.0], [x + 1.0, y + 1.0]] {
                let d = distance(&outline, corner);
                assert!(d <= outline.radius + 0.01, "{degrees}: {corner:?} is out");
            }
        }
        assert!(outline.radius < 4.0, "{degrees}: {outline:?}");
        let length = (outline.to[0] - outline.from[0]).hypot(outline.to[1] - outline.from[1]);
        assert!((198.0..206.0).contains(&length), "{degrees}: {length}");
    }
}

#[test]
fn only_a_long_mark_has_an_outline() {
    let disc = drawn(60, 60, |x, y| (x - 30.0).hypot(y - 30.0) < 12.0);
    assert_eq!(find_marks(&disc, 60, 60, 128, 0, 10).outlines, [None]);
    let pixel = drawn(9, 9, |x, y| (x, y) == (4.5, 4.5));
    assert_eq!(find_marks(&pixel, 9, 9, 128, 0, 10).outlines, [None]);
}

#[test]
fn an_outline_is_of_its_own_mark_and_not_of_a_neighbour() {
    // Side by side, the shorter one first in the scan.
    let probs = drawn(100, 40, |x, y| {
        (y as u32 == 10 && x < 30.0) || (y as u32 == 12 && x < 90.0)
    });
    let marks = find_marks(&probs, 100, 40, 128, 0, 10);
    let ends = |i: usize| marks.outlines[i].map(|o| (o.from, o.to));
    assert_eq!(marks.top[0].bbox, [0, 12, 90, 13]);
    assert_eq!(ends(0), Some(([0.0, 12.5], [90.0, 12.5])));
    assert_eq!(ends(1), Some(([0.0, 10.5], [30.0, 10.5])));
}

#[test]
fn a_mark_goes_only_when_all_of_it_is_erased() {
    // The scratch is columns 6 to 10 of row 4; only its last pixel is left.
    let left: Vec<bool> = (0..W * H).map(|i| i == 4 * W + 10).collect();
    let marks = find_marks_left(&probs(), W, H, 128, 0, 10, Some(&left));
    assert_eq!(marks.total, 1);
    assert_eq!((marks.top[0].bbox, marks.top[0].area), ([6, 4, 11, 5], 5));
    // Below the limit the next one moves up, and the count is of what is left.
    let left: Vec<bool> = (0..W * H).map(|i| i / W != 4).collect();
    let marks = find_marks_left(&probs(), W, H, 128, 0, 1, Some(&left));
    assert_eq!((marks.total, marks.top[0].bbox), (3, [4, 1, 6, 3]));
}
