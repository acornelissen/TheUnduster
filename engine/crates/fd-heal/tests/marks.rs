use fd_heal::{components, drop_small_marks, find_marks, Mark};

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
