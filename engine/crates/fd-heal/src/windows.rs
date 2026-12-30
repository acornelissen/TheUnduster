use std::collections::{BTreeMap, HashMap};

use crate::components::{Bbox, Defect};

/// One inpainter call: the masked pixels it must fill and the box around
/// them.
pub struct Window {
    pub bbox: Bbox,
    pub pixels: Vec<(u32, u32)>,
}

impl Window {
    /// A window for one defect, whatever its size.
    pub fn whole(defect: &Defect) -> Window {
        Window {
            bbox: defect.bbox,
            pixels: defect.pixels.clone(),
        }
    }
}

/// Shares the pixels of `defects` out over as few windows as a single pass
/// finds, each with a box of at most `reach` pixels a side. Every pixel
/// lands in exactly one window and no window is empty, because windows are
/// built from pixels rather than cut from a grid.
///
/// A defect that fits in `reach` is never split, so no seam runs through
/// it. Cost is linear in the number of masked pixels.
pub fn plan_windows(defects: &[&Defect], reach: u32) -> Vec<Window> {
    let mut windows: Vec<Window> = Vec::new();
    // Windows by the cell their first piece starts in. A piece that can
    // still join a window starts less than `reach` away from that point, so
    // only the neighbouring cells need a look.
    let mut by_cell: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    for piece in defects.iter().flat_map(|d| split(d, reach)) {
        let (cx, cy) = (piece.bbox.x0 / reach, piece.bbox.y0 / reach);
        let open = (cy.saturating_sub(1)..=cy + 1)
            .flat_map(|y| (cx.saturating_sub(1)..=cx + 1).map(move |x| (x, y)))
            .filter_map(|cell| by_cell.get(&cell))
            .flatten()
            .copied()
            .find(|&i| fits(&union(&windows[i].bbox, &piece.bbox), reach));
        match open {
            Some(i) => {
                windows[i].bbox = union(&windows[i].bbox, &piece.bbox);
                windows[i].pixels.extend(piece.pixels);
            }
            None => {
                by_cell.entry((cx, cy)).or_default().push(windows.len());
                windows.push(piece);
            }
        }
    }
    windows
}

/// Cuts a defect that is too large for one window into `reach`-sized cells,
/// keeping only the cells that hold any of it.
fn split(defect: &Defect, reach: u32) -> Vec<Window> {
    if fits(&defect.bbox, reach) {
        return vec![Window::whole(defect)];
    }
    let mut cells: BTreeMap<(u32, u32), Vec<(u32, u32)>> = BTreeMap::new();
    for &(x, y) in &defect.pixels {
        let cell = ((y - defect.bbox.y0) / reach, (x - defect.bbox.x0) / reach);
        cells.entry(cell).or_default().push((x, y));
    }
    cells
        .into_values()
        .map(|pixels| Window {
            bbox: Bbox::around(&pixels),
            pixels,
        })
        .collect()
}

fn fits(b: &Bbox, reach: u32) -> bool {
    b.x1 - b.x0 <= reach && b.y1 - b.y0 <= reach
}

fn union(a: &Bbox, b: &Bbox) -> Bbox {
    Bbox {
        x0: a.x0.min(b.x0),
        y0: a.y0.min(b.y0),
        x1: a.x1.max(b.x1),
        y1: a.y1.max(b.y1),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::components;

    const REACH: u32 = 48;

    fn plan(mask: &[bool], width: u32, height: u32) -> Vec<Window> {
        let defects = components(mask, width, height);
        plan_windows(&defects.iter().collect::<Vec<_>>(), REACH)
    }

    /// Boxes of (x, y, width, height) painted into a mask.
    fn mask_of(boxes: &[(u32, u32, u32, u32)], width: u32, height: u32) -> Vec<bool> {
        let mut mask = vec![false; (width * height) as usize];
        for &(x0, y0, w, h) in boxes {
            for y in y0..y0 + h {
                for x in x0..x0 + w {
                    mask[(y * width + x) as usize] = true;
                }
            }
        }
        mask
    }

    #[test]
    fn every_masked_pixel_belongs_to_exactly_one_window() {
        // A block larger than several windows, a long line, a frame around
        // clean film, and specks in between.
        let (w, h) = (400u32, 300u32);
        let mut boxes = vec![
            (10, 10, 130, 90),
            (0, 200, 400, 5),
            (200, 20, 150, 4),
            (200, 20, 4, 150),
            (346, 20, 4, 150),
        ];
        boxes.extend((0..40).map(|i| (i * 97 % 390, i * 61 % 290, 3, 3)));
        let mask = mask_of(&boxes, w, h);

        let mut owners = vec![0; mask.len()];
        for window in plan(&mask, w, h) {
            assert!(fits(&window.bbox, REACH));
            assert!(!window.pixels.is_empty());
            for (x, y) in window.pixels {
                assert!((window.bbox.x0..window.bbox.x1).contains(&x));
                assert!((window.bbox.y0..window.bbox.y1).contains(&y));
                owners[(y * w + x) as usize] += 1;
            }
        }
        for (i, &m) in mask.iter().enumerate() {
            assert_eq!(owners[i], m as i32, "pixel {i}");
        }
    }

    #[test]
    fn a_defect_that_fits_is_never_split() {
        // The first speck anchors a cell whose edge runs through the second.
        let mask = mask_of(&[(0, 0, 4, 4), (30, 30, 40, 40)], 100, 100);
        let windows = plan(&mask, 100, 100);
        assert_eq!(windows.len(), 2);
        assert_eq!(windows[1].pixels.len(), 40 * 40);
    }

    #[test]
    fn planning_does_not_slow_down_with_the_square_of_the_defects() {
        // 50,000 specks took 3 s when every pair was compared.
        let (w, h) = (2000u32, 2000u32);
        let boxes: Vec<_> = (0..50_000)
            .map(|i| (i % 250 * 8, i / 250 * 8, 3, 3))
            .collect();
        let mask = mask_of(&boxes, w, h);
        let defects = components(&mask, w, h);
        let start = std::time::Instant::now();
        let windows = plan_windows(&defects.iter().collect::<Vec<_>>(), REACH);
        assert!(start.elapsed().as_millis() < 1000);
        assert!(windows.len() < 3000, "{}", windows.len());
    }
}
