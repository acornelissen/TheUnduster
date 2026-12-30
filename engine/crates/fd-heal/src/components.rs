#[derive(Debug, Clone, Copy)]
pub struct Bbox {
    pub x0: u32,
    pub y0: u32,
    pub x1: u32, // exclusive
    pub y1: u32, // exclusive
}

impl Bbox {
    /// The smallest box around `pixels`, which must not be empty.
    pub fn around(pixels: &[(u32, u32)]) -> Bbox {
        let mut b = Bbox {
            x0: u32::MAX,
            y0: u32::MAX,
            x1: 0,
            y1: 0,
        };
        for &(x, y) in pixels {
            b.x0 = b.x0.min(x);
            b.y0 = b.y0.min(y);
            b.x1 = b.x1.max(x + 1);
            b.y1 = b.y1.max(y + 1);
        }
        b
    }
}

#[derive(Debug, Clone)]
pub struct Defect {
    pub pixels: Vec<(u32, u32)>,
    pub bbox: Bbox,
}

impl Defect {
    pub fn max_dim(&self) -> u32 {
        (self.bbox.x1 - self.bbox.x0).max(self.bbox.y1 - self.bbox.y0)
    }
}

/// Connected components over a boolean mask, 4-connectivity (matches
/// scipy.ndimage.label's default used by the training metrics).
pub fn components(mask: &[bool], width: u32, height: u32) -> Vec<Defect> {
    components_up_to(mask, width, height, usize::MAX)
}

/// `components`, but the WALK stops once `limit` components have been
/// collected -- not just the returned list truncated after a full pass. The
/// prefix is identical to `components`' first `limit` entries (both are
/// row-major scan order); the difference is cost on a pathological mask (a
/// bad model or threshold producing hundreds of thousands of specks), where
/// the capped bbox-listing path used to pay for the whole walk and then
/// throw the tail away. Healing keeps using the uncapped `components`: every
/// defect must actually heal.
pub fn components_up_to(mask: &[bool], width: u32, height: u32, limit: usize) -> Vec<Defect> {
    let (w, h) = (width as usize, height as usize);
    let mut seen = vec![false; w * h];
    let mut out = Vec::new();
    for start in 0..w * h {
        if out.len() >= limit {
            break;
        }
        if !mask[start] || seen[start] {
            continue;
        }
        let mut pixels = Vec::new();
        let mut stack = vec![start];
        seen[start] = true;
        while let Some(i) = stack.pop() {
            let (x, y) = ((i % w) as u32, (i / w) as u32);
            pixels.push((x, y));
            let neighbors = [
                (x > 0).then(|| i - 1),
                (x + 1 < width).then(|| i + 1),
                (y > 0).then(|| i - w),
                (y + 1 < height).then(|| i + w),
            ];
            for n in neighbors.into_iter().flatten() {
                if mask[n] && !seen[n] {
                    seen[n] = true;
                    stack.push(n);
                }
            }
        }
        out.push(Defect {
            bbox: Bbox::around(&pixels),
            pixels,
        });
    }
    out
}
