use fd_io::{ImageBuf, PixelData};

pub type Rgb = [f32; 3];

pub fn add(sum: &mut Rgb, v: Rgb) {
    for c in 0..3 {
        sum[c] += v[c];
    }
}

/// The scan and its mask, read pixel by pixel at native depth. Healing
/// touches a sliver of a frame, so nothing converts the whole of it.
#[derive(Clone, Copy)]
pub struct Source<'a> {
    pub img: &'a ImageBuf,
    pub mask: &'a [bool],
}

impl Source<'_> {
    pub fn width(&self) -> usize {
        self.img.width as usize
    }

    pub fn height(&self) -> usize {
        self.img.height as usize
    }

    pub fn size(&self) -> (usize, usize) {
        (self.width(), self.height())
    }

    /// Pixel `i` in [0, 1], with grey repeated in all three channels.
    pub fn rgb(&self, i: usize) -> Rgb {
        match self.img.channels {
            1 => [self.sample(i); 3],
            n => {
                let at = i * n as usize;
                [self.sample(at), self.sample(at + 1), self.sample(at + 2)]
            }
        }
    }

    fn sample(&self, at: usize) -> f32 {
        match &self.img.data {
            PixelData::U8(v) => v[at] as f32 / 255.0,
            PixelData::U16(v) => v[at] as f32 / 65535.0,
        }
    }

    /// The pixel at (x, y) if it is inside the image and not masked. The
    /// only way healing reads film to copy from, so defect pixels cannot
    /// leak into a fill.
    pub fn clean(&self, x: i64, y: i64) -> Option<Rgb> {
        self.clean_index(x, y).map(|i| self.rgb(i))
    }

    pub fn is_clean(&self, x: i64, y: i64) -> bool {
        self.clean_index(x, y).is_some()
    }

    fn clean_index(&self, x: i64, y: i64) -> Option<usize> {
        if x < 0 || y < 0 || x >= self.width() as i64 || y >= self.height() as i64 {
            return None;
        }
        let i = y as usize * self.width() + x as usize;
        (!self.mask[i]).then_some(i)
    }
}
