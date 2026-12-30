//! Synthetic film with known truth, and the numbers a heal is judged by.
//! Shared by the quality tests and `examples/heal_bench.rs`.
//!
//! Synthetic grain is not film, so a good score here is a floor, not proof.

#![allow(dead_code)] // each of the two uses only part of this

use fd_io::{ImageBuf, PixelData};

pub const SIZE: usize = 512;
pub const GRAIN_SIGMA: f32 = 0.04;
/// Grain diameters under test, in pixels.
pub const GRAINS: [usize; 3] = [1, 3, 5];

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Scene {
    /// Diagonal tone ramp, neutral grey stored as RGB.
    Ramp,
    /// Slanted light and dark bands with every defect on a band's edge,
    /// neutral grey stored as RGB.
    Edge,
    /// Concentric rings 24 px apart: structure that curves, so no patch
    /// elsewhere is an exact match. Neutral grey stored as RGB.
    Rings,
    /// The ramp again with partly independent grain per channel, as on
    /// colour film.
    Colour,
}

pub const SCENES: [Scene; 4] = [Scene::Ramp, Scene::Edge, Scene::Rings, Scene::Colour];

/// Defect shapes, at the size they have after mask dilation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Shape {
    /// 9 px discs.
    Speck,
    /// 5 px wide, curved.
    Hair,
    /// 9 px wide, the length of the frame.
    Scratch,
    /// 31 px discs.
    Blob,
    /// 121 px discs, the size of a brush stroke.
    Stroke,
}

pub const SHAPES: [Shape; 5] = [
    Shape::Speck,
    Shape::Hair,
    Shape::Scratch,
    Shape::Blob,
    Shape::Stroke,
];

pub struct Film {
    /// Tone without grain.
    pub tone: Vec<[f32; 3]>,
    /// Tone plus grain, what a perfect heal restores.
    pub truth: Vec<[f32; 3]>,
    pub mask: Vec<bool>,
    /// Where a defect sits, for the contact sheet.
    pub centre: (usize, usize),
}

struct Rng(u64);

impl Rng {
    fn uniform(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }

    fn gauss(&mut self) -> f32 {
        let u1 = self.uniform().max(1e-7);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }
}

/// Unit-variance noise with grains `size` pixels across: white noise under
/// a box filter, wrapping at the borders.
fn grain(rng: &mut Rng, size: usize) -> Vec<f32> {
    let white: Vec<f32> = (0..SIZE * SIZE).map(|_| rng.gauss()).collect();
    (0..SIZE * SIZE)
        .map(|i| {
            let (x, y) = (i % SIZE, i / SIZE);
            let mut sum = 0.0;
            for dy in 0..size {
                for dx in 0..size {
                    sum += white[(y + dy) % SIZE * SIZE + (x + dx) % SIZE];
                }
            }
            sum / size as f32
        })
        .collect()
}

/// Distance along the bands' normal, 25 degrees off horizontal.
fn across_bands(x: f32, y: f32) -> f32 {
    x * 0.9063 + y * 0.4226
}

const BAND: f32 = 96.0;

fn tone_at(scene: Scene, x: usize, y: usize) -> f32 {
    let (fx, fy) = (x as f32, y as f32);
    match scene {
        Scene::Ramp | Scene::Colour => 0.3 + 0.4 * (fx + fy) / (2 * SIZE) as f32,
        Scene::Edge => {
            // tanh keeps the edge about 3 px wide, as a sharp lens would.
            let phase = across_bands(fx, fy).rem_euclid(2.0 * BAND);
            let into_band = (phase - BAND / 2.0).min(1.5 * BAND - phase);
            0.45 + 0.15 * (into_band / 1.5).tanh()
        }
        Scene::Rings => {
            let r = (fx - 200.0).hypot(fy - 180.0);
            0.45 + 0.12 * (r / 24.0 * std::f32::consts::TAU).sin()
        }
    }
}

/// Moves a defect centre onto the nearest band edge.
fn onto_edge(x: f32, y: f32) -> (f32, f32) {
    let u = across_bands(x, y);
    let edge = ((u - BAND / 2.0) / BAND).round() * BAND + BAND / 2.0;
    (x + (edge - u) * 0.9063, y + (edge - u) * 0.4226)
}

fn centres(shape: Shape) -> Vec<(f32, f32)> {
    let grid = |step: usize| -> Vec<(f32, f32)> {
        (0..SIZE / step)
            .flat_map(|j| (0..SIZE / step).map(move |i| (i, j)))
            .map(|(i, j)| ((i * step + step / 2) as f32, (j * step + step / 2) as f32))
            .collect()
    };
    match shape {
        Shape::Speck => grid(64),
        Shape::Hair => grid(170),
        Shape::Scratch => vec![(256.0, 256.0)],
        Shape::Blob => grid(128),
        Shape::Stroke => grid(256),
    }
}

fn covers(shape: Shape, dx: f32, dy: f32) -> bool {
    match shape {
        Shape::Speck => dx.hypot(dy) <= 4.5,
        Shape::Hair => dx.abs() <= 60.0 && (dy - 15.0 * (dx / 20.0).sin()).abs() <= 3.0,
        // 30 degrees off vertical.
        Shape::Scratch => (dx * 0.866 + dy * 0.5).abs() <= 4.5 && dy.abs() < 250.0,
        Shape::Blob => dx.hypot(dy) <= 15.5,
        Shape::Stroke => dx.hypot(dy) <= 60.5,
    }
}

pub fn film(scene: Scene, shape: Shape, grain_px: usize) -> Film {
    let mut rng = Rng(0x2545F4914F6CDD1D);
    let shared = grain(&mut rng, grain_px);
    let own: Vec<Vec<f32>> = (0..3).map(|_| grain(&mut rng, grain_px)).collect();
    let mut tone = Vec::with_capacity(SIZE * SIZE);
    let mut truth = Vec::with_capacity(SIZE * SIZE);
    for i in 0..SIZE * SIZE {
        let t = tone_at(scene, i % SIZE, i / SIZE);
        tone.push([t; 3]);
        truth.push(std::array::from_fn(|c| {
            let g = match scene {
                Scene::Colour => 0.6f32.sqrt() * shared[i] + 0.4f32.sqrt() * own[c][i],
                _ => shared[i],
            };
            t + GRAIN_SIGMA * g
        }));
    }

    let centres: Vec<(f32, f32)> = centres(shape)
        .into_iter()
        .map(|(x, y)| match scene {
            Scene::Edge => onto_edge(x, y),
            _ => (x, y),
        })
        .collect();
    let mut mask = vec![false; SIZE * SIZE];
    for (i, m) in mask.iter_mut().enumerate() {
        let (x, y) = ((i % SIZE) as f32, (i / SIZE) as f32);
        *m = centres
            .iter()
            .any(|&(cx, cy)| covers(shape, x - cx, y - cy));
    }
    let (cx, cy) = centres[centres.len() / 2];
    Film {
        tone,
        truth,
        mask,
        centre: (cx as usize, cy as usize),
    }
}

impl Film {
    /// The scan as it comes in: bright dust over the truth, 16-bit RGB.
    pub fn damaged(&self) -> ImageBuf {
        let mut data = Vec::with_capacity(SIZE * SIZE * 3);
        for (px, &m) in self.truth.iter().zip(&self.mask) {
            for v in px {
                let v = if m { 0.95 } else { *v };
                data.push((v * 65535.0 + 0.5) as u16);
            }
        }
        let side = SIZE as u32;
        ImageBuf::new(side, side, 3, PixelData::U16(data), None, None).unwrap()
    }

    pub fn score(&self, healed: &[[f32; 3]]) -> Score {
        let inside: Vec<usize> = (0..SIZE * SIZE).filter(|&i| self.mask[i]).collect();
        let healed_grain = self.grain_of(healed, &inside);
        let true_grain = self.grain_of(&self.truth, &inside);
        Score {
            tone_error: self.tone_error(healed, &inside),
            step: self.step(healed, &inside) / self.step(&self.truth, &inside),
            sigma: healed_grain.sigma / true_grain.sigma,
            lag1: healed_grain.lag1 - true_grain.lag1,
            channels: healed_grain.channels - true_grain.channels,
        }
    }

    /// Mean size of the tone difference, with grain averaged away over the
    /// masked part of a 9x9 box.
    fn tone_error(&self, healed: &[[f32; 3]], inside: &[usize]) -> f32 {
        let mut total = 0.0;
        for &i in inside {
            let (x, y) = (i % SIZE, i / SIZE);
            let (mut sum, mut n) = (0.0, 0.0);
            for sy in y.saturating_sub(4)..(y + 5).min(SIZE) {
                for sx in x.saturating_sub(4)..(x + 5).min(SIZE) {
                    let j = sy * SIZE + sx;
                    if self.mask[j] {
                        sum += healed[j][1] - self.truth[j][1];
                        n += 1.0;
                    }
                }
            }
            total += (sum / n).abs();
        }
        total / inside.len() as f32
    }

    /// Mean jump between a masked pixel and an unmasked neighbour.
    fn step(&self, healed: &[[f32; 3]], inside: &[usize]) -> f32 {
        let (mut sum, mut n) = (0.0, 0.0);
        for &i in inside {
            for j in neighbours(i) {
                if !self.mask[j] {
                    sum += (healed[i][1] - healed[j][1]).abs();
                    n += 1.0;
                }
            }
        }
        sum / n
    }

    fn grain_of(&self, pixels: &[[f32; 3]], inside: &[usize]) -> Grain {
        let g = |i: usize, c: usize| pixels[i][c] - self.tone[i][c];
        let own: Vec<(f32, f32)> = inside.iter().map(|&i| (g(i, 1), g(i, 1))).collect();
        let lagged: Vec<(f32, f32)> = inside
            .iter()
            .flat_map(|&i| neighbours(i).into_iter().map(move |j| (i, j)))
            .filter(|&(_, j)| self.mask[j])
            .map(|(i, j)| (g(i, 1), g(j, 1)))
            .collect();
        let across: Vec<(f32, f32)> = inside.iter().map(|&i| (g(i, 0), g(i, 1))).collect();
        Grain {
            sigma: covariance(&own).sqrt(),
            lag1: correlation(&lagged),
            channels: correlation(&across),
        }
    }
}

struct Grain {
    sigma: f32,
    lag1: f32,
    channels: f32,
}

/// How far a heal is from the truth. A perfect one scores 0, 1, 1, 0, 0.
#[derive(Debug, Clone, Copy)]
pub struct Score {
    /// Mean tone error inside the mask, on a 0 to 1 scale.
    pub tone_error: f32,
    /// Jump across the mask's edge, relative to clean film.
    pub step: f32,
    /// Grain strength, relative to clean film.
    pub sigma: f32,
    /// Correlation between adjacent pixels, minus that of clean film.
    pub lag1: f32,
    /// Correlation between red and green, minus that of clean film.
    pub channels: f32,
}

fn neighbours(i: usize) -> Vec<usize> {
    let (x, y) = (i % SIZE, i / SIZE);
    let mut out = Vec::with_capacity(4);
    if x > 0 {
        out.push(i - 1);
    }
    if x + 1 < SIZE {
        out.push(i + 1);
    }
    if y > 0 {
        out.push(i - SIZE);
    }
    if y + 1 < SIZE {
        out.push(i + SIZE);
    }
    out
}

fn covariance(pairs: &[(f32, f32)]) -> f32 {
    let n = pairs.len() as f64;
    let (ma, mb) = pairs.iter().fold((0.0, 0.0), |(a, b), p| {
        (a + p.0 as f64 / n, b + p.1 as f64 / n)
    });
    pairs
        .iter()
        .map(|p| (p.0 as f64 - ma) * (p.1 as f64 - mb) / n)
        .sum::<f64>() as f32
}

fn correlation(pairs: &[(f32, f32)]) -> f32 {
    let a: Vec<(f32, f32)> = pairs.iter().map(|p| (p.0, p.0)).collect();
    let b: Vec<(f32, f32)> = pairs.iter().map(|p| (p.1, p.1)).collect();
    covariance(pairs) / (covariance(&a) * covariance(&b)).sqrt().max(1e-12)
}

pub fn pixels(img: &ImageBuf) -> Vec<[f32; 3]> {
    img.to_f32()
        .chunks_exact(3)
        .map(|p| [p[0], p[1], p[2]])
        .collect()
}
