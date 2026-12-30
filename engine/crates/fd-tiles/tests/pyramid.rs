use fd_io::{ImageBuf, PixelData};
use fd_tiles::{Pyramid, TILE_SIZE};

fn gray_image(width: u32, height: u32) -> ImageBuf {
    let n = (width * height) as usize;
    ImageBuf {
        width,
        height,
        channels: 1,
        data: PixelData::U16((0..n).map(|i| ((i * 65535) / n) as u16).collect()),
        icc: None,
        exif: None,
    }
}

#[test]
fn levels_halve_until_one_tile() {
    let p = Pyramid::build(&gray_image(2000, 1200));
    // 2000x1200 -> 1000x600 -> 500x300 (fits in one 512 tile)
    assert_eq!(p.levels.len(), 3);
    assert_eq!((p.levels[0].width, p.levels[0].height), (2000, 1200));
    assert_eq!((p.levels[1].width, p.levels[1].height), (1000, 600));
    assert_eq!((p.levels[2].width, p.levels[2].height), (500, 300));
}

#[test]
fn small_image_is_single_level() {
    let p = Pyramid::build(&gray_image(300, 200));
    assert_eq!(p.levels.len(), 1);
}

#[test]
fn tile_grid_and_edge_tiles() {
    let p = Pyramid::build(&gray_image(1100, 600));
    let (tx, ty) = p.tiles_at(0);
    assert_eq!((tx, ty), (3, 2)); // ceil(1100/512)=3, ceil(600/512)=2
    let full = p.tile(0, 0, 0).unwrap();
    assert_eq!((full.width, full.height), (TILE_SIZE, TILE_SIZE));
    let edge = p.tile(0, 2, 1).unwrap();
    assert_eq!((edge.width, edge.height), (1100 - 1024, 600 - 512));
    assert_eq!(edge.rgba.len(), (edge.width * edge.height * 4) as usize);
    assert!(p.tile(0, 3, 0).is_none());
    assert!(p.tile(9, 0, 0).is_none());
}

#[test]
fn rgba_is_opaque_and_downsample_averages() {
    // 2x2 image with values 0,0,65535,65535 -> level1 single pixel ~ mid gray
    let img = ImageBuf {
        width: 2,
        height: 2,
        channels: 1,
        data: PixelData::U16(vec![0, 0, 65535, 65535]),
        icc: None,
        exif: None,
    };
    let p = Pyramid::build(&img);
    let l0 = &p.levels[0];
    assert_eq!(l0.rgba[3], 255); // alpha opaque
                                 // level 0 exists only (2x2 fits one tile), so test averaging directly:
    let avg = fd_tiles::downsample_2x(&l0.rgba, 2, 2);
    // one output pixel, gray channels averaged: (0+0+255+255)/4 = 127 or 128
    assert!((avg.0[0] as i32 - 127).abs() <= 1);
    assert_eq!((avg.1, avg.2), (1, 1));
}

/// What `downsample_2x` must return, written the slow and obvious way: the
/// mean of the source pixels under each output pixel, rounded to nearest.
fn halve_slowly(rgba: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for y in (0..h).step_by(2) {
        for x in (0..w).step_by(2) {
            for c in 0..4 {
                let under: Vec<f64> = [(x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)]
                    .into_iter()
                    .filter(|&(x, y)| x < w && y < h)
                    .map(|(x, y)| rgba[(y * w + x) * 4 + c] as f64)
                    .collect();
                out.push((under.iter().sum::<f64>() / under.len() as f64).round() as u8);
            }
        }
    }
    out
}

/// An opaque RGBA buffer of noise.
fn noise(w: usize, h: usize) -> Vec<u8> {
    let mut x = 0x2545F491u32;
    (0..w * h * 4)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            if i % 4 == 3 {
                255
            } else {
                x as u8
            }
        })
        .collect()
}

#[test]
fn halving_rounds_to_nearest_at_every_size() {
    // Odd sizes end in half and quarter blocks; 300 rows span several bands
    // of the parallel version.
    for (w, h) in [
        (1, 1),
        (1, 7),
        (7, 1),
        (2, 2),
        (5, 4),
        (4, 5),
        (33, 301),
        (64, 300),
    ] {
        let rgba = noise(w, h);
        let (half, hw, hh) = fd_tiles::downsample_2x(&rgba, w as u32, h as u32);
        assert_eq!((hw as usize, hh as usize), (w.div_ceil(2), h.div_ceil(2)));
        assert!(half == halve_slowly(&rgba, w, h), "{w}x{h}");
    }
}

#[test]
fn zooming_out_does_not_darken_the_picture() {
    // Rounding down lost 3/8 of a value per level on average. Halves still
    // round up, which adds 1/8: less than one value over a whole pyramid.
    let (w, h) = (1024, 1024);
    let mean = |rgba: &[u8]| {
        let sum: u64 = rgba.chunks_exact(4).map(|p| p[0] as u64).sum();
        sum as f64 / (rgba.len() / 4) as f64
    };
    let mut level = noise(w, h);
    let before = mean(&level);
    let (mut w, mut h) = (w as u32, h as u32);
    for _ in 0..5 {
        (level, w, h) = fd_tiles::downsample_2x(&level, w, h);
    }
    let after = mean(&level);
    assert!((after - before).abs() < 1.0, "{before} became {after}");
}
