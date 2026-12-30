//! What a fill without a model must get right on film with known values.

use fd_heal::{heal, Inpainter, OutputRange};
use fd_io::{ImageBuf, PixelData};

fn grey(width: u32, height: u32, value: impl Fn(u32, u32) -> f32) -> ImageBuf {
    let data = (0..width * height)
        .map(|i| (value(i % width, i / width) * 65535.0 + 0.5) as u16)
        .collect();
    ImageBuf::new(width, height, 1, PixelData::U16(data), None, None).unwrap()
}

fn disc(width: u32, height: u32, r: i64) -> Vec<bool> {
    (0..(width * height) as i64)
        .map(|i| {
            let (x, y) = (i % width as i64, i / width as i64);
            (x - width as i64 / 2).pow(2) + (y - height as i64 / 2).pow(2) <= r * r
        })
        .collect()
}

/// Paints `value` over the masked pixels, as dust would.
fn damage(img: &mut ImageBuf, mask: &[bool], value: u16) {
    let PixelData::U16(v) = &mut img.data else {
        panic!("expected u16")
    };
    let channels = img.channels as usize;
    for (px, _) in v.chunks_exact_mut(channels).zip(mask).filter(|(_, &m)| m) {
        px.fill(value);
    }
}

/// Largest difference between two images, on a 0 to 1 scale.
fn worst(a: &ImageBuf, b: &ImageBuf) -> f32 {
    let (a, b) = (a.to_f32(), b.to_f32());
    a.iter()
        .zip(&b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}

#[test]
fn a_hole_in_even_film_fills_with_the_same_tone_to_the_core() {
    // 4 px is a speck, 40 a brush stroke, which once shipped with the dust
    // still in its centre.
    for r in [1, 4, 40] {
        let clean = grey(128, 128, |_, _| 0.8);
        let mask = disc(128, 128, r);
        let mut img = clean.clone();
        damage(&mut img, &mask, 3000);
        heal(&mut img, &mask, None).unwrap();
        assert!(worst(&img, &clean) < 1e-3, "radius {r}");
    }
}

/// The old fill copied the tone at the top of the hole all the way down.
#[test]
fn a_large_hole_follows_a_ramp_in_every_direction() {
    type Tone = fn(f32, f32) -> f32;
    let ramps: [(&str, Tone); 3] = [
        ("horizontal", |x, _| 0.2 + 0.6 * x),
        ("vertical", |_, y| 0.2 + 0.6 * y),
        ("diagonal", |x, y| 0.2 + 0.3 * (x + y)),
    ];
    for (name, ramp) in ramps {
        for (size, r) in [(160, 30), (480, 180)] {
            let at = |v: u32| v as f32 / size as f32;
            let clean = grey(size, size, |x, y| ramp(at(x), at(y)));
            let mask = disc(size, size, r);
            let mut img = clean.clone();
            damage(&mut img, &mask, 65535);
            heal(&mut img, &mask, None).unwrap();
            let off = worst(&img, &clean);
            assert!(off < 0.01, "{name} ramp, radius {r}: off by {off}");
        }
    }
}

/// Dust must not leak into its own fill, nor into that of a neighbour whose
/// grain could be copied from it.
#[test]
fn masked_pixels_never_influence_the_fill() {
    let noise = |x: u32, y: u32| 0.4 + (x * 31 + y * 17 + x * y % 13) as f32 % 10.0 / 50.0;
    let mut mask = vec![false; 128 * 128];
    for (cx, cy) in [(40, 40), (56, 40), (40, 58), (90, 90)] {
        for y in cy..cy + 8 {
            mask[y * 128 + cx..y * 128 + cx + 8].fill(true);
        }
    }
    let heal_with_dust = |value: u16| {
        let mut img = grey(128, 128, noise);
        damage(&mut img, &mask, value);
        heal(&mut img, &mask, None).unwrap();
        img
    };
    assert_eq!(heal_with_dust(0).data, heal_with_dust(65535).data);
}

#[test]
fn an_empty_mask_changes_nothing_and_a_full_one_does_not_panic() {
    let before = grey(40, 30, |x, y| (x + y) as f32 / 100.0);
    let mut img = before.clone();
    let mut calls = 0;
    let report = fd_heal::heal_with_progress(&mut img, &vec![false; 1200], None, &mut |_, _| {
        calls += 1;
        std::ops::ControlFlow::Continue(())
    })
    .unwrap();
    assert_eq!((report.defects, calls), (0, 0));
    assert_eq!(img.data, before.data);

    // Nothing to fill from. The scan stays as it was rather than going black.
    heal(&mut img, &vec![true; 1200], None).unwrap();
    assert_eq!(img.data, before.data);
}

/// The model's flat fill gets donor grain, which must not tint a neutral
/// scan stored as RGB.
#[test]
fn grain_added_to_a_model_fill_is_real_and_neutral() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/tiny-inpaint-fixed.onnx"
    );
    let mut model = Inpainter::load(
        ort::test_util::test_env(),
        &std::fs::read(path).unwrap(),
        OutputRange::ZeroTo255,
    )
    .unwrap();
    let mut state = 7u32;
    let data: Vec<u16> = (0..160 * 160)
        .flat_map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            [30000 + (state >> 20) as u16; 3]
        })
        .collect();
    let mut img = ImageBuf::new(160, 160, 3, PixelData::U16(data), None, None).unwrap();
    let mask = disc(160, 160, 15);
    let report = heal(&mut img, &mask, Some(&mut model)).unwrap();
    assert_eq!(report.inpainted, 1);

    let PixelData::U16(v) = &img.data else {
        panic!("depth changed")
    };
    let inside: Vec<&[u16]> = v
        .chunks_exact(3)
        .zip(&mask)
        .filter(|(_, &m)| m)
        .map(|(px, _)| px)
        .collect();
    assert!(inside.iter().all(|px| px[0] == px[1] && px[1] == px[2]));
    let mean = inside.iter().map(|px| px[0] as f64).sum::<f64>() / inside.len() as f64;
    let var = inside
        .iter()
        .map(|px| (px[0] as f64 - mean).powi(2))
        .sum::<f64>()
        / inside.len() as f64;
    let film = 4096.0 / 12f64.sqrt(); // evenly spread over 4096 levels
    let ratio = var.sqrt() / film;
    assert!(
        (0.8..1.2).contains(&ratio),
        "grain is {ratio} of the film's"
    );
}

/// A mask can swallow almost everything, from a wide brush or a detector
/// gone wrong. What film is left must still set the tone, never black.
#[test]
fn a_hole_with_only_a_sliver_of_film_around_it_keeps_the_tone() {
    let clean = grey(200, 200, |x, y| 0.3 + (x + y) as f32 / 1000.0);
    let masked = |hole: &dyn Fn(u32, u32) -> bool| -> Vec<bool> {
        (0..200 * 200).map(|i| hole(i % 200, i / 200)).collect()
    };
    let inside = |lo: u32, hi: u32, x: u32, y: u32| x.min(y) >= lo && x.max(y) < hi;
    let border = masked(&|x, y| inside(1, 199, x, y));
    // Two defects with one pixel of film between them.
    let moat = masked(&|x, y| inside(61, 141, x, y) || !inside(60, 142, x, y));
    for (name, mask) in [("border", border), ("moat", moat)] {
        let mut img = clean.clone();
        damage(&mut img, &mask, 65535);
        heal(&mut img, &mask, None).unwrap();
        let (healed, truth) = (img.to_f32(), clean.to_f32());
        // Outside the moat nothing but the moat itself is known, so only
        // the hole it encloses can be held to the ramp.
        let off = (0..200 * 200)
            .filter(|&i| name == "border" || inside(61, 141, i % 200, i / 200))
            .map(|i| (healed[i as usize] - truth[i as usize]).abs())
            .fold(0.0, f32::max);
        assert!(off < 0.01, "{name}: off by {off}");
        assert!(healed.iter().all(|&v| v > 0.2), "{name}: black in the fill");
    }
}

/// Clipped highlights and the clear edge of a scan hold no grain. They are
/// the flattest film around, which must not make them the best donor.
#[test]
fn a_hole_next_to_a_clipped_area_still_gets_grain() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/tiny-inpaint-fixed.onnx"
    );
    let mut model = Inpainter::load(
        ort::test_util::test_env(),
        &std::fs::read(path).unwrap(),
        OutputRange::ZeroTo255,
    )
    .unwrap();
    let mut state = 7u32;
    let noise: Vec<f32> = (0..400 * 400)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 20) as f32 / 4096.0 - 0.5
        })
        .collect();
    let mask = disc(400, 400, 15);
    // Clear film starts 20 px right of the hole.
    let film = grey(400, 400, |x, y| match x {
        ..235 => 0.85 + 0.12 * noise[(y * 400 + x) as usize],
        _ => 1.0,
    });
    for model in [None, Some(&mut model)] {
        let tier = if model.is_some() { "model" } else { "texture" };
        let mut img = film.clone();
        damage(&mut img, &mask, 0);
        heal(&mut img, &mask, model).unwrap();
        let healed = img.to_f32();
        // Differences between neighbours, so a tone the model got wrong
        // does not count as grain.
        let steps: Vec<f32> = (0..400 * 400 - 1)
            .filter(|&i| mask[i] && mask[i + 1])
            .map(|i| (healed[i] - healed[i + 1]).powi(2))
            .collect();
        let strength = (steps.iter().sum::<f32>() / steps.len() as f32 / 2.0).sqrt();
        let ratio = strength / (0.12 / 12f32.sqrt());
        assert!((0.8..1.2).contains(&ratio), "{tier}: grain is {ratio}");
    }
}
