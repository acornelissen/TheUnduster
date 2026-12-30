use std::path::PathBuf;

use fd_heal::{heal, Inpainter, OutputRange};
use fd_io::{ImageBuf, PixelData};

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures")
}

fn noisy_image(width: u32, height: u32) -> ImageBuf {
    let n = (width * height * 3) as usize;
    let mut state = 0x2545F4914F6CDD1Du64;
    let data: Vec<u16> = (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 48) as u16
        })
        .collect();
    ImageBuf {
        width,
        height,
        channels: 3,
        data: PixelData::U16(data),
        icc: None,
        exif: None,
    }
}

fn fixed_inpainter() -> Inpainter {
    Inpainter::load(
        ort::test_util::test_env(),
        &std::fs::read(fixtures().join("tiny-inpaint-fixed.onnx")).unwrap(),
        OutputRange::ZeroTo255,
    )
    .unwrap()
}

/// A defect wider than one 64px window (interior 48) forces multi-window
/// tiling; every masked pixel must change (mean fill differs from noise
/// with overwhelming probability) and every unmasked pixel must not.
#[test]
fn defect_wider_than_a_window_is_fully_filled() {
    let mut img = noisy_image(200, 90);
    let original = img.clone();
    let mut mask = vec![false; 200 * 90];
    for y in 30..60 {
        for x in 20..180 {
            mask[y * 200 + x] = true; // 160x30: spans 4 interiors horizontally
        }
    }
    let report = heal(&mut img, &mask, Some(&mut fixed_inpainter())).unwrap();
    assert_eq!(report.inpainted, 1);
    let (PixelData::U16(a), PixelData::U16(b)) = (&original.data, &img.data) else {
        panic!("depth changed");
    };
    let mut unchanged_masked = 0usize;
    for i in 0..200 * 90 {
        if mask[i] {
            if (0..3).all(|c| a[i * 3 + c] == b[i * 3 + c]) {
                unchanged_masked += 1;
            }
        } else {
            for c in 0..3 {
                assert_eq!(a[i * 3 + c], b[i * 3 + c], "pixel {i} changed outside mask");
            }
        }
    }
    // grain re-synthesis could coincidentally reproduce a value; allow a
    // whisper of slack but any systematic gap (a missed window interior
    // would leave 48x30 = 1440+ pixels untouched) must fail loudly
    assert!(
        unchanged_masked < 50,
        "{unchanged_masked} masked pixels untouched -- a window was skipped"
    );
}

/// Image smaller than the window in one dimension: edge-replicate padding
/// must kick in rather than erroring or panicking.
#[test]
fn image_smaller_than_window_pads() {
    let mut img = noisy_image(50, 40); // both dims < 64
    let mut mask = vec![false; 50 * 40];
    for y in 10..30 {
        for x in 10..40 {
            mask[y * 50 + x] = true;
        }
    }
    let report = heal(&mut img, &mask, Some(&mut fixed_inpainter())).unwrap();
    assert_eq!(report.inpainted, 1);
}

/// Corner-hugging defect (the 0cfe94b regression class) through the
/// windowed path.
#[test]
fn corner_defect_windows_safely() {
    let mut img = noisy_image(100, 70);
    let mut mask = vec![false; 100 * 70];
    for y in 40..70 {
        for x in 60..100 {
            mask[y * 100 + x] = true;
        }
    }
    heal(&mut img, &mask, Some(&mut fixed_inpainter())).unwrap();
}

/// Paints five 14px specks into `mask`, too wide for the texture tier, 2px
/// apart in an L of 46x46 that fits one 64px window's 48px interior.
fn five_clustered_specks(mask: &mut [bool], width: u32, x_off: u32, y_off: u32) {
    for (x0, y0) in [(9, 9), (25, 9), (41, 9), (9, 25), (9, 41)] {
        for y in y_off + y0..y_off + y0 + 14 {
            for x in x_off + x0..x_off + x0 + 14 {
                mask[(y * width + x) as usize] = true;
            }
        }
    }
}

/// Five clustered specks that fit one window must share ONE inpainter call,
/// not take one call each.
#[test]
fn clustered_specks_share_one_inpainter_call() {
    let mut img = noisy_image(64, 64);
    let original = img.clone();
    let mut mask = vec![false; 64 * 64];
    five_clustered_specks(&mut mask, 64, 0, 0);

    let mut inp = fixed_inpainter();
    let report = heal(&mut img, &mask, Some(&mut inp)).unwrap();

    assert_eq!(inp.calls(), 1, "clustered specks should share one window");
    assert_eq!(report.inpainted, 5);

    let (PixelData::U16(a), PixelData::U16(b)) = (&original.data, &img.data) else {
        panic!("depth changed");
    };
    let mut unchanged_masked = 0usize;
    for i in 0..64 * 64 {
        if mask[i] {
            if (0..3).all(|c| a[i * 3 + c] == b[i * 3 + c]) {
                unchanged_masked += 1;
            }
        } else {
            for c in 0..3 {
                assert_eq!(a[i * 3 + c], b[i * 3 + c], "pixel {i} changed outside mask");
            }
        }
    }
    assert!(
        unchanged_masked < 10,
        "{unchanged_masked} masked pixels untouched -- a speck was missed"
    );
}

/// Specks that share a window are one step of progress, not five.
#[test]
fn clustered_specks_are_one_step_of_progress() {
    let mut img = noisy_image(64, 64);
    let mut mask = vec![false; 64 * 64];
    five_clustered_specks(&mut mask, 64, 0, 0);

    let mut inp = fixed_inpainter();
    let mut calls: Vec<(usize, usize)> = Vec::new();
    let report =
        fd_heal::heal_with_progress(&mut img, &mask, Some(&mut inp), &mut |done, total| {
            calls.push((done, total));
            std::ops::ControlFlow::Continue(())
        })
        .unwrap();

    assert_eq!(report.inpainted, 5);
    assert_eq!(calls, vec![(1, 1)]);
}

/// A thousand specks take less time than one window of a real model, so a
/// shared count would stand at 99% for nearly the whole heal.
#[test]
fn windows_are_counted_apart_from_the_quick_defects() {
    let mut img = ImageBuf {
        data: PixelData::U16(vec![20_000; 600 * 200 * 3]),
        ..noisy_image(600, 200)
    };
    let mut mask = vec![false; 600 * 200];
    for i in 0..10 {
        mask[20 * 600 + 20 + i * 10] = true;
    }
    for x0 in [200, 400] {
        for i in 0..40 * 40 {
            mask[(80 + i / 40) * 600 + x0 + i % 40] = true;
        }
    }
    let mut inp = fixed_inpainter();
    let mut calls = Vec::new();
    let report =
        fd_heal::heal_with_progress(&mut img, &mask, Some(&mut inp), &mut |done, total| {
            calls.push((done, total));
            std::ops::ControlFlow::Continue(())
        })
        .unwrap();
    assert_eq!((report.tiny, report.inpainted), (10, 2));
    assert_eq!(calls[9], (10, 12));
    assert_eq!(calls[10..], [(1, 2), (2, 2)]);
}

/// Two clusters of five specks each, further apart than a window reaches:
/// two clusters, two inpainter calls.
#[test]
fn far_apart_clusters_get_separate_calls() {
    let mut img = noisy_image(300, 64);
    let original = img.clone();
    let mut mask = vec![false; 300 * 64];
    five_clustered_specks(&mut mask, 300, 0, 0);
    five_clustered_specks(&mut mask, 300, 200, 0); // >150px from the first cluster

    let mut inp = fixed_inpainter();
    let report = heal(&mut img, &mask, Some(&mut inp)).unwrap();

    assert_eq!(inp.calls(), 2, "far-apart clusters must not share a window");
    assert_eq!(report.inpainted, 10);

    let (PixelData::U16(a), PixelData::U16(b)) = (&original.data, &img.data) else {
        panic!("depth changed");
    };
    for i in 0..300 * 64 {
        if !mask[i] {
            for c in 0..3 {
                assert_eq!(a[i * 3 + c], b[i * 3 + c], "pixel {i} changed outside mask");
            }
        }
    }
}

/// Pins the batching win: 8 well-separated clusters of 5 specks each (40
/// defects) must heal through roughly one inpainter call per cluster, not
/// one per defect. The bound leaves headroom so the test does not depend on
/// where exactly windows fall. The clusters sit on a 200px pitch, far more
/// than a 64px window can bridge.
#[test]
fn eight_clusters_share_windows_not_per_defect_calls() {
    let (width, height) = (742u32, 342u32);
    let mut img = noisy_image(width, height);
    let original = img.clone();
    let mut mask = vec![false; (width * height) as usize];
    for row in 0..2u32 {
        for col in 0..4u32 {
            five_clustered_specks(&mut mask, width, col * 200, row * 200);
        }
    }

    let mut inp = fixed_inpainter();
    let report = heal(&mut img, &mask, Some(&mut inp)).unwrap();

    assert_eq!(report.inpainted, 40);
    assert!(
        inp.calls() <= 12,
        "expected <= 12 batched calls for 8 clusters of 5 specks each, got {} \
         (per-defect healing of the same 40 defects would cost >= 40)",
        inp.calls()
    );

    let (PixelData::U16(a), PixelData::U16(b)) = (&original.data, &img.data) else {
        panic!("depth changed");
    };
    for i in 0..(width * height) as usize {
        if !mask[i] {
            for c in 0..3 {
                assert_eq!(a[i * 3 + c], b[i * 3 + c], "pixel {i} changed outside mask");
            }
        }
    }
}

/// A scratch from corner to corner, just too wide for the texture tier: the
/// box around it is almost all clean film.
fn diagonal_scratch(width: u32, height: u32) -> Vec<bool> {
    let mut mask = vec![false; (width * height) as usize];
    for y in 0..height {
        let x = y * width / height;
        for x in x..(x + 24).min(width) {
            mask[(y * width + x) as usize] = true;
        }
    }
    mask
}

/// The model must not run on windows without a single pixel to fill. The
/// scratch crosses 13 window interiors in x and 9 in y, so a path along it
/// touches at most 21 of the 117 in its box.
#[test]
fn a_diagonal_scratch_skips_empty_windows() {
    let mut img = noisy_image(600, 400);
    let mut inp = fixed_inpainter();
    heal(&mut img, &diagonal_scratch(600, 400), Some(&mut inp)).unwrap();
    assert!(inp.calls() <= 21, "{} windows for one scratch", inp.calls());
}

/// One long defect is minutes of work for a real model, so progress must
/// move, and cancel must bite, between its windows.
#[test]
fn cancel_takes_effect_between_the_windows_of_one_defect() {
    let mut img = noisy_image(600, 400);
    let before = img.data.clone();
    let mut inp = fixed_inpainter();
    let mut seen = Vec::new();
    let err = fd_heal::heal_with_progress(
        &mut img,
        &diagonal_scratch(600, 400),
        Some(&mut inp),
        &mut |done, total| {
            seen.push((done, total));
            if done == 3 {
                std::ops::ControlFlow::Break(())
            } else {
                std::ops::ControlFlow::Continue(())
            }
        },
    )
    .unwrap_err();
    assert!(matches!(err, fd_heal::HealError::Cancelled));
    assert_eq!(inp.calls(), 3);
    assert!(seen[0].1 > 3, "progress must count windows: {seen:?}");
    assert_eq!(
        img.data, before,
        "a cancelled heal must not touch the image"
    );
}
