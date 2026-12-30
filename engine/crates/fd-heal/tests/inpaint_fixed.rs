use std::path::PathBuf;

use fd_heal::{Inpainter, OutputRange};

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures")
}

#[test]
fn fixed_contract_is_detected_and_output_unscaled() {
    let mut inp = Inpainter::load(
        ort::test_util::test_env(),
        &std::fs::read(fixtures().join("tiny-inpaint-fixed.onnx")).unwrap(),
        OutputRange::ZeroTo255,
    )
    .expect("fixed fixture loads");
    assert_eq!(inp.window_size(), Some(64));

    let n = 64usize;
    let planes = [
        vec![0.25f32; n * n],
        vec![0.5f32; n * n],
        vec![0.75f32; n * n],
    ];
    let mut mask = vec![false; n * n];
    for y in 20..40 {
        for x in 20..40 {
            mask[y * n + x] = true;
        }
    }
    let out = inp.inpaint(&planes, &mask, n, n).expect("inpaint runs");
    // unmasked pixels come back in [0,1], not 0-255: the adapter unscales
    assert!((out[0][0] - 0.25).abs() < 1e-3, "got {}", out[0][0]);
    assert!((out[2][0] - 0.75).abs() < 1e-3);
    // masked pixels are the channel mean (mean-fill fixture semantics)
    assert!((out[1][30 * n + 30] - 0.5).abs() < 1e-2);
}

#[test]
fn fixed_contract_rejects_wrong_crop_size() {
    let mut inp = Inpainter::load(
        ort::test_util::test_env(),
        &std::fs::read(fixtures().join("tiny-inpaint-fixed.onnx")).unwrap(),
        OutputRange::ZeroTo255,
    )
    .expect("fixed fixture loads");
    let planes = [
        vec![0f32; 32 * 32],
        vec![0f32; 32 * 32],
        vec![0f32; 32 * 32],
    ];
    let mask = vec![false; 32 * 32];
    assert!(inp.inpaint(&planes, &mask, 32, 32).is_err());
}

#[test]
fn dynamic_contract_unchanged() {
    let mut inp = Inpainter::load(
        ort::test_util::test_env(),
        &std::fs::read(fixtures().join("tiny-inpaint.onnx")).unwrap(),
        OutputRange::ZeroToOne,
    )
    .expect("dynamic fixture loads");
    assert_eq!(inp.window_size(), None);
    let planes = [
        vec![0.5f32; 24 * 16],
        vec![0.5f32; 24 * 16],
        vec![0.5f32; 24 * 16],
    ];
    let mask = vec![false; 24 * 16];
    let out = inp
        .inpaint(&planes, &mask, 24, 16)
        .expect("dynamic path still works");
    assert!((out[0][0] - 0.5).abs() < 1e-3);
}

/// Written back as they are, they would come out black.
#[test]
fn output_that_is_not_a_number_is_an_error() {
    let mut inp = Inpainter::load(
        ort::test_util::test_env(),
        &std::fs::read(fixtures().join("tiny-inpaint.onnx")).unwrap(),
        OutputRange::ZeroToOne,
    )
    .unwrap();
    for bad in [f32::NAN, f32::INFINITY] {
        // The fixture fills with the mean of the crop, so this spreads.
        let mut planes = [vec![0.5f32; 64], vec![0.5f32; 64], vec![0.5f32; 64]];
        planes[1][0] = bad;
        let mut mask = vec![false; 64];
        mask[20] = true;
        let err = inp.inpaint(&planes, &mask, 8, 8).unwrap_err();
        assert!(err.to_string().contains("not a number"), "{err}");
    }
}

#[test]
fn a_model_for_another_job_is_refused_when_it_loads() {
    let detector = std::fs::read(fixtures().join("tiny-detector.onnx")).unwrap();
    let env = ort::test_util::test_env();
    let Err(err) = Inpainter::load(env, &detector, OutputRange::ZeroToOne) else {
        panic!("a detector loaded as an inpainter");
    };
    assert!(err.to_string().contains("mask"), "{err}");
}
