use std::ops::ControlFlow;
use std::path::PathBuf;

use fd_infer::{Detector, DetectorSpec, Dust, Ep, FILM_DUST};
use fd_io::{ImageBuf, PixelData};
use ort::test_util::test_env;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures")
}

fn load_parity_input() -> (ImageBuf, u32, u32, f32) {
    let meta: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(fixtures().join("parity-meta.json")).unwrap(),
    )
    .unwrap();
    let (w, h) = (
        meta["width"].as_u64().unwrap() as u32,
        meta["height"].as_u64().unwrap() as u32,
    );
    let tol = meta["tolerance"].as_f64().unwrap() as f32;
    let bytes = std::fs::read(fixtures().join("parity-input.bin")).unwrap();
    let pixels: Vec<u16> = bytes
        .chunks_exact(2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect();
    assert_eq!(pixels.len(), (w * h) as usize);
    let img = ImageBuf {
        width: w,
        height: h,
        channels: 1,
        data: PixelData::U16(pixels),
        icc: None,
        exif: None,
    };
    (img, w, h, tol)
}

#[test]
fn probabilities_match_python_reference() {
    let (img, w, h, tol) = load_parity_input();
    let mut det = Detector::load(
        test_env(),
        &fixtures().join("tiny-detector.onnx"),
        Ep::Cpu,
        None,
    )
    .unwrap();
    let probs = det.probabilities(&img).unwrap();
    assert_eq!(probs.len(), (w * h) as usize);

    let expected_bytes = std::fs::read(fixtures().join("parity-expected.bin")).unwrap();
    let expected: Vec<f32> = expected_bytes
        .chunks_exact(2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]) as f32 / 65535.0)
        .collect();

    let mut max_diff = 0f32;
    for (a, b) in probs.iter().zip(expected.iter()) {
        max_diff = max_diff.max((a - b).abs());
    }
    assert!(
        max_diff < tol,
        "max deviation from Python reference: {max_diff} (tolerance {tol})"
    );
}

/// The app loads the detector CoreML-first with a CPU fallback (see
/// DetectorState::load), so its scans run on the CoreML EP while the parity
/// guarantee above is only proven for CPU. This asserts the EP swap the app
/// actually ships does not move the result: CoreML must match the CPU EP
/// within tolerance on the raw probabilities, and produce a bit-identical
/// thresholded mask -- the mask is what every downstream stage consumes.
/// The demo detector is there for its real U-Net operators (pooling,
/// transposed convolution, skip connections).
/// macOS-only: the CoreML EP does not exist on other targets.
#[cfg(target_os = "macos")]
#[test]
fn coreml_matches_the_cpu_ep() {
    let grey = load_parity_input().0;
    let default = DetectorSpec::default();
    assert_coreml_matches_cpu("tiny-detector.onnx", default, &grey);
    assert_coreml_matches_cpu("demo-detector.onnx", default, &grey);
    assert_coreml_matches_cpu("film-detector.onnx", FILM_SPEC, &film_scan());
}

#[cfg(target_os = "macos")]
fn assert_coreml_matches_cpu(name: &str, spec: DetectorSpec, img: &ImageBuf) {
    let model = fixtures().join(name);
    let load = |ep| Detector::load_with_spec(test_env(), &model, ep, None, spec);

    let mut cpu = load(Ep::Cpu).unwrap();
    let cpu_probs = cpu.probabilities(img).unwrap();

    // A virtual machine may have no usable CoreML, and then there is nothing to
    // compare: skip. CI looks for the "max prob diff" line below to tell a skip
    // from a pass. CoreML that starts but declines these models is not that
    // case, it is a regression, so it fails.
    let mut ml = match load(Ep::CoreML) {
        Ok(ml) => ml,
        Err(reason) => {
            let reason = reason.to_string();
            assert!(!reason.contains("CoreML can run only"), "{reason}");
            eprintln!("CoreML EP unavailable, skipping parity check: {reason}");
            return;
        }
    };
    let ml_probs = ml.probabilities(img).unwrap();
    assert_eq!(ml_probs.len(), cpu_probs.len());

    let mut max_diff = 0f32;
    for (a, b) in cpu_probs.iter().zip(ml_probs.iter()) {
        max_diff = max_diff.max((a - b).abs());
    }
    eprintln!("CoreML-vs-CPU max prob diff: {max_diff} ({name})");

    // Thresholded parity is the operational contract: the mask, not the raw
    // probability, is what tiling/healing consume.
    for (t, &p_cpu) in cpu_probs.iter().enumerate() {
        assert_eq!(
            p_cpu > 0.5,
            ml_probs[t] > 0.5,
            "CoreML and CPU disagree on the 0.5 mask at pixel {t}: cpu={p_cpu}, coreml={}",
            ml_probs[t]
        );
    }

    // Raw-probability tolerance: EP arithmetic differs, so this is looser than
    // the Python-reference tolerance, but still tight enough to catch a real
    // regression. The measured deviation is at most ~4e-6 (fp noise), so 0.01
    // leaves wide margin while still failing on any material divergence.
    const COREML_CPU_TOL: f32 = 0.01;
    assert!(
        max_diff < COREML_CPU_TOL,
        "CoreML deviates from CPU by {max_diff} (tolerance {COREML_CPU_TOL})"
    );
}

/// A model CoreML declines must come back as an error, not as a detector that
/// claims CoreML and runs on the CPU.
#[cfg(target_os = "macos")]
#[test]
fn coreml_load_refuses_a_model_that_would_run_on_the_cpu() {
    let model = fixtures().join("cpu-only-detector.onnx");
    assert!(Detector::load(test_env(), &model, Ep::Cpu, None).is_ok());
    let Err(err) = Detector::load(test_env(), &model, Ep::CoreML, None) else {
        panic!("loaded on CoreML although it runs none of the model");
    };
    assert!(
        err.to_string().contains("0 of the model's 1 nodes"),
        "{err}"
    );
}

/// The app's detections are the bare probabilities, quantized, when the spec has
/// no contrast filter.
#[test]
fn detect_quantizes_the_probabilities() {
    let (img, ..) = load_parity_input();
    let mut det = Detector::load(
        test_env(),
        &fixtures().join("tiny-detector.onnx"),
        Ep::Cpu,
        None,
    )
    .unwrap();
    let probs = det.probabilities(&img).unwrap();
    let map = det.detect(&img, Dust::Light, &mut go_on).unwrap();
    let quantized: Vec<u8> = probs.iter().map(|&p| fd_tiles::quantize_prob(p)).collect();
    assert!(map == quantized);
}

#[test]
fn progress_callback_fires_once_per_tile_with_monotonic_done() {
    // 600x600 against TILE=512/OVERLAP=64 (stride 448) tiles into a 2x2 grid
    // -- small enough to run fast on the CPU EP while still exercising more
    // than one tile in each axis.
    let img = ImageBuf {
        width: 600,
        height: 600,
        channels: 1,
        data: PixelData::U8(vec![128; 600 * 600]),
        icc: None,
        exif: None,
    };
    let mut det = Detector::load(
        test_env(),
        &fixtures().join("tiny-detector.onnx"),
        Ep::Cpu,
        None,
    )
    .unwrap();
    let mut calls: Vec<(usize, usize)> = Vec::new();
    let map = det
        .detect(&img, Dust::Light, &mut |done, total| {
            calls.push((done, total));
            ControlFlow::Continue(())
        })
        .unwrap();
    assert_eq!(map.len(), 600 * 600);

    assert_eq!(calls.len(), 4, "2x2 tile grid should fire exactly 4 times");
    let total = calls[0].1;
    for (i, &(done, t)) in calls.iter().enumerate() {
        assert_eq!(done, i + 1, "done must be monotonic starting at 1");
        assert_eq!(t, total, "total must stay constant across calls");
    }
    assert_eq!(total, calls.len(), "total must equal the number of calls");
}

/// A Break from the per-tile callback aborts the detect with
/// InferError::Cancelled after the current tile -- an operator cancelling a
/// queued-roll detect should not wait out hundreds of remaining tiles.
#[test]
fn break_from_progress_cancels_the_detect() {
    let img = ImageBuf {
        width: 600,
        height: 600,
        channels: 1,
        data: PixelData::U8(vec![128; 600 * 600]),
        icc: None,
        exif: None,
    };
    let mut det = Detector::load(
        test_env(),
        &fixtures().join("tiny-detector.onnx"),
        Ep::Cpu,
        None,
    )
    .unwrap();
    let mut calls = 0usize;
    let err = det
        .detect(&img, Dust::Light, &mut |_, _| {
            calls += 1;
            ControlFlow::Break(())
        })
        .unwrap_err();
    assert!(matches!(err, fd_infer::InferError::Cancelled));
    // Break after the first tile stops the loop: no further callbacks on a
    // 2x2 grid that would otherwise fire 4 times.
    assert_eq!(calls, 1);
}

#[test]
fn rgb_input_to_gray_model_is_adapted() {
    // 3-channel image against the 1-channel tiny detector must not error
    let img = ImageBuf {
        width: 100,
        height: 80,
        channels: 3,
        data: PixelData::U8(vec![100; 100 * 80 * 3]),
        icc: None,
        exif: None,
    };
    let mut det = Detector::load(
        test_env(),
        &fixtures().join("tiny-detector.onnx"),
        Ep::Cpu,
        None,
    )
    .unwrap();
    let probs = det.probabilities(&img).unwrap();
    assert_eq!(probs.len(), 100 * 80);
}

fn load_bad(name: &str) -> Result<Detector, String> {
    let path = fixtures().join("bad-detectors").join(name);
    Detector::load(test_env(), &path, Ep::Cpu, None).map_err(|e| e.to_string())
}

/// Anything that is not a detector is refused when it is loaded. It used to
/// panic, there or in the middle of a detect.
#[test]
fn load_refuses_models_that_are_not_detectors() {
    for (name, reason) in [
        ("two-inputs.onnx", "2 inputs and 1 outputs"),
        ("rank-3.onnx", "its input has 3 dimensions"),
        ("two-channels.onnx", "unsupported input channels: 2"),
        ("tile-256.onnx", "not one 512x512 tile"),
        ("integer-output.onnx", "not float32"),
        ("three-maps.onnx", "its output has 3 channels"),
        ("half-size-output.onnx", "answered a 512x512 tile with"),
        // An inpainter: the file most likely to be mixed up with a detector.
        ("../tiny-inpaint.onnx", "2 inputs and 1 outputs"),
    ] {
        let Err(err) = load_bad(name) else {
            panic!("{name} was loaded as a detector");
        };
        assert!(err.contains(reason), "{name}: {err}");
    }
}

/// NaN becomes 0 when it is quantized, so without this a broken model would
/// report a clean scan.
#[test]
fn output_that_is_not_a_number_fails_the_detect() {
    let mut det = load_bad("nan-in-shadows.onnx").unwrap();
    let mut pixels = vec![200u8; 600 * 540];
    let img = |pixels: Vec<u8>| ImageBuf {
        width: 600,
        height: 540,
        channels: 1,
        data: PixelData::U8(pixels),
        icc: None,
        exif: None,
    };
    assert!(det.probabilities(&img(pixels.clone())).is_ok());
    pixels[539 * 600 + 599] = 0; // one bad pixel, in the last tile
    let Err(err) = det.probabilities(&img(pixels)) else {
        panic!("a result with NaN in it passed for a clean scan");
    };
    assert!(err.to_string().contains("not a number"), "{err}");
}

/// The stand-in detector sees contrasts of 2.5 in the faint patches and 5 in the
/// dust, so the filter sits between the two.
const FILM_SPEC: DetectorSpec = DetectorSpec {
    min_contrast: Some(4.0),
    ..FILM_DUST
};

fn film_detector() -> Detector {
    let path = fixtures().join("film-detector.onnx");
    Detector::load_with_spec(test_env(), &path, Ep::Cpu, None, FILM_SPEC).unwrap()
}

/// An inverted colour negative with dust on it, from make_engine_fixtures.py.
fn film_scan() -> ImageBuf {
    let samples = std::fs::read(fixtures().join("film-parity-input.bin")).unwrap();
    ImageBuf::new(530, 300, 3, PixelData::U8(samples), None, None).unwrap()
}

fn go_on(_done: usize, _total: usize) -> ControlFlow<()> {
    ControlFlow::Continue(())
}

/// The whole path of a film detector against the Python reference: three
/// channels, the input mapping, a model with its own sigmoid, faint detections
/// lowered.
#[test]
fn film_detection_matches_the_python_reference() {
    let map = film_detector()
        .detect(&film_scan(), Dust::Light, &mut go_on)
        .unwrap();
    let expected = std::fs::read(fixtures().join("film-parity-expected.bin")).unwrap();
    assert_eq!(map.len(), expected.len());
    let max_diff = map.iter().zip(&expected).map(|(a, b)| a.abs_diff(*b)).max();
    assert!(
        max_diff <= Some(1),
        "off by {max_diff:?} of 255 from the Python reference"
    );
    assert!(map.iter().filter(|&&q| q > 128).count() > 500);
}

/// The scan has 16 patches that hardly stand out of the grain. They are hidden
/// at the default threshold and come back when the slider goes down.
#[test]
fn faint_detections_are_one_step_of_the_slider_away() {
    let count = |min_contrast, threshold: u8| {
        let spec = DetectorSpec {
            min_contrast,
            ..FILM_SPEC
        };
        let path = fixtures().join("film-detector.onnx");
        let map = Detector::load_with_spec(test_env(), &path, Ep::Cpu, None, spec)
            .unwrap()
            .detect(&film_scan(), Dust::Light, &mut go_on)
            .unwrap();
        map.iter().filter(|&&q| q > threshold).count()
    };
    let (half, forty_percent) = (128, 102);
    assert!(count(Some(4.0), half) < count(None, half));
    assert_eq!(count(Some(4.0), forty_percent), count(None, forty_percent));
}

/// Cancel works after the last tile too, while faint detections are looked for.
#[test]
fn break_after_the_last_tile_cancels_the_detect() {
    let mut calls = Vec::new();
    let result = film_detector().detect(&film_scan(), Dust::Light, &mut |done, total| {
        calls.push((done, total));
        match calls.len() {
            3 => ControlFlow::Break(()),
            _ => ControlFlow::Continue(()),
        }
    });
    assert!(matches!(result, Err(fd_infer::InferError::Cancelled)));
    assert_eq!(calls, [(1, 2), (2, 2), (2, 2)]);
}

/// Without knowing how the dust stands out, the filter would hide real dust.
#[test]
fn a_contrast_filter_needs_a_film_spec() {
    let spec = DetectorSpec {
        min_contrast: Some(2.5),
        ..DetectorSpec::default()
    };
    let path = fixtures().join("tiny-detector.onnx");
    let loaded = Detector::load_with_spec(test_env(), &path, Ep::Cpu, None, spec);
    assert!(loaded.is_err_and(|e| e.to_string().contains("contrast filter")));
}

/// The same dust on a slide is dark. Told the wrong way round, the model finds
/// none of it, which is why the caller has to say.
#[test]
fn dust_is_found_only_when_it_stands_out_as_stated() {
    let scan = film_scan();
    let PixelData::U8(samples) = &scan.data else {
        unreachable!()
    };
    let dark = samples.iter().map(|&v| 255 - v).collect();
    let slide = ImageBuf::new(530, 300, 3, PixelData::U8(dark), None, None).unwrap();

    let mut det = film_detector();
    let light = det.detect(&scan, Dust::Light, &mut go_on).unwrap();
    let dark = det.detect(&slide, Dust::Dark, &mut go_on).unwrap();
    assert!(light.iter().zip(&dark).all(|(a, b)| a.abs_diff(*b) <= 1));

    let wrong = det.detect(&scan, Dust::Dark, &mut go_on).unwrap();
    assert!(light
        .iter()
        .zip(&wrong)
        .all(|(&a, &b)| a <= 128 || b <= 128));
}

/// Film transmission is per colour, so a grey model cannot take it.
#[test]
fn a_film_spec_needs_a_colour_model() {
    let path = fixtures().join("tiny-detector.onnx");
    let loaded = Detector::load_with_spec(test_env(), &path, Ep::Cpu, None, FILM_SPEC);
    assert!(matches!(loaded, Err(fd_infer::InferError::Channels(1))));
}

/// The app loads a downloaded model from the bytes it has checked. That has to
/// be the same detector, on CoreML too.
#[test]
fn a_detector_from_bytes_is_the_one_from_the_file() {
    let bytes = std::fs::read(fixtures().join("film-detector.onnx")).unwrap();
    let expected = film_detector()
        .detect(&film_scan(), Dust::Light, &mut go_on)
        .unwrap();
    let load = |ep| Detector::load_from_bytes(test_env(), &bytes, ep, None, FILM_SPEC);
    let map = load(Ep::Cpu)
        .unwrap()
        .detect(&film_scan(), Dust::Light, &mut go_on)
        .unwrap();
    assert!(map == expected);
    // Not every machine has CoreML; the parity test above says when it is a fault.
    if let Ok(mut on_coreml) = load(Ep::CoreML) {
        let map = on_coreml
            .detect(&film_scan(), Dust::Light, &mut go_on)
            .unwrap();
        assert!(map.iter().zip(&expected).all(|(a, b)| a.abs_diff(*b) <= 3));
    }
}
