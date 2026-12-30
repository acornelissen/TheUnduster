//! Speed of one detector tile, CPU against CoreML. Ignored by default because
//! it measures the machine. Run it in release mode on an idle Mac:
//!
//!   cargo test --release -p fd-infer --test tile_speed -- --ignored --nocapture
//!
//! Set UNDUSTER_BENCH_MODEL to a detector file to measure that instead of the
//! demo detector.
#![cfg(target_os = "macos")]

use std::path::{Path, PathBuf};
use std::time::Instant;

use fd_infer::{Detector, Ep, TILE};
use fd_io::{ImageBuf, PixelData};

const RUNS: usize = 30;
/// About twice what the slowest intended model needs; the CPU takes far more.
const COREML_LIMIT_MS: f64 = 30.0;

fn one_tile() -> ImageBuf {
    let bytes = std::fs::read(fixtures().join("parity-input.bin")).unwrap();
    let pixels: Vec<u16> = bytes
        .chunks_exact(2)
        .take(TILE * TILE)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect();
    ImageBuf {
        width: TILE as u32,
        height: TILE as u32,
        channels: 1,
        data: PixelData::U16(pixels),
        icc: None,
        exif: None,
    }
}

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures")
}

/// Median milliseconds per tile, and the last run's probabilities.
fn measure(model: &Path, ep: Ep, img: &ImageBuf) -> (f64, Vec<f32>) {
    let mut det = Detector::load(ort::test_util::test_env(), model, ep, None).unwrap();
    let mut probs = det.probabilities(img).unwrap(); // the first run warms up
    let mut ms: Vec<f64> = (0..RUNS)
        .map(|_| {
            let start = Instant::now();
            probs = det.probabilities(img).unwrap();
            start.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    ms.sort_by(f64::total_cmp);
    (ms[RUNS / 2], probs)
}

#[test]
#[ignore = "measures the machine it runs on"]
fn coreml_tile_speed() {
    let model = std::env::var_os("UNDUSTER_BENCH_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| fixtures().join("demo-detector.onnx"));
    let img = one_tile();
    let (cpu_ms, cpu) = measure(&model, Ep::Cpu, &img);
    let (coreml_ms, coreml) = measure(&model, Ep::CoreML, &img);
    let max_diff = cpu
        .iter()
        .zip(&coreml)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    println!("CPU {cpu_ms:.1} ms, CoreML {coreml_ms:.1} ms per tile, max prob diff {max_diff:e}");
    assert!(
        coreml_ms < COREML_LIMIT_MS,
        "CoreML needs {coreml_ms:.1} ms per tile (limit {COREML_LIMIT_MS} ms)"
    );
}
