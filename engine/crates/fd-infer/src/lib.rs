//! Tiled ONNX detection. The tiling arithmetic mirrors
//! training/src/unduster_training/detectors.py (the reference):
//! 512px tiles, 64px overlap (stride 448), edge-replicate padding,
//! probability averaging in overlaps.

use std::ops::ControlFlow;
use std::path::Path;

use fd_io::ImageBuf;
use ndarray::Array4;
use ort::ep::{self, ArbitrarilyConfigurableExecutionProvider};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::{TensorElementType, ValueType};

mod session;
pub use session::{environment, session_builder, Environment};

pub const TILE: usize = 512;
pub const OVERLAP: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ep {
    Cpu,
    CoreML,
}

#[derive(Debug, thiserror::Error)]
pub enum InferError {
    #[error("cannot load model {path}: {reason}")]
    Load { path: String, reason: String },
    #[error("inference failed: {0}")]
    Run(String),
    #[error("model has unsupported input channels: {0}")]
    Channels(i64),
    #[error("model is not a detector: {0}")]
    NotADetector(String),
    /// The progress callback returned `Break`: the caller asked for a
    /// cooperative abort. Mirrors `fd_heal::HealError::Cancelled`.
    #[error("detect cancelled")]
    Cancelled,
}

pub struct Detector {
    session: Session,
    input_name: String,
    in_ch: usize,
}

/// Rec.709 grey, matching unduster_training.io.to_gray.
///
/// Streams straight from the native pixels: going through to_f32 first
/// materializes an interleaved f32 copy of the whole image (2 GB for a
/// 168MP RGB scan) only to immediately reduce it, and that transient spike
/// was enough to push the app past the OS memory watchdog on real color
/// rolls. Normalization and operation order are kept identical to the
/// to_f32-based reduction so the output stays bit-for-bit the same (pinned
/// by gray_matches_to_f32_reference_u8_and_u16).
fn to_gray_f32(img: &ImageBuf) -> Vec<f32> {
    if img.channels == 1 {
        return img.to_f32();
    }
    match &img.data {
        fd_io::PixelData::U8(v) => v
            .chunks_exact(3)
            .map(|p| {
                0.2126 * (p[0] as f32 / 255.0)
                    + 0.7152 * (p[1] as f32 / 255.0)
                    + 0.0722 * (p[2] as f32 / 255.0)
            })
            .collect(),
        fd_io::PixelData::U16(v) => v
            .chunks_exact(3)
            .map(|p| {
                0.2126 * (p[0] as f32 / 65535.0)
                    + 0.7152 * (p[1] as f32 / 65535.0)
                    + 0.0722 * (p[2] as f32 / 65535.0)
            })
            .collect(),
    }
}

/// Channel-first planes, adapting channel count to the model.
fn planes_for(img: &ImageBuf, in_ch: usize) -> Vec<Vec<f32>> {
    if in_ch == 1 {
        vec![to_gray_f32(img)]
    } else if img.channels == 1 {
        let g = img.to_f32();
        vec![g.clone(), g.clone(), g]
    } else {
        let f = img.to_f32();
        let n = (img.width * img.height) as usize;
        let mut planes = vec![vec![0f32; n]; 3];
        for i in 0..n {
            for (c, plane) in planes.iter_mut().enumerate() {
                plane[i] = f[i * 3 + c];
            }
        }
        planes
    }
}

/// Number of tile starts a single axis of length `len` visits under
/// `probabilities`'s tiling loop, given `stride = TILE - OVERLAP`. Written
/// as the same do-while shape as that loop's own `x0`/`y0` advance-and-break
/// arithmetic (start at 0, process, then break or advance by `stride`) so
/// the two can never drift apart -- this just counts iterations instead of
/// running them.
fn tile_start_count(len: usize, stride: usize) -> usize {
    let limit = len.saturating_sub(OVERLAP).max(1);
    let mut pos = 0usize;
    let mut n = 1usize;
    while pos + stride < limit {
        pos += stride;
        n += 1;
    }
    n
}

/// Checks that the model is a detector this crate can run and returns its
/// channel count. Dimensions the model leaves open are negative here; the trial
/// run at the end of `load` checks what they turn into.
fn check_signature(session: &Session) -> Result<usize, InferError> {
    let bad = |what: String| Err(InferError::NotADetector(what));
    let ([input], [output]) = (session.inputs(), session.outputs()) else {
        return bad(format!(
            "it has {} inputs and {} outputs, not one of each",
            session.inputs().len(),
            session.outputs().len()
        ));
    };
    for (role, value) in [("input", input.dtype()), ("output", output.dtype())] {
        let ValueType::Tensor { ty, shape, .. } = value else {
            return bad(format!("its {role} is not a tensor"));
        };
        if *ty != TensorElementType::Float32 {
            return bad(format!("its {role} is {ty}, not float32"));
        }
        let fits = |dim: i64, want: usize| dim < 0 || dim == want as i64;
        let &[batch, channels, height, width] = &shape[..] else {
            return bad(format!("its {role} has {} dimensions, not 4", shape.len()));
        };
        if !fits(batch, 1) || !fits(height, TILE) || !fits(width, TILE) {
            return bad(format!(
                "its {role} is {batch}x{channels}x{height}x{width}, not one {TILE}x{TILE} tile"
            ));
        }
        if role == "output" && !fits(channels, 1) {
            return bad(format!("its output has {channels} channels, not 1"));
        }
    }
    match input.dtype().tensor_shape().map(|dims| dims[1]) {
        Some(1) => Ok(1),
        Some(3) => Ok(3),
        other => Err(InferError::Channels(other.unwrap_or(-1))),
    }
}

/// Names of the input dimensions the model leaves open, paired with the only
/// sizes the tiler ever sends: one tile per run, TILE x TILE.
fn open_dimensions(input: &ValueType) -> Vec<(String, i64)> {
    let ValueType::Tensor {
        shape,
        dimension_symbols,
        ..
    } = input
    else {
        return Vec::new();
    };
    let tile = [Some(1), None, Some(TILE as i64), Some(TILE as i64)];
    shape
        .iter()
        .zip(dimension_symbols.iter())
        .zip(tile)
        .filter(|((&dim, name), _)| dim < 0 && !name.is_empty())
        .filter_map(|((_, name), size)| Some((name.to_string(), size?)))
        .collect()
}

fn coreml_provider() -> ep::CoreML {
    // MLProgram, not the default NeuralNetwork format: that one is a little
    // faster but its probabilities drift from the CPU's by a few hundredths,
    // where MLProgram agrees to about 1e-5.
    //
    // The static shape option is written by hand because ort 2.0.0-rc.15's
    // with_static_input_shapes(true) sends "true", and ONNX Runtime ignores
    // everything but "1".
    ep::CoreML::default()
        .with_model_format(ep::coreml::ModelFormat::MLProgram)
        .with_compute_units(ep::coreml::ComputeUnits::CPUAndGPU)
        .with_arbitrary_config("RequireStaticInputShapes", "1")
}

impl Detector {
    /// Loads the model onto `ep`, or fails: asking for CoreML never returns a
    /// detector that quietly runs on the CPU. Falling back is the caller's
    /// decision, and the error says why it is needed.
    ///
    /// `coreml_cache` is where CoreML keeps its compiled copy of the model;
    /// without it the model is compiled again on every load. The directory
    /// must belong to this exact model file, because ONNX Runtime does not
    /// notice when a cached model has changed weights.
    pub fn load(
        env: &Environment,
        path: &Path,
        ep: Ep,
        coreml_cache: Option<&Path>,
    ) -> Result<Detector, InferError> {
        let mk_err = |reason: String| InferError::Load {
            path: path.display().to_string(),
            reason,
        };

        // Read the input's shape first: its open dimensions have to be fixed
        // while the real session is being built.
        let probe = session_builder(env)
            .map_err(mk_err)?
            .with_optimization_level(GraphOptimizationLevel::Disable)
            .map_err(|e| mk_err(e.to_string()))?
            .commit_from_file(path)
            .map_err(|e| mk_err(e.to_string()))?;
        let in_ch = check_signature(&probe)?;
        let input = &probe.inputs()[0];
        let input_name = input.name().to_string();

        let mut builder = session_builder(env).map_err(mk_err)?;
        for (name, size) in open_dimensions(input.dtype()) {
            builder = builder
                .with_dimension_override(name, size)
                .map_err(|e| mk_err(e.to_string()))?;
        }
        // The session lives for the whole app run and serves hundreds of
        // same-shaped tile inferences per scanned frame. The default CPU
        // arena retains its high-water mark for the session's lifetime, so
        // run without an arena and without memory-pattern preallocation:
        // measured neutral on speed and peak, but freed pages return to the
        // OS between frames instead of accruing in a long-lived arena.
        builder = builder
            .with_memory_pattern(false)
            .map_err(|e| mk_err(e.to_string()))?
            .with_execution_providers([ep::CPU::default().with_arena_allocator(false).build()])
            .map_err(|e| mk_err(e.to_string()))?;
        if ep == Ep::CoreML {
            let mut coreml = coreml_provider();
            if let Some(dir) = coreml_cache.and_then(Path::to_str) {
                coreml = coreml.with_model_cache_dir(dir);
            }
            builder = builder
                .with_config_entry(session::RECORD_ASSIGNMENT, "1")
                .map_err(|e| mk_err(e.to_string()))?
                .with_execution_providers([coreml.build().error_on_failure()])
                .map_err(|e| mk_err(e.to_string()))?;
        }
        let session = builder
            .commit_from_file(path)
            .map_err(|e| mk_err(e.to_string()))?;
        if ep == Ep::CoreML {
            // A stray unsupported node is fine. A model mostly on the CPU is
            // slower than one entirely on it.
            let (coreml, total) = session::coreml_share(&session).map_err(mk_err)?;
            if coreml * 2 <= total {
                return Err(mk_err(format!(
                    "CoreML can run only {coreml} of the model's {total} nodes"
                )));
            }
        }
        let mut detector = Detector {
            session,
            input_name,
            in_ch,
        };
        // A model that leaves its output size open shows what it really
        // returns only when it runs.
        detector.run_tile(&Array4::from_elem((1, in_ch, TILE, TILE), 0.5))?;
        Ok(detector)
    }

    /// The model's TILE x TILE answer to one tile, row by row.
    fn run_tile(&mut self, tile: &Array4<f32>) -> Result<Vec<f32>, InferError> {
        let run_err = |e: ort::Error| InferError::Run(e.to_string());
        let tensor = ort::value::TensorRef::from_array_view(tile.view()).map_err(run_err)?;
        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => tensor])
            .map_err(run_err)?;
        let (shape, values) = outputs[0].try_extract_tensor::<f32>().map_err(run_err)?;
        if shape[..] != [1, 1, TILE as i64, TILE as i64] {
            return Err(InferError::NotADetector(format!(
                "it answered a {TILE}x{TILE} tile with a {shape} tensor"
            )));
        }
        // Quantizing would turn NaN into "no defect", and a broken model would
        // look like a clean scan.
        if values.iter().any(|v| !v.is_finite()) {
            return Err(InferError::Run(
                "the model gave a result that is not a number".into(),
            ));
        }
        Ok(values.to_vec())
    }

    pub fn probabilities(&mut self, img: &ImageBuf) -> Result<Vec<f32>, InferError> {
        self.probabilities_with_progress(img, &mut |_, _| ControlFlow::Continue(()))
    }

    /// `probabilities` with a per-tile progress callback `(done, total)`,
    /// called once per completed tile -- mirrors `fd_heal::heal_with_progress`'s
    /// shape exactly. A 168MP frame tiles into ~870 512px windows; on the
    /// CoreML EP the whole detect still takes several seconds, so the
    /// callback lets the app show motion instead of a frozen "Detecting..."
    /// label.
    ///
    /// The callback's return value is a cooperative stop signal, again
    /// mirroring `heal_with_progress`: `Break` aborts after the current tile
    /// with `InferError::Cancelled` and no probabilities are returned.
    pub fn probabilities_with_progress(
        &mut self,
        img: &ImageBuf,
        progress: &mut dyn FnMut(usize, usize) -> ControlFlow<()>,
    ) -> Result<Vec<f32>, InferError> {
        let planes = planes_for(img, self.in_ch);
        let (w, h) = (img.width as usize, img.height as usize);
        let stride = TILE - OVERLAP;
        let mut acc = vec![0f32; w * h];
        let mut weight = vec![0f32; w * h];

        // Counted with the identical start/break arithmetic as the tiling
        // loop below (isomorphic, not reimplemented from scratch), so this
        // can never drift from the actual number of tiles the loop visits.
        let total = tile_start_count(h, stride) * tile_start_count(w, stride);
        let mut done = 0usize;

        let mut y0 = 0usize;
        loop {
            let mut x0 = 0usize;
            loop {
                let y1 = (y0 + TILE).min(h);
                let x1 = (x0 + TILE).min(w);
                // Edge-replicate padded TILE x TILE tensor; replication clamps
                // into the cropped tile's own extent, matching numpy's
                // np.pad(tile, mode="edge") on the crop.
                let mut tile = Array4::<f32>::zeros((1, self.in_ch, TILE, TILE));
                for (c, plane) in planes.iter().enumerate() {
                    for ty in 0..TILE {
                        let sy = (y0 + ty).min(y1 - 1);
                        for tx in 0..TILE {
                            let sx = (x0 + tx).min(x1 - 1);
                            tile[[0, c, ty, tx]] = plane[sy * w + sx];
                        }
                    }
                }
                let logits = self.run_tile(&tile)?;
                for ty in 0..(y1 - y0) {
                    for tx in 0..(x1 - x0) {
                        let l = logits[ty * TILE + tx];
                        let p = 1.0 / (1.0 + (-l).exp());
                        let idx = (y0 + ty) * w + (x0 + tx);
                        acc[idx] += p;
                        weight[idx] += 1.0;
                    }
                }
                done += 1;
                if progress(done, total).is_break() {
                    return Err(InferError::Cancelled);
                }
                if x0 + stride >= w.saturating_sub(OVERLAP).max(1) {
                    break;
                }
                x0 += stride;
            }
            if y0 + stride >= h.saturating_sub(OVERLAP).max(1) {
                break;
            }
            y0 += stride;
        }
        for i in 0..acc.len() {
            acc[i] /= weight[i];
        }
        Ok(acc)
    }

    pub fn mask(&mut self, img: &ImageBuf, threshold: f32) -> Result<Vec<bool>, InferError> {
        Ok(self
            .probabilities(img)?
            .iter()
            .map(|&p| p > threshold)
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fd_io::PixelData;

    fn rgb_image(data: PixelData, w: u32, h: u32) -> ImageBuf {
        ImageBuf {
            width: w,
            height: h,
            channels: 3,
            data,
            icc: None,
            exif: None,
        }
    }

    /// The film-dust detector is about seven times slower on CoreML when its
    /// tile size is left open, so CoreML must decline such a model.
    #[cfg(target_os = "macos")]
    #[test]
    fn coreml_declines_a_model_with_an_open_tile_size() {
        let model = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/tiny-detector.onnx");
        let session = session_builder(ort::test_util::test_env())
            .unwrap()
            .with_config_entry(session::RECORD_ASSIGNMENT, "1")
            .unwrap()
            .with_execution_providers([coreml_provider().build().error_on_failure()])
            .unwrap()
            .commit_from_file(model)
            .unwrap();
        assert_eq!(session::coreml_share(&session).unwrap(), (0, 3));
    }

    fn pseudo_random_bytes(n: usize) -> Vec<u8> {
        let mut s = 7u32;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 24) as u8
            })
            .collect()
    }

    /// The streaming gray path must be bit-identical to the reference
    /// reduction over to_f32 (same normalization, same operation order) --
    /// the detector's output feeds threshold comparisons, so even 1-ulp
    /// drift would move defect boundaries between releases.
    #[test]
    fn gray_matches_to_f32_reference_u8_and_u16() {
        let (w, h) = (37u32, 23u32);
        let n = (w * h) as usize;

        let bytes = pseudo_random_bytes(n * 3);
        let img8 = rgb_image(PixelData::U8(bytes.clone()), w, h);
        let reference8: Vec<f32> = img8
            .to_f32()
            .chunks_exact(3)
            .map(|p| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2])
            .collect();
        assert_eq!(to_gray_f32(&img8), reference8);

        let words: Vec<u16> = pseudo_random_bytes(n * 3)
            .into_iter()
            .map(|b| (b as u16) << 8 | 0x2f)
            .collect();
        let img16 = rgb_image(PixelData::U16(words), w, h);
        let reference16: Vec<f32> = img16
            .to_f32()
            .chunks_exact(3)
            .map(|p| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2])
            .collect();
        assert_eq!(to_gray_f32(&img16), reference16);
    }

    #[test]
    fn gray_passes_single_channel_through() {
        let img = ImageBuf {
            width: 4,
            height: 2,
            channels: 1,
            data: PixelData::U8(vec![0, 51, 102, 153, 204, 255, 7, 91]),
            icc: None,
            exif: None,
        };
        assert_eq!(to_gray_f32(&img), img.to_f32());
    }
}
