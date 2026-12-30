//! Tiled ONNX detection. The tiling arithmetic mirrors
//! training/src/unduster_training/detectors.py (the reference): 512px tiles
//! that overlap by 64px or more and fade into each other there.

use std::ops::ControlFlow;
use std::path::Path;

use fd_io::ImageBuf;
use ndarray::Array4;
use ort::ep::{self, ArbitrarilyConfigurableExecutionProvider};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::{TensorElementType, ValueType};

mod contrast;
mod session;
mod spec;
mod tiles;
pub use session::{environment, session_builder, Environment};
pub use spec::{DetectorSpec, Dust, InputMapping, OutputKind, FILM_DUST};

pub const TILE: usize = 512;
pub const OVERLAP: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ep {
    Cpu,
    CoreML,
}

#[derive(Debug, thiserror::Error)]
pub enum InferError {
    #[error("cannot load the detector: {0}")]
    Load(String),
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
    spec: DetectorSpec,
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
    /// `load_with_spec` for a detector from this repo's training pipeline.
    pub fn load(
        env: &Environment,
        path: &Path,
        ep: Ep,
        coreml_cache: Option<&Path>,
    ) -> Result<Detector, InferError> {
        Detector::load_with_spec(env, path, ep, coreml_cache, DetectorSpec::default())
    }

    /// `load_from_bytes` for a model file that needs no check.
    pub fn load_with_spec(
        env: &Environment,
        path: &Path,
        ep: Ep,
        coreml_cache: Option<&Path>,
        spec: DetectorSpec,
    ) -> Result<Detector, InferError> {
        let model = std::fs::read(path)
            .map_err(|e| InferError::Load(format!("{}: {e}", path.display())))?;
        Detector::load_from_bytes(env, &model, ep, coreml_cache, spec)
    }

    /// `model` is the content of an ONNX file. Taking bytes and not a path lets
    /// the caller check exactly what gets loaded.
    ///
    /// Loads the model onto `ep`, or fails: asking for CoreML never returns a
    /// detector that quietly runs on the CPU. Falling back is the caller's
    /// decision, and the error says why it is needed.
    ///
    /// `coreml_cache` is where CoreML keeps its compiled copy of the model;
    /// without it the model is compiled again on every load. The directory
    /// must belong to this exact model file, because ONNX Runtime does not
    /// notice when a cached model has changed weights.
    pub fn load_from_bytes(
        env: &Environment,
        model: &[u8],
        ep: Ep,
        coreml_cache: Option<&Path>,
        spec: DetectorSpec,
    ) -> Result<Detector, InferError> {
        let mk_err = InferError::Load;

        // Read the input's shape first: its open dimensions have to be fixed
        // while the real session is being built.
        let probe = session_builder(env)
            .map_err(mk_err)?
            .with_optimization_level(GraphOptimizationLevel::Disable)
            .map_err(|e| mk_err(e.to_string()))?
            .commit_from_memory(model)
            .map_err(|e| mk_err(e.to_string()))?;
        let in_ch = check_signature(&probe)?;
        if spec.input != InputMapping::Byte255 && in_ch != 3 {
            // Film transmission is per colour. How to reduce it to one channel
            // would be a guess.
            return Err(InferError::Channels(in_ch as i64));
        }
        if spec.input == InputMapping::Byte255 && spec.min_contrast.is_some() {
            return Err(mk_err(
                "a contrast filter needs film transmission as input".into(),
            ));
        }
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
            .commit_from_memory(model)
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
            spec,
        };
        // A model that leaves its output size open shows what it really
        // returns only when it runs.
        detector.run_tile(&Array4::from_elem((1, in_ch, TILE, TILE), 0.5))?;
        Ok(detector)
    }

    /// The TILE x TILE probabilities for one tile, row by row.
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
        Ok(match self.spec.output {
            OutputKind::Logits => values.iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect(),
            OutputKind::Probability => values.to_vec(),
        })
    }

    /// The defect map of a scan: one probability per pixel, quantized by
    /// `fd_tiles::quantize_prob`, with faint detections lowered as the spec
    /// says. `dust` matters only to a detector that is fed film transmission.
    ///
    /// `progress` gets `(done, total)` after every tile. A 168 MP frame has
    /// about 870 tiles and takes several seconds even on CoreML. While faint
    /// detections are looked for, `(total, total)` is repeated. Returning
    /// `Break` stops there with `InferError::Cancelled`, like
    /// `fd_heal::heal_with_progress`.
    pub fn detect(
        &mut self,
        img: &ImageBuf,
        dust: Dust,
        progress: &mut dyn FnMut(usize, usize) -> ControlFlow<()>,
    ) -> Result<Vec<u8>, InferError> {
        let quantize_prob = fd_tiles::quantize_prob;
        let mut map = Vec::with_capacity(img.width as usize * img.height as usize);
        let mut tiles = 0;
        self.stream_rows(
            img,
            dust,
            &mut |done, total| {
                tiles = total;
                progress(done, total)
            },
            &mut |row| map.extend(row.iter().map(|&p| quantize_prob(p))),
        )?;
        if let Some(min_contrast) = self.spec.min_contrast {
            let demoted = contrast::demote_faint(
                &mut map,
                img,
                &self.spec.input.table(img, dust),
                quantize_prob(self.spec.threshold),
                quantize_prob(self.spec.threshold - 0.01),
                min_contrast,
                &mut || progress(tiles, tiles),
            );
            if demoted.is_break() {
                return Err(InferError::Cancelled);
            }
        }
        Ok(map)
    }

    /// The bare probabilities, neither lowered nor quantized, of a detector that
    /// does not need to know how the dust stands out. For comparing the model's
    /// own output with a reference; the app uses `detect`.
    pub fn probabilities(&mut self, img: &ImageBuf) -> Result<Vec<f32>, InferError> {
        let mut out = Vec::with_capacity(img.width as usize * img.height as usize);
        self.stream_rows(
            img,
            Dust::Light,
            &mut |_, _| ControlFlow::Continue(()),
            &mut |row| out.extend_from_slice(row),
        )?;
        Ok(out)
    }

    /// Runs the model over the scan and hands on the finished probabilities row
    /// by row from the top. Only one tile's height of rows is in memory.
    fn stream_rows(
        &mut self,
        img: &ImageBuf,
        dust: Dust,
        progress: &mut dyn FnMut(usize, usize) -> ControlFlow<()>,
        emit: &mut dyn FnMut(&[f32]),
    ) -> Result<(), InferError> {
        let (w, h) = (img.width as usize, img.height as usize);
        let (xs, ys) = (tiles::tile_starts(w), tiles::tile_starts(h));
        let (x_weights, y_weights) = (tiles::blend_weights(&xs), tiles::blend_weights(&ys));
        let table = self.spec.input.table(img, dust);
        let mut tile = Array4::<f32>::zeros((1, self.in_ch, TILE, TILE));
        let total = xs.len() * ys.len();
        let mut done = 0usize;

        // The rows from y0 on, summed up over the tiles so far.
        let mut band = vec![0f32; TILE * w];
        for (i, &y0) in ys.iter().enumerate() {
            for (&x0, x_weight) in xs.iter().zip(&x_weights) {
                tiles::cut_tile(img, &table, x0, y0, &mut tile);
                let probs = self.run_tile(&tile)?;
                for ((row, probs), wy) in band
                    .chunks_exact_mut(w)
                    .zip(probs.chunks_exact(TILE))
                    .zip(&y_weights[i])
                {
                    for ((sum, p), wx) in row[x0..].iter_mut().zip(probs).zip(x_weight) {
                        *sum += wy * wx * p;
                    }
                }
                done += 1;
                if progress(done, total).is_break() {
                    return Err(InferError::Cancelled);
                }
            }
            // The next row of tiles does not reach above its first row.
            let finished = ys.get(i + 1).unwrap_or(&h) - y0;
            band.chunks_exact(w).take(finished).for_each(&mut *emit);
            band.copy_within(finished * w.., 0);
            let kept = band.len() - finished * w;
            band[kept..].fill(0.0);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fd_io::PixelData;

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

    fn fixture(name: &str) -> Detector {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures")
            .join(name);
        Detector::load(ort::test_util::test_env(), &path, Ep::Cpu, None).unwrap()
    }

    fn image(w: u32, h: u32, sample: impl FnMut(u32) -> u16) -> ImageBuf {
        let data = PixelData::U16((0..w * h).map(sample).collect());
        ImageBuf::new(w, h, 1, data, None, None).unwrap()
    }

    /// Working in bands must not show: the result is the one that summing up
    /// all tiles over the whole image gives, bit for bit. The sizes put one,
    /// two and three tiles over a pixel.
    #[test]
    fn streaming_gives_the_whole_image_result() {
        let mut det = fixture("tiny-detector.onnx");
        for (w, h) in [(90, 70), (530, 970), (970, 530)] {
            let img = image(w, h, |i| {
                i.wrapping_mul(2654435761).to_le_bytes()[3] as u16 * 257
            });
            let (w, h) = (w as usize, h as usize);
            let (xs, ys) = (tiles::tile_starts(w), tiles::tile_starts(h));
            let (wx, wy) = (tiles::blend_weights(&xs), tiles::blend_weights(&ys));
            let table = InputMapping::Byte255.table(&img, Dust::Light);
            let mut tile = Array4::zeros((1, 1, TILE, TILE));
            let mut whole = vec![0f32; w * h];
            for (j, &y0) in ys.iter().enumerate() {
                for (i, &x0) in xs.iter().enumerate() {
                    tiles::cut_tile(&img, &table, x0, y0, &mut tile);
                    let probs = det.run_tile(&tile).unwrap();
                    for y in y0..(y0 + TILE).min(h) {
                        for x in x0..(x0 + TILE).min(w) {
                            let (ty, tx) = (y - y0, x - x0);
                            whole[y * w + x] += wy[j][ty] * wx[i][tx] * probs[ty * TILE + tx];
                        }
                    }
                }
            }
            assert!(det.probabilities(&img).unwrap() == whole, "{w}x{h}");
        }
    }

    /// The model sees nothing past a tile's edge and answers differently there.
    /// On an even picture that must not show inside the image.
    #[test]
    fn tile_edges_leave_no_seam() {
        let (w, h) = (1000usize, 600usize);
        let mut det = fixture("tiny-detector.onnx");
        let probs = det
            .probabilities(&image(w as u32, h as u32, |_| 40000))
            .unwrap();
        // The model reaches 2 pixels, so this pixel sees no edge of anything.
        let inside = probs[20 * w + 20];
        let edge = (probs[20 * w] - inside).abs();
        assert!(edge > 0.01, "this model shows no edge: {edge}");
        for y in 2..h - 2 {
            for x in 2..w - 2 {
                let off = (probs[y * w + x] - inside).abs();
                assert!(off < edge / 10.0, "{x},{y} is off by {off}, edge {edge}");
            }
        }
    }
}
