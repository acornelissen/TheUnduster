use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use fd_heal::OutputRange;
use fd_infer::{Detector, DetectorSpec, Dust, Environment, Ep, InputMapping, OutputKind};
use fd_io::ImageBuf;
use sha2::{Digest, Sha256};

use crate::models::{hex_encode, ModelBytes};

/// What the loaded detector runs on, for the UI to show.
#[derive(serde::Serialize, Clone, Debug, PartialEq)]
pub struct DetectorProvider {
    /// "CoreML" or "CPU".
    pub name: &'static str,
    /// The same in a sentence for the operator.
    pub summary: &'static str,
    /// Why CoreML is not in use, in the words of the library that turned it
    /// down. `None` when it is.
    pub fallback_reason: Option<String>,
}

/// What was scanned. Dust keeps light from getting through, so it turns out
/// light where the picture was inverted and dark where it was not, and the
/// detector has to be told which to look for. Only the operator knows.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Film {
    /// Colour or black and white negative, inverted to a positive.
    Negative,
    /// Slide film, or a negative scanned as it is.
    Slide,
}

impl Film {
    fn dust(self) -> Dust {
        match self {
            Film::Negative => Dust::Light,
            Film::Slide => Dust::Dark,
        }
    }
}

/// Everything about a loaded detector that decides what it finds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DetectorId {
    /// SHA-256 of the model file.
    file: [u8; 32],
    spec: DetectorSpec,
}

impl DetectorId {
    /// Names what this detector finds on this kind of film. Results are stored
    /// under it (probabilities, counts, heals), so those made any
    /// other way never answer for these.
    pub fn key(&self, film: Film) -> [u8; 32] {
        // No `..`: what is added to a spec has to be added here as well.
        let DetectorSpec {
            input,
            output,
            threshold,
            min_contrast,
        } = self.spec;
        let mut key = Sha256::new();
        key.update(self.file);
        match input {
            InputMapping::Byte255 => key.update([0]),
            InputMapping::FilmTransmission { floor } => {
                key.update([1]);
                key.update(floor.to_le_bytes());
            }
        }
        key.update([match output {
            OutputKind::Logits => 0,
            OutputKind::Probability => 1,
        }]);
        key.update(threshold.to_le_bytes());
        key.update([min_contrast.is_some() as u8]);
        key.update(min_contrast.unwrap_or_default().to_le_bytes());
        key.update([match film.dust() {
            Dust::Light => 0,
            Dust::Dark => 1,
        }]);
        key.finalize().into()
    }

    /// The sensitivity it starts with.
    pub fn threshold(&self) -> f32 {
        self.spec.threshold
    }
}

#[cfg(test)]
impl DetectorId {
    /// One for tests that need no model, told apart by `n`.
    pub fn numbered(n: u8, threshold: f32) -> DetectorId {
        let spec = DetectorSpec {
            threshold,
            ..DetectorSpec::default()
        };
        DetectorId {
            file: [n; 32],
            spec,
        }
    }
}

struct LoadedDetector {
    detector: Detector,
    id: DetectorId,
}

/// Cheaply cloneable handle: Task 3's detect command clones it into a
/// spawn_blocking closure (which needs 'static).
#[derive(Clone)]
pub struct DetectorState {
    env: Environment,
    model: Arc<Mutex<Option<LoadedDetector>>>,
    /// The loaded model's id, mirrored out of `model` into its own
    /// briefly-held lock so `key()` never waits on `model`. Detection holds
    /// `model` for the whole tile sweep (~9s per frame, a full roll during a
    /// scan), and `enqueue_exports` reads this id from the main thread --
    /// reading it through `model` would freeze the app for that window, the
    /// same defect fixed for the inpainter (TheUnduster-2jv). Written only at
    /// load, so this lock is never held long enough to contend.
    id: Arc<Mutex<Option<DetectorId>>>,
    /// Set together with `id`, and separate from `model` for the same
    /// reason.
    provider: Arc<Mutex<Option<DetectorProvider>>>,
    /// Folder that holds one compiled CoreML copy per model. `None` compiles
    /// the model again on every load.
    coreml_cache_root: Arc<Mutex<Option<PathBuf>>>,
}

#[cfg(test)]
impl Default for DetectorState {
    fn default() -> Self {
        DetectorState::new(test_env())
    }
}

/// The one environment a test process may have, shared by all its tests.
#[cfg(test)]
pub(crate) fn test_env() -> Environment {
    static ENV: std::sync::OnceLock<Environment> = std::sync::OnceLock::new();
    ENV.get_or_init(|| fd_infer::environment().unwrap()).clone()
}

impl DetectorState {
    pub fn new(env: Environment) -> Self {
        DetectorState {
            env,
            model: Arc::new(Mutex::new(None)),
            id: Arc::new(Mutex::new(None)),
            provider: Arc::new(Mutex::new(None)),
            coreml_cache_root: Arc::new(Mutex::new(None)),
        }
    }

    /// Only known once the app is set up, which is after the state exists.
    pub fn set_coreml_cache_root(&self, root: PathBuf) {
        if let Ok(mut guard) = self.coreml_cache_root.lock() {
            *guard = Some(root);
        }
    }

    /// Loads on CoreML, or says why that is not possible. A cache problem is
    /// never the reason: it only costs a compile.
    fn load_coreml(&self, model: &ModelBytes, spec: DetectorSpec) -> Result<Detector, String> {
        let load = |cache: Option<&Path>| {
            Detector::load_from_bytes(&self.env, model.bytes(), Ep::CoreML, cache, spec)
                .map_err(|e| e.to_string())
        };
        let root = self
            .coreml_cache_root
            .lock()
            .map_err(|e| e.to_string())?
            .clone();
        let Some(root) = root else {
            return load(None);
        };
        // One folder per model file: ONNX Runtime reuses a cached model even
        // when the file it came from has been replaced.
        let cache = root.join(hex_encode(&model.hash()));
        load(Some(&cache)).or_else(|_| {
            // A quit halfway through compiling leaves a cache that fails every
            // later load. Clear it, so the next launch builds a new one.
            let _ = std::fs::remove_dir_all(&cache);
            load(None)
        })
    }

    /// Loads one of the repo's own detectors, for tests and dev builds.
    #[cfg(any(test, debug_assertions))]
    pub fn load_fixture(&self, path: &Path) -> Result<(), String> {
        let model = ModelBytes::read(path)
            .map_err(|e| format!("cannot load model {}: {e}", path.display()))?;
        self.load(&model, DetectorSpec::default())
    }

    pub fn load(&self, model: &ModelBytes, spec: DetectorSpec) -> Result<(), String> {
        // CoreML first: on Apple Silicon it detects a 168MP frame in ~9s at
        // ~2.9 GB peak versus ~36s at 11+ GB on the CPU EP (which was
        // enough, stacked with a decoded roll frame, to get the app
        // memory-killed). Per tile, tests/tile_speed.rs in fd-infer measures
        // both.
        let (det, provider) = match self.load_coreml(model, spec) {
            Ok(det) => (
                det,
                DetectorProvider {
                    name: "CoreML",
                    summary: "The dust detector runs on the graphics processor.",
                    fallback_reason: None,
                },
            ),
            Err(reason) => (
                Detector::load_from_bytes(&self.env, model.bytes(), Ep::Cpu, None, spec)
                    .map_err(|e| e.to_string())?,
                DetectorProvider {
                    name: "CPU",
                    summary: "The dust detector runs on the processor, which is slower.",
                    fallback_reason: Some(reason),
                },
            ),
        };
        if let Some(reason) = &provider.fallback_reason {
            eprintln!("[models] detector runs on the CPU: {reason}");
        }
        *self.provider.lock().map_err(|e| e.to_string())? = Some(provider);
        let id = DetectorId {
            file: model.hash(),
            spec,
        };
        // Mirror the id before taking `model`, matching the inpainter: the
        // standalone `key()` read stays cheap and current.
        *self.id.lock().map_err(|e| e.to_string())? = Some(id);
        *self.model.lock().map_err(|e| e.to_string())? = Some(LoadedDetector { detector: det, id });
        Ok(())
    }

    #[cfg(test)]
    pub fn detect(&self, img: &ImageBuf) -> Result<Vec<u8>, String> {
        self.detect_keyed(img, Film::Negative, &mut |_, _| ControlFlow::Continue(()))
            .map(|(probs, _)| probs)
    }

    /// Runs `Detector::detect` and works out the result's key under one lock
    /// acquisition, mirroring `InpainterState::with_inpainter_hashed`: with two
    /// separate locks a model load could complete between them, and the result
    /// would be stored under the name of a model that did not make it.
    pub fn detect_keyed(
        &self,
        img: &ImageBuf,
        film: Film,
        progress: &mut dyn FnMut(usize, usize) -> ControlFlow<()>,
    ) -> Result<(Vec<u8>, [u8; 32]), String> {
        let mut guard = self.model.lock().map_err(|e| e.to_string())?;
        match guard.as_mut() {
            Some(loaded) => {
                let probs = loaded
                    .detector
                    .detect(img, film.dust(), progress)
                    .map_err(|e| e.to_string())?;
                Ok((probs, loaded.id.key(film)))
            }
            None => Err("no detector loaded".to_string()),
        }
    }

    /// The loaded detector, `None` without one. Like `key`, it never waits on a
    /// running detect.
    pub fn id(&self) -> Option<DetectorId> {
        *self.id.lock().ok()?
    }

    /// The key of what the loaded detector finds on `film`. `None` for film of
    /// an unknown kind, which nothing is looked for on, on no detector
    /// loaded, or (via `.ok()`) on a poisoned mutex -- unlike sibling methods,
    /// poisoning is not propagated as `Err` here: a poisoned state already
    /// fails `detect_keyed` loudly on the hot path, so a cache write/read on
    /// this path just skips instead of erroring.
    ///
    /// Reads the `id` mirror, NOT `model`: detection holds `model` for
    /// seconds-to-minutes and this runs on the main-thread `enqueue_exports`
    /// command, so locking `model` here would freeze the app (TheUnduster-2jv).
    pub fn key(&self, film: Option<Film>) -> Option<[u8; 32]> {
        Some(self.id()?.key(film?))
    }

    /// What the loaded detector runs on, or `None` when none is loaded. Never
    /// waits on a running detect.
    pub fn provider(&self) -> Option<DetectorProvider> {
        self.provider.lock().ok()?.clone()
    }
}

/// Loaded inpainting model together with its file SHA-256.
struct LoadedInpainter {
    inpainter: fd_heal::Inpainter,
    hash: [u8; 32],
}

/// Cheaply cloneable handle to the (optional) inpainting model, mirroring
/// DetectorState. None means heal_frame falls back to classical fill only.
#[derive(Clone)]
pub struct InpainterState {
    env: Environment,
    inner: Arc<Mutex<Option<LoadedInpainter>>>,
    /// Set by `load_fixture` and cleared by `load`. This is the fixture-ness
    /// detection seam: the debug-build autoload in `lib.rs` is the one place
    /// that KNOWS it is falling back to the mean-fill dev stub instead of
    /// real LaMa, so it records that fact explicitly at load time by calling
    /// `load_fixture` rather than `load`. `models::inpainter_status` reads
    /// this flag directly -- comparing file hashes after the fact would be
    /// guessing at something the loader already knew for certain.
    fixture: Arc<AtomicBool>,
    /// The loaded model's file hash, mirrored out of `inner` into its own
    /// briefly-held lock so `hash()` can read it WITHOUT waiting on `inner`.
    /// A heal holds `inner` for its entire multi-minute run (see
    /// `with_inpainter_hashed`), and `enqueue_exports` reads this hash from
    /// the main thread -- reading it through `inner` froze the whole app
    /// until the heal finished (TheUnduster-2jv). Written only at load, so
    /// this lock is never held long enough to contend.
    hash: Arc<Mutex<Option<[u8; 32]>>>,
}

#[cfg(test)]
impl Default for InpainterState {
    fn default() -> Self {
        InpainterState::new(test_env())
    }
}

impl InpainterState {
    pub fn new(env: Environment) -> Self {
        InpainterState {
            env,
            inner: Arc::new(Mutex::new(None)),
            fixture: Arc::new(AtomicBool::new(false)),
            hash: Arc::new(Mutex::new(None)),
        }
    }

    pub fn load(&self, model: &ModelBytes, output: OutputRange) -> Result<(), String> {
        self.load_internal(model, output)?;
        self.fixture.store(false, Ordering::SeqCst);
        Ok(())
    }

    /// Loads the dev fixture inpainter at `path` and marks it as such, rather
    /// than as real LaMa (see the `fixture` field doc
    /// comment for why this is a separate entry point rather than a bool
    /// parameter on `load`: the distinct name makes every call site's intent
    /// readable without checking an argument).
    #[cfg(any(test, debug_assertions))]
    pub fn load_fixture(&self, path: &Path) -> Result<(), String> {
        let model = ModelBytes::read(path).map_err(|e| e.to_string())?;
        self.load_internal(&model, OutputRange::ZeroToOne)?;
        self.fixture.store(true, Ordering::SeqCst);
        Ok(())
    }

    fn load_internal(&self, model: &ModelBytes, output: OutputRange) -> Result<(), String> {
        // CPU on purpose, with measurements (2026-07-10 benchmark): LaMa's
        // FFC/Fourier blocks are not CoreML-convertible -- the CoreML EP
        // shatters the graph into 621 partitions (46% node coverage), runs
        // ~3x SLOWER than CPU (4.0s vs 1.3s per 512px window), and diverges
        // up to ~44/255 inside the healed region. Do not "upgrade" this to
        // CoreML-first like the detector without re-measuring.
        let inp = fd_heal::Inpainter::load(&self.env, model.bytes(), output)
            .map_err(|e| e.to_string())?;
        let hash = model.hash();
        // Mirror the hash into its own lock BEFORE taking `inner`, so a
        // standalone `hash()` read is never even briefly stale against the
        // model that's about to become current, and never has to wait on
        // `inner`. `with_inpainter_hashed` still reads its paired hash from
        // `inner` for the provenance atomicity guarantee it documents.
        *self.hash.lock().map_err(|e| e.to_string())? = Some(hash);
        *self.inner.lock().map_err(|e| e.to_string())? = Some(LoadedInpainter {
            inpainter: inp,
            hash,
        });
        Ok(())
    }

    /// True when the currently loaded model (if any) was loaded via
    /// `load_fixture` rather than `load`. Meaningless when nothing is
    /// loaded; callers that care check `with_inpainter(|i| i.is_some())`
    /// first, same as `models::inpainter_status` does.
    pub fn is_fixture(&self) -> bool {
        self.fixture.load(Ordering::SeqCst)
    }

    /// Runs `f` with mutable access to the loaded inpainter (or None).
    /// Production "is a model loaded" checks go through `is_loaded` (the
    /// cheap hash mirror); this is for the tests that assert the two agree.
    #[cfg(test)]
    pub fn with_inpainter<R>(
        &self,
        f: impl FnOnce(Option<&mut fd_heal::Inpainter>) -> R,
    ) -> Result<R, String> {
        let mut guard = self.inner.lock().map_err(|e| e.to_string())?;
        Ok(f(guard.as_mut().map(|loaded| &mut loaded.inpainter)))
    }

    /// Runs `f` with mutable access to the loaded inpainter AND its file hash,
    /// observed under one lock acquisition. This is the atomicity guarantee
    /// heal-cache provenance depends on: `with_inpainter` and `hash()` taken
    /// as two separate locks would let a model download complete between
    /// them, so the model that actually heals could be model B while the
    /// provenance recorded (from a hash taken before or after) says model A
    /// -- or the zeros sentinel for "no model". Pairing them under a single
    /// guard makes "the hash used for provenance" and "the model that heals"
    /// the same observation, closing that race.
    pub fn with_inpainter_hashed<R>(
        &self,
        f: impl FnOnce(Option<(&mut fd_heal::Inpainter, [u8; 32])>) -> R,
    ) -> Result<R, String> {
        let mut guard = self.inner.lock().map_err(|e| e.to_string())?;
        Ok(f(guard
            .as_mut()
            .map(|loaded| (&mut loaded.inpainter, loaded.hash))))
    }

    /// Heal-cache provenance must NOT use this: it reads the hash through
    /// with_inpainter_hashed (one lock, paired with the model that actually
    /// heals -- see that method's doc comment). This standalone read is for
    /// callers where a racing model swap is harmless, like the export skip
    /// decision (`export_provenance_hex`), where a mismatch only causes a
    /// spare re-export.
    ///
    /// Reads the `hash` mirror, NOT `inner`: a running heal holds `inner` for
    /// minutes, and this is called from the main-thread `enqueue_exports`
    /// command, so locking `inner` here froze the app (TheUnduster-2jv).
    pub fn hash(&self) -> Option<[u8; 32]> {
        *self.hash.lock().ok()?
    }

    /// True when a model is loaded, decided WITHOUT touching `inner`. The hash
    /// mirror is written at load and never cleared (no unload path), so
    /// `hash.is_some()` is exactly `with_inpainter(|i| i.is_some())` -- but it
    /// never waits on a running heal that holds `inner`. Sync commands on the
    /// main thread (`inpainter_status`, `heal_cached`, `healing_engine`) must
    /// use this rather than `with_inpainter`, or a running heal freezes the
    /// UI (TheUnduster-2jv).
    pub fn is_loaded(&self) -> bool {
        self.hash.lock().map(|h| h.is_some()).unwrap_or(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NEGATIVE: Option<Film> = Some(Film::Negative);
    use fd_io::PixelData;

    fn fixture() -> std::path::PathBuf {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../engine/fixtures/tiny-detector.onnx")
    }

    #[test]
    fn detect_without_model_names_the_problem() {
        let state = DetectorState::default();
        let img = ImageBuf {
            width: 8,
            height: 8,
            channels: 1,
            data: PixelData::U8(vec![0; 64]),
            icc: None,
            exif: None,
        };
        assert!(state.detect(&img).unwrap_err().contains("no detector"));
    }

    #[test]
    fn loads_fixture_and_detects() {
        let state = DetectorState::default();
        state.load_fixture(&fixture()).unwrap();
        let img = ImageBuf {
            width: 64,
            height: 48,
            channels: 1,
            data: PixelData::U8(vec![128; 64 * 48]),
            icc: None,
            exif: None,
        };
        let probs = state.detect(&img).unwrap();
        assert_eq!(probs.len(), 64 * 48);
    }

    #[test]
    fn detect_keyed_fires_the_callback_and_pairs_the_key() {
        let state = DetectorState::default();
        state.load_fixture(&fixture()).unwrap();
        let expected_key = state.key(NEGATIVE).unwrap();
        let img = ImageBuf {
            width: 64,
            height: 48,
            channels: 1,
            data: PixelData::U8(vec![128; 64 * 48]),
            icc: None,
            exif: None,
        };
        let mut calls: Vec<(usize, usize)> = Vec::new();
        let (probs, key) = state
            .detect_keyed(&img, Film::Negative, &mut |done, total| {
                calls.push((done, total));
                ControlFlow::Continue(())
            })
            .unwrap();
        assert_eq!(probs.len(), 64 * 48);
        assert_eq!(key, expected_key);
        assert!(
            !calls.is_empty(),
            "at least one tile should fire the callback"
        );
        let total = calls[0].1;
        for (i, &(done, t)) in calls.iter().enumerate() {
            assert_eq!(done, i + 1);
            assert_eq!(t, total);
        }
    }

    #[test]
    fn detect_keyed_errors_without_a_model() {
        let state = DetectorState::default();
        let img = ImageBuf {
            width: 8,
            height: 8,
            channels: 1,
            data: PixelData::U8(vec![0; 64]),
            icc: None,
            exif: None,
        };
        assert!(state
            .detect_keyed(&img, Film::Negative, &mut |_, _| ControlFlow::Continue(()))
            .unwrap_err()
            .contains("no detector"));
    }

    /// CoreML is macOS-only and a virtual machine may not offer it, so the
    /// tests that need it running return early without it.
    fn runs_on_coreml(state: &DetectorState) -> bool {
        let provider = state.provider().expect("a detector is loaded");
        if provider.fallback_reason.is_some() {
            eprintln!("CoreML unavailable, skipping: {provider:?}");
        }
        provider.name == "CoreML"
    }

    #[test]
    fn a_model_coreml_cannot_run_falls_back_to_the_cpu_and_says_why() {
        let state = DetectorState::default();
        assert_eq!(state.provider(), None);
        state
            .load_fixture(&fixture().with_file_name("cpu-only-detector.onnx"))
            .unwrap();
        let provider = state.provider().unwrap();
        assert_eq!(provider.name, "CPU");
        assert!(provider.fallback_reason.unwrap().contains("CoreML"));
        // A later load that does get CoreML clears the reason.
        state.load_fixture(&fixture()).unwrap();
        if runs_on_coreml(&state) {
            assert_eq!(state.provider().unwrap().fallback_reason, None);
        }
    }

    #[test]
    fn the_compiled_model_is_cached_per_model_file() {
        let dir = tempfile::tempdir().unwrap();
        let state = DetectorState::default();
        state.set_coreml_cache_root(dir.path().join("coreml"));
        state.load_fixture(&fixture()).unwrap();
        if !runs_on_coreml(&state) {
            return;
        }
        let hex = hex_encode(&ModelBytes::read(&fixture()).unwrap().hash());
        let cached = dir.path().join("coreml").join(hex);
        assert!(std::fs::read_dir(&cached).unwrap().next().is_some());
    }

    #[test]
    fn a_damaged_coreml_cache_does_not_push_the_detector_onto_the_cpu() {
        fn remove_model_programs(dir: &Path) -> usize {
            let mut removed = 0;
            for entry in std::fs::read_dir(dir).unwrap().flatten() {
                let path = entry.path();
                if path.is_dir() {
                    removed += remove_model_programs(&path);
                } else if path.ends_with("model.mil") {
                    std::fs::remove_file(&path).unwrap();
                    removed += 1;
                }
            }
            removed
        }

        let dir = tempfile::tempdir().unwrap();
        let state = DetectorState::default();
        state.set_coreml_cache_root(dir.path().to_path_buf());
        state.load_fixture(&fixture()).unwrap();
        if !runs_on_coreml(&state) {
            return;
        }
        assert!(remove_model_programs(dir.path()) > 0);
        state.load_fixture(&fixture()).unwrap();
        assert_eq!(state.provider().unwrap().name, "CoreML");
        // The damaged copy is gone, so the next load caches a good one.
        state.load_fixture(&fixture()).unwrap();
        assert!(remove_model_programs(dir.path()) > 0);
    }

    #[test]
    fn load_missing_model_errors_with_path() {
        let state = DetectorState::default();
        let err = state
            .load_fixture(Path::new("/nonexistent/model.onnx"))
            .unwrap_err();
        assert!(err.contains("model.onnx"));
    }

    #[test]
    fn inpainter_state_loads_fixture_and_runs() {
        let state = InpainterState::default();
        load_as_real(&state);
        let has = state.with_inpainter(|i| i.is_some()).unwrap();
        assert!(has);
    }

    #[test]
    fn inpainter_state_defaults_to_none() {
        let state = InpainterState::default();
        assert!(!state.with_inpainter(|i| i.is_some()).unwrap());
        assert!(state
            .load_fixture(Path::new("/nonexistent/x.onnx"))
            .is_err());
    }

    fn inpaint_fixture() -> std::path::PathBuf {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../engine/fixtures/tiny-inpaint.onnx")
    }

    /// Loads the fixture the way downloaded LaMa is loaded.
    fn load_as_real(state: &InpainterState) {
        let model = ModelBytes::read(&inpaint_fixture()).unwrap();
        state.load(&model, OutputRange::ZeroToOne).unwrap();
    }

    #[test]
    fn a_loaded_detector_has_a_key() {
        let state = DetectorState::default();
        assert!(state.key(NEGATIVE).is_none());
        state.load_fixture(&fixture()).unwrap();
        let key = state.key(NEGATIVE).expect("key after load");
        // stable across loads of the same file
        state.load_fixture(&fixture()).unwrap();
        assert_eq!(state.key(NEGATIVE).unwrap(), key);
    }

    #[test]
    fn the_key_tells_apart_everything_that_changes_a_result() {
        let film = DetectorId {
            file: [1; 32],
            spec: fd_infer::FILM_DUST,
        };
        let with = |spec| DetectorId { spec, ..film }.key(Film::Negative);
        let keys = [
            film.key(Film::Negative),
            film.key(Film::Slide),
            DetectorId {
                file: [2; 32],
                ..film
            }
            .key(Film::Negative),
            with(DetectorSpec {
                input: InputMapping::FilmTransmission { floor: 0.04 },
                ..film.spec
            }),
            with(DetectorSpec {
                input: InputMapping::Byte255,
                ..film.spec
            }),
            with(DetectorSpec {
                output: OutputKind::Logits,
                ..film.spec
            }),
            with(DetectorSpec {
                threshold: 0.4,
                ..film.spec
            }),
            with(DetectorSpec {
                min_contrast: Some(2.0),
                ..film.spec
            }),
            with(DetectorSpec {
                min_contrast: None,
                ..film.spec
            }),
        ];
        let different: std::collections::HashSet<_> = keys.iter().collect();
        assert_eq!(different.len(), keys.len());
        // Zeros stand for "no detector" in a heal's provenance.
        assert!(!keys.contains(&[0; 32]));
    }

    #[test]
    fn is_loaded_matches_a_loaded_model_and_never_touches_inner() {
        let state = InpainterState::default();
        assert!(!state.is_loaded());
        assert_eq!(
            state.is_loaded(),
            state.with_inpainter(|i| i.is_some()).unwrap()
        );
        load_as_real(&state);
        assert!(state.is_loaded());
        assert_eq!(
            state.is_loaded(),
            state.with_inpainter(|i| i.is_some()).unwrap()
        );
    }

    #[test]
    fn is_loaded_does_not_block_while_a_heal_holds_the_inpainter() {
        // Same freeze class as the hash() test: heal_cached/inpainter_status
        // call this from the main thread while a heal holds `inner` for
        // minutes. See TheUnduster-2jv.
        use std::sync::mpsc;
        use std::time::Duration;

        let state = InpainterState::default();
        load_as_real(&state);

        let (release_tx, release_rx) = mpsc::channel::<()>();
        let (entered_tx, entered_rx) = mpsc::channel::<()>();
        let heal_state = state.clone();
        let heal = std::thread::spawn(move || {
            heal_state
                .with_inpainter_hashed(|_pair| {
                    entered_tx.send(()).unwrap();
                    release_rx.recv().unwrap();
                })
                .unwrap();
        });

        entered_rx.recv().unwrap();

        let probe_state = state.clone();
        let (loaded_tx, loaded_rx) = mpsc::channel();
        std::thread::spawn(move || {
            let _ = loaded_tx.send(probe_state.is_loaded());
        });
        let answered = loaded_rx.recv_timeout(Duration::from_secs(2));

        release_tx.send(()).unwrap();
        heal.join().unwrap();

        assert!(
            matches!(answered, Ok(true)),
            "is_loaded() blocked on the inpainter lock held by a running heal"
        );
    }

    #[test]
    fn detector_key_does_not_block_while_a_detect_holds_the_model() {
        // Detection holds `model` for its whole tile sweep; `key()` must read
        // the mirror instead, so the main-thread enqueue_exports command never
        // waits on it. Mirror of the inpainter test. See TheUnduster-2jv.
        use std::sync::mpsc;
        use std::time::Duration;

        let state = DetectorState::default();
        state.load_fixture(&fixture()).unwrap();

        // Hold `model` the way a running detect does, releasing on command.
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let (entered_tx, entered_rx) = mpsc::channel::<()>();
        let detect_state = state.clone();
        let detect = std::thread::spawn(move || {
            let _guard = detect_state.model.lock().unwrap();
            entered_tx.send(()).unwrap();
            release_rx.recv().unwrap();
        });

        entered_rx.recv().unwrap();

        let key_state = state.clone();
        let (key_tx, key_rx) = mpsc::channel();
        std::thread::spawn(move || {
            let _ = key_tx.send(key_state.key(NEGATIVE));
        });
        let answered = key_rx.recv_timeout(Duration::from_secs(2));

        release_tx.send(()).unwrap();
        detect.join().unwrap();

        assert!(
            matches!(answered, Ok(Some(_))),
            "key() blocked on the model lock held by a running detect"
        );
    }

    #[test]
    fn loaded_inpainter_exposes_file_hash() {
        let state = InpainterState::default();
        assert!(state.hash().is_none());
        load_as_real(&state);
        let h = state.hash().expect("hash after load");
        // stable across loads of the same file
        load_as_real(&state);
        assert_eq!(state.hash().unwrap(), h);
    }

    #[test]
    fn with_inpainter_hashed_pairs_the_model_with_its_own_hash() {
        let state = InpainterState::default();
        // No model loaded: the closure sees None.
        assert!(state.with_inpainter_hashed(|pair| pair.is_none()).unwrap());

        load_as_real(&state);
        // Capture the expected hash BEFORE entering the closure: calling
        // state.hash() from inside would try to lock the same non-reentrant
        // mutex that with_inpainter_hashed already holds, and deadlock.
        let expected_hash = state.hash().expect("hash after load");
        let saw_matching_pair = state
            .with_inpainter_hashed(|pair| {
                let (_inp, hash) = pair.expect("model loaded");
                hash == expected_hash
            })
            .unwrap();
        assert!(saw_matching_pair);
    }

    #[test]
    fn hash_does_not_block_while_a_heal_holds_the_inpainter() {
        // A running heal holds `inner` for its whole duration (minutes) via
        // with_inpainter_hashed. `hash()` must NOT contend on that lock:
        // enqueue_exports calls it on the main thread, so a blocked hash()
        // freezes the entire app until the heal finishes. See TheUnduster-2jv.
        use std::sync::mpsc;
        use std::time::Duration;

        let state = InpainterState::default();
        load_as_real(&state);

        // Stand-in for a long-running heal: hold `inner` inside the closure
        // until the test explicitly releases it.
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let (entered_tx, entered_rx) = mpsc::channel::<()>();
        let heal_state = state.clone();
        let heal = std::thread::spawn(move || {
            heal_state
                .with_inpainter_hashed(|_pair| {
                    entered_tx.send(()).unwrap();
                    release_rx.recv().unwrap();
                })
                .unwrap();
        });

        // Wait until the heal is inside the closure with the lock held.
        entered_rx.recv().unwrap();

        // Read the hash off-thread so a blocking lock shows up as a timeout
        // instead of wedging the test runner.
        let hash_state = state.clone();
        let (hash_tx, hash_rx) = mpsc::channel();
        std::thread::spawn(move || {
            let _ = hash_tx.send(hash_state.hash());
        });
        let answered = hash_rx.recv_timeout(Duration::from_secs(2));

        // Let the heal finish regardless of the assertion outcome.
        release_tx.send(()).unwrap();
        heal.join().unwrap();

        assert!(
            matches!(answered, Ok(Some(_))),
            "hash() blocked on the inpainter lock held by a running heal"
        );
    }

    #[test]
    fn fresh_state_is_not_a_fixture() {
        let state = InpainterState::default();
        assert!(!state.is_fixture());
    }

    #[test]
    fn load_fixture_marks_the_state_as_a_fixture() {
        // The detection seam: `load_fixture` is a distinctly-named entry
        // point the debug autoload calls precisely because it KNOWS it is
        // falling back to the dev stub -- `inpainter_status` (models.rs)
        // reads this flag rather than inferring fixture-ness later by
        // comparing hashes.
        let state = InpainterState::default();
        state.load_fixture(&inpaint_fixture()).unwrap();
        assert!(state.with_inpainter(|i| i.is_some()).unwrap());
        assert!(state.is_fixture());
    }

    #[test]
    fn plain_load_never_marks_the_state_as_a_fixture() {
        // Fixture-ness is a property of the CALL SITE, not the file: loading
        // the same fixture file through the regular `load` (as
        // `models::activate` does) must not be mistaken for the dev
        // autoload.
        let state = InpainterState::default();
        load_as_real(&state);
        assert!(!state.is_fixture());
    }

    #[test]
    fn a_real_load_after_a_fixture_load_clears_the_fixture_flag() {
        let state = InpainterState::default();
        state.load_fixture(&inpaint_fixture()).unwrap();
        assert!(state.is_fixture());
        load_as_real(&state);
        assert!(!state.is_fixture());
    }
}
