//! The one path from a scan to healed pixels, shared by the single-image
//! heal, the Heal job and the Export job. Free of Tauri types, so tests can
//! drive it with the fixture models. Everything here blocks.

use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use fd_io::ImageBuf;

use crate::cache::{self, SourceStamp};
use crate::detect::{DetectorState, Film, InpainterState};
use crate::images::{self, HealedParts, Images, MarkFilter};
use crate::masks::{self, Stroke};
use crate::{roll, stamp_or_skip};

/// Dilation applied to the thresholded mask before healing: model masks
/// cover a defect's confident core, and healing an under-covering mask
/// leaves a visible rim (3b-1 field notes / issue TheUnduster-0s4).
pub(crate) const HEAL_DILATE_RADIUS: u32 = 2;

/// A frame's pixels together with the stamp of the source they came from.
/// The two travel as one: a stamp taken at any other time could describe a
/// file overwritten since, and pair stale pixels with a fresh stamp in the
/// caches (TheUnduster-02y).
pub(crate) struct SourceFrame {
    /// The scan's file name, for messages.
    pub(crate) name: String,
    pub(crate) image: Arc<ImageBuf>,
    /// Taken before `image` was decoded. None when the stat failed, which
    /// skips every cache read and write but never the work itself.
    pub(crate) stamp: Option<SourceStamp>,
    /// Read together with `image`, for an export to carry over.
    pub(crate) meta: Arc<fd_io::Metadata>,
    /// The registry entry `image` belongs to, if it came from there.
    pub(crate) resident: Option<u64>,
}

fn display_name(path: &Path) -> String {
    let name = path.file_name().unwrap_or(path.as_os_str());
    name.to_string_lossy().into_owned()
}

impl SourceFrame {
    pub(crate) fn decode(path: &Path) -> Result<SourceFrame, String> {
        let stamp = stamp_or_skip(path);
        let (image, meta) = Images::decode_stage(path)?;
        Ok(SourceFrame {
            name: display_name(path),
            image,
            stamp,
            meta,
            resident: None,
        })
    }

    /// None when `id` has left the registry.
    pub(crate) fn resident(images: &Images, id: u64) -> Option<SourceFrame> {
        Some(SourceFrame {
            name: display_name(&images.source_path(id)?),
            image: images.image(id)?,
            stamp: images.source_stamp(id),
            meta: images.metadata(id)?,
            resident: Some(id),
        })
    }
}

/// Where a roll frame's results are cached. A single open image has none.
#[derive(Clone)]
pub(crate) struct CachePaths {
    pub(crate) probs: PathBuf,
    pub(crate) heal: PathBuf,
}

impl CachePaths {
    pub(crate) fn of(roll_dir: &Path, file_name: &str) -> CachePaths {
        CachePaths {
            probs: roll::probs_cache_path(roll_dir, file_name),
            heal: roll::heal_cache_path(roll_dir, file_name),
        }
    }
}

/// What the operator decides about a frame's heal.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct HealInputs {
    /// None until they said so. Nothing is looked for till then, because the
    /// wrong kind would mark the picture instead of the dust.
    pub(crate) film: Option<Film>,
    pub(crate) filter: MarkFilter,
    pub(crate) strokes: Vec<Stroke>,
}

/// Shown for a frame that needs the detector when there is none.
const NO_DETECTOR: &str = "No dust detector is installed. Paint over the marks to clean them.";

/// Shown for a frame that needs the detector before the film type is known.
const NO_FILM: &str = "Choose the film type first, or paint over the marks to clean them.";

/// Cheap handles to both models.
#[derive(Clone)]
pub(crate) struct Models {
    pub(crate) detector: DetectorState,
    /// Why the last detector load failed, if it did. No detector at all is a
    /// normal state in which painted marks still heal; one that is there but
    /// broken is a fault the operator has to hear about.
    pub(crate) detector_error: Option<String>,
    pub(crate) inpainter: InpainterState,
}

/// The heal provenance recipe, defined once: a probe, an export's skip check
/// and the heal itself must agree on it. Zeros stand for "no model loaded".
fn digest(
    inputs: &HealInputs,
    detection: Option<[u8; 32]>,
    inpainter_hash: Option<[u8; 32]>,
    stamp: &SourceStamp,
) -> [u8; 32] {
    cache::heal_provenance(
        inputs.filter,
        HEAL_DILATE_RADIUS,
        &inputs.strokes,
        &detection.unwrap_or([0u8; 32]),
        &inpainter_hash.unwrap_or([0u8; 32]),
        stamp,
    )
}

impl Models {
    /// Why nothing can be detected right now, in words for the operator;
    /// None when a detector is loaded.
    pub(crate) fn detector_problem(&self) -> Option<String> {
        if self.detector.id().is_some() {
            return None;
        }
        Some(match &self.detector_error {
            Some(e) => format!("The dust detector failed to load: {e}"),
            None => NO_DETECTOR.to_string(),
        })
    }

    /// The digest a heal made right now from these inputs would carry: what a
    /// resident heal, a cached one or a recorded export must match to count
    /// as current. Reads the hash mirrors, never the models: a running heal
    /// or scan holds those for minutes, and main-thread commands call this
    /// (TheUnduster-2jv). The two reads are not one observation, so this may
    /// key a comparison but never a cache write; a model swap racing it only
    /// ever produces a mismatch, i.e. a spare heal or re-export.
    pub(crate) fn current_digest(&self, inputs: &HealInputs, stamp: &SourceStamp) -> [u8; 32] {
        let detection = self.detector.key(inputs.film);
        digest(inputs, detection, self.inpainter.hash(), stamp)
    }
}

/// Reported through the progress callback, whose `Break` stops the work
/// before anything is cached.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Step {
    /// The model has to run; followed by one `Detected` per tile.
    DetectStarted,
    Detected {
        done: usize,
        total: usize,
    },
    /// Followed by one `Healed` per defect.
    HealStarted,
    Healed {
        done: usize,
        total: usize,
    },
}

pub(crate) type OnStep<'a> = &'a mut dyn FnMut(Step) -> ControlFlow<()>;

/// Where a heal's pixels came from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Origin {
    /// Already in the registry, so already on screen or one key away.
    Registry,
    Cache,
    Fresh,
}

pub(crate) struct Healed {
    /// (original, healed, mask).
    pub(crate) parts: HealedParts,
    /// Digest of the inputs `parts` was healed from. Record this one, never
    /// one recomputed from whatever the inputs are by then.
    pub(crate) provenance: Option<[u8; 32]>,
    /// Zeros unless `origin` is `Fresh`.
    pub(crate) report: fd_heal::HealReport,
    pub(crate) origin: Origin,
    /// False when there was no detector and only the painted strokes were
    /// healed.
    pub(crate) with_detector: bool,
}

fn cached_probs(
    detection: Option<[u8; 32]>,
    frame: &SourceFrame,
    cache: Option<&Path>,
) -> Option<(Vec<u8>, [u8; 32])> {
    let key = detection?;
    let (width, height) = (frame.image.width, frame.image.height);
    let probs = cache::read_probs(cache?, width, height, &key, frame.stamp.as_ref()?)?;
    Some((probs, key))
}

/// Runs the model and caches the result. The returned key is that of the model
/// that ran, observed under one lock with the run (see `detect_keyed`), so a
/// model loaded meanwhile can never be credited with another's output.
fn run_detector(
    detector: &DetectorState,
    frame: &SourceFrame,
    film: Film,
    cache: Option<&Path>,
    progress: OnStep,
) -> Result<(Vec<u8>, [u8; 32]), String> {
    let (probs, key) = detector.detect_keyed(&frame.image, film, &mut |done, total| {
        progress(Step::Detected { done, total })
    })?;
    if let (Some(path), Some(stamp)) = (cache, &frame.stamp) {
        let (width, height) = (frame.image.width, frame.image.height);
        if let Err(_e) = cache::write_probs(path, &probs, width, height, &key, stamp) {
            #[cfg(debug_assertions)]
            eprintln!("[cache] probs write failed for {}: {_e}", path.display());
        }
    }
    Ok((probs, key))
}

/// How often a heal reports and can be stopped. Specks take a fraction of a
/// millisecond each, and the window cannot keep up with an event for each.
const HEALED_EVERY: Duration = Duration::from_millis(50);

/// Dust probabilities for `frame` and their key (`DetectorId::key`): from
/// `cache` when it has them, else from a model run.
pub(crate) fn detect_probs(
    models: &Models,
    frame: &SourceFrame,
    film: Option<Film>,
    cache: Option<&Path>,
    progress: OnStep,
) -> Result<(Vec<u8>, [u8; 32]), String> {
    if let Some(problem) = models.detector_problem() {
        return Err(problem);
    }
    let film = film.ok_or(NO_FILM)?;
    match cached_probs(models.detector.key(Some(film)), frame, cache) {
        Some(hit) => Ok(hit),
        None => run_detector(&models.detector, frame, film, cache, progress),
    }
}

/// Healed pixels for `frame` that match `inputs` and the loaded models,
/// taking the cheapest source that has them: the registry's heal, the heal
/// cache, then a fresh heal from the registry's probabilities, the
/// probabilities cache, or a model run. With no detector installed, or before
/// the film type is known, the painted strokes alone are healed.
pub(crate) fn ensure_healed(
    images: &Mutex<Images>,
    models: &Models,
    frame: &SourceFrame,
    inputs: &HealInputs,
    cache: Option<&CachePaths>,
    progress: OnStep,
) -> Result<Healed, String> {
    inputs.filter.validate()?;
    masks::validate_strokes(&inputs.strokes)?;

    // Right unless this heal ends up running a detector loaded since, which
    // brings its own key.
    let detection = models.detector.key(inputs.film);
    let nothing_painted = inputs.strokes.iter().all(|s| s.erase);
    if detection.is_none() && (models.detector_error.is_some() || nothing_painted) {
        return Err(models
            .detector_problem()
            .unwrap_or_else(|| NO_FILM.to_string()));
    }
    let mut resident_probs = None;
    if let Some(id) = frame.resident {
        let images = images.lock().map_err(|e| e.to_string())?;
        if let Some(stamp) = &frame.stamp {
            let current = models.current_digest(inputs, stamp);
            if let Some(parts) = images.healed_parts(id, &current) {
                return Ok(Healed {
                    parts,
                    provenance: Some(current),
                    report: fd_heal::HealReport::default(),
                    origin: Origin::Registry,
                    with_detector: detection.is_some(),
                });
            }
        }
        resident_probs = detection.and_then(|key| Some((images.probs_from(id, &key)?, key)));
    } // the registry serves tiles; it must not wait for a heal

    // Everything provenance-dependent happens under this one lock: the model
    // that heals and the hash recorded for it must be the same observation,
    // or a download finishing mid-heal could pair one model's pixels with
    // the other's name.
    models.inpainter.with_inpainter_hashed(|pair| {
        let inpainter_hash = pair.as_ref().map(|(_, hash)| *hash);
        let provenance_with = |detection| {
            let stamp = frame.stamp.as_ref()?;
            Some(digest(inputs, detection, inpainter_hash, stamp))
        };

        if let Some((cache, provenance)) = cache.zip(provenance_with(detection)) {
            if let Some((healed, mask)) = cache::read_heal(&cache.heal, &frame.image, &provenance) {
                return Ok(Healed {
                    parts: (frame.image.clone(), Arc::new(healed), Arc::new(mask)),
                    provenance: Some(provenance),
                    report: fd_heal::HealReport::default(),
                    origin: Origin::Cache,
                    with_detector: detection.is_some(),
                });
            }
        }

        let probs_cache = cache.map(|c| c.probs.as_path());
        let (width, height) = (frame.image.width, frame.image.height);
        let from_probs = |probs: &[u8]| images::marked_pixels(probs, width, height, inputs.filter);
        let film = inputs.film.filter(|_| detection.is_some());
        let (detected, detection) = if let Some((probs, key)) = resident_probs {
            (from_probs(&probs), Some(key))
        } else if let Some((probs, key)) = cached_probs(detection, frame, probs_cache) {
            (from_probs(&probs), Some(key))
        } else if let Some(film) = film {
            if progress(Step::DetectStarted).is_break() {
                return Err("heal cancelled".to_string());
            }
            let (probs, key) = run_detector(&models.detector, frame, film, probs_cache, progress)?;
            (from_probs(&probs), Some(key))
        } else {
            (vec![false; width as usize * height as usize], None)
        };
        let provenance = provenance_with(detection);

        let mask =
            masks::compose_heal_mask(detected, width, height, HEAL_DILATE_RADIUS, &inputs.strokes)
                .map_err(|e| format!("{}: {e}", frame.name))?;
        if progress(Step::HealStarted).is_break() {
            return Err("heal cancelled".to_string());
        }
        let mut healed = (*frame.image).clone(); // the original stays pristine
        let mut reported: Option<Instant> = None;
        let report = fd_heal::heal_with_progress(
            &mut healed,
            &mask,
            pair.map(|(inpainter, _)| inpainter),
            &mut |done, total| {
                if done < total && reported.is_some_and(|at| at.elapsed() < HEALED_EVERY) {
                    return ControlFlow::Continue(());
                }
                reported = Some(Instant::now());
                progress(Step::Healed { done, total })
            },
        )
        .map_err(|e| e.to_string())?;
        if let Some((cache, provenance)) = cache.zip(provenance) {
            if let Err(_e) =
                cache::write_heal(&cache.heal, &frame.image, &healed, &mask, &provenance)
            {
                #[cfg(debug_assertions)]
                eprintln!(
                    "[cache] heal write failed for {}: {_e}",
                    cache.heal.display()
                );
            }
        }
        Ok(Healed {
            parts: (frame.image.clone(), Arc::new(healed), Arc::new(mask)),
            provenance,
            report,
            origin: Origin::Fresh,
            with_detector: detection.is_some(),
        })
    })?
}

#[cfg(test)]
mod tests {
    use super::*;

    const NEGATIVE: Option<Film> = Some(Film::Negative);
    use fd_io::PixelData;

    fn fixture(name: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../engine/fixtures")
            .join(name)
    }

    /// A one-frame roll on disk plus the fixture models.
    struct Setup {
        dir: tempfile::TempDir,
        images: Mutex<Images>,
        models: Models,
    }

    const NAME: &str = "a.png";
    const W: u32 = 64;
    const H: u32 = 48;

    impl Setup {
        fn new() -> Setup {
            let dir = tempfile::tempdir().unwrap();
            let img = ImageBuf {
                width: W,
                height: H,
                channels: 1,
                data: PixelData::U8((0..W * H).map(|i| (i * 37 % 251) as u8).collect()),
                icc: None,
                exif: None,
            };
            fd_io::encode(&dir.path().join(NAME), &img).unwrap();
            let models = Models {
                detector: DetectorState::default(),
                detector_error: None,
                inpainter: InpainterState::default(),
            };
            models
                .detector
                .load_fixture(&fixture("tiny-detector.onnx"))
                .unwrap();
            models
                .inpainter
                .load_fixture(&fixture("tiny-inpaint.onnx"))
                .unwrap();
            Setup {
                dir,
                images: Mutex::new(Images::default()),
                models,
            }
        }

        fn decode(&self) -> SourceFrame {
            SourceFrame::decode(&self.dir.path().join(NAME)).unwrap()
        }

        fn activate(&self) -> SourceFrame {
            let mut images = self.images.lock().unwrap();
            let id = images.open(&self.dir.path().join(NAME)).unwrap().id;
            SourceFrame::resident(&images, id).unwrap()
        }

        /// Stores probabilities marking only pixel 0, made by `detector`.
        fn set_probs(&self, id: u64, detector: [u8; 32]) {
            let mut probs = vec![0u8; (W * H) as usize];
            probs[0] = 255;
            let mut images = self.images.lock().unwrap();
            let dims = images.level_dims(id).unwrap();
            let pyramid = images::build_prob_pyramid_u8(&probs, &dims);
            assert!(images.set_probs_built(id, probs, pyramid, detector));
        }

        /// Heals and reports whether the detector had to run.
        fn heal(&self, frame: &SourceFrame, inputs: &HealInputs) -> (Healed, bool) {
            let mut detected = false;
            let healed = ensure_healed(
                &self.images,
                &self.models,
                frame,
                inputs,
                Some(&CachePaths::of(self.dir.path(), NAME)),
                &mut |step| {
                    detected |= step == Step::DetectStarted;
                    ControlFlow::Continue(())
                },
            )
            .unwrap();
            (healed, detected)
        }
    }

    fn inputs(strokes: Vec<Stroke>) -> HealInputs {
        HealInputs {
            film: NEGATIVE,
            filter: MarkFilter {
                threshold: 0.5,
                min_area: 0,
            },
            strokes,
        }
    }

    fn dab(x: f32, y: f32) -> Stroke {
        Stroke {
            erase: false,
            radius: 4.0,
            points: vec![[x, y]],
            boxes: false,
            radii: vec![],
        }
    }

    fn at(x: usize, y: usize) -> usize {
        y * W as usize + x
    }

    #[test]
    fn a_frame_is_detected_once_and_healed_once() {
        let setup = Setup::new();
        let inputs = inputs(vec![dab(30.0, 20.0)]);
        // Nothing known yet: the model runs, and its output is kept.
        let (fresh, detected) = setup.heal(&setup.decode(), &inputs);
        assert_eq!((fresh.origin, detected), (Origin::Fresh, true));
        assert!(fresh.report.defects > 0);
        // Same inputs: replayed from disk, bit for bit.
        let (cached, detected) = setup.heal(&setup.decode(), &inputs);
        assert_eq!((cached.origin, detected), (Origin::Cache, false));
        assert_eq!(cached.provenance, fresh.provenance);
        assert_eq!(cached.parts.1.data, fresh.parts.1.data);
        assert_eq!(cached.parts.2, fresh.parts.2);
        // Another stroke: healed again, from the probabilities on disk.
        let changed = HealInputs {
            strokes: vec![dab(30.0, 20.0), dab(50.0, 40.0)],
            ..inputs
        };
        let (again, detected) = setup.heal(&setup.decode(), &changed);
        assert_eq!((again.origin, detected), (Origin::Fresh, false));
        assert_ne!(again.provenance, fresh.provenance);
        assert!(again.parts.2[at(50, 40)]);
    }

    #[test]
    fn a_registry_heal_answers_only_for_its_own_inputs() {
        let setup = Setup::new();
        let frame = setup.activate();
        let id = frame.resident.unwrap();
        let first = inputs(vec![dab(30.0, 20.0)]);
        let (healed, _) = setup.heal(&frame, &first);
        let (_, image, mask) = healed.parts;
        let pyramid = fd_tiles::Pyramid::build(&image);
        assert!(setup.images.lock().unwrap().set_healed(
            id,
            image.clone(),
            pyramid,
            mask,
            healed.provenance
        ));
        let (same, _) = setup.heal(&frame, &first);
        assert_eq!(same.origin, Origin::Registry);
        assert!(Arc::ptr_eq(&same.parts.1, &image));
        let (other, _) = setup.heal(&frame, &inputs(vec![dab(50.0, 40.0)]));
        assert_eq!(other.origin, Origin::Fresh);
    }

    #[test]
    fn marks_below_the_smallest_size_do_not_heal() {
        let setup = Setup::new();
        let frame = setup.activate();
        // Detected: pixel 0, all on its own.
        let detector = setup.models.detector.key(NEGATIVE).unwrap();
        setup.set_probs(frame.resident.unwrap(), detector);
        let all = inputs(vec![]);
        let (healed, _) = setup.heal(&frame, &all);
        assert!(healed.parts.2[0]);
        let larger = HealInputs {
            film: NEGATIVE,
            filter: MarkFilter {
                min_area: 2,
                ..all.filter
            },
            ..all
        };
        let (left_alone, _) = setup.heal(&frame, &larger);
        assert_eq!(left_alone.origin, Origin::Fresh);
        assert_ne!(left_alone.provenance, healed.provenance);
        assert!(!left_alone.parts.2.contains(&true));
        assert_eq!(left_alone.parts.0.data, left_alone.parts.1.data);
    }

    #[test]
    fn registry_probabilities_are_used_only_for_the_detector_that_made_them() {
        let setup = Setup::new();
        let frame = setup.activate();
        let id = frame.resident.unwrap();
        setup.set_probs(id, setup.models.detector.key(NEGATIVE).unwrap());
        let (healed, detected) = setup.heal(&frame, &inputs(vec![]));
        assert!(!detected);
        // Pixel 0 plus the 2 px dilation.
        let mask = healed.parts.2;
        assert!(mask[at(2, 0)] && !mask[at(3, 0)]);

        // Made by a detector replaced since: provenance would name the
        // loaded one, so its output must be what the heal uses.
        let setup = Setup::new();
        let frame = setup.activate();
        setup.set_probs(frame.resident.unwrap(), [9; 32]);
        let (_, detected) = setup.heal(&frame, &inputs(vec![]));
        assert!(detected);
    }

    #[test]
    fn stopping_at_any_step_caches_no_heal() {
        for stop_at in [Step::DetectStarted, Step::HealStarted] {
            let setup = Setup::new();
            let cache = CachePaths::of(setup.dir.path(), NAME);
            let result = ensure_healed(
                &setup.images,
                &setup.models,
                &setup.decode(),
                &inputs(vec![dab(30.0, 20.0)]),
                Some(&cache),
                &mut |step| {
                    if step == stop_at {
                        return ControlFlow::Break(());
                    }
                    ControlFlow::Continue(())
                },
            );
            assert!(result.is_err());
            assert!(!cache.heal.exists());
        }
    }

    #[test]
    fn many_quick_marks_do_not_flood_the_window_with_events() {
        let mut setup = Setup::new();
        setup.models.inpainter = InpainterState::default();
        let strokes = (0..192)
            .map(|i| Stroke {
                radius: 1.0,
                ..dab((i % 16) as f32 * 4.0 + 1.0, (i / 16) as f32 * 4.0 + 1.0)
            })
            .collect();
        let mut steps = Vec::new();
        let start = Instant::now();
        let healed = ensure_healed(
            &setup.images,
            &setup.models,
            &setup.decode(),
            &inputs(strokes),
            None,
            &mut |step| {
                if let Step::Healed { done, total } = step {
                    steps.push((done, total));
                }
                ControlFlow::Continue(())
            },
        )
        .unwrap();
        let most = 2 + start.elapsed().as_millis() / HEALED_EVERY.as_millis();
        assert!(healed.report.defects > 20, "{:?}", healed.report);
        assert!(steps.len() as u128 <= most, "{} steps", steps.len());
        let last = steps.last().unwrap();
        assert_eq!(last.0, last.1);
    }

    #[test]
    fn a_frame_without_a_stamp_heals_without_touching_the_caches() {
        let setup = Setup::new();
        let mut frame = setup.decode();
        frame.stamp = None;
        let (healed, _) = setup.heal(&frame, &inputs(vec![]));
        assert_eq!(healed.provenance, None);
        let cache = CachePaths::of(setup.dir.path(), NAME);
        assert!(!cache.heal.exists() && !cache.probs.exists());
    }

    #[test]
    fn current_digest_is_the_provenance_a_heal_gets() {
        // Badges and the export skip check compare against this one.
        let setup = Setup::new();
        let frame = setup.decode();
        let inputs = inputs(vec![dab(30.0, 20.0)]);
        let (healed, _) = setup.heal(&frame, &inputs);
        let digest = setup.models.current_digest(&inputs, &frame.stamp.unwrap());
        assert_eq!(healed.provenance, Some(digest));
    }

    #[test]
    fn a_threshold_from_a_damaged_sidecar_is_refused() {
        let setup = Setup::new();
        for threshold in [f32::NAN, -0.1, 1.5] {
            let result = ensure_healed(
                &setup.images,
                &setup.models,
                &setup.decode(),
                &HealInputs {
                    film: NEGATIVE,
                    filter: MarkFilter {
                        threshold,
                        min_area: 0,
                    },
                    strokes: vec![],
                },
                None,
                &mut |_| ControlFlow::Continue(()),
            );
            assert!(result.is_err_and(|e| e.contains("threshold")));
        }
    }
    #[test]
    fn without_a_detector_painted_marks_still_heal() {
        let mut setup = Setup::new();
        setup.models.detector = DetectorState::default();
        let painted = inputs(vec![dab(30.0, 20.0)]);
        let (healed, detected) = setup.heal(&setup.decode(), &painted);
        assert!(!detected);
        let (original, image, mask) = healed.parts;
        assert!(mask[at(30, 20)] && !mask[at(0, 0)]);
        assert_ne!(original.data, image.data);
        // Cached like any other heal, and badged by the same digest.
        let (again, _) = setup.heal(&setup.decode(), &painted);
        assert_eq!(again.origin, Origin::Cache);
        // A detector installed later finds more, so that heal is no longer it.
        setup
            .models
            .detector
            .load_fixture(&fixture("tiny-detector.onnx"))
            .unwrap();
        let (fresh, detected) = setup.heal(&setup.decode(), &painted);
        assert_eq!((fresh.origin, detected), (Origin::Fresh, true));
    }

    #[test]
    fn a_frame_with_nothing_to_heal_says_what_is_missing() {
        let mut setup = Setup::new();
        setup.models.detector = DetectorState::default();
        let error = |setup: &Setup, strokes| {
            ensure_healed(
                &setup.images,
                &setup.models,
                &setup.decode(),
                &inputs(strokes),
                None,
                &mut |_| ControlFlow::Continue(()),
            )
            .err()
        };
        assert_eq!(error(&setup, vec![]).as_deref(), Some(NO_DETECTOR));
        // Erasing marks nothing: the scan would come back untouched and pass
        // for healed.
        let erased = Stroke {
            erase: true,
            ..dab(30.0, 20.0)
        };
        assert_eq!(error(&setup, vec![erased]).as_deref(), Some(NO_DETECTOR));
        // Installed but broken is a fault, strokes or not: healing only the
        // strokes would pass for a complete heal.
        setup.models.detector_error = Some("bad file".to_string());
        for strokes in [vec![], vec![dab(30.0, 20.0)]] {
            assert!(error(&setup, strokes).is_some_and(|e| e.contains("bad file")));
        }
    }
    #[test]
    fn strokes_that_cannot_be_applied_name_the_frame() {
        let mut setup = Setup::new();
        setup.models.detector = DetectorState::default();
        let side = 512;
        let frame = SourceFrame {
            name: "raw0007.tif".to_string(),
            image: Arc::new(ImageBuf {
                width: side,
                height: side,
                channels: 1,
                data: PixelData::U8(vec![0; (side * side) as usize]),
                icc: None,
                exif: None,
            }),
            stamp: None,
            meta: Default::default(),
            resident: None,
        };
        let bomb = Stroke {
            erase: false,
            radius: masks::MAX_RADIUS,
            points: [[0.0, 0.0], [512.0, 512.0]].repeat(masks::MAX_POINTS_PER_STROKE / 2),
            boxes: false,
            radii: vec![],
        };
        let result = ensure_healed(
            &setup.images,
            &setup.models,
            &frame,
            &inputs(vec![bomb; masks::MAX_STROKES]),
            None,
            &mut |_| ControlFlow::Continue(()),
        );
        assert!(result.is_err_and(|e| e.starts_with("raw0007.tif: ")));
    }
}
