//! The single background worker that drains the job queue, and the commands
//! that feed and cancel it.

use std::sync::Mutex;

use tauri::{Emitter, Manager, State};

use crate::activation::{decode_and_insert, evict_over_budget};
use crate::export_commands::{current_heal_digest, hex};
use crate::image_commands::{DetectProgress, HealProgress, HEAL_DILATE_RADIUS};
use crate::images::{self, build_prob_pyramid_u8, quantize_prob, Images};
use crate::scan::{RollProgress, SCAN_THRESHOLD};
use crate::{cache, detect, emit_tiles_revised, export, jobs, masks, roll, stamp_or_skip};

/// One background job's identity; the payload for the `job-queued`,
/// `job-started`, and `job-done` events. `generation` is the roll generation
/// the job was enqueued against (`job.generation`), so a listener can drop
/// events belonging to a roll that has since been swapped out -- closing the
/// same-index-across-roll-swap race at the event layer, not just the
/// registry-write layer.
#[derive(serde::Serialize, Clone)]
pub(crate) struct JobEvent {
    pub(crate) index: usize,
    pub(crate) kind: jobs::JobKind,
    pub(crate) generation: u64,
}

#[derive(serde::Serialize, Clone)]
struct JobError {
    index: usize,
    kind: jobs::JobKind,
    message: String,
    generation: u64,
}

#[derive(serde::Serialize, Clone)]
struct QueueIdlePayload {
    generation: u64,
}

/// A coarse stage marker for one frame's export, emitted from inside the
/// export job's `spawn_blocking` closure so a slow transient heal (cache
/// miss) shows the operator something more specific than "running".
/// `generation` matches the job-* events' field so the frontend listener
/// can drop stale narration from a roll that was swapped mid-export.
#[derive(serde::Serialize, Clone)]
struct ExportFrameStage {
    index: usize,
    stage: &'static str,
    generation: u64,
}

/// Per-defect heal progress during a transient export -- see
/// `ExportFrameStage` for why `generation` rides along.
#[derive(serde::Serialize, Clone)]
struct ExportHealProgress {
    index: usize,
    done: usize,
    total: usize,
    generation: u64,
}

#[derive(serde::Serialize, Clone)]
struct ExportProgress {
    index: usize,
    generation: u64,
    /// Which healing engine was loaded when this frame's export completed:
    /// "lama", "placeholder" (the dev fixture), or "classical" (no
    /// inpainting model). Read at export time, not heal time -- for the
    /// transient path they are the same job, and for the registry path the
    /// reviewed heal ran in this same session -- so this is the honest
    /// best-effort answer to "what healed the file that just shipped"
    /// (TheUnduster-80i).
    engine: &'static str,
}

/// The `ExportProgress::engine` value for the currently loaded inpainter.
fn healing_engine(app: &tauri::AppHandle) -> &'static str {
    let inpainter = app.state::<detect::InpainterState>();
    // "is a model loaded" needs only the hash mirror, not `inner`. This
    // caller runs on the worker thread after the export's lock is released,
    // so it never contended, but reading the mirror keeps every "is loaded"
    // check off the heavy lock uniformly (TheUnduster-2jv).
    if inpainter.is_loaded() {
        if inpainter.is_fixture() {
            "placeholder"
        } else {
            "lama"
        }
    } else {
        "classical"
    }
}

/// Clears the job-worker running flag when dropped, including on unwind, so
/// a panic anywhere in the drain task can never wedge the queue permanently.
/// Mirrors `ScanFlagGuard`.
struct JobFlagGuard(tauri::AppHandle);

impl Drop for JobFlagGuard {
    fn drop(&mut self) {
        self.0.state::<jobs::JobQueue>().clear_running();
    }
}

/// Clears the job queue's eviction pin when dropped, so an early `?` in a
/// job body can never leave a stale pin shielding a long-gone frame from
/// eviction.
struct PinGuard(tauri::AppHandle);

impl Drop for PinGuard {
    fn drop(&mut self) {
        let _ = self.0.state::<jobs::JobQueue>().pin(None);
    }
}

/// Runs the fallible body of one background job. Split out so the worker
/// loop's done/error emission is a single match, mirroring the export
/// queue's per-frame outcome shape.
async fn run_job(app: &tauri::AppHandle, generation: u64, job: jobs::Job) -> Result<(), String> {
    let index = job.index;
    let (path, file_name, threshold, strokes) =
        app.state::<roll::RollState>().export_frame_meta(index)?;
    let image_id = app.state::<roll::RollState>().image_id(index)?;
    let _ = app.emit(
        "job-started",
        JobEvent {
            index,
            kind: job.kind,
            generation,
        },
    );
    // Cache paths are keyed by the frame's own roll directory, mirroring
    // run_heal's transient path.
    let roll_dir = path
        .parent()
        .unwrap_or_else(|| std::path::Path::new(""))
        .to_path_buf();

    match job.kind {
        jobs::JobKind::Detect => {
            let images_state = app.state::<Mutex<Images>>();
            // Pin before reading registry Arcs so eviction cannot pull the
            // entry out from under the job; the guard unpins on every exit.
            let mut _pin_guard = None;
            let resident = match image_id {
                Some(id) => {
                    app.state::<jobs::JobQueue>().pin(Some(id))?;
                    _pin_guard = Some(PinGuard(app.clone()));
                    let images = images_state.lock().map_err(|e| e.to_string())?;
                    match images.image(id) {
                        Some(img) => {
                            if images.has_probs(id) {
                                // Resident and already detected: nothing to do.
                                return Ok(());
                            }
                            let level_dims = images
                                .level_dims(id)
                                .ok_or_else(|| format!("no image {id}"))?;
                            Some((id, img, level_dims, images.source_stamp(id)))
                        }
                        None => None, // stale id: fall through to a fresh decode
                    }
                }
                None => None,
            };
            // Captured before `resident` is consumed below: progress
            // narration keys off the id resident at job start, mirroring the
            // Heal arm's `resident_id` -- a frame that goes
            // non-resident-to-resident mid-job (late activation) simply gets
            // no detect-progress narration, the same trade-off heal makes.
            let resident_id = resident.as_ref().map(|(id, _, _, _)| *id);
            // The early resident id only gated the pin (already applied above
            // via `image_id`) and the has-probs short-circuit; the write
            // target below is resolved fresh after compute (see I3's comment
            // at the write site), so it is not carried out of this match.
            // The stamp travels WITH the image it describes: the resident
            // branch reuses the activation-time stamp, the fresh branch
            // stamps before its own decode -- never a stat at cache-write
            // time paired with pixels from an earlier read (TheUnduster-02y).
            let (image, level_dims, stamp) = match resident {
                Some((_id, img, dims, stamp)) => (img, Some(dims), stamp),
                None => {
                    let path = path.clone();
                    let (img, stamp) = tauri::async_runtime::spawn_blocking(move || {
                        let stamp = stamp_or_skip(&path);
                        Ok::<_, String>((Images::decode_stage(&path)?, stamp))
                    })
                    .await
                    .map_err(|e| e.to_string())??;
                    (img, None, stamp)
                }
            };
            let detector_state = app.state::<detect::DetectorState>();
            let detector = detector_state.inner().clone();
            // Read-path lookup only: a race against a concurrent model swap
            // means at worst a benign cache miss (falls through to a fresh,
            // correctly-paired detect below via detect_hashed).
            let detector_hash = detector_state.hash();
            let cache_path = roll::probs_cache_path(&roll_dir, &file_name);
            let app_for_progress = app.clone();
            let (probs, pyramid, bboxes) = tauri::async_runtime::spawn_blocking(move || {
                // `stamp` was captured alongside the pixels above (activation
                // time for a resident frame, pre-decode for a fresh one); a
                // None (stat failed) skips the cache interaction entirely,
                // both the lookup below and the write on a miss.
                // A valid cache entry for the current detector replaces the
                // (seconds-long) model run: a detect job means detection is
                // wanted, not necessarily recomputed.
                let cached = match (&detector_hash, &stamp) {
                    (Some(hash), Some(stamp)) => {
                        cache::read_probs(&cache_path, image.width, image.height, hash, stamp)
                    }
                    _ => None,
                };
                let probs = match cached {
                    Some(probs) => probs,
                    None => {
                        // detect_hashed_with_progress pairs the output with
                        // the hash of the model that produced it under one
                        // lock -- see detect_hashed's doc comment -- so the
                        // cache write below can never record a different
                        // model's hash. Progress narration only for a
                        // resident frame, mirroring the Heal arm's identical
                        // resident_id gate.
                        let (probs, hash) =
                            detector.detect_hashed_with_progress(&image, &mut |done, total| {
                                if let Some(id) = resident_id {
                                    let _ = app_for_progress.emit(
                                        "detect-progress",
                                        DetectProgress { id, done, total },
                                    );
                                }
                                // Cooperative abort check-in, once per tile.
                                if app_for_progress
                                    .state::<jobs::JobQueue>()
                                    .cancel_requested()
                                {
                                    return std::ops::ControlFlow::Break(());
                                }
                                std::ops::ControlFlow::Continue(())
                            })?;
                        // Quantize once at the fresh-detect boundary (the
                        // cache-hit arm above is already u8 from disk).
                        let probs: Vec<u8> = probs.iter().map(|&p| quantize_prob(p)).collect();
                        if let Some(stamp) = &stamp {
                            if let Err(_e) = cache::write_probs(
                                &cache_path,
                                &probs,
                                image.width,
                                image.height,
                                &hash,
                                stamp,
                            ) {
                                #[cfg(debug_assertions)]
                                eprintln!("[jobs] frame {index} probs cache write failed: {_e}");
                            }
                        }
                        probs
                    }
                };
                let bboxes = images::components_from_probs(
                    &probs,
                    image.width,
                    image.height,
                    SCAN_THRESHOLD,
                );
                let pyramid = level_dims.map(|dims| build_prob_pyramid_u8(&probs, &dims));
                Ok::<_, String>((probs, pyramid, bboxes))
            })
            .await
            .map_err(|e| e.to_string())??;
            // Re-resolve the resident id AFTER compute, not before: the frame
            // may have gone from non-resident to resident (the operator
            // activated it mid-job) since `image_id` was read at job start.
            // The file is unchanged either way, so a pyramid built now still
            // validates against whichever id is current; `set_probs_built`
            // rejects it otherwise.
            let current_id = app.state::<roll::RollState>().image_id(index)?;
            // A pyramid built off the early `level_dims` covers the common
            // case (already resident at job start); a late-resident frame
            // has no early `level_dims`, so fetch them now off the current id
            // instead of leaving the registry write unpopulated.
            let pyramid = match pyramid {
                Some(pyramid) => Some(pyramid),
                None => {
                    let dims = current_id.and_then(|id| {
                        images_state
                            .lock()
                            .ok()
                            .and_then(|images| images.level_dims(id))
                    });
                    dims.map(|dims| build_prob_pyramid_u8(&probs, &dims))
                }
            };
            // Land in the registry only when this job's generation is still
            // the live one: a roll swap can free `index` and a fresh roll's
            // frame can activate the very same index before this job
            // finishes, giving `current_id` a real (but WRONG-roll) image to
            // write into. Same index, same dims, different roll -- nothing
            // else here catches that. The sidecar write below stays
            // unconditional: it is roll-dir-scoped and content-validated
            // (`record_scan_result` re-checks the generation itself), so a
            // stale-generation result simply lands in the (still-correct)
            // directory or is discarded there, never in the wrong roll.
            if job.generation == app.state::<roll::RollState>().generation() {
                if let (Some(id), Some(pyramid)) = (current_id, pyramid) {
                    // A frame closed mid-job is benign for a background detect:
                    // the sidecar result below still lands.
                    images_state
                        .lock()
                        .map_err(|e| e.to_string())?
                        .set_probs_built(id, probs, pyramid);
                    emit_tiles_revised(app, id);
                }
            }
            let count = bboxes.len();
            app.state::<roll::RollState>().record_scan_result(
                generation,
                index,
                Some(count),
                Some(bboxes.clone()),
            )?;
            // The existing scan event shape, so the filmstrip count/rings
            // update exactly like a roll scan.
            let _ = app.emit(
                "roll-progress",
                RollProgress {
                    index,
                    count: Some(count),
                    bboxes: Some(bboxes),
                },
            );
            Ok(())
        }
        jobs::JobKind::Heal => {
            if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
                return Err(format!("threshold {threshold} out of range"));
            }
            masks::validate_strokes(&strokes)?;
            let images_state = app.state::<Mutex<Images>>();
            // Pin before reading registry Arcs; see the detect arm.
            let mut _pin_guard = None;
            let (resident_id, registry_image, registry_mask, registry_stamp) = match image_id {
                Some(id) => {
                    app.state::<jobs::JobQueue>().pin(Some(id))?;
                    _pin_guard = Some(PinGuard(app.clone()));
                    let images = images_state.lock().map_err(|e| e.to_string())?;
                    match images.image(id) {
                        Some(img) => {
                            // None until a detection is resident; the closure
                            // below then falls back to the probs cache or a
                            // fresh model run.
                            let mask = images.threshold_mask(id, threshold);
                            (Some(id), Some(img), mask, images.source_stamp(id))
                        }
                        None => (None, None, None, None), // stale id: fresh decode
                    }
                }
                None => (None, None, None, None),
            };
            // The stamp travels WITH the image it describes -- activation
            // time for a resident frame, pre-decode for a fresh one -- same
            // rationale as the Detect arm (TheUnduster-02y).
            let (image, stamp) = match registry_image {
                Some(img) => (img, registry_stamp),
                None => {
                    let path = path.clone();
                    tauri::async_runtime::spawn_blocking(move || {
                        let stamp = stamp_or_skip(&path);
                        Ok::<_, String>((Images::decode_stage(&path)?, stamp))
                    })
                    .await
                    .map_err(|e| e.to_string())??
                }
            };
            let detector_state = app.state::<detect::DetectorState>();
            let detector = detector_state.inner().clone();
            // Read path only: this hash feeds provenance and the probs-cache
            // lookup below, not a cache write, so a race against a concurrent
            // model swap means at worst a benign cache/provenance miss. The
            // Option distinguishes "no detector loaded" (no cache IO) from
            // the zeros sentinel run_heal folds into provenance.
            let detector_hash_opt = detector_state.hash();
            let detector_hash = detector_hash_opt.unwrap_or([0u8; 32]);
            let inpainter = app.state::<detect::InpainterState>().inner().clone();
            let heal_cache_path = roll::heal_cache_path(&roll_dir, &file_name);
            let probs_cache_path = roll::probs_cache_path(&roll_dir, &file_name);
            let app_for_progress = app.clone();
            let (healed, pyramid, mask, provenance) = tauri::async_runtime::spawn_blocking(move || {
                // `stamp` was captured alongside the pixels above; a None
                // (stat failed) skips every cache interaction below (heal
                // read/write and probs read/write alike) -- never fails the
                // job.

                // Everything provenance-dependent happens inside the one
                // with_inpainter_hashed lock, exactly as in run_heal and the
                // export queue's transient path.
                inpainter.with_inpainter_hashed(|pair| {
                    let inpainter_hash = pair.as_ref().map(|(_, h)| *h).unwrap_or([0u8; 32]);
                    let digest = |detector_hash: &[u8; 32]| {
                        stamp.as_ref().map(|stamp| {
                            cache::heal_provenance(
                                threshold,
                                HEAL_DILATE_RADIUS,
                                &strokes,
                                detector_hash,
                                &inpainter_hash,
                                stamp,
                            )
                        })
                    };
                    // The hash read at job start: right unless this job ends up
                    // running a detector loaded since, which re-digests below.
                    let mut provenance = digest(&detector_hash);

                    if let Some(provenance) = &provenance {
                        if let Some((healed, mask)) =
                            cache::read_heal(&heal_cache_path, &image, provenance)
                        {
                            let healed = std::sync::Arc::new(healed);
                            // Always build: the write-target id is resolved AFTER
                            // this closure returns (the frame may have gone
                            // non-resident-to-resident mid-job), so building only
                            // when `resident_id` was already Some would silently
                            // drop the registry write for a late-resident frame.
                            let pyramid = fd_tiles::Pyramid::build(&healed);
                            return Ok::<_, String>((
                                healed,
                                Some(pyramid),
                                std::sync::Arc::new(mask),
                                Some(*provenance),
                            ));
                        }
                    }

                    // Probs mask: the registry's live detection first, then
                    // the probs cache, then a fresh model run (cached for
                    // next time) -- only after the heal cache misses, so a
                    // cached heal never pays for a detect.
                    let raw: Vec<bool> = match registry_mask {
                        Some(m) => m,
                        None => {
                            let cached = match (&detector_hash_opt, &stamp) {
                                (Some(hash), Some(stamp)) => cache::read_probs(
                                    &probs_cache_path,
                                    image.width,
                                    image.height,
                                    hash,
                                    stamp,
                                ),
                                _ => None,
                            };
                            let probs = match cached {
                                Some(p) => p,
                                None => {
                                    // detect_hashed pairs the output with the
                                    // hash of the model that produced it
                                    // under one lock -- see its doc comment
                                    // -- so the cache write below can never
                                    // record a different model's hash.
                                    let (probs, hash) = detector.detect_hashed(&image)?;
                                    provenance = digest(&hash);
                                    // Quantize once at the fresh-detect
                                    // boundary (the cache-hit arm above is
                                    // already u8 from disk).
                                    let probs: Vec<u8> =
                                        probs.iter().map(|&p| quantize_prob(p)).collect();
                                    if let Some(stamp) = &stamp {
                                        if let Err(_e) = cache::write_probs(
                                            &probs_cache_path,
                                            &probs,
                                            image.width,
                                            image.height,
                                            &hash,
                                            stamp,
                                        ) {
                                            #[cfg(debug_assertions)]
                                            eprintln!(
                                                "[jobs] frame {index} probs cache write failed: {_e}"
                                            );
                                        }
                                    }
                                    probs
                                }
                            };
                            images::threshold_mask_from_probs(&probs, threshold)
                        }
                    };

                    let mask = masks::compose_heal_mask(
                        raw,
                        image.width,
                        image.height,
                        HEAL_DILATE_RADIUS,
                        &strokes,
                    );
                    let mut copy = (*image).clone(); // the original Arc stays pristine
                    let inp = pair.map(|(inp, _)| inp);
                    fd_heal::heal_with_progress(&mut copy, &mask, inp, &mut |done, total| {
                        // Per-defect progress only for a resident frame: the
                        // display contract keys heal-progress off a live
                        // image id (the current-frame status line).
                        if let Some(id) = resident_id {
                            let _ = app_for_progress
                                .emit("heal-progress", HealProgress { id, done, total });
                        }
                        // Cooperative abort check-in, once per defect.
                        if app_for_progress
                            .state::<jobs::JobQueue>()
                            .cancel_requested()
                        {
                            return std::ops::ControlFlow::Break(());
                        }
                        std::ops::ControlFlow::Continue(())
                    })
                    .map_err(|e| e.to_string())?;
                    if let Some(provenance) = &provenance {
                        if let Err(_e) =
                            cache::write_heal(&heal_cache_path, &image, &copy, &mask, provenance)
                        {
                            #[cfg(debug_assertions)]
                            eprintln!(
                                "[cache] heal write failed for frame {index} ({file_name}): {_e}"
                            );
                        }
                    }
                    let healed = std::sync::Arc::new(copy);
                    // Always build; see the cache-hit branch above for why.
                    let pyramid = fd_tiles::Pyramid::build(&healed);
                    Ok((
                        healed,
                        Some(pyramid),
                        std::sync::Arc::new(mask),
                        provenance,
                    ))
                })?
            })
            .await
            .map_err(|e| e.to_string())??;
            // Re-resolve the resident id AFTER compute, not before: the frame
            // may have gone from non-resident to resident (the operator
            // activated it mid-job) since `image_id` was read at job start.
            // The file is the same either way, so the healed image's dims
            // still validate against whichever id is current;
            // `set_healed` rejects it otherwise. The early `resident_id` was
            // only needed for the pin and to reuse a resident decode/mask as
            // compute input -- both already happened above.
            let current_id = app.state::<roll::RollState>().image_id(index)?;
            // Land in the registry only when this job's generation is still
            // the live one -- see the Detect arm's identical check. The heal
            // cache write above stays unconditional: it is roll-dir-scoped
            // and content-validated, so it is safe regardless of generation.
            if job.generation == app.state::<roll::RollState>().generation() {
                if let (Some(id), Some(pyramid)) = (current_id, pyramid) {
                    // A frame closed mid-heal is benign here: the heal cache
                    // already holds the result for the next activation or export.
                    images_state
                        .lock()
                        .map_err(|e| e.to_string())?
                        .set_healed(id, healed, pyramid, mask, provenance);
                    emit_tiles_revised(app, id);
                }
            }
            Ok(())
        }
        jobs::JobKind::Export => {
            let export_dest = app
                .state::<roll::RollState>()
                .export_dest()?
                .ok_or("no export destination set")?;
            let dest = export_dest.dir.join(&file_name);
            let sources = app.state::<roll::RollState>().source_paths(generation)?;
            let replace = if export_dest.replace.contains(&file_name) {
                export::Replace::Confirmed
            } else {
                export::Replace::OwnExport(app.state::<roll::RollState>().export_stamp(index)?)
            };
            // Prefer already-healed registry data (the operator reviewed it),
            // but only when it was made from the frame's current inputs. The
            // file's stamp is read fresh, so a source overwritten since
            // activation re-heals too; if it cannot be read at all, the
            // resident pixels are the only version there is.
            let current_stamp = stamp_or_skip(&path);
            // Pin before reading the Arcs so eviction cannot pull the entry
            // out from under the export; the guard unpins on every exit.
            let mut _pin_guard = None;
            let registry_export = match image_id {
                Some(id) => {
                    app.state::<jobs::JobQueue>().pin(Some(id))?;
                    _pin_guard = Some(PinGuard(app.clone()));
                    let images_state = app.state::<Mutex<Images>>();
                    let images = images_state.lock().map_err(|e| e.to_string())?;
                    current_stamp
                        .or_else(|| images.source_stamp(id))
                        .map(|stamp| current_heal_digest(app, &stamp, threshold, &strokes))
                        .and_then(|digest| Some((images.healed_parts(id, &digest)?, digest)))
                }
                None => None,
            };

            // Each branch reports the digest of the pixels it wrote, never one
            // recomputed from whatever the inputs are by then: a wrong record
            // makes the next "Export approved" skip a stale file.
            let (report, provenance) = if let Some(((original, healed, mask), digest)) =
                registry_export
            {
                // Last check-in before the file write: a write in flight is
                // never interrupted (no partial files), so cancellation for
                // the already-healed fast path means not starting it.
                if app.state::<jobs::JobQueue>().cancel_requested() {
                    return Err("export cancelled".to_string());
                }
                let dest_for_write = dest.clone();
                let report = tauri::async_runtime::spawn_blocking(move || {
                    export::export_healed(
                        &original,
                        &healed,
                        &mask,
                        &dest_for_write,
                        &sources,
                        replace,
                    )
                })
                .await
                .map_err(|e| e.to_string())
                .and_then(|r| r)?;
                (report, Some(digest))
            } else {
                // No current registry heal: heal cache, then the transient detect/heal
                // pipeline. Identical to run_heal's discipline: detector hash
                // resolved before the closure (read path, benign miss on race);
                // everything provenance-dependent inside one with_inpainter_hashed.
                let detector = app.state::<detect::DetectorState>().inner().clone();
                let inpainter = app.state::<detect::InpainterState>().inner().clone();
                let detector_hash = detector.hash().unwrap_or([0u8; 32]);
                let cache_path = roll::heal_cache_path(&roll_dir, &file_name);
                let app_for_stages = app.clone();
                let path_for_task = path.clone();
                let file_name_for_log = file_name.clone();
                tauri::async_runtime::spawn_blocking(move || {
                    let stage = |s: &'static str| {
                        let _ = app_for_stages.emit(
                            "export-frame-stage",
                            ExportFrameStage {
                                index,
                                stage: s,
                                generation,
                            },
                        );
                    };
                    // Between-stage abort check-ins; the detect and heal
                    // stages additionally check per tile / per defect via
                    // their progress callbacks. The file write itself is
                    // never interrupted, so a cancelled export leaves no
                    // partial file -- it just never starts writing.
                    let cancelled =
                        || app_for_stages.state::<jobs::JobQueue>().cancel_requested();
                    // Stamp BEFORE decoding -- see run_heal's identical comment.
                    // A stat failure skips the heal-cache interaction (read AND
                    // write); it must never fail the export.
                    let stamp = stamp_or_skip(&path_for_task);
                    let image = images::Images::decode_stage(&path_for_task)?;
                    masks::validate_strokes(&strokes)?;
                    if cancelled() {
                        return Err("export cancelled".to_string());
                    }

                    inpainter.with_inpainter_hashed(|pair| {
                        let inpainter_hash = pair.as_ref().map(|(_, h)| *h).unwrap_or([0u8; 32]);
                        let digest = |detector_hash: &[u8; 32]| {
                            stamp.as_ref().map(|stamp| {
                                cache::heal_provenance(
                                    threshold,
                                    HEAL_DILATE_RADIUS,
                                    &strokes,
                                    detector_hash,
                                    &inpainter_hash,
                                    stamp,
                                )
                            })
                        };
                        // The hash read at job start: right unless this job ends up
                        // running a detector loaded since, which re-digests below.
                        let provenance = digest(&detector_hash);

                        if let Some(provenance) = &provenance {
                            if let Some((healed, mask)) =
                                cache::read_heal(&cache_path, &image, provenance)
                            {
                                if cancelled() {
                                    return Err("export cancelled".to_string());
                                }
                                stage("writing");
                                let report = export::export_healed(
                                    &image, &healed, &mask, &dest, &sources, replace,
                                )?;
                                return Ok((report, Some(*provenance)));
                            }
                        }

                        stage("detecting");
                        // Quantize the transient detect output too: an
                        // exported frame's fresh mask must match what an
                        // in-app heal (u8 registry probs) would produce.
                        let (probs, hash) =
                            detector.detect_hashed_with_progress(&image, &mut |_, _| {
                                // No narration for the transient detect (the
                                // stage marker covers it); the callback is
                                // here purely as the per-tile abort check-in.
                                if cancelled() {
                                    return std::ops::ControlFlow::Break(());
                                }
                                std::ops::ControlFlow::Continue(())
                            })?;
                        let provenance = digest(&hash);
                        let probs: Vec<u8> = probs.iter().map(|&p| quantize_prob(p)).collect();
                        let raw = images::threshold_mask_from_probs(&probs, threshold);
                        let mask = masks::compose_heal_mask(
                            raw,
                            image.width,
                            image.height,
                            HEAL_DILATE_RADIUS,
                            &strokes,
                        );
                        stage("healing");
                        let mut copy = (*image).clone();
                        let inp = pair.map(|(inp, _)| inp);
                        fd_heal::heal_with_progress(&mut copy, &mask, inp, &mut |done, total| {
                            let _ = app_for_stages.emit(
                                "export-heal-progress",
                                ExportHealProgress {
                                    index,
                                    done,
                                    total,
                                    generation,
                                },
                            );
                            // Cooperative abort check-in, once per defect.
                            if cancelled() {
                                return std::ops::ControlFlow::Break(());
                            }
                            std::ops::ControlFlow::Continue(())
                        })
                        .map_err(|e| e.to_string())?;
                        // Cache the fresh heal so the next export or heal of this
                        // frame is instant.
                        if let Some(provenance) = &provenance {
                            if let Err(_e) =
                                cache::write_heal(&cache_path, &image, &copy, &mask, provenance)
                            {
                                #[cfg(debug_assertions)]
                                eprintln!(
                                    "[cache] heal write failed for frame {index} ({file_name_for_log}): {_e}"
                                );
                            }
                        }
                        if cancelled() {
                            return Err("export cancelled".to_string());
                        }
                        stage("writing");
                        let report = export::export_healed(
                            &image, &copy, &mask, &dest, &sources, replace,
                        )?;
                        Ok((report, provenance))
                    })?
                })
                .await
                .map_err(|e| e.to_string())
                .and_then(|r| r)?
            };

            // set_exported re-checks the generation under its own lock; the
            // worker's top-of-loop check plus this makes a roll-swap-mid-export
            // land nowhere. The narration emit is gated on that write actually
            // landing: a discarded write means the roll was swapped mid-export,
            // and unconditionally emitting here would tell the frontend's
            // listener to badge a frame that may not even belong to this
            // export anymore -- a false "out" badge on the new roll's
            // same-index frame, or an out-of-bounds write if the new roll is
            // shorter. `generation` in the payload lets the listener apply the
            // same guard the job-* events already use, belt-and-braces with
            // this gate.
            //
            // The gate also suppresses the badge when set_exported fails on
            // the sidecar SAVE itself (disk I/O), not just on a stale
            // generation. That direction is deliberate: the badge mirrors
            // persisted state, and a badge for an exported-but-not-recorded
            // frame would vanish on relaunch. The exported file itself is
            // fine either way.
            if let Err(_e) = app.state::<roll::RollState>().set_exported(
                generation,
                index,
                provenance.map(|digest| hex(&digest)),
                report.stamp,
            ) {
                #[cfg(debug_assertions)]
                eprintln!("[export] exported flag not recorded for frame {index}: {_e}");
            } else {
                let _ = app.emit(
                    "export-progress",
                    ExportProgress {
                        index,
                        generation,
                        engine: healing_engine(app),
                    },
                );
            }
            Ok(())
        }
        jobs::JobKind::Prefetch => {
            let images_state = app.state::<Mutex<Images>>();
            // Already registry-resident: nothing to do. Mirrors the Detect
            // arm's resident check (image_id + registry lookup), but a
            // prefetch has no "already detected" condition to also check --
            // residency alone is the whole job.
            if let Some(id) = image_id {
                let images = images_state.lock().map_err(|e| e.to_string())?;
                if images.image(id).is_some() {
                    return Ok(());
                }
            }
            let roll_state = app.state::<roll::RollState>();
            let queue = app.state::<jobs::JobQueue>();
            let info = decode_and_insert(&images_state, path, None::<fn()>).await?;
            // Tie-loss registration, NOT activation's supersede: the operator
            // can step onto this very frame while the decode above is in
            // flight, and their activate_frame races this job with its own
            // decode. If activation lands first, its id is the image on
            // screen -- a supersede here (set_image_id) would return that id
            // as "superseded" and close it out from under the viewer: blank
            // tiles until navigate-away-and-back. set_image_id_if_absent
            // does the has-an-id check and the set as one operation under
            // the roll lock, so exactly one racer wins; there is no
            // check-then-act window in which both can. The full interleaving
            // (prefetch decode straddling an activation of the same frame)
            // spans two tasks and real decodes, so it is not unit-testable;
            // the tie-loss primitive itself is covered by
            // roll::state_tests::set_image_id_if_absent_loses_to_an_existing_id.
            //
            // `generation` here is this job's own generation (`run_job`'s
            // parameter, equal to `job.generation`) -- a roll swap mid-decode
            // makes this a loss too, same as losing to another racer, so the
            // frame this job started against never gets an id written into
            // whatever roll now occupies that slot.
            if !roll_state.set_image_id_if_absent(generation, index, info.id)? {
                // Lost: an activation (or an earlier racer) owns this frame
                // now, or the roll was swapped mid-decode. Close our own
                // freshly-inserted image -- nothing references it, and
                // leaving it would orphan a full frame of pixels in the
                // registry.
                let mut images = images_state.lock().map_err(|e| e.to_string())?;
                images.close(info.id);
                return Ok(());
            }
            queue.pin(Some(info.id))?;
            // Unpins on every exit past this point, including an early `?`
            // from `current_index()` below. The pin slot holds an image id,
            // so it cannot be taken before decode+insert produces one; a
            // concurrent activate_frame's evict_over_budget could in
            // principle evict this frame in the gap between the if-absent
            // set above and this pin. That is a wasted decode (the next
            // visit re-decodes), never a display problem: eviction only ever
            // closes ids reached through eviction_candidates, which excludes
            // the current frame's keep-window, and the displayed image's id
            // is by definition inside it.
            let _pin_guard = PinGuard(app.clone());
            // Protect the frame actually on screen, not this prefetch job's
            // own index -- `current_index` is the roll's most-recently-touched
            // frame (set by activate_frame's `roll.touch`), which is exactly
            // what evict_over_budget must treat as `current` so its
            // keep-window (current-1..=current+1) shields the displayed frame
            // and not some other window centered on the neighbor being
            // warmed here.
            if let Some(current) = roll_state.current_index()? {
                evict_over_budget(&images_state, &roll_state, &queue, current)?;
            }
            Ok(())
        }
    }
}

#[tauri::command]
pub(crate) fn enqueue_job(
    app: tauri::AppHandle,
    roll: State<'_, roll::RollState>,
    queue: State<'_, jobs::JobQueue>,
    kind: jobs::JobKind,
    index: usize,
    front: bool,
) -> Result<(), String> {
    // Bounds/roll validation before anything lands in the queue: errors when
    // no roll is open or the index is out of range. Indices and generation
    // come from one lock acquisition (`frame_snapshot`) rather than two
    // separate calls, so a roll swap landing between them can never tag an
    // index validated against the OLD roll with the NEW generation -- see
    // that method's doc comment.
    let (_, generation) = roll.frame_snapshot(index)?;
    queue.enqueue(
        jobs::Job {
            kind,
            index,
            generation,
        },
        front,
    )?;
    let _ = app.emit(
        "job-queued",
        JobEvent {
            index,
            kind,
            generation,
        },
    );
    spawn_worker_if_idle(&app, generation);
    Ok(())
}

/// Returns the pending queue in order (front first), without draining it.
/// Backs the queue panel's poll-on-open-and-events refresh.
#[tauri::command]
pub(crate) fn queue_snapshot(queue: State<'_, jobs::JobQueue>) -> Result<Vec<jobs::Job>, String> {
    queue.snapshot()
}

/// Cancels one job: removed outright if it is still queued (job-cancelled
/// emitted immediately), or flagged for cooperative abort if it is the one
/// running (the worker emits job-cancelled once the job actually stops --
/// the frontend shows "cancelling" until then). The job identity is built
/// against the CURRENT generation: the queue panel only shows current-roll
/// jobs, and a stale-generation straggler is already discarded by the
/// worker's top-of-loop check.
#[tauri::command]
pub(crate) fn cancel_job(
    app: tauri::AppHandle,
    roll: State<'_, roll::RollState>,
    queue: State<'_, jobs::JobQueue>,
    kind: jobs::JobKind,
    index: usize,
) -> Result<(), String> {
    let generation = roll.generation();
    let job = jobs::Job {
        kind,
        index,
        generation,
    };
    if queue.remove(job)? {
        let _ = app.emit(
            "job-cancelled",
            JobEvent {
                index,
                kind,
                generation,
            },
        );
        return Ok(());
    }
    // Not queued: request an abort if it is the running job. A miss on both
    // (the job finished in the meantime) is not an error -- the outcome the
    // operator wanted already happened.
    queue.request_cancel(job);
    Ok(())
}

/// Cancels everything: drains the queue (one job-cancelled per dropped job,
/// each under its own generation so the frontend's listeners apply their
/// usual filter) and requests a cooperative abort of the running job,
/// whichever it is.
#[tauri::command]
pub(crate) fn cancel_all_jobs(
    app: tauri::AppHandle,
    queue: State<'_, jobs::JobQueue>,
) -> Result<(), String> {
    for job in queue.drain()? {
        let _ = app.emit(
            "job-cancelled",
            JobEvent {
                index: job.index,
                kind: job.kind,
                generation: job.generation,
            },
        );
    }
    queue.request_cancel_running();
    Ok(())
}

/// Claims the worker flag and spawns the drain loop if no worker is
/// running. `spawn_generation` is the roll generation at the caller's
/// enqueue time; see the comment inside for why the terminal queue-idle
/// must carry it rather than a generation read at emit time.
pub(crate) fn spawn_worker_if_idle(app: &tauri::AppHandle, spawn_generation: u64) {
    let queue = app.state::<jobs::JobQueue>();
    if !queue.try_start() {
        return; // a worker is already draining; it will reach the new jobs
    }
    // The flag is set; any fallible setup from here must clear it before
    // returning (the scan_roll discipline).
    let app_for_task = app.clone();
    // The worker's identity for its terminal queue-idle emit: the generation
    // at SPAWN (the `spawn_generation` parameter). Reading the current
    // generation at emit time instead would let an old worker's final idle
    // race a roll swap, read the NEW generation, pass the frontend's filter,
    // and wipe the new roll's live job entries -- the exact hole the
    // generation guard exists to close.
    tauri::async_runtime::spawn(async move {
        let _job_flag_guard = JobFlagGuard(app_for_task.clone());
        // Labeled so the exit handshake below can `continue 'drain` to adopt
        // a straggler without re-entering the whole spawn.
        'drain: loop {
            // Drains until empty; a poisoned queue lock also ends the drain
            // (falls through to the handshake below with a None-shaped pop,
            // same as a genuinely empty queue).
            while let Ok(Some(job)) = app_for_task.state::<jobs::JobQueue>().pop() {
                // Per-job check, not a snapshot-at-drain-start break: the
                // drain loop pops before it can know whether the job belongs
                // to the roll open when the worker started or a roll swapped
                // in since. A stale-roll job is silently discarded (its
                // siblings were already cleared from the queue by the roll
                // swap; this only catches the one straggler popped
                // mid-swap) while a job tagged with the CURRENT generation
                // always runs, regardless of when this worker began
                // draining.
                if job.generation != app_for_task.state::<roll::RollState>().generation() {
                    continue;
                }
                let generation = job.generation;
                // begin_job records this job as the cancel target (and clears
                // any request left over from the previous job); the flag is
                // read back BEFORE end_job clears it, so "did the operator
                // ask this job to stop" survives into the emit decision.
                app_for_task.state::<jobs::JobQueue>().begin_job(job);
                let outcome = run_job(&app_for_task, generation, job).await;
                let was_cancelled = app_for_task.state::<jobs::JobQueue>().cancel_requested();
                app_for_task.state::<jobs::JobQueue>().end_job();
                match outcome {
                    Ok(()) => {
                        let _ = app_for_task.emit(
                            "job-done",
                            JobEvent {
                                index: job.index,
                                kind: job.kind,
                                generation,
                            },
                        );
                    }
                    // A job that failed after a cancel request stopped
                    // because the operator asked it to -- report that, not a
                    // scary error. Decided on the flag rather than by
                    // matching error strings: the engine's Cancelled errors
                    // arrive here stringified.
                    Err(_) if was_cancelled => {
                        let _ = app_for_task.emit(
                            "job-cancelled",
                            JobEvent {
                                index: job.index,
                                kind: job.kind,
                                generation,
                            },
                        );
                    }
                    Err(message) => {
                        let _ = app_for_task.emit(
                            "job-error",
                            JobError {
                                index: job.index,
                                kind: job.kind,
                                message,
                                generation,
                            },
                        );
                    }
                }
            }

            // Clear-then-recheck handshake, closing the lost-wakeup window
            // between `pop()` returning None and the flag actually clearing
            // (a caller's `enqueue_job` could observe `running == true` in
            // that gap, coalesce into the queue, and see the flag already
            // taken -- so it would return without spawning a drain, and
            // this worker was about to exit without seeing the new job).
            let queue = app_for_task.state::<jobs::JobQueue>();

            // Step 1: pop() just returned None. Clear the flag now, before
            // re-checking the queue, so any enqueue that lands from this
            // point on is guaranteed to observe `running == false` if it
            // arrives after this clear (the guard's later duplicate clear
            // on drop is harmless -- clearing an already-clear flag is a
            // no-op).
            queue.clear_running();

            // Step 2: re-check the queue under the now-cleared flag. If
            // it's still empty (or the lock is poisoned), no job could have
            // landed and lost its wakeup: nothing enqueued between step 1
            // and here would have found `running == true`, so nothing was
            // silently dropped. This worker is the one that gets to emit
            // the terminal idle event.
            let still_empty = queue.is_empty().unwrap_or(true);
            if still_empty {
                let _ = app_for_task.emit(
                    "queue-idle",
                    QueueIdlePayload {
                        generation: spawn_generation,
                    },
                );
                break 'drain;
            }

            // Step 3: the queue is non-empty, which means either (a) this
            // worker's own clear in step 1 raced an enqueue that landed a
            // job right after, or (b) that same enqueue also re-armed the
            // flag itself and spawned its own drain task. Only one of this
            // worker and that racing enqueue may resume draining, so settle
            // it with the same compare_exchange primitive both sides use.
            if queue.try_start() {
                // Won: the racing enqueue's `job-queued` event already
                // fired and its own try_start lost (or hasn't run yet), so
                // this worker adopts the straggler and keeps draining under
                // the same flag acquisition. No idle event yet -- the queue
                // is not idle.
                continue 'drain;
            }
            // Lost: the racing enqueue's try_start won first and spawned
            // its own worker, which will run this exact handshake and emit
            // its own queue-idle when it eventually drains empty. Emitting
            // here too would be a duplicate terminal event for a worker
            // that no longer owns the flag, so this one exits silently.
            break 'drain;
        }
    });
}
