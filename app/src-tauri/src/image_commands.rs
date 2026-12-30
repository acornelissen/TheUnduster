//! Commands that work on one open image by registry id: open, detect, heal,
//! component boxes.

use std::sync::Mutex;

use tauri::{Emitter, State};

use crate::images::{self, build_prob_pyramid_u8, quantize_prob, ImageInfo, Images, Prepared};
use crate::{cache, detect, emit_tiles_revised, masks, roll, stamp_or_skip, Progress};

#[tauri::command]
pub(crate) async fn open_image(
    app: tauri::AppHandle,
    state: State<'_, Mutex<Images>>,
    path: String,
) -> Result<ImageInfo, String> {
    let _ = app.emit(
        "app-progress",
        Progress {
            id: 0,
            stage: "decoding",
        },
    );
    let source = std::path::PathBuf::from(&path);
    let (image, stamp) = tauri::async_runtime::spawn_blocking(move || {
        let path = std::path::Path::new(&path);
        // Stamp BEFORE decoding, same as Images::prepare: the entry's stamp
        // must describe the pixels actually decoded (TheUnduster-02y).
        let stamp = stamp_or_skip(path);
        Ok::<_, String>((Images::decode_stage(path)?, stamp))
    })
    .await
    .map_err(|e| e.to_string())??;
    let _ = app.emit(
        "app-progress",
        Progress {
            id: 0,
            stage: "building-pyramid",
        },
    );
    let pyramid = {
        let image = image.clone();
        tauri::async_runtime::spawn_blocking(move || Images::pyramid_stage(&image))
            .await
            .map_err(|e| e.to_string())?
    };
    let prepared = Prepared {
        image,
        pyramid,
        stamp,
        source,
    };
    let info = {
        let mut images = state.lock().map_err(|e| e.to_string())?;
        images.insert(prepared)
    };
    let _ = app.emit(
        "app-progress",
        Progress {
            id: info.id,
            stage: "ready",
        },
    );
    Ok(info)
}

#[tauri::command]
pub(crate) fn close_image(state: State<'_, Mutex<Images>>, id: u64) -> Result<(), String> {
    let mut images = state.lock().map_err(|e| e.to_string())?;
    images.close(id);
    Ok(())
}

#[tauri::command]
pub(crate) fn load_detector(
    state: tauri::State<'_, detect::DetectorState>,
    path: String,
) -> Result<(), String> {
    state.load(std::path::Path::new(&path))
}

#[derive(serde::Serialize, Clone)]
pub(crate) struct DetectReport {
    id: u64,
    components_at_half: usize,
}

/// Runs the fallible body of `detect`. Split out so `detect` can guarantee a
/// terminal "ready" emit after this resolves, on every exit path (success or
/// error alike) — the frontend gates its loading state on that emit and
/// would otherwise hang behind the loader on any failure.
async fn run_detect(
    app: &tauri::AppHandle,
    images: &State<'_, Mutex<Images>>,
    roll: &State<'_, roll::RollState>,
    detector: &State<'_, detect::DetectorState>,
    id: u64,
) -> Result<DetectReport, String> {
    let (img, activation_stamp) = {
        let images = images.lock().map_err(|e| e.to_string())?;
        let img = images.image(id).ok_or_else(|| format!("no image {id}"))?;
        // The stamp captured when these registry pixels were decoded -- the
        // cache write below must pair the probs with the source THEY came
        // from, not a fresh stat that could describe an overwritten file
        // (TheUnduster-02y).
        (img, images.source_stamp(id))
    }; // lock released; inference runs on the Arc clone
    let _ = app.emit(
        "app-progress",
        Progress {
            id,
            stage: "detecting",
        },
    );
    let level_dims = {
        let images = images.lock().map_err(|e| e.to_string())?;
        images
            .level_dims(id)
            .ok_or_else(|| format!("no image {id}"))?
    };
    // Resolved before spawn_blocking so the closure can write the probs
    // cache from the borrowed slice, before handing the Vec's ownership to
    // set_probs_built -- avoids cloning a 168MB vector for a 168MP frame.
    // The write is stamped with the ACTIVATION-time stamp fetched above,
    // never a fresh stat; a None stamp (stat failed at decode) skips the
    // write, per stamp_or_skip's rule.
    let cache_source = roll.frame_for_image(id)?.and_then(|(roll_dir, file_name)| {
        Some((
            roll::probs_cache_path(&roll_dir, &file_name),
            activation_stamp?,
        ))
    });
    let detector = detector.inner().clone(); // DetectorState is Clone over an Arc
    let app_for_progress = app.clone();
    let (probs, pyramid) = tauri::async_runtime::spawn_blocking(move || {
        // detect_hashed_with_progress pairs the output with the hash of the
        // model that produced it under one lock -- see detect_hashed's doc
        // comment -- so the cache write below can never record a different
        // model's hash. Progress narrates tile by tile, mirroring
        // run_heal's per-defect heal-progress emit.
        let (probs, hash) = detector.detect_hashed_with_progress(&img, &mut |done, total| {
            let _ = app_for_progress.emit("detect-progress", DetectProgress { id, done, total });
            std::ops::ControlFlow::Continue(())
        })?;
        // Quantize once at the fresh-detect boundary; the registry, the
        // disk cache, and the display pyramid all share these u8 bytes.
        let probs: Vec<u8> = probs.iter().map(|&p| quantize_prob(p)).collect();
        if let Some((path, stamp)) = &cache_source {
            if let Err(_e) = cache::write_probs(path, &probs, img.width, img.height, &hash, stamp) {
                #[cfg(debug_assertions)]
                eprintln!("[cache] probs write failed for image {id}: {_e}");
            }
        }
        let pyramid = build_prob_pyramid_u8(&probs, &level_dims);
        Ok::<_, String>((probs, pyramid))
    })
    .await
    .map_err(|e| e.to_string())??;
    {
        let mut images = images.lock().map_err(|e| e.to_string())?;
        if !images.set_probs_built(id, probs, pyramid) {
            return Err(format!(
                "image {id} closed during detection or detector output size mismatch"
            ));
        }
    }
    emit_tiles_revised(app, id);
    // Post-detect component count via the same off-lock spawn_blocking shape
    // as the components/set_frame_threshold commands: this was the last sync
    // CCL under the Images lock (TheUnduster-u98). Still primes the memo for
    // the threshold slider's first render.
    let components_at_half = compute_components(images, id, 0.5)
        .await?
        .unwrap_or_default()
        .len();
    Ok(DetectReport {
        id,
        components_at_half,
    })
}

#[tauri::command]
pub(crate) async fn detect(
    app: tauri::AppHandle,
    images: State<'_, Mutex<Images>>,
    roll: State<'_, roll::RollState>,
    detector: State<'_, detect::DetectorState>,
    id: u64,
) -> Result<DetectReport, String> {
    let result = run_detect(&app, &images, &roll, &detector, id).await;
    let _ = app.emit("app-progress", Progress { id, stage: "ready" });
    result
}

/// Dilation applied to the thresholded mask before healing: model masks
/// cover a defect's confident core, and healing an under-covering mask
/// leaves a visible rim (3b-1 field notes / issue TheUnduster-0s4).
pub(crate) const HEAL_DILATE_RADIUS: u32 = 2;

#[derive(serde::Serialize, Clone)]
pub(crate) struct HealProgress {
    pub(crate) id: u64,
    pub(crate) done: usize,
    pub(crate) total: usize,
}

/// Mirrors `HealProgress`'s shape exactly: a 168MP frame tiles into ~870
/// 512px windows, so a fresh detect emits this once per tile instead of
/// leaving the frontend behind one frozen "detecting" stage for the whole
/// ~9s run.
#[derive(serde::Serialize, Clone)]
pub(crate) struct DetectProgress {
    pub(crate) id: u64,
    pub(crate) done: usize,
    pub(crate) total: usize,
}

#[derive(serde::Serialize, Clone)]
pub(crate) struct HealSummary {
    id: u64,
    defects: usize,
    tiny: usize,
    inpainted: usize,
    /// True when this heal was restored from the on-disk delta cache
    /// (provenance-matched) instead of freshly computed. Informational only
    /// -- the frontend is free to ignore it.
    restored: bool,
}

/// Runs the fallible body of `heal_frame`. Split out so `heal_frame` can
/// guarantee a terminal "ready" emit on every exit path, mirroring
/// `run_detect`/`detect`. Also returns the healed pixels themselves, so
/// `export_frame` writes exactly what it just healed.
// Params mirror the Tauri states/args heal_frame receives, plus the roll and
// detector handles the cache read/write needs; splitting them into a struct
// would obscure rather than clarify this thin a function.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_heal(
    app: &tauri::AppHandle,
    images: &State<'_, Mutex<Images>>,
    roll: &State<'_, roll::RollState>,
    detector: &State<'_, detect::DetectorState>,
    inpainter: &State<'_, detect::InpainterState>,
    id: u64,
    threshold: f32,
    strokes: Vec<masks::Stroke>,
) -> Result<(HealSummary, images::HealedParts), String> {
    if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
        return Err(format!("threshold {threshold} out of range"));
    }
    masks::validate_strokes(&strokes)?;
    let (image, mask, activation_stamp) = {
        let images = images.lock().map_err(|e| e.to_string())?;
        let image = images.image(id).ok_or_else(|| format!("no image {id}"))?;
        let mask = images
            .threshold_mask(id, threshold)
            .ok_or_else(|| format!("no detection for image {id}"))?;
        // Activation-time stamp, same rationale as run_detect: the heal
        // cache write must be stamped against the source these registry
        // pixels came from, not a fresh stat (TheUnduster-02y).
        (image, mask, images.source_stamp(id))
    };
    // Resolved before spawn_blocking (owned values into the closure), mirroring
    // run_detect's cache_path resolution. `None` when the frame doesn't map to
    // a roll (single-image mode): the heal cache is roll-only.
    let cache_path = roll
        .frame_for_image(id)?
        .map(|(roll_dir, file_name)| roll::heal_cache_path(&roll_dir, &file_name));
    // The CURRENT detector's hash: the thresholded probs in the registry came
    // from it. Zeros when none loaded -- that race (detector swapped between
    // detect and heal) is bead-tracked separately as unreachable in practice.
    // Read path only (feeds provenance, not a cache write): a race here is a
    // benign cache miss.
    let detector_hash = detector.hash().unwrap_or([0u8; 32]);
    let inpainter = inpainter.inner().clone();
    let app_for_progress = app.clone();
    let original = image.clone();
    let (healed, pyramid, mask, report, restored, provenance) =
        tauri::async_runtime::spawn_blocking(move || {
            // Everything provenance-dependent -- including the inpainter's
            // hash -- happens inside this closure, under with_inpainter_hashed's
            // single lock: the model that actually heals (on a miss) and the
            // hash recorded in provenance must be the same observation, or a
            // model download completing mid-flight could heal with model B
            // while provenance says model A.
            inpainter.with_inpainter_hashed(|pair| {
                let inpainter_hash = pair.as_ref().map(|(_, h)| *h).unwrap_or([0u8; 32]);
                let provenance = activation_stamp.as_ref().map(|stamp| {
                    cache::heal_provenance(
                        threshold,
                        HEAL_DILATE_RADIUS,
                        &strokes,
                        &detector_hash,
                        &inpainter_hash,
                        stamp,
                    )
                });
                // `None` whenever the frame isn't roll-backed or the source
                // stat failed at decode -- in either case the cache
                // interaction (read AND write) is skipped, never the heal.
                let cache_entry = cache_path.as_ref().zip(provenance.as_ref());

                if let Some((path, provenance)) = cache_entry {
                    if let Some((healed, mask)) = cache::read_heal(path, &image, provenance) {
                        let healed = std::sync::Arc::new(healed);
                        let pyramid = fd_tiles::Pyramid::build(&healed);
                        return Ok::<_, String>((
                            healed,
                            pyramid,
                            std::sync::Arc::new(mask),
                            fd_heal::HealReport::default(),
                            true,
                            Some(*provenance),
                        ));
                    }
                }

                let mask = masks::compose_heal_mask(
                    mask,
                    image.width,
                    image.height,
                    HEAL_DILATE_RADIUS,
                    &strokes,
                );
                let mut copy = (*image).clone(); // the original Arc stays pristine
                                                 // A real inpainting model costs seconds per defect window; per-defect
                                                 // progress keeps a long heal visibly alive in the status line.
                let inp = pair.map(|(inp, _)| inp);
                let report =
                    fd_heal::heal_with_progress(&mut copy, &mask, inp, &mut |done, total| {
                        let _ = app_for_progress
                            .emit("heal-progress", HealProgress { id, done, total });
                        std::ops::ControlFlow::Continue(())
                    })
                    .map_err(|e| e.to_string())?;
                if let Some((path, provenance)) = cache_entry {
                    if let Err(_e) = cache::write_heal(path, &image, &copy, &mask, provenance) {
                        #[cfg(debug_assertions)]
                        eprintln!("[cache] heal write failed for image {id}: {_e}");
                    }
                }
                let healed = std::sync::Arc::new(copy);
                let pyramid = fd_tiles::Pyramid::build(&healed);
                let mask = std::sync::Arc::new(mask);
                Ok((healed, pyramid, mask, report, false, provenance))
            })?
        })
        .await
        .map_err(|e| e.to_string())??;
    let parts = (original, healed.clone(), mask.clone());
    {
        let mut images = images.lock().map_err(|e| e.to_string())?;
        if !images.set_healed(id, healed, pyramid, mask, provenance) {
            return Err(format!("image {id} closed during healing"));
        }
    }
    emit_tiles_revised(app, id);
    let summary = HealSummary {
        id,
        defects: report.defects,
        tiny: report.tiny,
        inpainted: report.inpainted,
        restored,
    };
    Ok((summary, parts))
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub(crate) async fn heal_frame(
    app: tauri::AppHandle,
    images: State<'_, Mutex<Images>>,
    roll: State<'_, roll::RollState>,
    detector: State<'_, detect::DetectorState>,
    inpainter: State<'_, detect::InpainterState>,
    id: u64,
    threshold: f32,
    strokes: Vec<masks::Stroke>,
) -> Result<HealSummary, String> {
    let _ = app.emit(
        "app-progress",
        Progress {
            id,
            stage: "healing",
        },
    );
    let result = run_heal(
        &app, &images, &roll, &detector, &inpainter, id, threshold, strokes,
    )
    .await;
    let _ = app.emit("app-progress", Progress { id, stage: "ready" });
    result.map(|(summary, _)| summary)
}

#[tauri::command]
pub(crate) fn load_inpainter(
    state: State<'_, detect::InpainterState>,
    path: String,
) -> Result<(), String> {
    state.load(std::path::Path::new(&path))
}

/// Runs the connected-component walk for `(id, threshold)` for a caller that
/// wants it OFF the registry lock: a memo hit returns without ever touching
/// the probs, and a miss clones the probs `Arc` under a brief lock, walks
/// the CCL in a blocking-pool thread (so it holds neither the lock nor --
/// when invoked from a sync-turned-async command -- the wry main thread that
/// tile serving shares), then re-acquires the lock only to write the memo
/// back. `None` means `id` is unknown or has no probabilities yet, mirroring
/// [`Images::components`]. Shared by the `components` and
/// `set_frame_threshold` commands below.
pub(crate) async fn compute_components(
    images: &State<'_, Mutex<Images>>,
    id: u64,
    threshold: f32,
) -> Result<Option<Vec<[u32; 4]>>, String> {
    let snapshot = {
        let images = images.lock().map_err(|e| e.to_string())?;
        if let Some(hit) = images.components_memo_hit(id, threshold) {
            return Ok(Some(hit));
        }
        images.probs_snapshot(id)
    };
    let Some((probs, width, height)) = snapshot else {
        return Ok(None);
    };
    let probs_for_walk = probs.clone();
    let boxes = tauri::async_runtime::spawn_blocking(move || {
        images::components_from_probs(&probs_for_walk, width, height, threshold)
    })
    .await
    .map_err(|e| e.to_string())?;
    {
        let mut images = images.lock().map_err(|e| e.to_string())?;
        images.store_components_memo(id, &probs, threshold, boxes.clone());
    }
    Ok(Some(boxes))
}

#[tauri::command]
pub(crate) async fn components(
    images: State<'_, Mutex<Images>>,
    id: u64,
    threshold: f32,
) -> Result<Vec<[u32; 4]>, String> {
    compute_components(&images, id, threshold)
        .await?
        .ok_or_else(|| format!("no detection for image {id}"))
}
