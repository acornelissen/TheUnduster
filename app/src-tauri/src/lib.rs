//! TheUnduster desktop shell: thin Tauri layer over the engine crates.

mod cache;
mod detect;
mod export;
mod images;
mod jobs;
mod masks;
mod models;
mod protocol;
mod roll;

use std::sync::atomic::Ordering;
use std::sync::Mutex;

use images::{build_prob_pyramid_u8, quantize_prob, ImageInfo, Images, Prepared};
use tauri::{Emitter, Manager, State};

#[derive(serde::Serialize, Clone)]
struct Progress {
    id: u64,
    stage: &'static str,
}

#[derive(serde::Serialize, Clone)]
struct TilesRevised {
    id: u64,
    revs: images::TileRevs,
}

/// Tells the webview which tile revisions to ask for from now on. Call after
/// every write of healed pixels or probabilities to the registry, without
/// holding its lock. Order does not matter: the frontend keeps the highest.
fn emit_tiles_revised(app: &tauri::AppHandle, id: u64) {
    let revs = app
        .state::<Mutex<Images>>()
        .lock()
        .ok()
        .and_then(|images| images.tile_revs(id));
    if let Some(revs) = revs {
        let _ = app.emit("tiles-revised", TilesRevised { id, revs });
    }
}

#[tauri::command]
async fn open_image(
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

/// Webview-side errors are invisible in the dev terminal; the frontend
/// forwards uncaught errors and rejections here so they surface in the log.
#[tauri::command]
fn log_js_error(message: String) {
    eprintln!("[webview] {message}");
}

#[tauri::command]
fn close_image(state: State<'_, Mutex<Images>>, id: u64) -> Result<(), String> {
    let mut images = state.lock().map_err(|e| e.to_string())?;
    images.close(id);
    Ok(())
}

#[tauri::command]
fn load_detector(
    state: tauri::State<'_, detect::DetectorState>,
    path: String,
) -> Result<(), String> {
    state.load(std::path::Path::new(&path))
}

#[derive(serde::Serialize, Clone)]
struct DetectReport {
    id: u64,
    components_at_half: usize,
}

/// Stats `path` for a cache stamp, or `None` on any stat failure. Every
/// cache read/write site goes through this: a stat failure (permission
/// error, race with a delete, etc.) skips the cache interaction entirely --
/// it must never fail the surrounding operation, only cost it a cache hit or
/// a cache write.
fn stamp_or_skip(path: &std::path::Path) -> Option<cache::SourceStamp> {
    match cache::source_stamp(path) {
        Ok(s) => Some(s),
        Err(_e) => {
            #[cfg(debug_assertions)]
            eprintln!("[cache] stamp failed for {}: {_e}", path.display());
            None
        }
    }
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
async fn detect(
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
const HEAL_DILATE_RADIUS: u32 = 2;

#[derive(serde::Serialize, Clone)]
struct HealProgress {
    id: u64,
    done: usize,
    total: usize,
}

/// Mirrors `HealProgress`'s shape exactly: a 168MP frame tiles into ~870
/// 512px windows, so a fresh detect emits this once per tile instead of
/// leaving the frontend behind one frozen "detecting" stage for the whole
/// ~9s run.
#[derive(serde::Serialize, Clone)]
struct DetectProgress {
    id: u64,
    done: usize,
    total: usize,
}

#[derive(serde::Serialize, Clone)]
struct HealSummary {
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
async fn run_heal(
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
async fn heal_frame(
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
fn load_inpainter(state: State<'_, detect::InpainterState>, path: String) -> Result<(), String> {
    state.load(std::path::Path::new(&path))
}

/// Probes whether frame `index`'s on-disk heal cache matches its CURRENT
/// persisted inputs (threshold, strokes) plus the live detector/inpainter
/// hashes and source stamp -- i.e. whether reactivating this frame would
/// replay an existing heal instantly, even if the frame was evicted or the
/// app restarted since. This is the single-frame counterpart to
/// `healed_cached_all`; both share the exact provenance recipe `run_heal`
/// uses (see that function's `with_inpainter_hashed` comment) so a probe can
/// never disagree with what a real heal would actually hit or miss.
///
/// A plain sync command, not async: unlike `heal_frame`, there is no image
/// decode or zstd payload decompression on this path -- just a roll-lock
/// read, a source stat, and `cache::heal_cache_matches`'s header-only file
/// read (tens of bytes), the same cost class as `path_kind`/`approve_frame`.
///
/// `Ok(false)` (not `Err`) on a source stat failure: a vanished or
/// permission-denied source file is a benign "can't tell, so no" for a probe,
/// mirroring `stamp_or_skip`'s cache-interaction-skip rule everywhere else.
/// Errors are reserved for a genuinely bad `index` or no roll open.
#[tauri::command]
fn heal_cached(
    roll: State<'_, roll::RollState>,
    detector: State<'_, detect::DetectorState>,
    inpainter: State<'_, detect::InpainterState>,
    index: usize,
) -> Result<bool, String> {
    let (path, file_name, threshold, strokes) = roll.export_frame_meta(index)?;
    let Some(stamp) = stamp_or_skip(&path) else {
        return Ok(false);
    };
    let Some(dir) = path.parent() else {
        return Ok(false);
    };
    let detector_hash = detector.hash().unwrap_or([0u8; 32]);
    // Read the hash off the cheap mirror, NOT through `with_inpainter_hashed`.
    // This is a main-thread sync command that fires on every frame
    // activation; taking `inner` here froze the UI whenever a heal was
    // running, since the heal holds it for its whole run (TheUnduster-2jv).
    // The mirror is Some exactly when a model is loaded, so this is the same
    // "loaded -> hash, else zeros" observation the provenance needs, and a
    // model load racing this probe only misflags a badge until the next probe
    // corrects it -- the same benign race documented on `hash()`.
    let inpainter_hash = inpainter.hash().unwrap_or([0u8; 32]);
    let cache_path = roll::heal_cache_path(dir, &file_name);
    let provenance = cache::heal_provenance(
        threshold,
        HEAL_DILATE_RADIUS,
        &strokes,
        &detector_hash,
        &inpainter_hash,
        &stamp,
    );
    Ok(cache::heal_cache_matches(&cache_path, &provenance))
}

/// Batch counterpart to `heal_cached`: probes every frame in the currently
/// open roll once, for the filmstrip's healed badges at roll-open time --
/// without this, a frame healed in a PREVIOUS session shows no indication
/// until the operator happens to revisit it (which re-probes on activation
/// via `heal_cached`).
///
/// The inpainter hash is read ONCE, under a single `with_inpainter_hashed`
/// lock, for the whole batch -- not once per frame. This is a deliberate,
/// documented race: a model load completing mid-batch could leave some
/// frames probed against a hash that's already stale by the time the batch
/// finishes, producing a badge that's wrong until the next probe (the next
/// activation, or the next roll-open). Locking per-frame would close that
/// window, but nothing in this app triggers a model load except an explicit
/// operator action (`download_inpaint_model`/`load_inpainter`), so the
/// window is narrow and self-correcting; paying for N mutex acquisitions on
/// every roll-open to close a race that in practice never happens is not
/// worth it. The per-frame stat and header read still run off the async
/// runtime, in `spawn_blocking`, since a large roll means real (if cheap:
/// header reads are ~100 bytes each) filesystem work.
#[tauri::command]
async fn healed_cached_all(
    roll: State<'_, roll::RollState>,
    detector: State<'_, detect::DetectorState>,
    inpainter: State<'_, detect::InpainterState>,
) -> Result<Vec<bool>, String> {
    let (dir, frames) = roll.frames_meta_snapshot()?;
    let detector_hash = detector.hash().unwrap_or([0u8; 32]);
    // Cheap mirror, not `inner`: a running heal holds `inner` for its whole
    // run, and waiting on it here would stall this probe (and its runtime
    // thread) for minutes. Same benign load-race as `heal_cached`
    // (TheUnduster-2jv).
    let inpainter_hash = inpainter.hash().unwrap_or([0u8; 32]);
    let results = tauri::async_runtime::spawn_blocking(move || {
        frames
            .into_iter()
            .map(|(file_name, threshold, strokes)| {
                let source_path = dir.join(&file_name);
                let Some(stamp) = stamp_or_skip(&source_path) else {
                    return false;
                };
                let cache_path = roll::heal_cache_path(&dir, &file_name);
                let provenance = cache::heal_provenance(
                    threshold,
                    HEAL_DILATE_RADIUS,
                    &strokes,
                    &detector_hash,
                    &inpainter_hash,
                    &stamp,
                );
                cache::heal_cache_matches(&cache_path, &provenance)
            })
            .collect::<Vec<bool>>()
    })
    .await
    .map_err(|e| e.to_string())?;
    Ok(results)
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
async fn compute_components(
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
async fn components(
    images: State<'_, Mutex<Images>>,
    id: u64,
    threshold: f32,
) -> Result<Vec<[u32; 4]>, String> {
    compute_components(&images, id, threshold)
        .await?
        .ok_or_else(|| format!("no detection for image {id}"))
}

#[tauri::command]
fn open_roll(
    roll: State<'_, roll::RollState>,
    images: State<'_, Mutex<Images>>,
    queue: State<'_, jobs::JobQueue>,
    dir: String,
) -> Result<roll::RollInfo, String> {
    let (info, stale_ids) = roll.open(std::path::Path::new(&dir))?;
    // Queued jobs referenced the replaced roll's indices; drop them. An
    // in-flight worker (if any) exits on its own via the generation check.
    queue.clear()?;
    if !stale_ids.is_empty() {
        let mut images = images.lock().map_err(|e| e.to_string())?;
        for id in stale_ids {
            images.close(id);
        }
    }
    Ok(info)
}

/// Closes whatever roll is currently open (if any), releasing its live
/// activated frames from `Images`. Used when the operator opens a single
/// scan while a roll was open: `App.svelte`'s `openScan` previously just
/// nulled the client-side `roll` reference, leaking any activated frame ids
/// server-side.
/// Stats `path` and reports whether it is a file or a directory, so the
/// frontend's drop handler can route a dropped path to `openScanPath` or
/// `openRollPath` without hand-rolling its own filesystem checks.
#[tauri::command]
fn path_kind(path: String) -> Result<String, String> {
    let meta = std::fs::metadata(&path).map_err(|e| format!("{path}: {e}"))?;
    Ok(if meta.is_dir() { "dir" } else { "file" }.to_string())
}

#[tauri::command]
fn close_roll(
    roll: State<'_, roll::RollState>,
    images: State<'_, Mutex<Images>>,
    queue: State<'_, jobs::JobQueue>,
) -> Result<(), String> {
    let stale_ids = roll.close()?;
    // Queued jobs referenced the closed roll's indices; drop them. An
    // in-flight worker (if any) exits on its own via the generation check.
    queue.clear()?;
    if !stale_ids.is_empty() {
        let mut images = images.lock().map_err(|e| e.to_string())?;
        for id in stale_ids {
            images.close(id);
        }
    }
    Ok(())
}

/// Backs the "Reset roll decisions" File-menu action (TheUnduster-vem):
/// clears operator decisions in the sidecar, keeps caches and scan results.
/// The frontend reopens the roll afterwards so its in-memory state reloads
/// from the reset sidecar under a fresh generation.
#[tauri::command]
fn reset_roll_decisions(roll: State<'_, roll::RollState>) -> Result<(), String> {
    roll.reset_decisions()
}

/// Backs the "Delete roll data" File-menu action (TheUnduster-vem): closes
/// the roll (generation bump strands any straggler job's writes), drops
/// queued jobs, cancels the running one, releases activated images, then
/// removes the whole `.unduster` directory -- sidecar, caches, thumbnails.
/// Returns the roll directory so the frontend can reopen it (which rescans
/// from scratch). The scans themselves are never touched.
#[tauri::command]
fn delete_roll_data(
    roll: State<'_, roll::RollState>,
    images: State<'_, Mutex<Images>>,
    queue: State<'_, jobs::JobQueue>,
) -> Result<String, String> {
    let dir = roll.dir()?;
    let stale_ids = roll.close()?;
    queue.clear()?;
    // A running job could otherwise recreate cache files right after the
    // delete; the cooperative abort stops it at its next check-in. Its
    // straggler writes would be harmless either way (provenance-keyed) --
    // this just avoids surprising leftovers.
    queue.request_cancel_running();
    if !stale_ids.is_empty() {
        let mut images = images.lock().map_err(|e| e.to_string())?;
        for id in stale_ids {
            images.close(id);
        }
    }
    let sidecar = roll::sidecar_dir(&dir);
    match std::fs::remove_dir_all(&sidecar) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {} // never scanned: fine
        Err(e) => return Err(format!("{}: {e}", sidecar.display())),
    }
    Ok(dir.to_string_lossy().into_owned())
}

/// Retained-pixel budget for activated roll frames. Frames stay decoded
/// until this is exceeded, then the least-recently-viewed release first
/// (never the current frame or its immediate neighbors). Big-memory
/// machines keep whole small rolls warm; an 8GB machine degrades to
/// re-decoding old frames rather than swapping or crashing. Override with
/// UNDUSTER_PIXEL_BUDGET_GB for unusual setups.
fn pixel_budget_bytes() -> usize {
    const DEFAULT_GB: usize = 6;
    std::env::var("UNDUSTER_PIXEL_BUDGET_GB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&gb| gb > 0)
        .unwrap_or(DEFAULT_GB)
        * 1024
        * 1024
        * 1024
}

/// Closes least-recently-viewed activated frames until retained pixel bytes
/// fit the budget. The keep window around `current` is never evicted, so
/// the window's worst case (three very large frames) may exceed the budget;
/// that degrades to OS paging, never to a crash. The pinned frame (the one
/// job worker's active job, if any) is a fourth exempt frame beyond
/// current+/-1, but it is similarly bounded -- one worker, one pin -- so it
/// degrades the same way as the window overhang rather than opening an
/// unbounded exemption.
fn evict_over_budget(
    images: &State<'_, Mutex<Images>>,
    roll: &State<'_, roll::RollState>,
    queue: &State<'_, jobs::JobQueue>,
    current: usize,
) -> Result<(), String> {
    let candidates = roll.eviction_candidates(current)?; // LRU first
                                                         // The frame an active background job is operating on must not be pulled
                                                         // out from under it, wherever it sits in the LRU order.
    let pinned = queue.pinned()?;
    let mut sized: Vec<(usize, u64, usize)> = Vec::new();
    let mut total: usize = 0;
    {
        let images = images.lock().map_err(|e| e.to_string())?;
        // Total includes protected frames: the budget bounds overall
        // retained memory, not just the evictable share.
        for id in images.known_ids() {
            total += images.retained_bytes(id).unwrap_or(0);
        }
        for (idx, id) in candidates {
            sized.push((idx, id, images.retained_bytes(id).unwrap_or(0)));
        }
    }
    let budget = pixel_budget_bytes();
    for (idx, id, bytes) in sized {
        if total <= budget {
            break;
        }
        if Some(id) == pinned {
            continue;
        }
        let mut images = images.lock().map_err(|e| e.to_string())?;
        images.close(id);
        drop(images);
        roll.clear_image_id(idx)?;
        total = total.saturating_sub(bytes);
        #[cfg(debug_assertions)]
        eprintln!(
            "[evict] frame {idx} (id {id}, {}MB) released",
            bytes / (1024 * 1024)
        );
    }
    Ok(())
}

/// Default per-roll display-pyramid disk cache budget: `UNDUSTER_PYRAMID_BUDGET_GB`,
/// parsed with the same shape as [`pixel_budget_bytes`] (invalid/zero/absent
/// falls back to the default; both are per-process one-shot reads, not
/// cached, since env changes mid-run are a debug/tuning affordance, not a
/// hot path).
fn pyramid_budget_bytes() -> u64 {
    const DEFAULT_GB: u64 = 20;
    std::env::var("UNDUSTER_PYRAMID_BUDGET_GB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&gb| gb > 0)
        .unwrap_or(DEFAULT_GB)
        * 1024
        * 1024
        * 1024
}

/// Best-effort mtime bump on a cache-hit `.pyr` file so the LRU prune
/// (`cache::prune_pyramid_cache`) treats recently-revisited frames as fresh,
/// not just recently-built ones -- without this, prune degrades from LRU to
/// FIFO-by-write-time. `File::set_modified` has been stable since Rust
/// 1.75; the pinned toolchain here is 1.96, so the std-only path landed
/// (no `filetime` dependency needed). Opened without `O_TRUNC`/`O_CREAT`
/// (`File::open`, not `File::create`) so this never disturbs the cached
/// bytes themselves. Failures are silent: a missed touch just costs this
/// entry a little eviction priority next prune, never correctness.
fn touch_pyramid_cache_file(path: &std::path::Path) {
    if let Ok(file) = std::fs::File::open(path) {
        let _ = file.set_modified(std::time::SystemTime::now());
    }
}

/// Decode + pyramid (cache-hit or build) + registry-insert core shared by
/// `activate_frame`'s fresh-decode path and the `Prefetch` job arm. Registry
/// insert only, no roll bookkeeping: the two callers resolve a same-frame
/// decode race in opposite directions (activation supersedes and closes the
/// loser via `set_image_id`; prefetch loses ties via
/// `set_image_id_if_absent` and closes its own image), so which id the
/// frame ends up pointing at is the caller's decision, not this core's.
///
/// `on_decoded` fires (if given) right after the decode, before the pyramid
/// step -- inside the blocking closure, between `decode_stage` and the cache
/// read, so it marks the decode->pyramid boundary whether the pyramid then
/// comes from the cache or a build. `activate_frame` uses it to emit the
/// "building-pyramid" progress stage; `Prefetch` passes `None` since it
/// emits no progress at all. On a cache hit the stage is just near-instant
/// -- no new event is added for the hit/miss distinction.
///
/// The pyramid cache path mirrors the heal cache's exactly: keyed by the
/// frame's own directory (`path.parent()`) plus its file name, so
/// single-image mode (no roll) gets the cache for free the same way the
/// heal/probs caches already do -- any directory holding the source file
/// can carry a `.unduster/cache/` sibling.
async fn decode_and_insert(
    images: &State<'_, Mutex<Images>>,
    path: std::path::PathBuf,
    on_decoded: Option<impl FnOnce() + Send + 'static>,
) -> Result<ImageInfo, String> {
    // Stat + path derivation happen inside the blocking closure (stat is a
    // syscall) alongside the decode; the closure hands back a fresh-build
    // flag plus everything the fire-and-forget write needs, so the caller
    // never re-derives the cache path or re-stats the source.
    type FreshWrite = Option<(std::path::PathBuf, cache::SourceStamp)>;
    let source = path.clone();
    let (image, pyramid, fresh_write, stamp): (_, _, FreshWrite, _) =
        tauri::async_runtime::spawn_blocking(move || {
            let cache_path = path.parent().map(|dir| {
                let file_name = path.file_name().unwrap_or_default().to_string_lossy();
                roll::pyramid_cache_path(dir, &file_name)
            });
            // Stamp BEFORE decoding (fail-safe direction, mirroring every other
            // cache site): a source changed after the stat mismatches on the
            // next read instead of pairing a fresh stamp with stale pixels. A
            // stat failure skips the cache interaction entirely -- read AND
            // write -- and never fails activation; only a build is attempted.
            let stamp = stamp_or_skip(&path);
            let image = Images::decode_stage(&path)?;
            if let Some(on_decoded) = on_decoded {
                on_decoded();
            }

            if let (Some(cache_path), Some(stamp)) = (cache_path.as_ref(), stamp.as_ref()) {
                // read_pyramid validates the full shape (level 0 equals the
                // just-decoded image's dims, every level the exact halving
                // of the previous, correct termination) in a header-only
                // pre-pass before decompressing anything; an incoherent or
                // corrupt file is deleted inside the read and returns None,
                // falling through to a fresh build here.
                if let Some(pyramid) =
                    cache::read_pyramid(cache_path, stamp, (image.width, image.height))
                {
                    // Touch-on-read here, inside the blocking stage: it's a
                    // single cheap syscall on a file we just proved we can
                    // read, not worth a second background hop.
                    touch_pyramid_cache_file(cache_path);
                    // `stamp` is the if-let's shadowed &SourceStamp here;
                    // deref-copy it back into the Option shape the caller's
                    // registry insert takes.
                    return Ok((image, pyramid, None, Some(*stamp)));
                }
            }

            let pyramid = Images::pyramid_stage(&image);
            let fresh_write = match (cache_path, stamp) {
                (Some(cache_path), Some(stamp)) => Some((cache_path, stamp)),
                _ => None,
            };
            // `stamp` rides out to the registry entry (SourceStamp is Copy,
            // so fresh_write holding one too costs nothing) -- cache writes
            // made later from these registry pixels reuse it.
            Ok::<_, String>((image, pyramid, fresh_write, stamp))
        })
        .await
        .map_err(|e| e.to_string())??;

    // Fire-and-forget write + prune: only on a fresh build (a cache hit has
    // nothing new to persist) with a usable stamp+cache_path pair. Never
    // awaited -- activation must return at decode+insert speed, not
    // decode+insert+encode+fsync speed. Clones the pyramid (~336MB memcpy,
    // tens of ms) for the background task rather than the alternatives:
    // writing before insert would hold the zstd encode on the activation
    // path (slower, not faster); encoding to bytes here on the blocking
    // stage just relocates the same expensive work instead of backgrounding
    // it. This mirrors the probs-cache fire-and-forget restore in
    // `activate_frame` (`spawn` wrapping `spawn_blocking`), just a write
    // instead of a read.
    if let Some((cache_path, stamp)) = fresh_write {
        let pyramid_for_write = pyramid.clone();
        tauri::async_runtime::spawn_blocking(move || {
            if let Err(_e) = cache::write_pyramid(&cache_path, &pyramid_for_write, &stamp) {
                #[cfg(debug_assertions)]
                eprintln!("[cache] pyramid write failed: {_e}");
                return;
            }
            if let Some(dir) = cache_path.parent() {
                cache::prune_pyramid_cache(dir, pyramid_budget_bytes(), &cache_path);
            }
        });
    }

    let prepared = Prepared {
        image,
        pyramid,
        stamp,
        source,
    };
    let mut images = images.lock().map_err(|e| e.to_string())?;
    Ok(images.insert(prepared))
}

/// `activate_frame`'s fresh-decode path: `decode_and_insert` plus the
/// activation-only supersede step. Neither the reuse path (already resident)
/// nor activation's other UI-contract steps -- the "decoding" progress emit,
/// the probs-cache restore, `roll.touch`, `evict_over_budget`, and the
/// terminal "ready" emit -- live here; `activate_frame` keeps them.
///
/// `generation` is the roll generation this activation was scheduled
/// against (the frontend's `rollGeneration` at invoke time); it travels with
/// the decode and is re-checked under `set_image_id`'s own lock, mirroring
/// `set_exported`/`record_scan_result`. That check is airtight because roll
/// swaps bump the generation inside the same lock (see `RollState::open`) --
/// there is no window where a new roll coexists with the old generation
/// value. A decode already running when the operator opens a new roll must
/// not register its (old-roll) pixels into the new roll's same-index frame
/// just because that frame starts with `image_id` `None` -- so a generation
/// loss here closes the fresh image and returns `Ok(None)` instead of
/// writing anywhere.
///
/// The benign loss is data (`Ok(None)`), not an `Err`, for the same reason
/// `set_threshold_and_components` returns `Ok(false)` on a discard: a lost
/// race against a roll swap is a no-op the operator should never see an
/// error toast for, and returning it as data keeps the frontend from
/// string-matching an error message to tell "benign race" from real
/// failures.
async fn decode_and_register(
    images: &State<'_, Mutex<Images>>,
    roll: &State<'_, roll::RollState>,
    generation: u64,
    index: usize,
    path: std::path::PathBuf,
    on_decoded: Option<impl FnOnce() + Send + 'static>,
) -> Result<Option<ImageInfo>, String> {
    let info = decode_and_insert(images, path, on_decoded).await?;
    // Concurrent activations of the same frame each decode independently;
    // whichever lands later replaces the frame's id, and the superseded
    // image must be closed or it is orphaned in the registry (about a
    // gigabyte of leaked pixels per rapid re-click on a 168MP scan).
    match roll.set_image_id(generation, index, info.id)? {
        roll::SetImageId::Written(Some(superseded)) => {
            let mut images = images.lock().map_err(|e| e.to_string())?;
            images.close(superseded);
        }
        roll::SetImageId::Written(None) => {}
        roll::SetImageId::GenerationLost => {
            let mut images = images.lock().map_err(|e| e.to_string())?;
            images.close(info.id);
            return Ok(None);
        }
    }
    Ok(Some(info))
}

/// Returns `Ok(None)` when the freshly-decoded image lost its registration
/// to a roll swap (benign; the backend already closed it -- see
/// `decode_and_register`). The frontend null-checks this instead of
/// inspecting error strings; real failures still arrive as `Err`.
#[tauri::command]
async fn activate_frame(
    app: tauri::AppHandle,
    images: State<'_, Mutex<Images>>,
    roll: State<'_, roll::RollState>,
    detector: State<'_, detect::DetectorState>,
    index: usize,
    generation: u64,
) -> Result<Option<ImageInfo>, String> {
    #[cfg(debug_assertions)]
    eprintln!("[activate] frame {index} requested");
    // Reuse path: already activated and the registry still has it.
    if let Some(id) = roll.image_id(index)? {
        let known = {
            let images = images.lock().map_err(|e| e.to_string())?;
            images.image(id)
        };
        if let Some(image) = known {
            let (levels, revs) = {
                let images = images.lock().map_err(|e| e.to_string())?;
                let levels = images
                    .level_dims(id)
                    .ok_or_else(|| format!("no image {id}"))?;
                (levels, images.tile_revs(id).unwrap_or_default())
            };
            let info = ImageInfo {
                id,
                width: image.width,
                height: image.height,
                levels: levels
                    .into_iter()
                    .map(|(width, height)| images::LevelInfo { width, height })
                    .collect(),
                revs,
            };
            // Reuse path never emits "decoding"/"building-pyramid", but the
            // frontend's loading state is only cleared on "ready" -- without
            // this emit, reactivating a cached frame wedges the loader
            // forever since no terminal event ever arrives.
            let _ = app.emit("app-progress", Progress { id, stage: "ready" });
            #[cfg(debug_assertions)]
            eprintln!("[activate] frame {index} reused id {id}");
            roll.touch(index)?; // recency drives byte-budget eviction
            return Ok(Some(info));
        }
    }

    let path = roll.frame_path(index)?;
    let _ = app.emit(
        "app-progress",
        Progress {
            id: 0,
            stage: "decoding",
        },
    );
    let decode_progress = app.clone();
    let Some(info) = decode_and_register(
        &images,
        &roll,
        generation,
        index,
        path,
        Some(move || {
            let _ = decode_progress.emit(
                "app-progress",
                Progress {
                    id: 0,
                    stage: "building-pyramid",
                },
            );
        }),
    )
    .await?
    else {
        // Benign generation loss: the roll this activation was scheduled
        // against is gone and the decoded image is already closed. Skip the
        // post-registration steps too -- touch/evict would act on the NEW
        // roll's frame at this index, and the "ready" emit would clear a
        // loader that belongs to whatever the swap put on screen. The
        // frontend clears its own loading state on the null result.
        #[cfg(debug_assertions)]
        eprintln!("[activate] frame {index} lost to a roll swap; discarded");
        return Ok(None);
    };

    // Decode-path frames start with no probs; restore a cache hit so a
    // scanned frame becomes detection-ready across relaunches without
    // re-running the (seconds-long) detector. The cache stores u8 and the
    // registry now retains u8, so the read lands directly -- no
    // dequantize-to-f32 step. Fire-and-forget: the restore
    // costs file IO plus a pyramid build, and
    // awaiting it here made every first frame visit seconds slower (field
    // report) -- activation must return at decode speed. A stale or closed
    // id is harmless: set_probs_built validates and drops the result.
    // Read path only (cache lookup, not a write): a race against a
    // concurrent model swap is a benign cache miss.
    if let (Some((roll_dir, file_name)), Some(hash)) =
        (roll.frame_for_image(info.id)?, detector.hash())
    {
        let cache_path = roll::probs_cache_path(&roll_dir, &file_name);
        let source_path = roll_dir.join(&file_name);
        let (width, height) = (info.width, info.height);
        let level_dims: Vec<(u32, u32)> = info.levels.iter().map(|l| (l.width, l.height)).collect();
        let app_for_restore = app.clone();
        let id = info.id;
        tauri::async_runtime::spawn(async move {
            let hit = tauri::async_runtime::spawn_blocking(move || {
                let stamp = stamp_or_skip(&source_path)?;
                cache::read_probs(&cache_path, width, height, &hash, &stamp)
                    .map(|probs| (build_prob_pyramid_u8(&probs, &level_dims), probs))
            })
            .await
            .ok()
            .flatten();
            if let Some((pyramid, probs)) = hit {
                if let Ok(mut guard) = app_for_restore.state::<Mutex<Images>>().lock() {
                    guard.set_probs_built(id, probs, pyramid);
                }
                emit_tiles_revised(&app_for_restore, id);
            }
        });
    }

    roll.touch(index)?;
    let queue = app.state::<jobs::JobQueue>();
    evict_over_budget(&images, &roll, &queue, index)?;

    let _ = app.emit(
        "app-progress",
        Progress {
            id: info.id,
            stage: "ready",
        },
    );
    #[cfg(debug_assertions)]
    eprintln!("[activate] frame {index} decoded as id {}", info.id);
    Ok(Some(info))
}

/// Sets a frame's threshold and, when the frame's image is registry-resident
/// with probabilities, recomputes and persists its component count and boxes
/// alongside it -- so the filmstrip's defect-count chip (sourced from the
/// sidecar) follows the sensitivity slider instead of staying pinned at the
/// scan's fixed `SCAN_THRESHOLD`. Returns the new count: `None` when the
/// frame isn't resident or has no probabilities yet (nothing to recompute),
/// or when the write was discarded because the roll changed mid-command --
/// either way the frontend leaves the chip alone.
///
/// The generation travels with the work, `record_scan_result`-style: the
/// frontend captures it when the debounced save is SCHEDULED and forwards
/// it here, so a timer that fires entirely after a roll swap carries the
/// old roll's generation and is discarded -- a fresh snapshot at command
/// entry would legitimize it against the new roll. The setter re-checks
/// under the write lock, closing the mid-command swap window too (this
/// command takes several separate lock acquisitions -- image-id read,
/// `compute_components`'s memo check/snapshot and, on a miss, its write-back,
/// sidecar write -- with nothing held across them, and the CCL walk itself
/// (see `compute_components`) runs off the lock entirely).
#[tauri::command]
async fn set_frame_threshold(
    roll: State<'_, roll::RollState>,
    images: State<'_, Mutex<Images>>,
    index: usize,
    threshold: f32,
    generation: u64,
) -> Result<Option<usize>, String> {
    let (count, bboxes) = match roll.image_id(index)? {
        Some(id) => match compute_components(&images, id, threshold).await? {
            Some(bboxes) => (Some(bboxes.len()), Some(bboxes)),
            None => (None, None),
        },
        None => (None, None),
    };
    if roll.set_threshold_and_components(generation, index, threshold, count, bboxes)? {
        Ok(count)
    } else {
        Ok(None)
    }
}

#[tauri::command]
fn approve_frame(
    state: State<'_, roll::RollState>,
    index: usize,
    approved: bool,
) -> Result<(), String> {
    state.set_approved(index, approved)
}

/// Inverse of `approve_frame`: un-marks a frame as approved without touching
/// `exported` (an operator un-approving a frame they already exported still
/// wants "export approved" to skip it next time unless they re-approve it).
/// `set_approved` already takes the bool both directions, so this is a thin
/// mirrored command rather than a new roll.rs setter.
#[tauri::command]
fn unapprove_frame(state: State<'_, roll::RollState>, index: usize) -> Result<(), String> {
    state.set_approved(index, false)
}

#[tauri::command]
fn set_frame_strokes(
    roll: State<'_, roll::RollState>,
    index: usize,
    strokes: Vec<masks::Stroke>,
    redo_strokes: Vec<masks::Stroke>,
) -> Result<(), String> {
    masks::validate_strokes(&strokes)?;
    masks::validate_strokes(&redo_strokes)?;
    roll.set_strokes(index, strokes, redo_strokes)
}

#[derive(serde::Serialize)]
struct SingleExport {
    changed_pixels: usize,
    /// True when the heal on screen no longer matched the settings, so the
    /// frame was healed again before writing.
    rehealed: bool,
}

/// Exports the single open image. `threshold` and `strokes` are its current
/// inputs, which only the frontend holds in single-image mode; a resident
/// heal made from anything else is replaced by a fresh one, the same rule
/// the roll's Export job follows.
#[tauri::command]
#[allow(clippy::too_many_arguments)]
async fn export_frame(
    app: tauri::AppHandle,
    images: State<'_, Mutex<Images>>,
    roll: State<'_, roll::RollState>,
    detector: State<'_, detect::DetectorState>,
    inpainter: State<'_, detect::InpainterState>,
    id: u64,
    dest: String,
    threshold: f32,
    strokes: Vec<masks::Stroke>,
) -> Result<SingleExport, String> {
    let dest = std::path::PathBuf::from(dest);
    let (source, resident) = {
        let images = images.lock().map_err(|e| e.to_string())?;
        let source = images
            .source_path(id)
            .ok_or_else(|| format!("no image {id}"))?;
        let resident = images
            .source_stamp(id)
            .map(|stamp| current_heal_digest(&app, &stamp, threshold, &strokes))
            .and_then(|digest| images.healed_parts(id, &digest));
        (source, resident)
    };
    let sources = [source];
    // Refuse before a heal that can take minutes, not only at the write.
    export::SourceScans::identify(&sources).ensure_not_source(&dest)?;
    let rehealed = resident.is_none();
    let (original, healed, mask) = match resident {
        Some(parts) => parts,
        None => {
            run_heal(
                &app, &images, &roll, &detector, &inpainter, id, threshold, strokes,
            )
            .await?
            .1
        }
    };
    let report = tauri::async_runtime::spawn_blocking(move || {
        // The save dialog already asked about an existing file.
        let replace = export::Replace::Confirmed;
        export::export_healed(&original, &healed, &mask, &dest, &sources, replace)
    })
    .await
    .map_err(|e| e.to_string())??;
    Ok(SingleExport {
        changed_pixels: report.changed_pixels,
        rehealed,
    })
}

/// Fixed threshold for the background queue's stored bboxes/count. The
/// operator's per-frame sensitivity slider (Task 2's `set_frame_threshold`)
/// only affects live overlay/z-navigation on the activated frame; the queue
/// runs once per roll at a stable threshold so counts are comparable across
/// frames regardless of what the operator was looking at when the queue
/// reached them.
const SCAN_THRESHOLD: f32 = 0.5;

#[derive(serde::Serialize, Clone)]
struct RollProgress {
    index: usize,
    count: Option<usize>,
    /// The scan's defect boxes ride along so the viewer can draw ring
    /// markers for the active frame immediately; without them the frontend
    /// only learns bboxes when a roll is (re)opened from its sidecar.
    bboxes: Option<Vec<[u32; 4]>>,
}

#[derive(serde::Serialize, Clone)]
struct RollFrameError {
    index: usize,
    message: String,
}

/// Emitted as soon as a frame's thumbnail exists on disk, well before its
/// (slow) detection finishes, so the filmstrip can show previews early.
#[derive(serde::Serialize, Clone)]
struct RollThumb {
    index: usize,
}

/// Clears the roll-scan flag when dropped, including on unwind, so a panic
/// anywhere in the `scan_roll` queue task (outer async body, not just the
/// `spawn_blocking` closures) can never wedge scanning permanently.
struct ScanFlagGuard(tauri::AppHandle);

impl Drop for ScanFlagGuard {
    fn drop(&mut self) {
        self.0.state::<roll::RollState>().clear_scanning();
    }
}

#[tauri::command]
fn scan_roll(
    app: tauri::AppHandle,
    roll: State<'_, roll::RollState>,
    detector: State<'_, detect::DetectorState>,
) -> Result<(), String> {
    if roll
        .scanning
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return Ok(()); // already running; idempotent from the caller's view
    }
    // The flag is set; if either lookup fails (no roll open) it must be
    // cleared here, since the task carrying the drop guard never spawns.
    let setup = roll.dir().and_then(|dir| Ok((dir, roll.frames_to_scan()?)));
    let (roll_dir, indices) = match setup {
        Ok(v) => v,
        Err(e) => {
            roll.clear_scanning();
            return Err(e);
        }
    };
    // RollState is managed (lives for the app's lifetime), so re-fetching the
    // `State` via `app.state()` inside the task avoids needing RollState to
    // be Clone or the borrowed `State` to outlive this function.
    let detector = detector.inner().clone();
    let app_for_task = app.clone();
    // Snapshot the generation this scan is running against. `RollState::open`
    // and `close` each bump it, so if the roll is replaced or torn down
    // mid-scan the loop below detects the mismatch and bails before touching
    // the (now wrong) roll_dir/sidecar -- see the generation check just
    // inside the loop for the actual enforcement point.
    let generation = roll.generation();
    tauri::async_runtime::spawn(async move {
        let _scan_flag_guard = ScanFlagGuard(app_for_task.clone());
        // Bounded re-arm loop, closing the lost-wakeup window between the
        // final frame of a drain and the scanning flag actually clearing: if
        // `open_roll` swaps in roll B while roll A's scan is still draining,
        // B's own `scan_roll` call sees `scanning == true`, returns its
        // idempotent Ok, and never scans -- unless this task notices the new
        // roll's frames after it finishes A's and re-arms itself. Capped at
        // 3 re-arms against a pathological caller that keeps swapping rolls
        // faster than a single re-arm can drain; each iteration still
        // re-resolves generation, indices, AND roll_dir fresh, since a
        // re-arm can hand this task an entirely different roll.
        const MAX_REARMS: u32 = 3;
        let mut generation = generation;
        let mut roll_dir = roll_dir;
        let mut indices = indices;
        let mut rearms = 0u32;
        'rearm: loop {
            // Two passes over the same index snapshot: thumbnails first (cheap,
            // seconds each) so the filmstrip fills in immediately, then
            // detections (slow, ~9s each) trickle in behind them. A frame whose
            // decode fails in pass 1 has no pixels to detect on, so its index is
            // recorded here and pass 2 skips it outright.
            let mut failed_indices: std::collections::HashSet<usize> =
                std::collections::HashSet::new();

            // Pass 1: thumbnails.
            for &index in &indices {
                let roll_state = app_for_task.state::<roll::RollState>();
                // Enforcement point: a roll swap/close bumped the generation
                // counter since this task spawned, so `roll_dir`/`indices`
                // (captured once, above) no longer describe the roll that's
                // open now. Stop rather than writing this frame's thumbnail
                // into the old roll's directory or its result into the new
                // roll's sidecar. `ScanFlagGuard` clears the scanning flag on
                // the way out, so a fresh scan of the new roll can start.
                if roll_state.generation() != generation {
                    break;
                }
                let path = match roll_state.frame_path(index) {
                    Ok(p) => p,
                    Err(e) => {
                        let _ = roll_state.record_scan_result(generation, index, None, None);
                        let _ = app_for_task
                            .emit("roll-frame-error", RollFrameError { index, message: e });
                        failed_indices.insert(index);
                        continue;
                    }
                };
                // Thumbnails are keyed by file name, not index (see
                // `roll::thumb_path`), so indices that shift across sessions
                // never pair a frame with another image's stale thumbnail.
                let file_name = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or_default()
                    .to_string();
                let thumb_path = roll::thumb_path(&roll_dir, &file_name);
                if thumb_path.exists() {
                    // Backfill run: this frame already has a thumbnail from an
                    // earlier scan, so there's nothing to decode here.
                    continue;
                }
                #[cfg(debug_assertions)]
                eprintln!("[queue] frame {index} thumbnail");
                let staged = tauri::async_runtime::spawn_blocking(move || {
                    let prepared = images::Images::prepare(&path)?;
                    let coarsest = prepared
                        .pyramid
                        .levels
                        .last()
                        .expect("pyramid always has at least one level");
                    let thumb = roll::write_thumbnail(
                        &coarsest.rgba,
                        coarsest.width,
                        coarsest.height,
                        &thumb_path,
                    );
                    Ok::<_, String>(thumb)
                    // `prepared` (pyramid + decoded pixels) drops here; pass 2
                    // decodes its own copy so at most one frame's pixels are
                    // resident at a time across the whole scan.
                })
                .await
                .map_err(|e| e.to_string())
                .and_then(|r| r);

                match staged {
                    Ok(Ok(())) => {
                        let _ = app_for_task.emit("roll-thumb", RollThumb { index });
                    }
                    Ok(Err(e)) => {
                        // Decode succeeded but the thumbnail write failed: the
                        // frame still has pixels, so it still detects in pass 2.
                        let _ = app_for_task.emit(
                            "roll-frame-error",
                            RollFrameError {
                                index,
                                message: format!("thumbnail: {e}"),
                            },
                        );
                    }
                    Err(message) => {
                        // Decode itself failed: no pixels, so pass 2 can't
                        // detect on this frame either.
                        let _ = roll_state.record_scan_result(generation, index, None, None);
                        let _ = app_for_task
                            .emit("roll-frame-error", RollFrameError { index, message });
                        failed_indices.insert(index);
                    }
                }
            }

            // Pass 2: detections.
            for &index in &indices {
                if failed_indices.contains(&index) {
                    continue;
                }
                let roll_state = app_for_task.state::<roll::RollState>();
                if roll_state.generation() != generation {
                    break;
                }
                let path = match roll_state.frame_path(index) {
                    Ok(p) => p,
                    Err(e) => {
                        let _ = roll_state.record_scan_result(generation, index, None, None);
                        let _ = app_for_task
                            .emit("roll-frame-error", RollFrameError { index, message: e });
                        continue;
                    }
                };
                let file_name = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or_default()
                    .to_string();
                #[cfg(debug_assertions)]
                eprintln!("[queue] frame {index} detect starting");
                // No pyramid here (ff90566's export-queue shape): this pass only
                // ever reads the decoded pixels for detection, so building the
                // multi-resolution display pyramid would just waste memory/CPU.
                let detector = detector.clone();
                let cache_path = roll::probs_cache_path(&roll_dir, &file_name);
                let outcome = tauri::async_runtime::spawn_blocking(move || {
                    // Stamp BEFORE decoding (fail-safe direction: a source
                    // changed after the stat mismatches on the next read
                    // instead of pairing a fresh stamp with stale pixels).
                    let stamp = stamp_or_skip(&path);
                    let image = images::Images::decode_stage(&path)?;
                    // detect_hashed pairs the output with the hash of the model
                    // that produced it under one lock -- see its doc comment --
                    // so the cache write below can never record a different
                    // model's hash.
                    let (probs, hash) = detector.detect_hashed(&image)?;
                    // Quantize once at the fresh-detect boundary: the bbox
                    // computation and the cache write below both consume
                    // the same u8 bytes the registry would retain.
                    let probs: Vec<u8> = probs.iter().map(|&p| quantize_prob(p)).collect();
                    let bboxes = images::components_from_probs(
                        &probs,
                        image.width,
                        image.height,
                        SCAN_THRESHOLD,
                    );
                    // Cache write is sequential with detection here (milliseconds
                    // against a ~9s detect); failures eprintln in debug only,
                    // never fail the scan. A source stat failure skipped the
                    // stamp above, which skips this write outright.
                    if let Some(stamp) = stamp {
                        if let Err(_e) = cache::write_probs(
                            &cache_path,
                            &probs,
                            image.width,
                            image.height,
                            &hash,
                            &stamp,
                        ) {
                            #[cfg(debug_assertions)]
                            eprintln!("[queue] frame {index} probs cache write failed: {_e}");
                        }
                    }
                    Ok::<_, String>(bboxes)
                    // `image` (the full-res pixels) drops here, before the task
                    // moves to the next frame.
                })
                .await
                .map_err(|e| e.to_string())
                .and_then(|r| r);

                match outcome {
                    Ok(bboxes) => {
                        let count = bboxes.len();
                        let _ = roll_state.record_scan_result(
                            generation,
                            index,
                            Some(count),
                            Some(bboxes.clone()),
                        );
                        let _ = app_for_task.emit(
                            "roll-progress",
                            RollProgress {
                                index,
                                count: Some(count),
                                bboxes: Some(bboxes),
                            },
                        );
                    }
                    Err(message) => {
                        let _ = roll_state.record_scan_result(generation, index, None, None);
                        let _ = app_for_task
                            .emit("roll-frame-error", RollFrameError { index, message });
                        // Recorded for the re-arm recheck below, same as a
                        // pass-1 decode failure: a frame that just failed to
                        // detect must not re-arm the whole drain.
                        failed_indices.insert(index);
                    }
                }
            }
            // roll-done fires once per drain iteration, not once per task. That
            // matches the existing frontend contract (it sets scanDone = true on
            // receipt) and is harmless to repeat on a re-arm: the second receipt
            // is an idempotent no-op set, not a second "scan started" signal.
            let _ = app_for_task.emit("roll-done", ());

            // Clear-then-recheck handshake, mirroring the job worker's. Clear
            // the flag before re-resolving frames_to_scan, so any open_roll that
            // lands after this clear is guaranteed to observe scanning == false
            // rather than finding the flag held and returning its idempotent Ok
            // without scanning.
            let roll_state = app_for_task.state::<roll::RollState>();
            roll_state.clear_scanning();

            if rearms >= MAX_REARMS {
                #[cfg(debug_assertions)]
                eprintln!("[scan] re-arm cap ({MAX_REARMS}) reached; not re-arming further");
                break 'rearm;
            }

            // Re-resolve under the CURRENT generation -- not the one this
            // iteration started with. If open_roll swapped in a different roll
            // while the drain above was running, frames_to_scan() and dir() now
            // describe that new roll, which is exactly the case this loop
            // exists to catch: without it, the new roll's own scan_roll call
            // would have seen scanning == true, returned Ok, and never scanned.
            let next_generation = roll_state.generation();
            let setup = roll_state
                .dir()
                .and_then(|dir| Ok((dir, roll_state.frames_to_scan()?)));
            let (next_roll_dir, mut next_indices) = match setup {
                Ok(v) => v,
                Err(_) => break 'rearm, // no roll open (or lookup failed): nothing to re-arm for
            };
            // Frames that just failed (decode or detect) stay unscanned in
            // the sidecar, so frames_to_scan re-lists them -- and re-arming
            // for them alone would re-drain the roll up to the cap for one
            // undecodable file, duplicating its error toast each time and
            // burning the re-arm budget meant for swap races. Only valid
            // against the SAME roll: a new generation's indices are
            // different frames that merely reuse the index space.
            if next_generation == generation {
                next_indices.retain(|i| !failed_indices.contains(i));
            }
            if next_indices.is_empty() {
                break 'rearm;
            }

            // Only one of this task's re-arm and a racing scan_roll's own
            // compare_exchange may win the flag back. On loss, the racing call
            // already spawned (or is about to spawn) its own task that will
            // scan next_indices itself, so this task must not also proceed.
            if roll_state
                .scanning
                .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
                .is_err()
            {
                break 'rearm;
            }

            generation = next_generation;
            roll_dir = next_roll_dir;
            indices = next_indices;
            rearms += 1;
        }
    });
    Ok(())
}

/// One background job's identity; the payload for the `job-queued`,
/// `job-started`, and `job-done` events. `generation` is the roll generation
/// the job was enqueued against (`job.generation`), so a listener can drop
/// events belonging to a roll that has since been swapped out -- closing the
/// same-index-across-roll-swap race at the event layer, not just the
/// registry-write layer.
#[derive(serde::Serialize, Clone)]
struct JobEvent {
    index: usize,
    kind: jobs::JobKind,
    generation: u64,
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
fn enqueue_job(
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
fn queue_snapshot(queue: State<'_, jobs::JobQueue>) -> Result<Vec<jobs::Job>, String> {
    queue.snapshot()
}

/// The digest a heal made right now from these inputs would carry: what a
/// resident heal or a recorded export must match to count as current. Model
/// hashes are read as two separate observations rather than under
/// `with_inpainter_hashed`'s pairing lock: this digest keys a comparison,
/// not cache contents, and a model swap racing it only ever produces a
/// mismatch, i.e. a spare heal or re-export.
fn current_heal_digest(
    app: &tauri::AppHandle,
    stamp: &cache::SourceStamp,
    threshold: f32,
    strokes: &[masks::Stroke],
) -> [u8; 32] {
    let detector_hash = app.state::<detect::DetectorState>().hash();
    let inpainter_hash = app.state::<detect::InpainterState>().hash();
    cache::heal_provenance(
        threshold,
        HEAL_DILATE_RADIUS,
        strokes,
        &detector_hash.unwrap_or([0u8; 32]),
        &inpainter_hash.unwrap_or([0u8; 32]),
        stamp,
    )
}

fn hex(digest: &[u8; 32]) -> String {
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

/// The current heal provenance of one frame, hex-encoded for sidecar
/// storage and comparison -- the "would exporting this frame today produce
/// the same file as last time" key.
/// None when the source cannot be statted -- no stamp means no proof of
/// anything, so the caller must not skip.
fn export_provenance_hex(
    app: &tauri::AppHandle,
    path: &std::path::Path,
    threshold: f32,
    strokes: &[masks::Stroke],
) -> Option<String> {
    let stamp = stamp_or_skip(path)?;
    Some(hex(&current_heal_digest(app, &stamp, threshold, strokes)))
}

/// The export skip decision, pure so every axis is directly testable:
/// skip only when the frame was exported before, BOTH provenances are known
/// and equal, the file at the destination is the one that export wrote, and
/// the operator did not force a full re-export. Anything unprovable exports
/// again -- a wasted re-export costs minutes, a wrongly skipped frame
/// silently ships stale pixels.
fn should_skip_export(
    force: bool,
    exported: bool,
    stored: Option<&str>,
    current: Option<&str>,
    dest_is_own_export: bool,
) -> bool {
    if force || !exported || !dest_is_own_export {
        return false;
    }
    matches!((stored, current), (Some(s), Some(c)) if s == c)
}

/// What one "Export approved" click decided.
#[derive(serde::Serialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
enum ExportEnqueueOutcome {
    /// How many frames were queued and how many were skipped as already up
    /// to date. The frontend narrates both so a skip never reads as a
    /// silently dropped frame.
    Queued { queued: usize, skipped: usize },
    /// Nothing queued: exporting here would replace original scans. The
    /// frontend offers `subfolder` instead.
    HoldsScans { subfolder: String },
    /// Nothing queued: these files are in the way and the roll did not
    /// write them. The frontend asks once, then retries with their names in
    /// `replace`.
    Conflicts { files: Vec<String> },
}

/// Cancels one job: removed outright if it is still queued (job-cancelled
/// emitted immediately), or flagged for cooperative abort if it is the one
/// running (the worker emits job-cancelled once the job actually stops --
/// the frontend shows "cancelling" until then). The job identity is built
/// against the CURRENT generation: the queue panel only shows current-roll
/// jobs, and a stale-generation straggler is already discarded by the
/// worker's top-of-loop check.
#[tauri::command]
fn cancel_job(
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
fn cancel_all_jobs(app: tauri::AppHandle, queue: State<'_, jobs::JobQueue>) -> Result<(), String> {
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

#[tauri::command]
fn enqueue_exports(
    app: tauri::AppHandle,
    roll: State<'_, roll::RollState>,
    queue: State<'_, jobs::JobQueue>,
    dest_dir: String,
    force: bool,
    replace: std::collections::HashSet<String>,
) -> Result<ExportEnqueueOutcome, String> {
    // Validation before anything lands in the queue: errors when no roll is
    // open. Candidates and generation come from one lock acquisition rather
    // than two separate calls, so a roll swap landing between them can
    // never tag the OLD roll's indices with the NEW generation -- see that
    // method's doc comment. Frames whose recorded export provenance still
    // matches their current inputs are skipped (unless `force`, the
    // deliberate full re-export): approving two more frames must not re-run
    // minutes of healing on the frames that already shipped.
    let (roll_dir, candidates, generation) = roll.approved_export_snapshot()?;
    let dest_root = std::path::PathBuf::from(&dest_dir);
    let sources = export::SourceScans::identify(&roll.source_paths(generation)?);
    if candidates.iter().any(|c| {
        sources
            .ensure_not_source(&dest_root.join(&c.file_name))
            .is_err()
    }) {
        return Ok(ExportEnqueueOutcome::HoldsScans {
            subfolder: dest_root
                .join(export::EXPORT_SUBFOLDER)
                .to_string_lossy()
                .into_owned(),
        });
    }
    let (up_to_date, to_export): (Vec<_>, Vec<_>) = candidates.into_iter().partition(|candidate| {
        let current = export_provenance_hex(
            &app,
            &roll_dir.join(&candidate.file_name),
            candidate.threshold,
            &candidate.strokes,
        );
        should_skip_export(
            force,
            candidate.exported,
            candidate.export_provenance.as_deref(),
            current.as_deref(),
            export::is_own_export(
                &dest_root.join(&candidate.file_name),
                candidate.export_stamp,
            ),
        )
    });
    let files = export::unconfirmed_replacements(&dest_root, &to_export, &replace);
    if !files.is_empty() {
        return Ok(ExportEnqueueOutcome::Conflicts { files });
    }
    roll.set_export_dest(roll::ExportDest {
        dir: dest_root,
        replace,
    })?;
    for candidate in &to_export {
        let newly_queued = queue.enqueue(
            jobs::Job {
                kind: jobs::JobKind::Export,
                index: candidate.index,
                generation,
            },
            false, // back of queue: never jumps ahead of queued heals
        )?;
        if newly_queued {
            let _ = app.emit(
                "job-queued",
                JobEvent {
                    index: candidate.index,
                    kind: jobs::JobKind::Export,
                    generation,
                },
            );
        }
    }
    spawn_worker_if_idle(&app, generation);
    Ok(ExportEnqueueOutcome::Queued {
        queued: to_export.len(),
        skipped: up_to_date.len(),
    })
}

/// Claims the worker flag and spawns the drain loop if no worker is
/// running. `spawn_generation` is the roll generation at the caller's
/// enqueue time; see the comment inside for why the terminal queue-idle
/// must carry it rather than a generation read at emit time.
fn spawn_worker_if_idle(app: &tauri::AppHandle, spawn_generation: u64) {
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

/// Builds the app menu for the main window: the platform's default menu set
/// (app menu with Quit, Edit with clipboard shortcuts, Window, Help, and on
/// macOS a "File" submenu that ships with only Close Window) with two more
/// items -- Open Scan.../Open Roll... -- appended to that existing File
/// submenu.
///
/// Built from `Menu::default(handle)` rather than a bare `MenuBuilder` menu:
/// the latter replaces the whole menu bar, which on macOS drops the app menu
/// (Quit, About, hide/services) and the Edit menu (cut/copy/paste, needed by
/// the threshold input and any future text field) entirely. `Menu::default`
/// is the only way in this tauri version to keep those, since neither it nor
/// the File submenu it creates carries a fixed id to `Menu::get` by --
/// `items()`'s positional order is the only handle available, so the macOS
/// layout `[app, File, Edit, View, Window, Help]` (see
/// `tauri::menu::Menu::default`'s source) is relied on directly and asserted
/// against by name as a guard.
fn build_menu(handle: &tauri::AppHandle) -> tauri::Result<tauri::menu::Menu<tauri::Wry>> {
    use tauri::menu::{Menu, MenuItemBuilder, PredefinedMenuItem};

    let menu = Menu::default(handle)?;

    let file_submenu = menu
        .items()?
        .into_iter()
        .find_map(|item| {
            let submenu = item.as_submenu()?.clone();
            (submenu.text().ok()?.trim_start_matches('&') == "File").then_some(submenu)
        })
        .ok_or_else(|| {
            tauri::Error::AssetNotFound("default menu has no \"File\" submenu".into())
        })?;

    let open_scan = MenuItemBuilder::with_id("open-scan", "Open Scan...")
        .accelerator("CmdOrCtrl+O")
        .build(handle)?;
    let open_roll = MenuItemBuilder::with_id("open-roll", "Open Roll...")
        .accelerator("CmdOrCtrl+Shift+O")
        .build(handle)?;
    // The destructive pair (TheUnduster-vem). No accelerators on purpose --
    // these are deliberate, occasional actions, and both confirm in the
    // frontend before touching anything.
    let reset_roll = MenuItemBuilder::with_id("reset-roll-decisions", "Reset Roll Decisions...")
        .build(handle)?;
    let delete_roll_data =
        MenuItemBuilder::with_id("delete-roll-data", "Delete Roll Data...").build(handle)?;

    // Prepended (position 0), so insert in reverse of the intended reading
    // order: open actions first, then a separator, then the destructive
    // pair, then the original separator above the platform-provided Close
    // Window.
    file_submenu.insert(&PredefinedMenuItem::separator(handle)?, 0)?;
    file_submenu.insert(&delete_roll_data, 0)?;
    file_submenu.insert(&reset_roll, 0)?;
    file_submenu.insert(&PredefinedMenuItem::separator(handle)?, 0)?;
    file_submenu.insert(&open_roll, 0)?;
    file_submenu.insert(&open_scan, 0)?;

    Ok(menu)
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(Mutex::new(Images::default()))
        .manage(detect::DetectorState::default())
        .manage(detect::InpainterState::default())
        .manage(roll::RollState::default())
        .manage(jobs::JobQueue::default())
        .manage(models::ModelDownloadState::default())
        .menu(build_menu)
        .on_menu_event(|app, event| match event.id().as_ref() {
            "open-scan" => {
                let _ = app.emit("menu-open-scan", ());
            }
            "open-roll" => {
                let _ = app.emit("menu-open-roll", ());
            }
            "reset-roll-decisions" => {
                let _ = app.emit("menu-reset-roll-decisions", ());
            }
            "delete-roll-data" => {
                let _ = app.emit("menu-delete-roll-data", ());
            }
            _ => {}
        })
        .invoke_handler(tauri::generate_handler![
            log_js_error,
            open_image,
            close_image,
            load_detector,
            detect,
            load_inpainter,
            heal_frame,
            heal_cached,
            healed_cached_all,
            components,
            open_roll,
            close_roll,
            reset_roll_decisions,
            delete_roll_data,
            path_kind,
            activate_frame,
            set_frame_threshold,
            approve_frame,
            unapprove_frame,
            set_frame_strokes,
            export_frame,
            scan_roll,
            enqueue_job,
            enqueue_exports,
            queue_snapshot,
            cancel_job,
            cancel_all_jobs,
            models::inpainter_status,
            models::inpainter_load_error,
            models::download_inpaint_model,
            models::cancel_model_download
        ])
        .register_uri_scheme_protocol("tiles", |ctx, request| {
            let images = ctx.app_handle().state::<Mutex<Images>>();
            let roll = ctx.app_handle().state::<roll::RollState>();
            protocol::tile_response(&images, &roll.roll, request.uri().path())
        })
        .setup(|app| {
            #[cfg(debug_assertions)]
            {
                use tauri::Manager;
                // Prefer the trained demo model; the random-weight tiny
                // detector exists only for protocol tests and fires on
                // everything when pointed at real scans.
                let fixtures =
                    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../engine/fixtures");
                let state = app.state::<detect::DetectorState>();
                if state.load(&fixtures.join("demo-detector.onnx")).is_err() {
                    let _ = state.load(&fixtures.join("tiny-detector.onnx"));
                }
            }
            let inpainter = app.state::<detect::InpainterState>();
            let mut loaded = false;
            if let Ok(lama) = models::lama_path(app.handle()) {
                // A crash or quit mid-download orphans a 100MB+ temp file;
                // it is never loaded, only wasted disk. Sweep any that have
                // not been written to for an hour -- the age gate is what
                // makes this safe alongside another instance's live download
                // (see sweep_stale_temps).
                if let Some(dir) = lama.parent() {
                    let _ = models::sweep_stale_temps(dir, std::time::Duration::from_secs(3600));
                }
                if lama.exists() {
                    match inpainter.load(&lama) {
                        Ok(()) => loaded = true,
                        Err(e) => {
                            eprintln!("[models] lama load failed, falling back: {e}");
                            // eprintln alone is invisible to the operator (no
                            // terminal in a packaged app); recording it here
                            // lets `inpainter_load_error` surface it through
                            // the same polled-status channel the frontend
                            // already uses for `inpainter_status`.
                            inpainter.record_load_error(e);
                        }
                    }
                }
            }
            // The fixture autoload makes dev builds report a loaded inpainter,
            // which hides the model-download UI entirely; the env var lets a
            // dev session exercise the missing/download states. `load_fixture`
            // (not `load`) is the fixture-ness detection seam: this call site
            // is the one place that KNOWS it is falling back to the mean-fill
            // dev stub, so it records that fact explicitly rather than making
            // `inpainter_status` guess later by comparing file hashes.
            #[cfg(debug_assertions)]
            if !loaded && std::env::var("UNDUSTER_NO_FIXTURE_INPAINT").is_err() {
                let fixtures =
                    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../engine/fixtures");
                let _ = inpainter.load_fixture(&fixtures.join("tiny-inpaint.onnx"));
            }
            #[cfg(not(debug_assertions))]
            let _ = loaded;
            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}

#[cfg(test)]
mod roll_queue_tests {
    use super::*;

    fn fixture_detector() -> std::path::PathBuf {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../engine/fixtures/tiny-detector.onnx")
    }

    #[test]
    fn export_skip_requires_proof_on_every_axis() {
        // The only skippable shape: previously exported, both provenances
        // known and equal, destination file still there, no force.
        assert!(should_skip_export(
            false,
            true,
            Some("abc"),
            Some("abc"),
            true
        ));
        // force overrides everything -- the deliberate full re-export.
        assert!(!should_skip_export(
            true,
            true,
            Some("abc"),
            Some("abc"),
            true
        ));
        // Never exported: nothing recorded to be up to date against.
        assert!(!should_skip_export(
            false,
            false,
            Some("abc"),
            Some("abc"),
            true
        ));
        // Inputs changed since the recorded export.
        assert!(!should_skip_export(
            false,
            true,
            Some("abc"),
            Some("def"),
            true
        ));
        // Unknown provenance on either side proves nothing.
        assert!(!should_skip_export(false, true, None, Some("abc"), true));
        assert!(!should_skip_export(false, true, Some("abc"), None, true));
        assert!(!should_skip_export(false, true, None, None, true));
        // The exported file was deleted from the destination: re-export.
        assert!(!should_skip_export(
            false,
            true,
            Some("abc"),
            Some("abc"),
            false
        ));
    }

    #[test]
    fn frames_to_scan_lists_uncounted_and_uncached_frames() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.png"), b"x").unwrap();
        std::fs::write(dir.path().join("b.png"), b"x").unwrap();
        let state = roll::RollState::default();
        state.open(dir.path()).unwrap();
        state
            .record_scan_result(state.generation(), 0, Some(2), Some(vec![]))
            .unwrap();
        // Frame 0 is counted but has no probs cache file: it backfills, so
        // both frames are queued (rolls scanned before the cache existed
        // must not silently never cache).
        assert_eq!(state.frames_to_scan().unwrap(), vec![0, 1]);
        // Once its probs cache exists, a counted frame leaves the queue.
        let cache_path = roll::probs_cache_path(dir.path(), "a.png");
        let stamp = crate::cache::source_stamp(&dir.path().join("a.png")).unwrap();
        crate::cache::write_probs(&cache_path, &[128u8], 1, 1, &[7u8; 32], &stamp).unwrap();
        assert_eq!(state.frames_to_scan().unwrap(), vec![1]);
    }

    #[test]
    fn scan_result_from_a_replaced_roll_is_discarded() {
        // A frame decoded against roll A must never land in roll B's sidecar
        // when the operator swaps rolls mid-decode.
        let dir_a = tempfile::tempdir().unwrap();
        std::fs::write(dir_a.path().join("a.png"), b"x").unwrap();
        let dir_b = tempfile::tempdir().unwrap();
        std::fs::write(dir_b.path().join("b.png"), b"x").unwrap();
        let state = roll::RollState::default();
        state.open(dir_a.path()).unwrap();
        let stale_generation = state.generation();
        state.open(dir_b.path()).unwrap();
        let err = state
            .record_scan_result(stale_generation, 0, Some(9), Some(vec![]))
            .unwrap_err();
        assert!(err.contains("roll changed"));
        assert_eq!(state.frames_to_scan().unwrap(), vec![0]); // B untouched
    }

    #[test]
    fn path_kind_reports_dir_for_a_directory() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(path_kind(dir.path().display().to_string()).unwrap(), "dir");
    }

    #[test]
    fn path_kind_reports_file_for_a_file() {
        let dir = tempfile::tempdir().unwrap();
        let file_path = dir.path().join("a.png");
        std::fs::write(&file_path, b"x").unwrap();
        assert_eq!(path_kind(file_path.display().to_string()).unwrap(), "file");
    }

    #[test]
    fn path_kind_errors_on_a_missing_path() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("does-not-exist");
        assert!(path_kind(missing.display().to_string()).is_err());
    }

    #[test]
    fn detector_state_clone_shares_the_loaded_model() {
        // Guards the scan_roll assumption that `detector.inner().clone()`
        // yields a handle that still resolves after the original `State`
        // borrow is gone (used across an async task boundary).
        let state = detect::DetectorState::default();
        state.load(&fixture_detector()).unwrap();
        let cloned = state.clone();
        let img = fd_io::ImageBuf {
            width: 8,
            height: 8,
            channels: 1,
            data: fd_io::PixelData::U8(vec![0; 64]),
            icc: None,
            exif: None,
        };
        assert!(cloned.detect(&img).is_ok());
    }
}
