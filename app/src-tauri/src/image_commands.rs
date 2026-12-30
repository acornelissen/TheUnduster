//! Commands that work on one open image by registry id: open, detect, heal,
//! component boxes.

use std::sync::Mutex;

use tauri::{Emitter, Manager, State};

use crate::heal_pipeline::{
    detect_probs, ensure_healed, CachePaths, HealInputs, Healed, Origin, SourceFrame, Step,
};
use crate::images::{self, build_prob_pyramid_u8, ImageInfo, Images, Prepared};
use crate::{detect, emit_tiles_revised, masks, models, roll, stamp_or_skip, Progress};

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
    let (frame, level_dims) = {
        let images = images.lock().map_err(|e| e.to_string())?;
        SourceFrame::resident(&images, id).zip(images.level_dims(id))
    }
    .ok_or_else(|| format!("no image {id}"))?; // lock released; inference runs on the Arc clone
    let _ = app.emit(
        "app-progress",
        Progress {
            id,
            stage: "detecting",
        },
    );
    let cache_path = roll
        .frame_for_image(id)?
        .map(|(roll_dir, file_name)| roll::probs_cache_path(&roll_dir, &file_name));
    let detector = detector.inner().clone(); // DetectorState is Clone over an Arc
    let app_for_progress = app.clone();
    let (probs, detector_hash, pyramid) = tauri::async_runtime::spawn_blocking(move || {
        // Progress narrates tile by tile, mirroring run_heal's per-defect
        // heal-progress emit.
        let (probs, hash) = detect_probs(&detector, &frame, cache_path.as_deref(), &mut |step| {
            if let Step::Detected { done, total } = step {
                let _ =
                    app_for_progress.emit("detect-progress", DetectProgress { id, done, total });
            }
            std::ops::ControlFlow::Continue(())
        })?;
        let pyramid = build_prob_pyramid_u8(&probs, &level_dims);
        Ok::<_, String>((probs, hash, pyramid))
    })
    .await
    .map_err(|e| e.to_string())??;
    {
        let mut images = images.lock().map_err(|e| e.to_string())?;
        if !images.set_probs_built(id, probs, pyramid, detector_hash) {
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
    /// True when a heal made earlier from the same inputs was reused instead
    /// of computed. Informational only -- the frontend is free to ignore it.
    restored: bool,
}

/// Runs the fallible body of `heal_frame`. Split out so `heal_frame` can
/// guarantee a terminal "ready" emit on every exit path, mirroring
/// `run_detect`/`detect`. Returns the healed pixels themselves, so
/// `export_frame` writes exactly what it just healed.
pub(crate) async fn run_heal(
    app: &tauri::AppHandle,
    id: u64,
    inputs: HealInputs,
) -> Result<Healed, String> {
    // `None` when the frame doesn't map to a roll (single-image mode): the
    // caches are roll-only.
    let cache = app
        .state::<roll::RollState>()
        .frame_for_image(id)?
        .map(|(roll_dir, file_name)| CachePaths::of(&roll_dir, &file_name));
    let app = app.clone();
    tauri::async_runtime::spawn_blocking(move || {
        let images = app.state::<Mutex<Images>>();
        let frame = {
            let images = images.lock().map_err(|e| e.to_string())?;
            SourceFrame::resident(&images, id).ok_or_else(|| format!("no image {id}"))?
        };
        let healed = ensure_healed(
            &images,
            &models(&app),
            &frame,
            &inputs,
            cache.as_ref(),
            // A real inpainting model costs seconds per defect window;
            // per-defect progress keeps a long heal visibly alive in the
            // status line.
            &mut |step| {
                match step {
                    Step::Detected { done, total } => {
                        let _ = app.emit("detect-progress", DetectProgress { id, done, total });
                    }
                    Step::Healed { done, total } => {
                        let _ = app.emit("heal-progress", HealProgress { id, done, total });
                    }
                    Step::DetectStarted | Step::HealStarted => {}
                }
                std::ops::ControlFlow::Continue(())
            },
        )?;
        if healed.origin != Origin::Registry {
            let (_, image, mask) = healed.parts.clone();
            let pyramid = fd_tiles::Pyramid::build(&image);
            let landed = images.lock().map_err(|e| e.to_string())?.set_healed(
                id,
                image,
                pyramid,
                mask,
                healed.provenance,
            );
            if !landed {
                return Err(format!("image {id} closed during healing"));
            }
            emit_tiles_revised(&app, id);
        }
        Ok(healed)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub(crate) async fn heal_frame(
    app: tauri::AppHandle,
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
    let result = run_heal(&app, id, HealInputs { threshold, strokes }).await;
    let _ = app.emit("app-progress", Progress { id, stage: "ready" });
    result.map(|healed| HealSummary {
        id,
        defects: healed.report.defects,
        tiny: healed.report.tiny,
        inpainted: healed.report.inpainted,
        restored: healed.origin != Origin::Fresh,
    })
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
