//! Commands that work on one open image by registry id: open, detect, heal,
//! component boxes.

use std::sync::Mutex;

use tauri::{Emitter, Manager, State};

use crate::detect::Film;
use crate::heal_pipeline::{
    detect_probs, ensure_healed, CachePaths, HealInputs, Healed, Origin, SourceFrame, Step,
};
use crate::images::{
    self, build_prob_pyramid_u8, ImageInfo, Images, MarkFilter, MarkList, Prepared,
};
use crate::{emit_tiles_revised, masks, models, roll, stamp_or_skip, Progress};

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
    let ((image, meta), stamp) = tauri::async_runtime::spawn_blocking(move || {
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
        meta,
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

#[derive(serde::Serialize, Clone)]
pub(crate) struct DetectReport {
    id: u64,
    /// The smallest mark to start with, see `images::starting_min_area`.
    min_area: u32,
}

/// The sensitivity a single scan opens with in the window.
const START_THRESHOLD: f32 = 0.5;

/// Runs the fallible body of `detect`. Split out so `detect` can guarantee a
/// terminal "ready" emit after this resolves, on every exit path (success or
/// error alike) — the frontend gates its loading state on that emit and
/// would otherwise hang behind the loader on any failure.
async fn run_detect(
    app: &tauri::AppHandle,
    images: &State<'_, Mutex<Images>>,
    roll: &State<'_, roll::RollState>,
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
    let film = film_of(app, id)?;
    let cache_path = roll
        .frame_for_image(id)?
        .map(|(roll_dir, file_name)| roll::probs_cache_path(&roll_dir, &file_name));
    let models = models(app);
    let app_for_progress = app.clone();
    let (probs, key, pyramid, min_area) = tauri::async_runtime::spawn_blocking(move || {
        // Progress narrates tile by tile, mirroring run_heal's per-defect
        // heal-progress emit.
        let (probs, key) =
            detect_probs(&models, &frame, film, cache_path.as_deref(), &mut |step| {
                if let Step::Detected { done, total } = step {
                    let _ = app_for_progress
                        .emit("detect-progress", DetectProgress { id, done, total });
                }
                std::ops::ControlFlow::Continue(())
            })?;
        let pyramid = build_prob_pyramid_u8(&probs, &level_dims);
        let (width, height) = (frame.image.width, frame.image.height);
        let min_area = images::starting_min_area(&probs, width, height, START_THRESHOLD);
        Ok::<_, String>((probs, key, pyramid, min_area))
    })
    .await
    .map_err(|e| e.to_string())??;
    if film_of(app, id)? != film {
        return Err("the film type changed meanwhile; detect it again".to_string());
    }
    {
        let mut images = images.lock().map_err(|e| e.to_string())?;
        if !images.set_probs_built(id, probs, pyramid, key) {
            return Err(format!(
                "image {id} closed during detection or detector output size mismatch"
            ));
        }
    }
    emit_tiles_revised(app, id);
    // Primes the memo for the first look at the marks, off the lock.
    let start = MarkFilter {
        threshold: START_THRESHOLD,
        min_area,
    };
    compute_components(images, id, start).await?;
    Ok(DetectReport { id, min_area })
}

#[tauri::command]
pub(crate) async fn detect(
    app: tauri::AppHandle,
    images: State<'_, Mutex<Images>>,
    roll: State<'_, roll::RollState>,
    id: u64,
) -> Result<DetectReport, String> {
    let result = run_detect(&app, &images, &roll, id).await;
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

/// The kind of film image `id` was scanned from, once the operator said so.
fn film_of<R: tauri::Runtime>(app: &tauri::AppHandle<R>, id: u64) -> Result<Option<Film>, String> {
    if let Some(film) = app.state::<roll::RollState>().film_for_image(id)? {
        return Ok(Some(film));
    }
    let images = app.state::<Mutex<Images>>();
    let images = images.lock().map_err(|e| e.to_string())?;
    Ok(images.film(id))
}

/// Sets the film type of a scan opened by itself. What was found on it as
/// another type is let go of; the caller detects again.
///
/// Off the main thread because `models` may wait right after launch.
#[tauri::command(async)]
pub(crate) fn set_image_film<R: tauri::Runtime>(
    app: tauri::AppHandle<R>,
    images: State<'_, Mutex<Images>>,
    id: u64,
    film: Film,
) -> Result<(), String> {
    let key = models(&app).detector.key(Some(film));
    {
        let mut images = images.lock().map_err(|e| e.to_string())?;
        if !images.set_film(id, film) {
            return Err(format!("no image {id}"));
        }
        images.forget_other_probs(id, &key.unwrap_or_default());
    }
    emit_tiles_revised(&app, id);
    Ok(())
}

/// Runs the fallible body of `heal_frame`. Split out so `heal_frame` can
/// guarantee a terminal "ready" emit on every exit path, mirroring
/// `run_detect`/`detect`. Returns the healed pixels themselves, so
/// `export_frame` writes exactly what it just healed.
pub(crate) async fn run_heal<R: tauri::Runtime>(
    app: &tauri::AppHandle<R>,
    id: u64,
    filter: MarkFilter,
    strokes: Vec<masks::Stroke>,
) -> Result<Healed, String> {
    let inputs = HealInputs {
        film: film_of(app, id)?,
        filter,
        strokes,
    };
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
    min_area: u32,
    strokes: Vec<masks::Stroke>,
) -> Result<HealSummary, String> {
    let _ = app.emit(
        "app-progress",
        Progress {
            id,
            stage: "healing",
        },
    );
    let filter = MarkFilter {
        threshold,
        min_area,
    };
    let result = run_heal(&app, id, filter, strokes).await;
    let _ = app.emit("app-progress", Progress { id, stage: "ready" });
    result.map(|healed| HealSummary {
        id,
        defects: healed.report.defects,
        tiny: healed.report.tiny,
        inpainted: healed.report.inpainted,
        restored: healed.origin != Origin::Fresh,
    })
}

/// Runs the connected-component walk for `(id, filter)` for a caller that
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
    filter: MarkFilter,
) -> Result<Option<MarkList>, String> {
    let snapshot = {
        let images = images.lock().map_err(|e| e.to_string())?;
        if let Some(hit) = images.components_memo_hit(id, filter) {
            return Ok(Some(hit));
        }
        images.probs_snapshot(id)
    };
    let Some((probs, width, height)) = snapshot else {
        return Ok(None);
    };
    let probs_for_walk = probs.clone();
    let marks = tauri::async_runtime::spawn_blocking(move || {
        images::components_from_probs(&probs_for_walk, width, height, filter)
    })
    .await
    .map_err(|e| e.to_string())?;
    {
        let mut images = images.lock().map_err(|e| e.to_string())?;
        images.store_components_memo(id, &probs, filter, marks.clone());
    }
    Ok(Some(marks))
}

/// The marks that would heal: those of the detection without the ones the
/// strokes erase. Counted here because the UI only knows the listed ones, and
/// not which pixels are theirs.
#[tauri::command]
pub(crate) async fn components(
    images: State<'_, Mutex<Images>>,
    id: u64,
    threshold: f32,
    min_area: u32,
    strokes: Vec<masks::Stroke>,
) -> Result<MarkList, String> {
    let filter = MarkFilter {
        threshold,
        min_area,
    };
    let undetected = || format!("no detection for image {id}");
    if !strokes.iter().any(|s| s.erase) {
        let marks = compute_components(&images, id, filter).await?;
        return marks.ok_or_else(undetected);
    }
    masks::validate_strokes(&strokes)?;
    let snapshot = {
        let images = images.lock().map_err(|e| e.to_string())?;
        images.probs_snapshot(id)
    };
    let (probs, width, height) = snapshot.ok_or_else(undetected)?;
    tauri::async_runtime::spawn_blocking(move || {
        images::components_left(&probs, width, height, filter, &strokes)
    })
    .await
    .map_err(|e| e.to_string())?
}
