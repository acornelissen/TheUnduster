//! TheUnduster desktop shell: thin Tauri layer over the engine crates.

mod activation;
mod cache;
mod detect;
#[cfg(test)]
mod end_to_end;
mod export;
mod export_commands;
mod heal_pipeline;
mod image_commands;
mod images;
mod job_worker;
mod jobs;
mod logfile;
mod masks;
mod menu;
mod model_download;
mod models;
mod protocol;
mod roll;
mod roll_commands;
mod scan;
mod windows;

use std::sync::Mutex;

use images::Images;
use tauri::{Emitter, Manager};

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

/// Tells the webview which tile revisions to ask for from now on, and makes
/// room for what was added. Call after every write of healed pixels or
/// probabilities to the registry, without holding its lock. Order does not
/// matter: the frontend keeps the highest.
fn emit_tiles_revised<R: tauri::Runtime>(app: &tauri::AppHandle<R>, id: u64) {
    let revs = app
        .state::<Mutex<Images>>()
        .lock()
        .ok()
        .and_then(|images| images.tile_revs(id));
    if let Some(revs) = revs {
        let _ = app.emit("tiles-revised", TilesRevised { id, revs });
    }
    activation::make_room(app);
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

/// Why the last detector load failed; None after a success, or when none was
/// ever tried. For the inpainter, `models::ModelStore` keeps it.
#[derive(Default)]
struct DetectorLoadError(Mutex<Option<String>>);

impl DetectorLoadError {
    fn set(&self, problem: Option<String>) {
        if let Ok(mut error) = self.0.lock() {
            *error = problem;
        }
    }
}

/// Loads one of the repo's own detectors, so that a debug build has one before
/// film-dust is downloaded.
#[cfg(debug_assertions)]
fn load_detector_file(app: &tauri::AppHandle, path: &std::path::Path) -> Result<(), String> {
    let result = app.state::<detect::DetectorState>().load_fixture(path);
    app.state::<DetectorLoadError>().set(result.clone().err());
    result
}

/// Handles to the two loaded models, for work that outlives a command. Right
/// after launch this waits for them to load.
fn models<R: tauri::Runtime>(app: &tauri::AppHandle<R>) -> heal_pipeline::Models {
    app.state::<models::ModelStore>().wait_for_startup();
    heal_pipeline::Models {
        detector: app.state::<detect::DetectorState>().inner().clone(),
        detector_error: app
            .state::<DetectorLoadError>()
            .0
            .lock()
            .ok()
            .and_then(|e| e.clone()),
        inpainter: app.state::<detect::InpainterState>().inner().clone(),
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let context = tauri::generate_context!();
    logfile::start(
        &context.config().identifier,
        &context.package_info().version.to_string(),
    );
    let env = fd_infer::environment().expect("error while starting ONNX Runtime");
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(Mutex::new(Images::default()))
        .manage(detect::DetectorState::new(env.clone()))
        .manage(DetectorLoadError::default())
        .manage(detect::InpainterState::new(env))
        .manage(roll::RollState::default())
        .manage(jobs::JobQueue::default())
        .manage(models::ModelStore::new())
        .menu(menu::build)
        .on_menu_event(menu::on_event)
        .invoke_handler(tauri::generate_handler![
            logfile::log_js_error,
            menu::set_menu_state,
            image_commands::open_image,
            image_commands::close_image,
            image_commands::detect,
            image_commands::heal_frame,
            image_commands::set_image_film,
            roll_commands::heal_cached,
            roll_commands::healed_cached_all,
            image_commands::components,
            roll_commands::open_roll,
            roll_commands::close_roll,
            roll_commands::reset_roll_decisions,
            roll_commands::delete_roll_data,
            roll_commands::path_kind,
            activation::activate_frame,
            roll_commands::set_film,
            roll_commands::set_frame_threshold,
            roll_commands::approve_frame,
            roll_commands::unapprove_frame,
            roll_commands::set_frame_strokes,
            roll_commands::heal_shown,
            roll_commands::accept_held_heals,
            export_commands::export_frame,
            scan::scan_roll,
            job_worker::enqueue_job,
            export_commands::enqueue_exports,
            job_worker::queue_snapshot,
            job_worker::cancel_job,
            job_worker::cancel_all_jobs,
            models::model_status,
            model_download::download_model,
            model_download::cancel_model_download
        ])
        .register_asynchronous_uri_scheme_protocol("tiles", |ctx, request, responder| {
            let path = request.uri().path().to_string();
            protocol::serve(ctx.app_handle().clone(), path, |r| responder.respond(r));
        })
        .setup(|app| {
            windows::open_main(app.handle())?;
            if let Ok(dir) = app.path().app_cache_dir() {
                app.state::<detect::DetectorState>()
                    .set_coreml_cache_root(dir.join("coreml"));
            }
            #[cfg(debug_assertions)]
            {
                // Prefer the trained demo model; the random-weight tiny
                // detector exists only for protocol tests and fires on
                // everything when pointed at real scans.
                let fixtures =
                    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../engine/fixtures");
                let app = app.handle();
                if load_detector_file(app, &fixtures.join("demo-detector.onnx")).is_err() {
                    let _ = load_detector_file(app, &fixtures.join("tiny-detector.onnx"));
                }
            }
            models::load_at_startup(app.handle(), app.path().app_data_dir());
            Ok(())
        })
        .run(context)
        .expect("error while running tauri application");
}
