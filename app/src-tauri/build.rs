/// Every command that `lib.rs` registers. Tauri makes one permission of each,
/// and only the ones in `capabilities/default.json` can be called.
const COMMANDS: &[&str] = &[
    "log_js_error",
    "set_menu_state",
    "open_image",
    "close_image",
    "detect",
    "heal_frame",
    "set_image_film",
    "heal_cached",
    "healed_cached_all",
    "components",
    "open_roll",
    "close_roll",
    "reset_roll_decisions",
    "delete_roll_data",
    "path_kind",
    "activate_frame",
    "set_film",
    "set_frame_threshold",
    "approve_frame",
    "unapprove_frame",
    "set_frame_strokes",
    "heal_shown",
    "accept_held_heals",
    "export_frame",
    "scan_roll",
    "enqueue_job",
    "enqueue_exports",
    "queue_snapshot",
    "cancel_job",
    "cancel_all_jobs",
    "model_status",
    "download_model",
    "cancel_model_download",
];

fn main() {
    let manifest = tauri_build::AppManifest::new().commands(COMMANDS);
    tauri_build::try_build(tauri_build::Attributes::new().app_manifest(manifest))
        .expect("tauri build failed");
}
