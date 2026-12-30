//! Commands on the open roll: open and close, per-frame decisions, and the
//! healed-badge probes.

use std::sync::Mutex;

use tauri::State;

use crate::detect::Film;
use crate::heal_pipeline::{CachePaths, HealInputs, Models};
use crate::image_commands::compute_components;
use crate::images::{Images, MarkFilter};
use crate::{cache, jobs, masks, models, roll, stamp_or_skip};

/// Probes whether frame `index`'s on-disk heal cache matches its CURRENT
/// persisted inputs (threshold, strokes) plus the live detector/inpainter
/// hashes and source stamp -- i.e. whether reactivating this frame would
/// replay an existing heal instantly, even if the frame was evicted or the
/// app restarted since. This is the single-frame counterpart to
/// `healed_cached_all`; both compare against `Models::current_digest`, the
/// recipe a real heal uses, so a probe can never disagree with what a heal
/// would actually hit or miss.
///
/// Cheap: unlike `heal_frame`, there is no image decode or zstd payload
/// decompression on this path -- just a roll-lock read, a source stat, and
/// `cache::heal_cache_matches`'s header-only file read (tens of bytes). Off
/// the main thread only because `models` may wait right after launch.
///
/// `Ok(false)` (not `Err`) on a source stat failure: a vanished or
/// permission-denied source file is a benign "can't tell, so no" for a probe,
/// mirroring `stamp_or_skip`'s cache-interaction-skip rule everywhere else.
/// Errors are reserved for a genuinely bad `index` or no roll open.
#[tauri::command(async)]
pub(crate) fn heal_cached<R: tauri::Runtime>(
    app: tauri::AppHandle<R>,
    roll: State<'_, roll::RollState>,
    index: usize,
) -> Result<bool, String> {
    let (path, file_name, inputs) = roll.export_frame_meta(index)?;
    Ok(path
        .parent()
        .is_some_and(|dir| is_heal_cached(&models(&app), dir, &file_name, &inputs)))
}

fn is_heal_cached(
    models: &Models,
    roll_dir: &std::path::Path,
    file_name: &str,
    inputs: &HealInputs,
) -> bool {
    let Some(stamp) = stamp_or_skip(&roll_dir.join(file_name)) else {
        return false;
    };
    let digest = models.current_digest(inputs, &stamp);
    cache::heal_cache_matches(&CachePaths::of(roll_dir, file_name).heal, &digest)
}

/// Batch counterpart to `heal_cached`: probes every frame in the currently
/// open roll once, for the filmstrip's healed badges at roll-open time --
/// without this, a frame healed in a PREVIOUS session shows no indication
/// until the operator happens to revisit it (which re-probes on activation
/// via `heal_cached`).
///
/// A model load completing mid-batch can leave some frames compared against
/// a hash that is stale by the time the batch finishes. That badge is wrong
/// until the next probe (the next activation, or the next roll-open), which
/// is not worth guarding against. The per-frame stat and header read run in
/// `spawn_blocking`, since a large roll means real (if cheap: header reads
/// are ~100 bytes each) filesystem work.
#[tauri::command]
pub(crate) async fn healed_cached_all<R: tauri::Runtime>(
    app: tauri::AppHandle<R>,
    roll: State<'_, roll::RollState>,
) -> Result<Vec<bool>, String> {
    let (dir, frames) = roll.frames_meta_snapshot()?;
    let models = models(&app);
    tauri::async_runtime::spawn_blocking(move || {
        frames
            .into_iter()
            .map(|(file_name, inputs)| is_heal_cached(&models, &dir, &file_name, &inputs))
            .collect()
    })
    .await
    .map_err(|e| e.to_string())
}

#[tauri::command]
pub(crate) fn open_roll(
    roll: State<'_, roll::RollState>,
    images: State<'_, Mutex<Images>>,
    queue: State<'_, jobs::JobQueue>,
    dir: String,
) -> Result<roll::RollInfo, String> {
    let (info, stale_ids) = roll.open(std::path::Path::new(&dir))?;
    // Queued jobs referenced the replaced roll's indices; drop them. The
    // running one would keep the only worker from the new roll for minutes.
    queue.clear()?;
    queue.request_cancel_running();
    if !stale_ids.is_empty() {
        let mut images = images.lock().map_err(|e| e.to_string())?;
        for id in stale_ids {
            images.close(id);
        }
    }
    Ok(info)
}

/// Stats `path` and reports whether it is a file or a directory, so the
/// frontend's drop handler can route a dropped path to `openScanPath` or
/// `openRollPath` without hand-rolling its own filesystem checks.
#[tauri::command]
pub(crate) fn path_kind(path: String) -> Result<String, String> {
    let meta = std::fs::metadata(&path).map_err(|e| format!("{path}: {e}"))?;
    Ok(if meta.is_dir() { "dir" } else { "file" }.to_string())
}

/// Closes whatever roll is currently open (if any), releasing its live
/// activated frames from `Images`. Used when the operator opens a single
/// scan while a roll was open: `App.svelte`'s `openScan` previously just
/// nulled the client-side `roll` reference, leaking any activated frame ids
/// server-side.
#[tauri::command]
pub(crate) fn close_roll(
    roll: State<'_, roll::RollState>,
    images: State<'_, Mutex<Images>>,
    queue: State<'_, jobs::JobQueue>,
) -> Result<(), String> {
    let stale_ids = roll.close()?;
    queue.clear()?; // see open_roll
    queue.request_cancel_running();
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
pub(crate) fn reset_roll_decisions(roll: State<'_, roll::RollState>) -> Result<(), String> {
    roll.reset_decisions()
}

/// Backs the "Delete roll data" File-menu action (TheUnduster-vem): closes
/// the roll (generation bump strands any straggler job's writes), drops
/// queued jobs, cancels the running one, releases activated images, then
/// removes the whole `.unduster` directory -- sidecar, caches, thumbnails.
/// Returns the roll directory so the frontend can reopen it (which rescans
/// from scratch). The scans themselves are never touched.
#[tauri::command]
pub(crate) fn delete_roll_data(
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

/// Sets a frame's threshold and smallest mark and, when the frame's image is
/// registry-resident with probabilities, recomputes and persists its
/// component count and boxes alongside them -- so the filmstrip's
/// defect-count chip (sourced from the sidecar) follows the sliders. Returns
/// the new count: `None` when the frame isn't resident or has no probabilities yet (nothing to recompute),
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
pub(crate) async fn set_frame_threshold(
    roll: State<'_, roll::RollState>,
    images: State<'_, Mutex<Images>>,
    index: usize,
    threshold: f32,
    min_area: u32,
    generation: u64,
) -> Result<Option<usize>, String> {
    let filter = MarkFilter {
        threshold,
        min_area,
    };
    let (count, bboxes) = match roll.image_id(index)? {
        Some(id) => match compute_components(&images, id, filter).await? {
            Some(marks) => (Some(marks.total), Some(marks.bboxes())),
            None => (None, None),
        },
        None => (None, None),
    };
    if roll.set_filter_and_components(generation, index, filter, count, bboxes)? {
        Ok(count)
    } else {
        Ok(None)
    }
}

/// Sets what kind of film the roll is, or with `index` one frame of it. What
/// that changes takes effect with the next `scan_roll`.
#[tauri::command]
pub(crate) fn set_film(
    roll: State<'_, roll::RollState>,
    index: Option<usize>,
    film: Film,
    generation: u64,
) -> Result<(), String> {
    roll.set_film(generation, index, film)
}

#[tauri::command]
pub(crate) fn approve_frame(
    state: State<'_, roll::RollState>,
    index: usize,
    approved: bool,
    generation: u64,
) -> Result<(), String> {
    state.set_approved(generation, index, approved)
}

/// Inverse of `approve_frame`: un-marks a frame as approved without touching
/// `exported` (an operator un-approving a frame they already exported still
/// wants "export approved" to skip it next time unless they re-approve it).
/// `set_approved` already takes the bool both directions, so this is a thin
/// mirrored command rather than a new roll.rs setter.
#[tauri::command]
pub(crate) fn unapprove_frame(
    state: State<'_, roll::RollState>,
    index: usize,
    generation: u64,
) -> Result<(), String> {
    state.set_approved(generation, index, false)
}

/// The operator is looking at heal `rev` of image `id`. Any other heal by now
/// means this message is late, and a new one is on its way.
#[tauri::command]
pub(crate) fn heal_shown(
    roll: State<'_, roll::RollState>,
    images: State<'_, Mutex<Images>>,
    id: u64,
    rev: u64,
) -> Result<(), String> {
    let heal = images
        .lock()
        .map_err(|e| e.to_string())?
        .healed_provenance(id, rev);
    match heal {
        Some(heal) => roll.set_heal_seen(id, &heal),
        None => Ok(()),
    }
}

/// "Export anyway" for frames an export held back; the frontend then exports
/// again.
#[tauri::command]
pub(crate) fn accept_held_heals(
    roll: State<'_, roll::RollState>,
    indices: Vec<usize>,
    generation: u64,
) -> Result<(), String> {
    roll.accept_held(generation, &indices)
}

#[tauri::command]
pub(crate) fn set_frame_strokes(
    roll: State<'_, roll::RollState>,
    index: usize,
    strokes: Vec<masks::Stroke>,
    redo_strokes: Vec<masks::Stroke>,
    seq: u64,
    generation: u64,
) -> Result<(), String> {
    masks::validate_strokes(&strokes)?;
    masks::validate_strokes(&redo_strokes)?;
    roll.set_strokes(generation, index, seq, strokes, redo_strokes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tauri::Manager;

    #[test]
    fn leaving_a_roll_stops_its_running_job() {
        // A heal takes minutes, and the one worker cannot start on the next
        // roll until it is over.
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.png"), b"x").unwrap();
        let app = tauri::test::mock_app();
        app.manage(roll::RollState::default());
        app.manage(Mutex::new(Images::default()));
        app.manage(jobs::JobQueue::default());
        let queue = app.state::<jobs::JobQueue>();
        let path = dir.path().display().to_string();
        let open = || open_roll(app.state(), app.state(), app.state(), path.clone()).unwrap();
        let running = |generation| jobs::Job {
            kind: jobs::JobKind::Heal,
            index: 0,
            generation,
        };

        queue.begin_job(running(open().generation));
        assert!(!queue.cancel_requested());
        let next = open().generation;
        assert!(queue.cancel_requested(), "opening a roll must cancel");

        queue.begin_job(running(next));
        close_roll(app.state(), app.state(), app.state()).unwrap();
        assert!(queue.cancel_requested(), "closing the roll must cancel");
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
}
