//! Commands on the open roll: open and close, per-frame decisions, and the
//! healed-badge probes.

use std::sync::Mutex;

use tauri::State;

use crate::image_commands::{compute_components, HEAL_DILATE_RADIUS};
use crate::images::Images;
use crate::{cache, detect, jobs, masks, roll, stamp_or_skip};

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
pub(crate) fn heal_cached(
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
pub(crate) async fn healed_cached_all(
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

#[tauri::command]
pub(crate) fn open_roll(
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
pub(crate) async fn set_frame_threshold(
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
pub(crate) fn approve_frame(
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
pub(crate) fn unapprove_frame(
    state: State<'_, roll::RollState>,
    index: usize,
) -> Result<(), String> {
    state.set_approved(index, false)
}

#[tauri::command]
pub(crate) fn set_frame_strokes(
    roll: State<'_, roll::RollState>,
    index: usize,
    strokes: Vec<masks::Stroke>,
    redo_strokes: Vec<masks::Stroke>,
) -> Result<(), String> {
    masks::validate_strokes(&strokes)?;
    masks::validate_strokes(&redo_strokes)?;
    roll.set_strokes(index, strokes, redo_strokes)
}

#[cfg(test)]
mod tests {
    use super::*;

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
