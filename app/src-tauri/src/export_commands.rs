//! Export commands: the single open image, and enqueueing approved frames.

use std::sync::Mutex;

use tauri::{Emitter, Manager, State};

use crate::heal_pipeline::{HealInputs, Models, Origin};
use crate::image_commands::run_heal;
use crate::images::{Images, MarkFilter};
use crate::job_worker::{spawn_worker_if_idle, JobEvent};
use crate::{export, jobs, masks, models, roll, stamp_or_skip};

#[derive(serde::Serialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub(crate) enum SingleExport {
    Written {
        changed_pixels: usize,
        /// True when the heal on screen no longer matched the settings, so
        /// the frame was healed again before writing.
        rehealed: bool,
    },
    /// Nothing written: the operator has not seen the heal that would be,
    /// which is revision `rev` in the registry now. The frontend shows it,
    /// asks, and exports again with it as `seen`.
    Held { rev: u64 },
}

/// Exports the single open image. `threshold`, `min_area` and `strokes` are
/// its current inputs, which only the frontend holds in single-image mode; a
/// resident heal made from anything else is replaced by a fresh one, the same
/// rule the roll's Export job follows. `seen` is the revision of the last heal
/// the operator looked at or agreed to; a roll keeps that itself, see
/// `RollState::hold_unless_seen`.
#[tauri::command]
pub(crate) async fn export_frame<R: tauri::Runtime>(
    app: tauri::AppHandle<R>,
    id: u64,
    dest: String,
    threshold: f32,
    min_area: u32,
    strokes: Vec<masks::Stroke>,
    seen: Option<u64>,
) -> Result<SingleExport, String> {
    let images = app.state::<Mutex<Images>>();
    let dest = std::path::PathBuf::from(dest);
    let (source, meta) = {
        let images = images.lock().map_err(|e| e.to_string())?;
        images
            .source_path(id)
            .zip(images.metadata(id))
            .ok_or_else(|| format!("no image {id}"))?
    };
    let sources = [source];
    // Refuse before a heal that can take minutes, not only at the write.
    export::SourceScans::identify(&sources).ensure_not_source(&dest)?;
    let filter = MarkFilter {
        threshold,
        min_area,
    };
    let healed = run_heal(&app, id, filter, strokes).await?;
    // The same two exceptions as in the Export job.
    let changes_something = healed.parts.2.iter().any(|&healed| healed);
    if let Some(heal) = healed.provenance.filter(|_| changes_something) {
        let images = images.lock().map_err(|e| e.to_string())?;
        let seen_heal = seen.and_then(|rev| images.healed_provenance(id, rev));
        if seen_heal != Some(heal) {
            let revs = images.tile_revs(id).ok_or("the scan was closed")?;
            return Ok(SingleExport::Held { rev: revs.healed });
        }
    }
    let rehealed = healed.origin != Origin::Registry;
    let report = tauri::async_runtime::spawn_blocking(move || {
        let (original, healed, mask) = &healed.parts;
        // The save dialog already asked about an existing file.
        let replace = export::Replace::Confirmed;
        export::export_healed_with(original, healed, mask, &dest, &sources, replace, &meta)
    })
    .await
    .map_err(|e| e.to_string())??;
    Ok(SingleExport::Written {
        changed_pixels: report.changed_pixels,
        rehealed,
    })
}

pub(crate) fn hex(digest: &[u8; 32]) -> String {
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

/// The current heal provenance of one frame, hex-encoded for sidecar
/// storage and comparison -- the "would exporting this frame today produce
/// the same file as last time" key.
/// None when the source cannot be statted -- no stamp means no proof of
/// anything, so the caller must not skip.
fn export_provenance_hex(
    models: &Models,
    path: &std::path::Path,
    inputs: &HealInputs,
) -> Option<String> {
    let stamp = stamp_or_skip(path)?;
    Some(hex(&models.current_digest(inputs, &stamp)))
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
pub(crate) enum ExportEnqueueOutcome {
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
    /// Nothing queued: these files are the roll's own, made when a detector
    /// was installed. Without one the new files would have less repaired. The
    /// frontend asks and retries, as for `Conflicts`.
    WithoutDetector { files: Vec<String> },
}

#[tauri::command]
pub(crate) fn enqueue_exports<R: tauri::Runtime>(
    app: tauri::AppHandle<R>,
    roll: State<'_, roll::RollState>,
    queue: State<'_, jobs::JobQueue>,
    dest_dir: String,
    force: bool,
    replace: std::collections::HashSet<String>,
    format: fd_io::ExportFormat,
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
    let dest = roll::ExportDest {
        dir: dest_dir.into(),
        replace,
        format,
    };
    let path_for = |file_name: &str| dest.dir.join(dest.name_for(file_name));
    let sources = export::SourceScans::identify(&roll.source_paths(generation)?);
    // The roll's own folder also when no name is taken there: an export of a
    // JPEG scan as TIFF would come back as one more scan.
    if export::is_same_folder(&dest.dir, &roll_dir)
        || candidates
            .iter()
            .any(|c| sources.ensure_not_source(&path_for(&c.file_name)).is_err())
    {
        return Ok(ExportEnqueueOutcome::HoldsScans {
            subfolder: dest
                .dir
                .join(export::EXPORT_SUBFOLDER)
                .to_string_lossy()
                .into_owned(),
        });
    }
    // All of them, also those that turn out to be up to date: their files are
    // the ones that would be replaced.
    export::ensure_own_names(&dest, &candidates)?;
    let models = models(&app);
    let (up_to_date, to_export): (Vec<_>, Vec<_>) = candidates.into_iter().partition(|candidate| {
        let current = export_provenance_hex(
            &models,
            &roll_dir.join(&candidate.file_name),
            &candidate.inputs,
        );
        should_skip_export(
            force,
            candidate.exported,
            candidate.export_provenance.as_deref(),
            current.as_deref(),
            // Another format for JPEG scans is another name, so an export
            // made in the old one does not count.
            export::is_own_export(&path_for(&candidate.file_name), candidate.export_stamp),
        )
    });
    let files = export::unconfirmed_replacements(&dest, &to_export);
    if !files.is_empty() {
        return Ok(ExportEnqueueOutcome::Conflicts { files });
    }
    // A detector that is broken fails every heal, so it replaces nothing.
    if models.detector_error.is_none() {
        // No detector, or no film type to run it with: strokes alone heal.
        let strokes_only: Vec<_> = to_export
            .iter()
            .filter(|c| models.detector.key(c.inputs.film).is_none())
            .cloned()
            .collect();
        let files = export::poorer_replacements(&dest, &strokes_only);
        if !files.is_empty() {
            return Ok(ExportEnqueueOutcome::WithoutDetector { files });
        }
    }
    roll.set_export_dest(dest)?;
    for candidate in &to_export {
        // Said before queueing; see `enqueue_job`.
        let _ = app.emit(
            "job-queued",
            JobEvent {
                index: candidate.index,
                kind: jobs::JobKind::Export,
                generation,
            },
        );
        queue.enqueue(
            jobs::Job {
                kind: jobs::JobKind::Export,
                index: candidate.index,
                generation,
            },
            false, // back of queue: never jumps ahead of queued heals
        )?;
    }
    spawn_worker_if_idle(&app, generation);
    Ok(ExportEnqueueOutcome::Queued {
        queued: to_export.len(),
        skipped: up_to_date.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
