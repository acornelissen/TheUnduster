//! Export commands: the single open image, and enqueueing approved frames.

use std::sync::Mutex;

use tauri::{Emitter, Manager, State};

use crate::image_commands::{run_heal, HEAL_DILATE_RADIUS};
use crate::images::Images;
use crate::job_worker::{spawn_worker_if_idle, JobEvent};
use crate::{cache, detect, export, jobs, masks, roll, stamp_or_skip};

#[derive(serde::Serialize)]
pub(crate) struct SingleExport {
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
pub(crate) async fn export_frame(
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

/// The digest a heal made right now from these inputs would carry: what a
/// resident heal or a recorded export must match to count as current. Model
/// hashes are read as two separate observations rather than under
/// `with_inpainter_hashed`'s pairing lock: this digest keys a comparison,
/// not cache contents, and a model swap racing it only ever produces a
/// mismatch, i.e. a spare heal or re-export.
pub(crate) fn current_heal_digest(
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

pub(crate) fn hex(digest: &[u8; 32]) -> String {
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
}

#[tauri::command]
pub(crate) fn enqueue_exports(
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
