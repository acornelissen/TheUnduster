//! The single background worker that drains the job queue, and the commands
//! that feed and cancel it.

use std::ops::ControlFlow;
use std::sync::Mutex;

use tauri::{Emitter, Manager, State};

use crate::activation::{decode_and_insert, make_room};
use crate::cache::SourceStamp;
use crate::export_commands::hex;
use crate::heal_pipeline::{
    detect_probs, ensure_healed, CachePaths, Healed, Origin, SourceFrame, Step,
};
use crate::image_commands::{DetectProgress, HealProgress};
use crate::images::{self, build_prob_pyramid_u8, Images};
use crate::scan::RollProgress;
use crate::{detect, emit_tiles_revised, export, jobs, models, roll, stamp_or_skip};

/// One background job's identity; the payload for the `job-queued`,
/// `job-started`, and `job-done` events. `generation` is the roll generation
/// the job was enqueued against (`job.generation`), so a listener can drop
/// events belonging to a roll that has since been swapped out -- closing the
/// same-index-across-roll-swap race at the event layer, not just the
/// registry-write layer.
#[derive(serde::Serialize, Clone)]
pub(crate) struct JobEvent {
    pub(crate) index: usize,
    pub(crate) kind: jobs::JobKind,
    pub(crate) generation: u64,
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

/// The frame was not written: its heal has to be looked at first.
#[derive(serde::Serialize, Clone)]
struct ExportHeld {
    index: usize,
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
fn healing_engine<R: tauri::Runtime>(app: &tauri::AppHandle<R>) -> &'static str {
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
struct JobFlagGuard<R: tauri::Runtime>(tauri::AppHandle<R>);

impl<R: tauri::Runtime> Drop for JobFlagGuard<R> {
    fn drop(&mut self) {
        self.0.state::<jobs::JobQueue>().clear_running();
    }
}

/// Clears the job queue's eviction pin when dropped, so an early `?` in a
/// job body can never leave a stale pin shielding a long-gone frame from
/// eviction.
struct PinGuard<R: tauri::Runtime>(tauri::AppHandle<R>);

impl<R: tauri::Runtime> Drop for PinGuard<R> {
    fn drop(&mut self) {
        let _ = self.0.state::<jobs::JobQueue>().pin(None);
    }
}

/// Cooperative abort check-in for the running job, passed on by every
/// progress callback: once per detected tile and once per healed defect.
fn cancel_check<R: tauri::Runtime>(app: &tauri::AppHandle<R>) -> ControlFlow<()> {
    if app.state::<jobs::JobQueue>().cancel_requested() {
        return ControlFlow::Break(());
    }
    ControlFlow::Continue(())
}

/// Forwards a detect or heal job's progress for the frame that was resident
/// as `id` when the job started, if any.
fn narrate<R: tauri::Runtime>(app: &tauri::AppHandle<R>, id: Option<u64>, step: Step) {
    let Some(id) = id else { return };
    match step {
        Step::Detected { done, total } => {
            let _ = app.emit("detect-progress", DetectProgress { id, done, total });
        }
        Step::Healed { done, total } => {
            let _ = app.emit("heal-progress", HealProgress { id, done, total });
        }
        Step::DetectStarted | Step::HealStarted => {}
    }
}

/// Puts a heal in the registry entry of the frame it was made for, if that
/// has one. The heal cache holds it already, for the next activation or
/// export, so a frame without an entry loses nothing.
fn land_heal<R: tauri::Runtime>(
    app: &tauri::AppHandle<R>,
    generation: u64,
    index: usize,
    healed: Healed,
    pyramid: fd_tiles::Pyramid,
    stamp: Option<SourceStamp>,
) -> Result<(), String> {
    let roll = app.state::<roll::RollState>();
    // Resolved now, not when the job started: the frame may have been
    // activated since.
    let current_id = roll.image_id(index)?;
    // Only while this job's generation is the live one -- see the Detect
    // arm's identical check.
    if generation != roll.generation() {
        return Ok(());
    }
    if let Some(id) = current_id {
        let (_, image, mask) = healed.parts;
        let images = app.state::<Mutex<Images>>();
        let mut images = images.lock().map_err(|e| e.to_string())?;
        // An export heals the file as it is now. If that was replaced since
        // the entry was decoded, before and after would not be one picture.
        if images.source_stamp(id) != stamp {
            return Ok(());
        }
        images.set_healed(id, image, pyramid, mask, healed.provenance);
        drop(images); // emitting reads the new revision from it
        emit_tiles_revised(app, id);
    }
    Ok(())
}

/// What became of one frame's export.
enum Exported {
    Written(export::ExportReport, Option<[u8; 32]>),
    /// Nobody has seen this heal; the pyramid is for showing it. None when it
    /// is in the registry already.
    Held(Option<(Healed, fd_tiles::Pyramid, Option<SourceStamp>)>),
}

/// Runs the fallible body of one background job. Split out so the worker
/// loop's done/error emission is a single match, mirroring the export
/// queue's per-frame outcome shape.
async fn run_job<R: tauri::Runtime>(
    app: &tauri::AppHandle<R>,
    generation: u64,
    job: jobs::Job,
) -> Result<(), String> {
    let index = job.index;
    let (path, file_name, inputs) = app.state::<roll::RollState>().export_frame_meta(index)?;
    let image_id = app.state::<roll::RollState>().image_id(index)?;
    let _ = app.emit(
        "job-started",
        JobEvent {
            index,
            kind: job.kind,
            generation,
        },
    );
    let roll_dir = path.parent().unwrap_or_else(|| std::path::Path::new(""));
    let cache_paths = CachePaths::of(roll_dir, &file_name);

    match job.kind {
        jobs::JobKind::Detect => {
            let images_state = app.state::<Mutex<Images>>();
            let models = models(app);
            // Pin before reading registry Arcs so eviction cannot pull the
            // entry out from under the job; the guard unpins on every exit.
            let mut _pin_guard = None;
            let mut resident = None;
            let mut level_dims = None;
            if let Some(id) = image_id {
                app.state::<jobs::JobQueue>().pin(Some(id))?;
                _pin_guard = Some(PinGuard(app.clone()));
                let images = images_state.lock().map_err(|e| e.to_string())?;
                if models
                    .detector
                    .key(inputs.film)
                    .is_some_and(|key| images.probs_from(id, &key).is_some())
                {
                    return Ok(()); // resident and already detected: nothing to do
                }
                level_dims = images.level_dims(id);
                resident = SourceFrame::resident(&images, id); // None: stale id
            }
            // Captured before `resident` is consumed below: progress
            // narration keys off the id resident at job start, mirroring the
            // Heal arm's `resident_id` -- a frame that goes
            // non-resident-to-resident mid-job (late activation) simply gets
            // no detect-progress narration, the same trade-off heal makes.
            let resident_id = resident.as_ref().and_then(|frame| frame.resident);
            let cache_path = cache_paths.probs;
            let app_for_progress = app.clone();
            let (probs, key, stamp, pyramid, marks) =
                tauri::async_runtime::spawn_blocking(move || {
                    let frame = match resident {
                        Some(frame) => frame,
                        None => SourceFrame::decode(&path)?,
                    };
                    // A valid cache entry for the current detector replaces the
                    // (seconds-long) model run: a detect job means detection is
                    // wanted, not necessarily recomputed.
                    let (probs, key) = detect_probs(
                        &models,
                        &frame,
                        inputs.film,
                        Some(&cache_path),
                        &mut |step| {
                            narrate(&app_for_progress, resident_id, step);
                            cancel_check(&app_for_progress)
                        },
                    )?;
                    // Read after the detection; see scan_once.
                    let filter = app_for_progress
                        .state::<roll::RollState>()
                        .mark_filter(generation, index)?;
                    let marks = images::components_from_probs(
                        &probs,
                        frame.image.width,
                        frame.image.height,
                        filter,
                    );
                    let pyramid = level_dims.map(|dims| build_prob_pyramid_u8(&probs, &dims));
                    Ok::<_, String>((probs, key, frame.stamp, pyramid, marks))
                })
                .await
                .map_err(|e| e.to_string())??;
            // Re-resolve the resident id AFTER compute, not before: the frame
            // may have gone from non-resident to resident (the operator
            // activated it mid-job) since `image_id` was read at job start.
            // A pyramid built now still validates against whichever id is
            // current; `set_probs_built` rejects it otherwise.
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
                    let mut images = images_state.lock().map_err(|e| e.to_string())?;
                    // Opening a frame decodes it again when its file was
                    // replaced, and the marks of the old scan would then
                    // decide what heals in the new one. An error, not
                    // silence: the frame on screen is still undetected.
                    if images.image(id).is_some() && images.source_stamp(id) != stamp {
                        return Err("the scan was replaced while it was being checked; \
                                    detect it again"
                            .to_string());
                    }
                    if !app
                        .state::<roll::RollState>()
                        .takes_detection(index, &key)?
                    {
                        return Err("the dust detector or the film type changed \
                                    meanwhile; detect it again"
                            .to_string());
                    }
                    // A frame closed mid-job is benign for a background detect:
                    // the sidecar result below still lands.
                    images.set_probs_built(id, probs, pyramid, key);
                    drop(images); // emitting reads the new revision from it
                    emit_tiles_revised(app, id);
                }
            }
            let (count, bboxes) = (marks.total, marks.bboxes());
            app.state::<roll::RollState>().record_scan_result(
                generation,
                index,
                Some(count),
                Some(bboxes.clone()),
                stamp.map(|stamp| roll::CountSource::new(&key, stamp)),
            )?;
            // The existing scan event shape, so the filmstrip count/rings
            // update exactly like a roll scan.
            let _ = app.emit(
                "roll-progress",
                RollProgress {
                    index,
                    count: Some(count),
                    bboxes: Some(bboxes),
                    generation,
                },
            );
            Ok(())
        }
        jobs::JobKind::Heal => {
            let images_state = app.state::<Mutex<Images>>();
            // Pin before reading registry Arcs; see the detect arm.
            let mut _pin_guard = None;
            let mut resident = None;
            if let Some(id) = image_id {
                app.state::<jobs::JobQueue>().pin(Some(id))?;
                _pin_guard = Some(PinGuard(app.clone()));
                let images = images_state.lock().map_err(|e| e.to_string())?;
                resident = SourceFrame::resident(&images, id); // None: stale id
            }
            // Per-defect progress only for a resident frame: the display
            // contract keys heal-progress off a live image id (the
            // current-frame status line).
            let resident_id = resident.as_ref().and_then(|frame| frame.resident);
            let app_for_task = app.clone();
            let healed = tauri::async_runtime::spawn_blocking(move || {
                let app = app_for_task;
                let frame = match resident {
                    Some(frame) => frame,
                    None => SourceFrame::decode(&path)?,
                };
                let healed = ensure_healed(
                    &app.state::<Mutex<Images>>(),
                    &models(&app),
                    &frame,
                    &inputs,
                    Some(&cache_paths),
                    &mut |step| {
                        narrate(&app, resident_id, step);
                        cancel_check(&app)
                    },
                )?;
                if healed.origin == Origin::Registry {
                    return Ok::<_, String>(None); // on screen already
                }
                // Built even when no entry was resident at the start: the
                // write target is resolved after this returns, and the frame
                // may have been activated mid-job.
                let pyramid = fd_tiles::Pyramid::build(&healed.parts.1);
                Ok(Some((healed, pyramid, frame.stamp)))
            })
            .await
            .map_err(|e| e.to_string())??;
            let Some((healed, pyramid, stamp)) = healed else {
                return Ok(());
            };
            land_heal(app, generation, index, healed, pyramid, stamp)?;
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
            // Prefer the registry's pixels (the operator reviewed them), but
            // only while they are the file's: its stamp is read fresh, so a
            // source overwritten since activation is decoded and healed anew.
            // If it cannot be read at all, the resident pixels are the only
            // version there is.
            let current_stamp = stamp_or_skip(&path);
            // Pin before reading the Arcs so eviction cannot pull the entry
            // out from under the export; the guard unpins on every exit.
            let mut _pin_guard = None;
            let mut resident = None;
            if let Some(id) = image_id {
                app.state::<jobs::JobQueue>().pin(Some(id))?;
                _pin_guard = Some(PinGuard(app.clone()));
                let images_state = app.state::<Mutex<Images>>();
                let images = images_state.lock().map_err(|e| e.to_string())?;
                resident = SourceFrame::resident(&images, id)
                    .filter(|frame| current_stamp.is_none() || frame.stamp == current_stamp);
            }
            let app_for_task = app.clone();
            let exported = tauri::async_runtime::spawn_blocking(move || {
                let app = app_for_task;
                let stage = |stage: &'static str| {
                    let _ = app.emit(
                        "export-frame-stage",
                        ExportFrameStage {
                            index,
                            stage,
                            generation,
                        },
                    );
                };
                let frame = match resident {
                    Some(frame) => frame,
                    None => SourceFrame::decode(&path)?,
                };
                if cancel_check(&app).is_break() {
                    return Err("export cancelled".to_string());
                }
                let healed = ensure_healed(
                    &app.state::<Mutex<Images>>(),
                    &models(&app),
                    &frame,
                    &inputs,
                    Some(&cache_paths),
                    &mut |step| {
                        match step {
                            Step::DetectStarted => stage("detecting"),
                            Step::Detected { .. } => {} // the stage marker covers it
                            Step::HealStarted => stage("healing"),
                            Step::Healed { done, total } => {
                                let _ = app.emit(
                                    "export-heal-progress",
                                    ExportHealProgress {
                                        index,
                                        done,
                                        total,
                                        generation,
                                    },
                                );
                            }
                        }
                        cancel_check(&app)
                    },
                )?;
                // Last check-in before the file write, which is never
                // interrupted: a cancelled export leaves no partial file
                // because it never starts writing.
                if cancel_check(&app).is_break() {
                    return Err("export cancelled".to_string());
                }
                // A heal that changes nothing has nothing to look at, except
                // that another detector found something here when the frame
                // was approved. One without provenance (a drive that keeps no
                // file times) can never be recorded as seen, so holding it
                // would hold it forever.
                let changes_something = healed.parts.2.iter().any(|&healed| healed);
                let roll = app.state::<roll::RollState>();
                let worth_a_look = changes_something || roll.look_again(index)?;
                if let Some(heal) = healed.provenance.filter(|_| worth_a_look) {
                    if roll.hold_unless_seen(generation, index, &heal)? {
                        let to_show = (healed.origin != Origin::Registry).then(|| {
                            let pyramid = fd_tiles::Pyramid::build(&healed.parts.1);
                            (healed, pyramid, frame.stamp)
                        });
                        return Ok(Exported::Held(to_show));
                    }
                }
                stage("writing");
                let (original, image, mask) = &healed.parts;
                let report =
                    export::export_healed(original, image, mask, &dest, &sources, replace)?;
                Ok(Exported::Written(report, healed.provenance))
            })
            .await
            .map_err(|e| e.to_string())??;
            let (report, provenance) = match exported {
                Exported::Written(report, provenance) => (report, provenance),
                Exported::Held(to_show) => {
                    // Said first: a viewer that is showing this frame healed
                    // reports the new heal as seen as soon as it lands.
                    let _ = app.emit("export-held", ExportHeld { index, generation });
                    if let Some((healed, pyramid, stamp)) = to_show {
                        land_heal(app, generation, index, healed, pyramid, stamp)?;
                    }
                    return Ok(());
                }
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
            // The operator can page on faster than frames decode; one they
            // have left behind would only push out something useful.
            if let Some(current) = roll_state.current_index()? {
                if index.abs_diff(current) > 1 {
                    return Ok(());
                }
            }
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
            // Unpins on every exit past this point. The pin slot holds an
            // image id, so it cannot be taken before decode+insert produces
            // one; a concurrent make_room could in principle evict this
            // frame in the gap between the if-absent set above and this pin.
            // That is a wasted decode (the next visit re-decodes), never a
            // display problem: eviction only ever closes ids reached through
            // eviction_candidates, which excludes the current frame's
            // keep-window, and the displayed image's id is by definition
            // inside it.
            let _pin_guard = PinGuard(app.clone());
            make_room(app);
            Ok(())
        }
    }
}

#[tauri::command]
pub(crate) fn enqueue_job<R: tauri::Runtime>(
    app: tauri::AppHandle<R>,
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
    // Said first: a worker that is already draining can start, and even
    // finish, the job before this thread gets to its next line, and a
    // "queued" that arrives last would stay on show.
    let _ = app.emit(
        "job-queued",
        JobEvent {
            index,
            kind,
            generation,
        },
    );
    queue.enqueue(
        jobs::Job {
            kind,
            index,
            generation,
        },
        front,
    )?;
    spawn_worker_if_idle(&app, generation);
    Ok(())
}

/// Returns the pending queue in order (front first), without draining it.
/// Backs the queue panel's poll-on-open-and-events refresh.
#[tauri::command]
pub(crate) fn queue_snapshot(queue: State<'_, jobs::JobQueue>) -> Result<Vec<jobs::Job>, String> {
    queue.snapshot()
}

/// Cancels one job: removed outright if it is still queued (job-cancelled
/// emitted immediately), or flagged for cooperative abort if it is the one
/// running (the worker emits job-cancelled once the job actually stops --
/// the frontend shows "cancelling" until then). The job identity is built
/// against the CURRENT generation: the queue panel only shows current-roll
/// jobs, and a stale-generation straggler is already discarded by the
/// worker's top-of-loop check.
#[tauri::command]
pub(crate) fn cancel_job(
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
pub(crate) fn cancel_all_jobs(
    app: tauri::AppHandle,
    queue: State<'_, jobs::JobQueue>,
) -> Result<(), String> {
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

/// Claims the worker flag and spawns the drain loop if no worker is
/// running. `spawn_generation` is the roll generation at the caller's
/// enqueue time; see the comment inside for why the terminal queue-idle
/// must carry it rather than a generation read at emit time.
pub(crate) fn spawn_worker_if_idle<R: tauri::Runtime>(
    app: &tauri::AppHandle<R>,
    spawn_generation: u64,
) {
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
                // begin_job records this job as the cancel target (and clears
                // any request left over from the previous job); the flag is
                // read back BEFORE end_job clears it, so "did the operator
                // ask this job to stop" survives into the emit decision.
                app_for_task.state::<jobs::JobQueue>().begin_job(job);
                // Per-job check, not a snapshot-at-drain-start break: the
                // drain loop pops before it can know whether the job belongs
                // to the roll open when the worker started or a roll swapped
                // in since. A stale-roll job is silently discarded (its
                // siblings were already cleared from the queue by the roll
                // swap; this only catches the one straggler popped
                // mid-swap) while a job tagged with the CURRENT generation
                // always runs, regardless of when this worker began
                // draining. After begin_job on purpose: a swap bumps the
                // generation and then cancels the running job, so it either
                // finds this job recorded or is seen by this check.
                if job.generation != app_for_task.state::<roll::RollState>().generation() {
                    app_for_task.state::<jobs::JobQueue>().end_job();
                    continue;
                }
                let generation = job.generation;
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
