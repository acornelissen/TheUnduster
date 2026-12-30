//! The background roll scan: thumbnails first, then detections.

use std::ops::ControlFlow;
use std::sync::atomic::Ordering;

use tauri::{Emitter, Manager, State};

use crate::heal_pipeline::{detect_probs, SourceFrame};
use crate::{cache, images, models, roll, stamp_or_skip};

/// Fixed threshold for the background queue's stored bboxes/count. The
/// operator's per-frame sensitivity slider (Task 2's `set_frame_threshold`)
/// only affects live overlay/z-navigation on the activated frame; the queue
/// runs once per roll at a stable threshold so counts are comparable across
/// frames regardless of what the operator was looking at when the queue
/// reached them.
pub(crate) const SCAN_THRESHOLD: f32 = 0.5;

#[derive(serde::Serialize, Clone)]
pub(crate) struct RollProgress {
    pub(crate) index: usize,
    pub(crate) count: Option<usize>,
    /// The scan's defect boxes ride along so the viewer can draw ring
    /// markers for the active frame immediately; without them the frontend
    /// only learns bboxes when a roll is (re)opened from its sidecar.
    pub(crate) bboxes: Option<Vec<[u32; 4]>>,
    pub(crate) generation: u64,
}

#[derive(serde::Serialize, Clone)]
struct RollFrameError {
    index: usize,
    message: String,
    generation: u64,
}

/// Emitted as soon as a frame's thumbnail exists on disk, well before its
/// (slow) detection finishes, so the filmstrip can show previews early.
#[derive(serde::Serialize, Clone)]
struct RollThumb {
    index: usize,
    generation: u64,
}

/// One pass over the roll is finished.
#[derive(serde::Serialize, Clone)]
struct RollDone {
    generation: u64,
    /// Why no frame was checked for dust, when none could be. Said once here
    /// rather than once per frame.
    detector_problem: Option<String>,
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
pub(crate) fn scan_roll(
    app: tauri::AppHandle,
    roll: State<'_, roll::RollState>,
) -> Result<(), String> {
    if roll
        .scanning
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return Ok(()); // already running; idempotent from the caller's view
    }
    // The flag is set; if the lookup fails (no roll open) it must be cleared
    // here, since the task carrying the drop guard never spawns.
    let plan = match roll.scan_plan(models(&app).detector.hash()) {
        Ok(plan) => plan,
        Err(e) => {
            roll.clear_scanning();
            return Err(e);
        }
    };
    tauri::async_runtime::spawn(async move {
        let _scan_flag_guard = ScanFlagGuard(app.clone());
        // Bounded re-arm loop, closing the lost-wakeup window between the
        // final frame of a drain and the scanning flag actually clearing: if
        // `open_roll` swaps in roll B while roll A's scan is still draining,
        // B's own `scan_roll` call sees `scanning == true`, returns its
        // idempotent Ok, and never scans -- unless this task notices the new
        // roll after it finishes A's and re-arms itself. Capped at 3 re-arms
        // against a pathological caller that keeps swapping rolls faster
        // than a single re-arm can drain.
        const MAX_REARMS: u32 = 3;
        let mut plan = plan;
        for rearm in 0..=MAX_REARMS {
            scan_once(&app, &plan).await;

            // Clear-then-recheck handshake, mirroring the job worker's. Clear
            // the flag before looking at the roll again, so any open_roll that
            // lands after this clear is guaranteed to observe scanning == false
            // rather than finding the flag held and returning its idempotent Ok
            // without scanning.
            let roll_state = app.state::<roll::RollState>();
            roll_state.clear_scanning();

            if rearm == MAX_REARMS {
                #[cfg(debug_assertions)]
                eprintln!("[scan] re-arm cap ({MAX_REARMS}) reached; not re-arming further");
                break;
            }
            // Only for a roll swapped in meanwhile. The same roll was just
            // scanned: what is still listed failed, or could not be cached
            // (a read-only folder), and would only do so again. A new roll
            // goes round even with nothing to scan: its own scan_roll call
            // was turned away, so its roll-done has to come from here.
            let next = match roll_state.scan_plan(models(&app).detector.hash()) {
                Ok(next) if next.generation != plan.generation => next,
                _ => break,
            };
            // Only one of this task's re-arm and a racing scan_roll's own
            // compare_exchange may win the flag back. On loss, the racing call
            // already spawned (or is about to spawn) its own task that will
            // scan the new roll itself, so this task must not also proceed.
            if roll_state
                .scanning
                .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
                .is_err()
            {
                break;
            }
            plan = next;
        }
    });
    Ok(())
}

/// Two passes over the plan: thumbnails first (cheap, seconds each) so the
/// filmstrip fills in immediately, then detections (slow, ~9s each) trickle
/// in behind them.
///
/// `RollState::open` and `close` bump the generation, so a roll replaced or
/// torn down mid-scan shows as a mismatch with the plan's. Every frame checks
/// it before starting and again before reporting: a stale scan stops, rather
/// than writing into the old folder or naming the new roll's frames.
async fn scan_once(app: &tauri::AppHandle, plan: &roll::ScanPlan) {
    let roll_state = app.state::<roll::RollState>();
    let generation = plan.generation;
    let replaced = || app.state::<roll::RollState>().generation() != generation;
    let report_error = |index, message| {
        let _ = app.emit(
            "roll-frame-error",
            RollFrameError {
                index,
                message,
                generation,
            },
        );
    };
    // A frame that does not decode has no pixels to detect on either.
    let mut undecodable = std::collections::HashSet::new();

    // Pass 1: thumbnails.
    for (index, file_name) in &plan.frames {
        if replaced() {
            break;
        }
        let index = *index;
        let path = plan.dir.join(file_name);
        // Thumbnails are keyed by file name, not index (see
        // `roll::thumb_path`), so indices that shift across sessions
        // never pair a frame with another image's stale thumbnail.
        let thumb_path = roll::thumb_path(&plan.dir, file_name);
        // The scan this frame was last detected on is not the one here now,
        // so neither is the thumbnail's.
        let source_replaced = cache::probs_cache_key(&roll::probs_cache_path(&plan.dir, file_name))
            .is_some_and(|(_, made_from)| Some(made_from) != stamp_or_skip(&path));
        if thumb_path.exists() && !source_replaced {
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
            let thumb =
                roll::write_thumbnail(&coarsest.rgba, coarsest.width, coarsest.height, &thumb_path);
            Ok::<_, String>(thumb)
            // `prepared` (pyramid + decoded pixels) drops here; pass 2
            // decodes its own copy so at most one frame's pixels are
            // resident at a time across the whole scan.
        })
        .await
        .map_err(|e| e.to_string())
        .and_then(|r| r);
        if replaced() {
            break;
        }

        match staged {
            Ok(Ok(())) => {
                let _ = app.emit("roll-thumb", RollThumb { index, generation });
            }
            // Decode succeeded but the thumbnail write failed: the frame
            // still has pixels, so it still detects in pass 2.
            Ok(Err(e)) => report_error(index, format!("thumbnail: {e}")),
            Err(message) => {
                let _ = roll_state.record_scan_result(generation, index, None, None);
                report_error(index, message);
                undecodable.insert(index);
            }
        }
    }

    // Pass 2: detections.
    let models = models(app);
    let detector_problem = models
        .detector_problem()
        .filter(|_| !plan.frames.is_empty());
    for (index, file_name) in &plan.frames {
        if detector_problem.is_some() || replaced() {
            break;
        }
        let index = *index;
        if undecodable.contains(&index) {
            continue;
        }
        #[cfg(debug_assertions)]
        eprintln!("[queue] frame {index} detect starting");
        // No pyramid here (ff90566's export-queue shape): this pass only
        // ever reads the decoded pixels for detection, so building the
        // multi-resolution display pyramid would just waste memory/CPU.
        let models = models.clone();
        let path = plan.dir.join(file_name);
        let cache_path = roll::probs_cache_path(&plan.dir, file_name);
        let app_for_task = app.clone();
        let outcome = tauri::async_runtime::spawn_blocking(move || {
            let frame = SourceFrame::decode(&path)?;
            let (probs, _) = detect_probs(&models, &frame, Some(&cache_path), &mut |_| {
                // The next roll waits for the detector; stop at the next tile.
                if app_for_task.state::<roll::RollState>().generation() != generation {
                    return ControlFlow::Break(());
                }
                ControlFlow::Continue(())
            })?;
            let bboxes = images::components_from_probs(
                &probs,
                frame.image.width,
                frame.image.height,
                SCAN_THRESHOLD,
            );
            Ok::<_, String>(bboxes)
            // `frame` (the full-res pixels) drops here, before the task
            // moves to the next frame.
        })
        .await
        .map_err(|e| e.to_string())
        .and_then(|r| r);
        if replaced() {
            break;
        }

        match outcome {
            Ok(bboxes) => {
                let count = bboxes.len();
                let _ = roll_state.record_scan_result(
                    generation,
                    index,
                    Some(count),
                    Some(bboxes.clone()),
                );
                let _ = app.emit(
                    "roll-progress",
                    RollProgress {
                        index,
                        count: Some(count),
                        bboxes: Some(bboxes),
                        generation,
                    },
                );
            }
            Err(message) => {
                let _ = roll_state.record_scan_result(generation, index, None, None);
                report_error(index, message);
            }
        }
    }
    let _ = app.emit(
        "roll-done",
        RollDone {
            generation,
            detector_problem,
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detect;

    fn fixture_detector() -> std::path::PathBuf {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../engine/fixtures/tiny-detector.onnx")
    }

    fn planned(state: &roll::RollState, detector: Option<[u8; 32]>) -> Vec<usize> {
        let plan = state.scan_plan(detector).unwrap();
        plan.frames.into_iter().map(|(index, _)| index).collect()
    }

    #[test]
    fn scan_plan_lists_frames_the_current_detector_has_not_seen() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("a.png");
        std::fs::write(&source, b"x").unwrap();
        std::fs::write(dir.path().join("b.png"), b"x").unwrap();
        let state = roll::RollState::default();
        state.open(dir.path()).unwrap();
        state
            .record_scan_result(state.generation(), 0, Some(2), Some(vec![]))
            .unwrap();
        let (old, new) = ([7u8; 32], [8u8; 32]);
        // Frame 0 is counted but has no probs cache file: it backfills, so
        // both frames are queued (rolls scanned before the cache existed
        // must not silently never cache).
        assert_eq!(planned(&state, Some(old)), vec![0, 1]);
        // Once its probs cache exists, a counted frame leaves the queue.
        let cache_path = roll::probs_cache_path(dir.path(), "a.png");
        let write = |detector| {
            let stamp = cache::source_stamp(&source).unwrap();
            cache::write_probs(&cache_path, &[128u8], 1, 1, detector, &stamp).unwrap();
        };
        write(&old);
        assert_eq!(planned(&state, Some(old)), vec![1]);
        // Another detector was installed: its counts replace the old ones.
        assert_eq!(planned(&state, Some(new)), vec![0, 1]);
        // None is: the old counts are all there is.
        assert_eq!(planned(&state, None), vec![1]);
        // The scan itself was replaced.
        write(&new);
        assert_eq!(planned(&state, Some(new)), vec![1]);
        std::fs::write(&source, b"another scan").unwrap();
        assert_eq!(planned(&state, Some(new)), vec![0, 1]);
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
        assert_eq!(planned(&state, None), vec![0]); // B untouched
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
