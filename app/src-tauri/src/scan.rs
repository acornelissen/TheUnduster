//! The background roll scan: thumbnails first, then detections.

use std::sync::atomic::Ordering;

use tauri::{Emitter, Manager, State};

use crate::images::{self, quantize_prob};
use crate::{cache, detect, roll, stamp_or_skip};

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
}

#[derive(serde::Serialize, Clone)]
struct RollFrameError {
    index: usize,
    message: String,
}

/// Emitted as soon as a frame's thumbnail exists on disk, well before its
/// (slow) detection finishes, so the filmstrip can show previews early.
#[derive(serde::Serialize, Clone)]
struct RollThumb {
    index: usize,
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
    detector: State<'_, detect::DetectorState>,
) -> Result<(), String> {
    if roll
        .scanning
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return Ok(()); // already running; idempotent from the caller's view
    }
    // The flag is set; if either lookup fails (no roll open) it must be
    // cleared here, since the task carrying the drop guard never spawns.
    let setup = roll.dir().and_then(|dir| Ok((dir, roll.frames_to_scan()?)));
    let (roll_dir, indices) = match setup {
        Ok(v) => v,
        Err(e) => {
            roll.clear_scanning();
            return Err(e);
        }
    };
    // RollState is managed (lives for the app's lifetime), so re-fetching the
    // `State` via `app.state()` inside the task avoids needing RollState to
    // be Clone or the borrowed `State` to outlive this function.
    let detector = detector.inner().clone();
    let app_for_task = app.clone();
    // Snapshot the generation this scan is running against. `RollState::open`
    // and `close` each bump it, so if the roll is replaced or torn down
    // mid-scan the loop below detects the mismatch and bails before touching
    // the (now wrong) roll_dir/sidecar -- see the generation check just
    // inside the loop for the actual enforcement point.
    let generation = roll.generation();
    tauri::async_runtime::spawn(async move {
        let _scan_flag_guard = ScanFlagGuard(app_for_task.clone());
        // Bounded re-arm loop, closing the lost-wakeup window between the
        // final frame of a drain and the scanning flag actually clearing: if
        // `open_roll` swaps in roll B while roll A's scan is still draining,
        // B's own `scan_roll` call sees `scanning == true`, returns its
        // idempotent Ok, and never scans -- unless this task notices the new
        // roll's frames after it finishes A's and re-arms itself. Capped at
        // 3 re-arms against a pathological caller that keeps swapping rolls
        // faster than a single re-arm can drain; each iteration still
        // re-resolves generation, indices, AND roll_dir fresh, since a
        // re-arm can hand this task an entirely different roll.
        const MAX_REARMS: u32 = 3;
        let mut generation = generation;
        let mut roll_dir = roll_dir;
        let mut indices = indices;
        let mut rearms = 0u32;
        'rearm: loop {
            // Two passes over the same index snapshot: thumbnails first (cheap,
            // seconds each) so the filmstrip fills in immediately, then
            // detections (slow, ~9s each) trickle in behind them. A frame whose
            // decode fails in pass 1 has no pixels to detect on, so its index is
            // recorded here and pass 2 skips it outright.
            let mut failed_indices: std::collections::HashSet<usize> =
                std::collections::HashSet::new();

            // Pass 1: thumbnails.
            for &index in &indices {
                let roll_state = app_for_task.state::<roll::RollState>();
                // Enforcement point: a roll swap/close bumped the generation
                // counter since this task spawned, so `roll_dir`/`indices`
                // (captured once, above) no longer describe the roll that's
                // open now. Stop rather than writing this frame's thumbnail
                // into the old roll's directory or its result into the new
                // roll's sidecar. `ScanFlagGuard` clears the scanning flag on
                // the way out, so a fresh scan of the new roll can start.
                if roll_state.generation() != generation {
                    break;
                }
                let path = match roll_state.frame_path(index) {
                    Ok(p) => p,
                    Err(e) => {
                        let _ = roll_state.record_scan_result(generation, index, None, None);
                        let _ = app_for_task
                            .emit("roll-frame-error", RollFrameError { index, message: e });
                        failed_indices.insert(index);
                        continue;
                    }
                };
                // Thumbnails are keyed by file name, not index (see
                // `roll::thumb_path`), so indices that shift across sessions
                // never pair a frame with another image's stale thumbnail.
                let file_name = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or_default()
                    .to_string();
                let thumb_path = roll::thumb_path(&roll_dir, &file_name);
                if thumb_path.exists() {
                    // Backfill run: this frame already has a thumbnail from an
                    // earlier scan, so there's nothing to decode here.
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
                    let thumb = roll::write_thumbnail(
                        &coarsest.rgba,
                        coarsest.width,
                        coarsest.height,
                        &thumb_path,
                    );
                    Ok::<_, String>(thumb)
                    // `prepared` (pyramid + decoded pixels) drops here; pass 2
                    // decodes its own copy so at most one frame's pixels are
                    // resident at a time across the whole scan.
                })
                .await
                .map_err(|e| e.to_string())
                .and_then(|r| r);

                match staged {
                    Ok(Ok(())) => {
                        let _ = app_for_task.emit("roll-thumb", RollThumb { index });
                    }
                    Ok(Err(e)) => {
                        // Decode succeeded but the thumbnail write failed: the
                        // frame still has pixels, so it still detects in pass 2.
                        let _ = app_for_task.emit(
                            "roll-frame-error",
                            RollFrameError {
                                index,
                                message: format!("thumbnail: {e}"),
                            },
                        );
                    }
                    Err(message) => {
                        // Decode itself failed: no pixels, so pass 2 can't
                        // detect on this frame either.
                        let _ = roll_state.record_scan_result(generation, index, None, None);
                        let _ = app_for_task
                            .emit("roll-frame-error", RollFrameError { index, message });
                        failed_indices.insert(index);
                    }
                }
            }

            // Pass 2: detections.
            for &index in &indices {
                if failed_indices.contains(&index) {
                    continue;
                }
                let roll_state = app_for_task.state::<roll::RollState>();
                if roll_state.generation() != generation {
                    break;
                }
                let path = match roll_state.frame_path(index) {
                    Ok(p) => p,
                    Err(e) => {
                        let _ = roll_state.record_scan_result(generation, index, None, None);
                        let _ = app_for_task
                            .emit("roll-frame-error", RollFrameError { index, message: e });
                        continue;
                    }
                };
                let file_name = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or_default()
                    .to_string();
                #[cfg(debug_assertions)]
                eprintln!("[queue] frame {index} detect starting");
                // No pyramid here (ff90566's export-queue shape): this pass only
                // ever reads the decoded pixels for detection, so building the
                // multi-resolution display pyramid would just waste memory/CPU.
                let detector = detector.clone();
                let cache_path = roll::probs_cache_path(&roll_dir, &file_name);
                let outcome = tauri::async_runtime::spawn_blocking(move || {
                    // Stamp BEFORE decoding (fail-safe direction: a source
                    // changed after the stat mismatches on the next read
                    // instead of pairing a fresh stamp with stale pixels).
                    let stamp = stamp_or_skip(&path);
                    let image = images::Images::decode_stage(&path)?;
                    // detect_hashed pairs the output with the hash of the model
                    // that produced it under one lock -- see its doc comment --
                    // so the cache write below can never record a different
                    // model's hash.
                    let (probs, hash) = detector.detect_hashed(&image)?;
                    // Quantize once at the fresh-detect boundary: the bbox
                    // computation and the cache write below both consume
                    // the same u8 bytes the registry would retain.
                    let probs: Vec<u8> = probs.iter().map(|&p| quantize_prob(p)).collect();
                    let bboxes = images::components_from_probs(
                        &probs,
                        image.width,
                        image.height,
                        SCAN_THRESHOLD,
                    );
                    // Cache write is sequential with detection here (milliseconds
                    // against a ~9s detect); failures eprintln in debug only,
                    // never fail the scan. A source stat failure skipped the
                    // stamp above, which skips this write outright.
                    if let Some(stamp) = stamp {
                        if let Err(_e) = cache::write_probs(
                            &cache_path,
                            &probs,
                            image.width,
                            image.height,
                            &hash,
                            &stamp,
                        ) {
                            #[cfg(debug_assertions)]
                            eprintln!("[queue] frame {index} probs cache write failed: {_e}");
                        }
                    }
                    Ok::<_, String>(bboxes)
                    // `image` (the full-res pixels) drops here, before the task
                    // moves to the next frame.
                })
                .await
                .map_err(|e| e.to_string())
                .and_then(|r| r);

                match outcome {
                    Ok(bboxes) => {
                        let count = bboxes.len();
                        let _ = roll_state.record_scan_result(
                            generation,
                            index,
                            Some(count),
                            Some(bboxes.clone()),
                        );
                        let _ = app_for_task.emit(
                            "roll-progress",
                            RollProgress {
                                index,
                                count: Some(count),
                                bboxes: Some(bboxes),
                            },
                        );
                    }
                    Err(message) => {
                        let _ = roll_state.record_scan_result(generation, index, None, None);
                        let _ = app_for_task
                            .emit("roll-frame-error", RollFrameError { index, message });
                        // Recorded for the re-arm recheck below, same as a
                        // pass-1 decode failure: a frame that just failed to
                        // detect must not re-arm the whole drain.
                        failed_indices.insert(index);
                    }
                }
            }
            // roll-done fires once per drain iteration, not once per task. That
            // matches the existing frontend contract (it sets scanDone = true on
            // receipt) and is harmless to repeat on a re-arm: the second receipt
            // is an idempotent no-op set, not a second "scan started" signal.
            let _ = app_for_task.emit("roll-done", ());

            // Clear-then-recheck handshake, mirroring the job worker's. Clear
            // the flag before re-resolving frames_to_scan, so any open_roll that
            // lands after this clear is guaranteed to observe scanning == false
            // rather than finding the flag held and returning its idempotent Ok
            // without scanning.
            let roll_state = app_for_task.state::<roll::RollState>();
            roll_state.clear_scanning();

            if rearms >= MAX_REARMS {
                #[cfg(debug_assertions)]
                eprintln!("[scan] re-arm cap ({MAX_REARMS}) reached; not re-arming further");
                break 'rearm;
            }

            // Re-resolve under the CURRENT generation -- not the one this
            // iteration started with. If open_roll swapped in a different roll
            // while the drain above was running, frames_to_scan() and dir() now
            // describe that new roll, which is exactly the case this loop
            // exists to catch: without it, the new roll's own scan_roll call
            // would have seen scanning == true, returned Ok, and never scanned.
            let next_generation = roll_state.generation();
            let setup = roll_state
                .dir()
                .and_then(|dir| Ok((dir, roll_state.frames_to_scan()?)));
            let (next_roll_dir, mut next_indices) = match setup {
                Ok(v) => v,
                Err(_) => break 'rearm, // no roll open (or lookup failed): nothing to re-arm for
            };
            // Frames that just failed (decode or detect) stay unscanned in
            // the sidecar, so frames_to_scan re-lists them -- and re-arming
            // for them alone would re-drain the roll up to the cap for one
            // undecodable file, duplicating its error toast each time and
            // burning the re-arm budget meant for swap races. Only valid
            // against the SAME roll: a new generation's indices are
            // different frames that merely reuse the index space.
            if next_generation == generation {
                next_indices.retain(|i| !failed_indices.contains(i));
            }
            if next_indices.is_empty() {
                break 'rearm;
            }

            // Only one of this task's re-arm and a racing scan_roll's own
            // compare_exchange may win the flag back. On loss, the racing call
            // already spawned (or is about to spawn) its own task that will
            // scan next_indices itself, so this task must not also proceed.
            if roll_state
                .scanning
                .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
                .is_err()
            {
                break 'rearm;
            }

            generation = next_generation;
            roll_dir = next_roll_dir;
            indices = next_indices;
            rearms += 1;
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_detector() -> std::path::PathBuf {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../engine/fixtures/tiny-detector.onnx")
    }

    #[test]
    fn frames_to_scan_lists_uncounted_and_uncached_frames() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.png"), b"x").unwrap();
        std::fs::write(dir.path().join("b.png"), b"x").unwrap();
        let state = roll::RollState::default();
        state.open(dir.path()).unwrap();
        state
            .record_scan_result(state.generation(), 0, Some(2), Some(vec![]))
            .unwrap();
        // Frame 0 is counted but has no probs cache file: it backfills, so
        // both frames are queued (rolls scanned before the cache existed
        // must not silently never cache).
        assert_eq!(state.frames_to_scan().unwrap(), vec![0, 1]);
        // Once its probs cache exists, a counted frame leaves the queue.
        let cache_path = roll::probs_cache_path(dir.path(), "a.png");
        let stamp = crate::cache::source_stamp(&dir.path().join("a.png")).unwrap();
        crate::cache::write_probs(&cache_path, &[128u8], 1, 1, &[7u8; 32], &stamp).unwrap();
        assert_eq!(state.frames_to_scan().unwrap(), vec![1]);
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
        assert_eq!(state.frames_to_scan().unwrap(), vec![0]); // B untouched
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
