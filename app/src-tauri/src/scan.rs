//! The background roll scan: thumbnails first, then detections.

use std::ops::ControlFlow;
use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::Mutex;

use tauri::{Emitter, Manager, State};

use crate::detect::DetectorId;
use crate::heal_pipeline::{detect_probs, SourceFrame};
use crate::images::Images;
use crate::{cache, emit_tiles_revised, images, models, roll};

#[derive(serde::Serialize, Clone)]
pub(crate) struct RollProgress {
    pub(crate) index: usize,
    pub(crate) count: Option<usize>,
    /// The scan's defect boxes ride along so the viewer can draw ring
    /// markers for the active frame immediately; without them the frontend
    /// only learns bboxes when a roll is (re)opened from its sidecar.
    pub(crate) bboxes: Option<Vec<[u32; 4]>>,
    /// The first detection of a frame decides this, see `count_marks`.
    pub(crate) min_area: u32,
    pub(crate) generation: u64,
}

/// Counts the marks of a frame that was just detected, by its own filter. The
/// first time that filter gets its smallest mark here, now that there is
/// something to base it on.
pub(crate) fn count_marks(
    roll: &roll::RollState,
    generation: u64,
    index: usize,
    probs: &[u8],
    width: u32,
    height: u32,
) -> Result<(images::MarkList, u32), String> {
    // Read after the detection, which takes seconds in which the operator can
    // move the slider.
    let threshold = roll.mark_filter(generation, index)?.threshold;
    let start = images::starting_min_area(probs, width, height, threshold);
    let filter = roll.start_min_area(generation, index, start)?;
    let marks = images::components_from_probs(probs, width, height, filter);
    Ok((marks, filter.min_area))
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

/// These frames go by another detection now: whatever was known about their
/// marks is out of date.
#[derive(serde::Serialize, Clone)]
struct RollRevised {
    generation: u64,
    frames: Vec<roll::FrameRevision>,
}

/// One pass over the roll is finished.
#[derive(serde::Serialize, Clone)]
struct RollDone {
    generation: u64,
    /// Why no frame was checked for dust, when the detector is broken. Said
    /// once here rather than once per frame. None is not an error: the window
    /// offers the download.
    detector_problem: Option<String>,
}

/// Clears the roll-scan flag when dropped, including on unwind, so a panic
/// anywhere in the `scan_roll` queue task (outer async body, not just the
/// `spawn_blocking` closures) can never wedge scanning permanently.
struct ScanFlagGuard<R: tauri::Runtime>(tauri::AppHandle<R>);

impl<R: tauri::Runtime> Drop for ScanFlagGuard<R> {
    fn drop(&mut self) {
        self.0.state::<roll::RollState>().clear_scanning();
    }
}

/// Brings the open roll in line with the loaded detector, before anything is
/// detected with it.
fn adopt_detector<R: tauri::Runtime>(
    app: &tauri::AppHandle<R>,
    detector: &DetectorId,
) -> Result<(), String> {
    let roll = app.state::<roll::RollState>();
    let (generation, frames, save) = roll.adopt_detector(detector)?;
    if frames.is_empty() {
        return Ok(());
    }
    // Only now: a detection that lands after this has asked the roll first.
    for frame in &frames {
        let Some(id) = frame.image_id else { continue };
        let images = app.state::<Mutex<Images>>();
        let forgotten = images
            .lock()
            .map_err(|e| e.to_string())?
            .forget_other_probs(id, &frame.key);
        if forgotten {
            emit_tiles_revised(app, id);
        }
    }
    // A roll on a read-only drive can be scanned too; it only forgets.
    if let Err(_e) = roll.commit_sidecar(save) {
        #[cfg(debug_assertions)]
        eprintln!("[queue] new detector not recorded: {_e}");
    }
    let _ = app.emit("roll-revised", RollRevised { generation, frames });
    Ok(())
}

/// Scans what the loaded detector has not seen yet; frames of an unknown film
/// type only get their thumbnails. Called again it starts over with whatever
/// changed, and a scan that is running makes way.
///
/// Off the main thread because `models` may wait right after launch.
#[tauri::command(async)]
pub(crate) fn scan_roll<R: tauri::Runtime>(
    app: tauri::AppHandle<R>,
    roll: State<'_, roll::RollState>,
) -> Result<(), String> {
    let detector = models(&app).detector.id();
    if let Some(detector) = &detector {
        adopt_detector(&app, detector)?;
    }
    // Only now: a running scan that made way earlier could count a frame anew
    // before the line above clears its count, and would not come back to it.
    roll.scan_epoch.fetch_add(1, Ordering::SeqCst);
    if roll
        .scanning
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return Ok(()); // the running scan goes round again for this one
    }
    // The flag is set; if the lookup fails (no roll open) it must be cleared
    // here, since the task carrying the drop guard never spawns.
    let plan = match roll.scan_plan(detector) {
        Ok(plan) => plan,
        Err(e) => {
            roll.clear_scanning();
            return Err(e);
        }
    };
    tauri::async_runtime::spawn(async move {
        let _scan_flag_guard = ScanFlagGuard(app.clone());
        // Re-arm loop, closing the lost-wakeup window between the
        // final frame of a drain and the scanning flag actually clearing: if
        // `open_roll` swaps in roll B while roll A's scan is still draining,
        // B's own `scan_roll` call sees `scanning == true`, returns Ok, and
        // never scans -- unless this task notices the new roll after it
        // finishes A's and re-arms itself. The same goes for a `scan_roll`
        // after the detector changed. Each round needs another such call, so
        // the operator bounds it; a cap would leave the last one unscanned.
        let mut plan = plan;
        loop {
            scan_once(&app, &plan).await;

            // Clear-then-recheck handshake, mirroring the job worker's. Clear
            // the flag before looking at the roll again, so any open_roll that
            // lands after this clear is guaranteed to observe scanning == false
            // rather than finding the flag held and returning its idempotent Ok
            // without scanning.
            let roll_state = app.state::<roll::RollState>();
            roll_state.clear_scanning();

            // Only for a scan_roll call that was turned away meanwhile. Without
            // one, the roll was just scanned: what is still listed failed, or
            // could not be cached (a read-only folder), and would only do so
            // again. It goes round even with nothing to scan: the roll-done
            // that caller waits for has to come from here.
            let next = match roll_state.scan_plan(models(&app).detector.id()) {
                Ok(next) if (next.generation, next.epoch) != (plan.generation, plan.epoch) => next,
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

fn is_replaced<R: tauri::Runtime>(app: &tauri::AppHandle<R>, generation: u64, epoch: u64) -> bool {
    let roll = app.state::<roll::RollState>();
    roll.generation() != generation || roll.scan_epoch.load(Ordering::SeqCst) != epoch
}

/// Whether the thumbnail at `thumb` can stay for the scan at `path`. Older
/// versions made thumbnails of the image as stored, which is only wrong for
/// a scan that is not stored upright.
fn thumbnail_is_upright(thumb: &Path, path: &Path) -> bool {
    matches!(fd_io::probe_orientation(thumb), Ok(Some(1)))
        || (thumb.exists() && images::stored_upright(path))
}

/// The RGBA image turned as its EXIF `orientation` says.
fn upright(rgba: &[u8], width: u32, height: u32, orientation: u8) -> (Vec<u8>, u32, u32) {
    let (w, h) = (width as usize, height as usize);
    let (out_w, out_h) = if orientation >= 5 { (h, w) } else { (w, h) };
    let mut out = Vec::with_capacity(rgba.len());
    for y in 0..out_h {
        for x in 0..out_w {
            let (from_x, from_y) = match orientation {
                2 => (w - 1 - x, y),
                3 => (w - 1 - x, h - 1 - y),
                4 => (x, h - 1 - y),
                5 => (y, x),
                6 => (y, h - 1 - x),
                7 => (w - 1 - y, h - 1 - x),
                8 => (w - 1 - y, x),
                _ => (x, y),
            };
            let at = (from_y * w + from_x) * 4;
            out.extend_from_slice(&rgba[at..at + 4]);
        }
    }
    (out, out_w as u32, out_h as u32)
}

/// Hands a detection to the frame's image if that is open, or its marks would
/// stay the bare boxes of the scan result for as long as it is.
fn show_detection<R: tauri::Runtime>(
    app: &tauri::AppHandle<R>,
    index: usize,
    probs: Vec<u8>,
    key: [u8; 32],
    stamp: Option<cache::SourceStamp>,
) -> Result<(), String> {
    let roll = app.state::<roll::RollState>();
    let Some(id) = roll.image_id(index)? else {
        return Ok(());
    };
    let images = app.state::<Mutex<Images>>();
    let level_dims = {
        let images = images.lock().map_err(|e| e.to_string())?;
        // Closed since, opened from another version of the file, or shown
        // already.
        let wanted = images.source_stamp(id) == stamp && images.probs_from(id, &key).is_none();
        images.level_dims(id).filter(|_| wanted)
    };
    let Some(level_dims) = level_dims else {
        return Ok(());
    };
    let pyramid = images::build_prob_pyramid_u8(&probs, &level_dims);
    {
        let mut images = images.lock().map_err(|e| e.to_string())?;
        // The roll can have changed meanwhile, or the frame's film type.
        if roll.image_id(index)? == Some(id) && roll.takes_detection(index, &key)? {
            images.set_probs_built(id, probs, pyramid, key);
        }
    }
    emit_tiles_revised(app, id);
    Ok(())
}

/// Two passes over the plan: thumbnails first (cheap, seconds each) so the
/// filmstrip fills in immediately, then detections (slow, ~9s each) trickle
/// in behind them.
///
/// `RollState::open` and `close` bump the generation, so a roll replaced or
/// torn down mid-scan shows as a mismatch with the plan's, and another
/// `scan_roll` call bumps the epoch. Every frame checks both before starting
/// and again before reporting: a stale scan stops without a word, rather than
/// writing into the old folder or naming the new roll's frames.
async fn scan_once<R: tauri::Runtime>(app: &tauri::AppHandle<R>, plan: &roll::ScanPlan) {
    let roll_state = app.state::<roll::RollState>();
    let generation = plan.generation;
    let replaced = || is_replaced(app, plan.generation, plan.epoch);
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

    // Pass 1: thumbnails, for every frame of the roll. One that is counted
    // already can still have a thumbnail of an older version.
    let all_frames = roll_state.frames_meta_snapshot().map(|(_, frames)| frames);
    for (index, (file_name, ..)) in all_frames.unwrap_or_default().iter().enumerate() {
        if replaced() {
            break;
        }
        let planned = plan.frames.iter().find(|frame| frame.index == index);
        let source_replaced = planned.is_some_and(|frame| frame.replaced);
        let path = plan.dir.join(file_name);
        // Thumbnails are keyed by file name, not index (see
        // `roll::thumb_path`), so indices that shift across sessions
        // never pair a frame with another image's stale thumbnail.
        let thumb_path = roll::thumb_path(&plan.dir, file_name);
        let staged = tauri::async_runtime::spawn_blocking(move || {
            if !source_replaced && thumbnail_is_upright(&thumb_path, &path) {
                return Ok(None);
            }
            #[cfg(debug_assertions)]
            eprintln!("[queue] frame {index} thumbnail");
            let prepared = images::Images::prepare(&path)?;
            let coarsest = prepared
                .pyramid
                .levels
                .last()
                .expect("pyramid always has at least one level");
            let (rgba, width, height) = upright(
                &coarsest.rgba,
                coarsest.width,
                coarsest.height,
                images::shown_orientation(&prepared.meta),
            );
            let thumb = roll::write_thumbnail(&rgba, width, height, &thumb_path);
            Ok::<_, String>(Some(thumb))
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
            Ok(None) => {}
            Ok(Some(Ok(()))) => {
                let _ = app.emit("roll-thumb", RollThumb { index, generation });
            }
            // Decode succeeded but the thumbnail write failed: the frame
            // still has pixels, so it still detects in pass 2.
            Ok(Some(Err(e))) => report_error(index, format!("thumbnail: {e}")),
            // A frame outside the plan keeps the count it has.
            Err(_) if planned.is_none() => {}
            Err(message) => {
                let _ = roll_state.record_scan_result(generation, index, None, None, None);
                report_error(index, message);
                undecodable.insert(index);
            }
        }
    }

    // Pass 2: detections.
    let models = models(app);
    let can_detect = models.detector_problem().is_none();
    for frame in &plan.frames {
        if !can_detect || replaced() {
            break;
        }
        let (index, file_name) = (frame.index, &frame.file_name);
        if undecodable.contains(&index) || frame.film.is_none() {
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
        let (film, epoch) = (frame.film, plan.epoch);
        let app_for_task = app.clone();
        let outcome = tauri::async_runtime::spawn_blocking(move || {
            let frame = SourceFrame::decode(&path)?;
            let (probs, key) = detect_probs(&models, &frame, film, Some(&cache_path), &mut |_| {
                // The next scan waits for the detector; stop at the next tile.
                if is_replaced(&app_for_task, generation, epoch) {
                    return ControlFlow::Break(());
                }
                ControlFlow::Continue(())
            })?;
            let marks = count_marks(
                &app_for_task.state::<roll::RollState>(),
                generation,
                index,
                &probs,
                frame.image.width,
                frame.image.height,
            )?;
            let counted_from = frame.stamp.map(|stamp| roll::CountSource::new(&key, stamp));
            show_detection(&app_for_task, index, probs, key, frame.stamp)?;
            Ok::<_, String>((marks, counted_from))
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
            Ok(((marks, min_area), counted_from)) => {
                let (count, bboxes) = (marks.total, marks.bboxes());
                let _ = roll_state.record_scan_result(
                    generation,
                    index,
                    Some(count),
                    Some(bboxes.clone()),
                    counted_from,
                );
                let _ = app.emit(
                    "roll-progress",
                    RollProgress {
                        index,
                        count: Some(count),
                        bboxes: Some(bboxes),
                        min_area,
                        generation,
                    },
                );
            }
            Err(message) => {
                let _ = roll_state.record_scan_result(generation, index, None, None, None);
                report_error(index, message);
            }
        }
    }
    if replaced() {
        return;
    }
    let _ = app.emit(
        "roll-done",
        RollDone {
            generation,
            detector_problem: models
                .detector_problem()
                .filter(|_| models.detector_error.is_some() && !plan.frames.is_empty()),
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detect::{self, Film};

    #[test]
    fn upright_puts_the_first_row_and_column_where_exif_says() {
        // 3 x 2, numbered by row; the red channel is the number.
        let stored: Vec<u8> = (0..6).flat_map(|i| [i, 0, 0, 255]).collect();
        for (orientation, width, expected) in [
            (1, 3, [0, 1, 2, 3, 4, 5]),
            (2, 3, [2, 1, 0, 5, 4, 3]),
            (3, 3, [5, 4, 3, 2, 1, 0]),
            (4, 3, [3, 4, 5, 0, 1, 2]),
            (5, 2, [0, 3, 1, 4, 2, 5]),
            (6, 2, [3, 0, 4, 1, 5, 2]),
            (7, 2, [5, 2, 4, 1, 3, 0]),
            (8, 2, [2, 5, 1, 4, 0, 3]),
        ] {
            let (rgba, w, h) = upright(&stored, 3, 2, orientation);
            let reds: Vec<u8> = rgba.chunks(4).map(|p| p[0]).collect();
            assert_eq!(
                (reds.as_slice(), w, h),
                (&expected[..], width, 6 / width),
                "{orientation}"
            );
        }
    }

    fn fixture_detector() -> std::path::PathBuf {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../engine/fixtures/tiny-detector.onnx")
    }

    fn planned(state: &roll::RollState, detector: Option<DetectorId>) -> Vec<usize> {
        let plan = state.scan_plan(detector).unwrap();
        plan.frames.into_iter().map(|frame| frame.index).collect()
    }

    #[test]
    fn scan_plan_lists_frames_the_current_detector_has_not_seen() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("a.png");
        std::fs::write(&source, b"x").unwrap();
        std::fs::write(dir.path().join("b.png"), b"x").unwrap();
        let state = roll::RollState::default();
        state.open(dir.path()).unwrap();
        let [old, new] = [7, 8].map(|n| DetectorId::numbered(n, 0.5));
        let generation = state.generation();
        state.set_film(generation, None, Film::Negative).unwrap();
        let count = |detector: &DetectorId| {
            let key = detector.key(Film::Negative);
            let from = roll::CountSource::new(&key, cache::source_stamp(&source).unwrap());
            state
                .record_scan_result(generation, 0, Some(2), Some(vec![]), Some(from))
                .unwrap();
        };
        let cache_path = roll::probs_cache_path(dir.path(), "a.png");
        let write_probs = |detector: &DetectorId| {
            let stamp = cache::source_stamp(&source).unwrap();
            cache::write_probs(
                &cache_path,
                &[128u8],
                1,
                1,
                &detector.key(Film::Negative),
                &stamp,
            )
            .unwrap();
        };
        count(&old);
        // Frame 0 is counted but has no probs cache file: it backfills, so
        // both frames are queued (rolls scanned before the cache existed
        // must not silently never cache).
        assert_eq!(planned(&state, Some(old)), vec![0, 1]);
        // Once its probs cache exists, a counted frame leaves the queue.
        write_probs(&old);
        assert_eq!(planned(&state, Some(old)), vec![1]);
        // Another detector was installed: its counts replace the old ones.
        assert_eq!(planned(&state, Some(new)), vec![0, 1]);
        // None is: the old counts are all there is.
        assert_eq!(planned(&state, None), vec![1]);
        // A heal ran the new detector and cached what it found, but the
        // count is still the old one's.
        write_probs(&new);
        assert_eq!(planned(&state, Some(new)), vec![0, 1]);
        count(&new);
        assert_eq!(planned(&state, Some(new)), vec![1]);
        // The scan itself was replaced, and an export detected on it.
        std::fs::write(&source, b"another scan").unwrap();
        assert_eq!(planned(&state, Some(new)), vec![0, 1]);
        write_probs(&new);
        let plan = state.scan_plan(Some(new)).unwrap();
        assert!(plan.frames[0].index == 0 && plan.frames[0].replaced);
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
            .record_scan_result(stale_generation, 0, Some(9), Some(vec![]), None)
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
        state.load_fixture(&fixture_detector()).unwrap();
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
