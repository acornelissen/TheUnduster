//! Bringing a roll frame's pixels into the registry, and evicting others to
//! stay within the pixel budget.

use std::sync::{Arc, Mutex};

use tauri::{Emitter, Manager, State};

use crate::images::{build_prob_pyramid_u8, Decoded, ImageInfo, Images, Prepared};
use crate::{cache, emit_tiles_revised, jobs, models, roll, stamp_or_skip, Progress};

const GB: usize = 1024 * 1024 * 1024;

/// Retained-pixel budget for activated roll frames. Frames stay decoded
/// until this is exceeded, then the least-recently-viewed release first
/// (never the current frame or its immediate neighbors). Big-memory
/// machines keep whole small rolls warm; an 8GB machine degrades to
/// re-decoding old frames rather than swapping or crashing. Override with
/// UNDUSTER_PIXEL_BUDGET_GB for unusual setups.
fn pixel_budget_bytes() -> usize {
    std::env::var("UNDUSTER_PIXEL_BUDGET_GB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&gb| gb > 0)
        .and_then(|gb| gb.checked_mul(GB))
        .unwrap_or_else(|| budget_for(physical_memory()))
}

/// A quarter of the machine's memory: the rest is for the models, the system
/// and the image editor next to this app. At least one detected 100-megapixel
/// frame, and no more than a roll has use for.
fn budget_for(memory: Option<usize>) -> usize {
    memory.map_or(4 * GB, |bytes| (bytes / 4).clamp(2 * GB, 12 * GB))
}

/// Installed memory in bytes; None where it cannot be asked.
#[cfg(target_os = "macos")]
fn physical_memory() -> Option<usize> {
    let mut bytes: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    // SAFETY: hw.memsize is a u64, and `len` says that is all there is room
    // for.
    let status = unsafe {
        libc::sysctlbyname(
            c"hw.memsize".as_ptr(),
            (&raw mut bytes).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    (status == 0).then_some(bytes as usize)
}

#[cfg(not(target_os = "macos"))]
fn physical_memory() -> Option<usize> {
    None
}

/// Evicts frames if the registry has outgrown its budget. Call after anything
/// that adds pixels: an activation or prefetch, but also a heal, which more
/// than doubles its frame, or a detection.
pub(crate) fn make_room<R: tauri::Runtime>(app: &tauri::AppHandle<R>) {
    // Best effort: a frame left resident for now is no reason to fail.
    let _ = evict_over_budget(
        &app.state(),
        &app.state(),
        &app.state(),
        pixel_budget_bytes(),
    );
}

/// Closes least-recently-viewed activated frames until retained pixel bytes
/// fit the budget. The keep window around the frame on screen is never
/// evicted, so the window's worst case (three very large frames) may exceed
/// the budget; that degrades to OS paging, never to a crash. The pinned
/// frame (the one job worker's active job, if any) is a fourth exempt frame
/// beyond current+/-1, but it is similarly bounded -- one worker, one pin --
/// so it degrades the same way as the window overhang rather than opening an
/// unbounded exemption.
fn evict_over_budget(
    images: &Mutex<Images>,
    roll: &roll::RollState,
    queue: &jobs::JobQueue,
    budget: usize,
) -> Result<(), String> {
    // Held throughout, also while asking which frame is current, and by
    // activation while it marks one: a frame going on screen cannot be picked
    // from an outdated answer. The roll's lock is only ever taken inside this
    // one, never around it.
    let mut images = images.lock().map_err(|e| e.to_string())?;
    let Some(current) = roll.current_index()? else {
        return Ok(()); // nothing on screen yet, or no roll
    };
    // The frame an active background job is operating on must not be pulled
    // out from under it, wherever it sits in the LRU order.
    let pinned = queue.pinned()?;
    // Total includes protected frames: the budget bounds overall retained
    // memory, not just the evictable share.
    let mut total: usize = images
        .known_ids()
        .into_iter()
        .filter_map(|id| images.retained_bytes(id))
        .sum();
    // Least recently viewed first.
    for (idx, id) in roll.eviction_candidates(current)? {
        if total <= budget {
            break;
        }
        if Some(id) == pinned {
            continue;
        }
        let bytes = images.retained_bytes(id).unwrap_or(0);
        images.close(id);
        roll.clear_image_id(idx)?;
        total = total.saturating_sub(bytes);
        #[cfg(debug_assertions)]
        eprintln!(
            "[evict] frame {idx} (id {id}, {}MB) released",
            bytes / (1024 * 1024)
        );
    }
    Ok(())
}

/// Default per-roll display-pyramid disk cache budget: `UNDUSTER_PYRAMID_BUDGET_GB`,
/// parsed with the same shape as [`pixel_budget_bytes`] (invalid/zero/absent
/// falls back to the default; both are per-process one-shot reads, not
/// cached, since env changes mid-run are a debug/tuning affordance, not a
/// hot path).
fn pyramid_budget_bytes() -> u64 {
    const DEFAULT_GB: u64 = 20;
    std::env::var("UNDUSTER_PYRAMID_BUDGET_GB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&gb| gb > 0)
        .unwrap_or(DEFAULT_GB)
        * 1024
        * 1024
        * 1024
}

/// Best-effort mtime bump on a cache-hit `.pyr` file so the LRU prune
/// (`cache::prune_pyramid_cache`) treats recently-revisited frames as fresh,
/// not just recently-built ones -- without this, prune degrades from LRU to
/// FIFO-by-write-time. `File::set_modified` has been stable since Rust
/// 1.75; the pinned toolchain here is 1.96, so the std-only path landed
/// (no `filetime` dependency needed). Opened without `O_TRUNC`/`O_CREAT`
/// (`File::open`, not `File::create`) so this never disturbs the cached
/// bytes themselves. Failures are silent: a missed touch just costs this
/// entry a little eviction priority next prune, never correctness.
fn touch_pyramid_cache_file(path: &std::path::Path) {
    if let Ok(file) = std::fs::File::open(path) {
        let _ = file.set_modified(std::time::SystemTime::now());
    }
}

/// Decode + pyramid (cache-hit or build) + registry-insert core shared by
/// `activate_frame`'s fresh-decode path and the `Prefetch` job arm. Registry
/// insert only, no roll bookkeeping: the two callers resolve a same-frame
/// decode race in opposite directions (activation supersedes and closes the
/// loser via `set_image_id`; prefetch loses ties via
/// `set_image_id_if_absent` and closes its own image), so which id the
/// frame ends up pointing at is the caller's decision, not this core's.
///
/// `on_decoded` fires (if given) right after the decode, before the pyramid
/// step -- inside the blocking closure, between `decode_stage` and the cache
/// read, so it marks the decode->pyramid boundary whether the pyramid then
/// comes from the cache or a build. `activate_frame` uses it to emit the
/// "building-pyramid" progress stage; `Prefetch` passes `None` since it
/// emits no progress at all. On a cache hit the stage is just near-instant
/// -- no new event is added for the hit/miss distinction.
///
/// The pyramid cache path mirrors the heal cache's exactly: keyed by the
/// frame's own directory (`path.parent()`) plus its file name, so
/// single-image mode (no roll) gets the cache for free the same way the
/// heal/probs caches already do -- any directory holding the source file
/// can carry a `.unduster/cache/` sibling.
pub(crate) async fn decode_and_insert(
    images: &State<'_, Mutex<Images>>,
    path: std::path::PathBuf,
    on_decoded: Option<impl FnOnce() + Send + 'static>,
) -> Result<ImageInfo, String> {
    // Stat + path derivation happen inside the blocking closure (stat is a
    // syscall) alongside the decode; the closure hands back a fresh-build
    // flag plus everything the fire-and-forget write needs, so the caller
    // never re-derives the cache path or re-stats the source.
    type FreshWrite = Option<(std::path::PathBuf, cache::SourceStamp)>;
    let source = path.clone();
    let ((image, meta), pyramid, fresh_write, stamp): (Decoded, _, FreshWrite, _) =
        tauri::async_runtime::spawn_blocking(move || {
            let cache_path = path.parent().map(|dir| {
                let file_name = path.file_name().unwrap_or_default().to_string_lossy();
                roll::pyramid_cache_path(dir, &file_name)
            });
            // Stamp BEFORE decoding (fail-safe direction, mirroring every other
            // cache site): a source changed after the stat mismatches on the
            // next read instead of pairing a fresh stamp with stale pixels. A
            // stat failure skips the cache interaction entirely -- read AND
            // write -- and never fails activation; only a build is attempted.
            let stamp = stamp_or_skip(&path);
            let (image, meta) = Images::decode_stage(&path)?;
            if let Some(on_decoded) = on_decoded {
                on_decoded();
            }

            if let (Some(cache_path), Some(stamp)) = (cache_path.as_ref(), stamp.as_ref()) {
                // read_pyramid validates the full shape (level 0 equals the
                // just-decoded image's dims, every level the exact halving
                // of the previous, correct termination) in a header-only
                // pre-pass before decompressing anything; an incoherent or
                // corrupt file is deleted inside the read and returns None,
                // falling through to a fresh build here.
                if let Some(pyramid) =
                    cache::read_pyramid(cache_path, stamp, (image.width, image.height))
                {
                    // Touch-on-read here, inside the blocking stage: it's a
                    // single cheap syscall on a file we just proved we can
                    // read, not worth a second background hop.
                    touch_pyramid_cache_file(cache_path);
                    // `stamp` is the if-let's shadowed &SourceStamp here;
                    // deref-copy it back into the Option shape the caller's
                    // registry insert takes.
                    return Ok(((image, meta), Arc::new(pyramid), None, Some(*stamp)));
                }
            }

            let pyramid = Images::pyramid_stage(&image);
            let fresh_write = match (cache_path, stamp) {
                (Some(cache_path), Some(stamp)) => Some((cache_path, stamp)),
                _ => None,
            };
            // `stamp` rides out to the registry entry (SourceStamp is Copy,
            // so fresh_write holding one too costs nothing) -- cache writes
            // made later from these registry pixels reuse it.
            Ok::<_, String>(((image, meta), pyramid, fresh_write, stamp))
        })
        .await
        .map_err(|e| e.to_string())??;

    // Fire-and-forget write + prune: only on a fresh build (a cache hit has
    // nothing new to persist) with a usable stamp+cache_path pair. Never
    // awaited -- activation must return at decode+insert speed, not
    // decode+insert+encode+fsync speed. The write shares the registry's
    // pyramid, so it costs no second copy of the pixels.
    if let Some((cache_path, stamp)) = fresh_write {
        let pyramid_for_write = pyramid.clone();
        tauri::async_runtime::spawn_blocking(move || {
            if let Err(_e) = cache::write_pyramid(&cache_path, &pyramid_for_write, &stamp) {
                #[cfg(debug_assertions)]
                eprintln!("[cache] pyramid write failed: {_e}");
                return;
            }
            if let Some(dir) = cache_path.parent() {
                cache::prune_pyramid_cache(dir, pyramid_budget_bytes(), &cache_path);
            }
        });
    }

    let prepared = Prepared {
        image,
        pyramid,
        stamp,
        meta,
        source,
    };
    let mut images = images.lock().map_err(|e| e.to_string())?;
    Ok(images.insert(prepared))
}

/// `activate_frame`'s fresh-decode path: `decode_and_insert` plus the
/// activation-only supersede step. Neither the reuse path (already resident)
/// nor activation's other UI-contract steps -- the "decoding" progress emit,
/// the probs-cache restore, `make_room`, and the terminal "ready" emit --
/// live here; `activate_frame` keeps them.
///
/// `generation` is the roll generation this activation was scheduled
/// against (the frontend's `rollGeneration` at invoke time); it travels with
/// the decode and is re-checked under `set_image_id`'s own lock, mirroring
/// `set_exported`/`record_scan_result`. That check is airtight because roll
/// swaps bump the generation inside the same lock (see `RollState::open`) --
/// there is no window where a new roll coexists with the old generation
/// value. A decode already running when the operator opens a new roll must
/// not register its (old-roll) pixels into the new roll's same-index frame
/// just because that frame starts with `image_id` `None` -- so a generation
/// loss here closes the fresh image and returns `Ok(None)` instead of
/// writing anywhere.
///
/// The benign loss is data (`Ok(None)`), not an `Err`, for the same reason
/// `set_threshold_and_components` returns `Ok(false)` on a discard: a lost
/// race against a roll swap is a no-op the operator should never see an
/// error toast for, and returning it as data keeps the frontend from
/// string-matching an error message to tell "benign race" from real
/// failures.
async fn decode_and_register(
    images: &State<'_, Mutex<Images>>,
    roll: &State<'_, roll::RollState>,
    generation: u64,
    index: usize,
    path: std::path::PathBuf,
    on_decoded: Option<impl FnOnce() + Send + 'static>,
) -> Result<Option<ImageInfo>, String> {
    let info = decode_and_insert(images, path, on_decoded).await?;
    // Concurrent activations of the same frame each decode independently;
    // whichever lands later replaces the frame's id, and the superseded
    // image must be closed or it is orphaned in the registry (about a
    // gigabyte of leaked pixels per rapid re-click on a 168MP scan).
    // Locked until the frame counts as current; see `evict_over_budget`.
    let mut images = images.lock().map_err(|e| e.to_string())?;
    match roll.set_image_id(generation, index, info.id)? {
        roll::SetImageId::Written(superseded) => {
            roll.touch(index)?;
            if let Some(superseded) = superseded {
                images.close(superseded);
            }
            Ok(Some(info))
        }
        roll::SetImageId::GenerationLost => {
            images.close(info.id);
            Ok(None)
        }
    }
}

/// Brings back the cached probabilities of a frame that is in the registry
/// without any: it was just decoded, or prefetched, or it let go of those of
/// another detection. So a scanned frame is detection-ready without another
/// (seconds-long) run of the detector. The cache stores u8 and the registry
/// retains u8, so the read lands directly.
///
/// Fire-and-forget: the restore costs file IO plus a pyramid build, and
/// awaiting it made every first frame visit seconds slower (field report) --
/// activation must return at decode speed. A stale or closed id is harmless:
/// set_probs_built validates and drops the result. Read path only (cache
/// lookup, not a write): a race against a concurrent model swap is a benign
/// cache miss.
fn restore_probs<R: tauri::Runtime>(
    app: &tauri::AppHandle<R>,
    index: usize,
    info: &ImageInfo,
) -> Result<(), String> {
    let id = info.id;
    let stamp = {
        let images = app.state::<Mutex<Images>>();
        let images = images.lock().map_err(|e| e.to_string())?;
        if images.probs_snapshot(id).is_some() {
            return Ok(());
        }
        images.source_stamp(id) // of these pixels, not of the file by now
    };
    let Some(stamp) = stamp else {
        return Ok(());
    };
    let Some((roll_dir, file_name)) = app.state::<roll::RollState>().frame_for_image(id)? else {
        return Ok(());
    };
    let cache_path = roll::probs_cache_path(&roll_dir, &file_name);
    let (width, height) = (info.width, info.height);
    let level_dims: Vec<(u32, u32)> = info.levels.iter().map(|l| (l.width, l.height)).collect();
    let app = app.clone();
    tauri::async_runtime::spawn(async move {
        let app_for_read = app.clone();
        let hit = tauri::async_runtime::spawn_blocking(move || {
            // Waits for the detector right after launch.
            let film = app_for_read.state::<roll::RollState>().film_for_image(id);
            let key = models(&app_for_read).detector.key(film.ok()?)?;
            cache::read_probs(&cache_path, width, height, &key, &stamp)
                .map(|probs| (build_prob_pyramid_u8(&probs, &level_dims), probs, key))
        })
        .await
        .ok()
        .flatten();
        if let Some((pyramid, probs, key)) = hit {
            if let Ok(mut guard) = app.state::<Mutex<Images>>().lock() {
                let roll = app.state::<roll::RollState>();
                if roll.takes_detection(index, &key).unwrap_or(false) {
                    guard.set_probs_built(id, probs, pyramid, key);
                }
            }
            emit_tiles_revised(&app, id);
        }
    });
    Ok(())
}

/// Returns `Ok(None)` when the freshly-decoded image lost its registration
/// to a roll swap (benign; the backend already closed it -- see
/// `decode_and_register`). The frontend null-checks this instead of
/// inspecting error strings; real failures still arrive as `Err`.
#[tauri::command]
pub(crate) async fn activate_frame<R: tauri::Runtime>(
    app: tauri::AppHandle<R>,
    images: State<'_, Mutex<Images>>,
    roll: State<'_, roll::RollState>,
    index: usize,
    generation: u64,
) -> Result<Option<ImageInfo>, String> {
    #[cfg(debug_assertions)]
    eprintln!("[activate] frame {index} requested");
    // Reuse path: already activated and the registry still has it.
    if let Some(id) = roll.image_id(index)? {
        // Not when the file was replaced since: it is decoded again below,
        // which closes this image. A file that cannot be read right now
        // leaves the pixels here as the only version there is.
        let on_disk = stamp_or_skip(&roll.frame_path(index)?);
        let known = {
            // Locked until the frame counts as current; see
            // `evict_over_budget`.
            let images = images.lock().map_err(|e| e.to_string())?;
            let same_file = on_disk.is_none() || images.source_stamp(id) == on_disk;
            let known = images.info(id).filter(|_| same_file);
            if known.is_some() {
                roll.touch(index)?;
            }
            known
        };
        if let Some(info) = known {
            // Reuse path never emits "decoding"/"building-pyramid", but the
            // frontend's loading state is only cleared on "ready" -- without
            // this emit, reactivating a cached frame wedges the loader
            // forever since no terminal event ever arrives.
            let _ = app.emit("app-progress", Progress { id, stage: "ready" });
            #[cfg(debug_assertions)]
            eprintln!("[activate] frame {index} reused id {id}");
            restore_probs(&app, index, &info)?;
            return Ok(Some(info));
        }
    }

    let path = roll.frame_path(index)?;
    let _ = app.emit(
        "app-progress",
        Progress {
            id: 0,
            stage: "decoding",
        },
    );
    let decode_progress = app.clone();
    let Some(info) = decode_and_register(
        &images,
        &roll,
        generation,
        index,
        path,
        Some(move || {
            let _ = decode_progress.emit(
                "app-progress",
                Progress {
                    id: 0,
                    stage: "building-pyramid",
                },
            );
        }),
    )
    .await?
    else {
        // Benign generation loss: the roll this activation was scheduled
        // against is gone and the decoded image is already closed. Skip the
        // post-registration steps too -- the "ready" emit would clear a
        // loader that belongs to whatever the swap put on screen. The
        // frontend clears its own loading state on the null result.
        #[cfg(debug_assertions)]
        eprintln!("[activate] frame {index} lost to a roll swap; discarded");
        return Ok(None);
    };

    restore_probs(&app, index, &info)?;

    make_room(&app);

    let _ = app.emit(
        "app-progress",
        Progress {
            id: info.id,
            stage: "ready",
        },
    );
    #[cfg(debug_assertions)]
    eprintln!("[activate] frame {index} decoded as id {}", info.id);
    Ok(Some(info))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_budget_follows_the_machine_between_a_floor_and_a_cap() {
        assert_eq!(budget_for(Some(4 * GB)), 2 * GB);
        assert_eq!(budget_for(Some(8 * GB)), 2 * GB);
        assert_eq!(budget_for(Some(24 * GB)), 6 * GB);
        assert_eq!(budget_for(Some(128 * GB)), 12 * GB);
        assert_eq!(budget_for(None), 4 * GB);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn the_machine_says_how_much_memory_it_has() {
        assert!(physical_memory().unwrap() >= 4 * GB);
    }

    /// Six activated frames, viewed in order, so the last is on screen.
    fn six_frames(dir: &std::path::Path) -> (Mutex<Images>, roll::RollState, Vec<u64>) {
        let image = fd_io::ImageBuf {
            width: 40,
            height: 30,
            channels: 1,
            data: fd_io::PixelData::U8(vec![90; 40 * 30]),
            icc: None,
            exif: None,
        };
        for i in 0..6 {
            fd_io::encode(&dir.join(format!("f{i}.png")), &image).unwrap();
        }
        let roll = roll::RollState::default();
        roll.open(dir).unwrap();
        let mut images = Images::default();
        let ids = (0..6)
            .map(|i| {
                let info = images.open(&roll.frame_path(i).unwrap()).unwrap();
                roll.set_image_id(roll.generation(), i, info.id).unwrap();
                roll.touch(i).unwrap();
                info.id
            })
            .collect();
        (Mutex::new(images), roll, ids)
    }

    fn resident(images: &Mutex<Images>, roll: &roll::RollState, ids: &[u64]) -> Vec<bool> {
        let images = images.lock().unwrap();
        let has = |(i, &id): (usize, &u64)| {
            let here = images.info(id).is_some();
            // The roll never points at a frame that is gone.
            assert_eq!(roll.image_id(i).unwrap(), here.then_some(id));
            here
        };
        ids.iter().enumerate().map(has).collect()
    }

    #[test]
    fn eviction_stops_at_the_budget_and_spares_the_screen_and_the_worker() {
        let dir = tempfile::tempdir().unwrap();
        let (images, roll, ids) = six_frames(dir.path());
        let queue = jobs::JobQueue::default();
        queue.pin(Some(ids[1])).unwrap();
        let frame = images.lock().unwrap().retained_bytes(ids[0]).unwrap();
        let evict = |budget| evict_over_budget(&images, &roll, &queue, budget).unwrap();

        evict(6 * frame);
        assert_eq!(resident(&images, &roll, &ids), [true; 6]);
        evict(4 * frame);
        assert_eq!(
            resident(&images, &roll, &ids),
            [false, true, false, true, true, true]
        );
        evict(0);
        assert_eq!(
            resident(&images, &roll, &ids),
            [false, true, false, false, true, true]
        );
    }

    #[test]
    fn a_frame_that_goes_on_screen_while_eviction_waits_is_spared() {
        // A heal lands while frame 5 is on screen, and its eviction has to
        // wait for an activation that brings frame 0 back.
        let dir = tempfile::tempdir().unwrap();
        let (images, roll, ids) = six_frames(dir.path());
        std::thread::scope(|s| {
            let activating = images.lock().unwrap();
            s.spawn(|| evict_over_budget(&images, &roll, &jobs::JobQueue::default(), 0).unwrap());
            // Long enough for the eviction to reach the lock.
            std::thread::sleep(std::time::Duration::from_millis(200));
            roll.touch(0).unwrap();
            drop(activating);
        });
        assert_eq!(
            resident(&images, &roll, &ids),
            [true, true, false, false, false, false]
        );
    }

    #[test]
    fn a_heal_that_lands_counts_against_the_budget() {
        let dir = tempfile::tempdir().unwrap();
        let (images, roll, ids) = six_frames(dir.path());
        let budget = 6 * images.lock().unwrap().retained_bytes(ids[0]).unwrap();
        {
            let mut images = images.lock().unwrap();
            let healed = images.image(ids[5]).unwrap();
            let pyramid = fd_tiles::Pyramid::build(&healed);
            let mask = Arc::new(vec![false; 40 * 30]);
            assert!(images.set_healed(ids[5], healed, pyramid, mask, None));
        }
        evict_over_budget(&images, &roll, &jobs::JobQueue::default(), budget).unwrap();
        assert_eq!(
            resident(&images, &roll, &ids),
            [false, false, true, true, true, true]
        );
    }
}
