//! Bringing a roll frame's pixels into the registry, and evicting others to
//! stay within the pixel budget.

use std::sync::Mutex;

use tauri::{Emitter, Manager, State};

use crate::images::{self, build_prob_pyramid_u8, ImageInfo, Images, Prepared};
use crate::{cache, detect, emit_tiles_revised, jobs, roll, stamp_or_skip, Progress};

/// Retained-pixel budget for activated roll frames. Frames stay decoded
/// until this is exceeded, then the least-recently-viewed release first
/// (never the current frame or its immediate neighbors). Big-memory
/// machines keep whole small rolls warm; an 8GB machine degrades to
/// re-decoding old frames rather than swapping or crashing. Override with
/// UNDUSTER_PIXEL_BUDGET_GB for unusual setups.
fn pixel_budget_bytes() -> usize {
    const DEFAULT_GB: usize = 6;
    std::env::var("UNDUSTER_PIXEL_BUDGET_GB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&gb| gb > 0)
        .unwrap_or(DEFAULT_GB)
        * 1024
        * 1024
        * 1024
}

/// Closes least-recently-viewed activated frames until retained pixel bytes
/// fit the budget. The keep window around `current` is never evicted, so
/// the window's worst case (three very large frames) may exceed the budget;
/// that degrades to OS paging, never to a crash. The pinned frame (the one
/// job worker's active job, if any) is a fourth exempt frame beyond
/// current+/-1, but it is similarly bounded -- one worker, one pin -- so it
/// degrades the same way as the window overhang rather than opening an
/// unbounded exemption.
pub(crate) fn evict_over_budget(
    images: &State<'_, Mutex<Images>>,
    roll: &State<'_, roll::RollState>,
    queue: &State<'_, jobs::JobQueue>,
    current: usize,
) -> Result<(), String> {
    let candidates = roll.eviction_candidates(current)?; // LRU first
                                                         // The frame an active background job is operating on must not be pulled
                                                         // out from under it, wherever it sits in the LRU order.
    let pinned = queue.pinned()?;
    let mut sized: Vec<(usize, u64, usize)> = Vec::new();
    let mut total: usize = 0;
    {
        let images = images.lock().map_err(|e| e.to_string())?;
        // Total includes protected frames: the budget bounds overall
        // retained memory, not just the evictable share.
        for id in images.known_ids() {
            total += images.retained_bytes(id).unwrap_or(0);
        }
        for (idx, id) in candidates {
            sized.push((idx, id, images.retained_bytes(id).unwrap_or(0)));
        }
    }
    let budget = pixel_budget_bytes();
    for (idx, id, bytes) in sized {
        if total <= budget {
            break;
        }
        if Some(id) == pinned {
            continue;
        }
        let mut images = images.lock().map_err(|e| e.to_string())?;
        images.close(id);
        drop(images);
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
    let (image, pyramid, fresh_write, stamp): (_, _, FreshWrite, _) =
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
            let image = Images::decode_stage(&path)?;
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
                    return Ok((image, pyramid, None, Some(*stamp)));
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
            Ok::<_, String>((image, pyramid, fresh_write, stamp))
        })
        .await
        .map_err(|e| e.to_string())??;

    // Fire-and-forget write + prune: only on a fresh build (a cache hit has
    // nothing new to persist) with a usable stamp+cache_path pair. Never
    // awaited -- activation must return at decode+insert speed, not
    // decode+insert+encode+fsync speed. Clones the pyramid (~336MB memcpy,
    // tens of ms) for the background task rather than the alternatives:
    // writing before insert would hold the zstd encode on the activation
    // path (slower, not faster); encoding to bytes here on the blocking
    // stage just relocates the same expensive work instead of backgrounding
    // it. This mirrors the probs-cache fire-and-forget restore in
    // `activate_frame` (`spawn` wrapping `spawn_blocking`), just a write
    // instead of a read.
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
        source,
    };
    let mut images = images.lock().map_err(|e| e.to_string())?;
    Ok(images.insert(prepared))
}

/// `activate_frame`'s fresh-decode path: `decode_and_insert` plus the
/// activation-only supersede step. Neither the reuse path (already resident)
/// nor activation's other UI-contract steps -- the "decoding" progress emit,
/// the probs-cache restore, `roll.touch`, `evict_over_budget`, and the
/// terminal "ready" emit -- live here; `activate_frame` keeps them.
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
    match roll.set_image_id(generation, index, info.id)? {
        roll::SetImageId::Written(Some(superseded)) => {
            let mut images = images.lock().map_err(|e| e.to_string())?;
            images.close(superseded);
        }
        roll::SetImageId::Written(None) => {}
        roll::SetImageId::GenerationLost => {
            let mut images = images.lock().map_err(|e| e.to_string())?;
            images.close(info.id);
            return Ok(None);
        }
    }
    Ok(Some(info))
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
    detector: State<'_, detect::DetectorState>,
    index: usize,
    generation: u64,
) -> Result<Option<ImageInfo>, String> {
    #[cfg(debug_assertions)]
    eprintln!("[activate] frame {index} requested");
    // Reuse path: already activated and the registry still has it.
    if let Some(id) = roll.image_id(index)? {
        let known = {
            let images = images.lock().map_err(|e| e.to_string())?;
            images.image(id)
        };
        if let Some(image) = known {
            let (levels, revs) = {
                let images = images.lock().map_err(|e| e.to_string())?;
                let levels = images
                    .level_dims(id)
                    .ok_or_else(|| format!("no image {id}"))?;
                (levels, images.tile_revs(id).unwrap_or_default())
            };
            let info = ImageInfo {
                id,
                width: image.width,
                height: image.height,
                levels: levels
                    .into_iter()
                    .map(|(width, height)| images::LevelInfo { width, height })
                    .collect(),
                revs,
            };
            // Reuse path never emits "decoding"/"building-pyramid", but the
            // frontend's loading state is only cleared on "ready" -- without
            // this emit, reactivating a cached frame wedges the loader
            // forever since no terminal event ever arrives.
            let _ = app.emit("app-progress", Progress { id, stage: "ready" });
            #[cfg(debug_assertions)]
            eprintln!("[activate] frame {index} reused id {id}");
            roll.touch(index)?; // recency drives byte-budget eviction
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
        // post-registration steps too -- touch/evict would act on the NEW
        // roll's frame at this index, and the "ready" emit would clear a
        // loader that belongs to whatever the swap put on screen. The
        // frontend clears its own loading state on the null result.
        #[cfg(debug_assertions)]
        eprintln!("[activate] frame {index} lost to a roll swap; discarded");
        return Ok(None);
    };

    // Decode-path frames start with no probs; restore a cache hit so a
    // scanned frame becomes detection-ready across relaunches without
    // re-running the (seconds-long) detector. The cache stores u8 and the
    // registry now retains u8, so the read lands directly -- no
    // dequantize-to-f32 step. Fire-and-forget: the restore
    // costs file IO plus a pyramid build, and
    // awaiting it here made every first frame visit seconds slower (field
    // report) -- activation must return at decode speed. A stale or closed
    // id is harmless: set_probs_built validates and drops the result.
    // Read path only (cache lookup, not a write): a race against a
    // concurrent model swap is a benign cache miss.
    if let (Some((roll_dir, file_name)), Some(hash)) =
        (roll.frame_for_image(info.id)?, detector.hash())
    {
        let cache_path = roll::probs_cache_path(&roll_dir, &file_name);
        let source_path = roll_dir.join(&file_name);
        let (width, height) = (info.width, info.height);
        let level_dims: Vec<(u32, u32)> = info.levels.iter().map(|l| (l.width, l.height)).collect();
        let app_for_restore = app.clone();
        let id = info.id;
        tauri::async_runtime::spawn(async move {
            let hit = tauri::async_runtime::spawn_blocking(move || {
                let stamp = stamp_or_skip(&source_path)?;
                cache::read_probs(&cache_path, width, height, &hash, &stamp)
                    .map(|probs| (build_prob_pyramid_u8(&probs, &level_dims), probs))
            })
            .await
            .ok()
            .flatten();
            if let Some((pyramid, probs)) = hit {
                if let Ok(mut guard) = app_for_restore.state::<Mutex<Images>>().lock() {
                    guard.set_probs_built(id, probs, pyramid, hash);
                }
                emit_tiles_revised(&app_for_restore, id);
            }
        });
    }

    roll.touch(index)?;
    let queue = app.state::<jobs::JobQueue>();
    evict_over_budget(&images, &roll, &queue, index)?;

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
