use std::sync::Mutex;

use tauri::Manager;

use crate::images::{prob_tile, Images};

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum Layer {
    Rgba,
    /// `rev` as in [`crate::images::TileRevs`]; any but the current one 404s.
    Probs {
        rev: u64,
    },
    Thumb,
    Healed {
        rev: u64,
    },
}

/// Parses:
/// - "/{id}/{level}/{tx}/{ty}" (Rgba)
/// - "/probs/{id}/{rev}/{level}/{tx}/{ty}" (Probs)
/// - "/healed/{id}/{rev}/{level}/{tx}/{ty}" (Healed)
/// - "/thumb/{index}" (Thumb; level/tx/ty are unused and returned as 0)
///
/// Leading slash optional on all four forms.
pub fn parse_tile_path(path: &str) -> Option<(Layer, u64, u8, u32, u32)> {
    let trimmed = path.trim_start_matches('/');
    if let Some(rest) = trimmed.strip_prefix("thumb/") {
        if rest.is_empty() {
            return None;
        }
        let mut parts = rest.split('/');
        let index = parts.next()?.parse().ok()?;
        if parts.next().is_some() {
            return None;
        }
        return Some((Layer::Thumb, index, 0, 0, 0));
    }
    let mut parts = trimmed.split('/');
    let first = parts.next()?;
    let (layer, id) = match first {
        "probs" | "healed" => {
            let id = parts.next()?.parse().ok()?;
            let rev = parts.next()?.parse().ok()?;
            let layer = if first == "probs" {
                Layer::Probs { rev }
            } else {
                Layer::Healed { rev }
            };
            (layer, id)
        }
        id => (Layer::Rgba, id.parse().ok()?),
    };
    let level = parts.next()?.parse().ok()?;
    let tx = parts.next()?.parse().ok()?;
    let ty = parts.next()?.parse().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some((layer, id, level, tx, ty))
}

pub fn tile_response(
    images: &Mutex<Images>,
    roll: &Mutex<Option<crate::roll::Roll>>,
    path: &str,
) -> tauri::http::Response<Vec<u8>> {
    let respond = |status: u16, body: Vec<u8>, w: u32, h: u32| {
        let mut builder = tauri::http::Response::builder()
            .status(status)
            .header("Content-Type", "application/octet-stream")
            .header("Access-Control-Allow-Origin", "*")
            // Without this, cross-origin JS sees the custom headers as null
            // and uploads 0x0 textures: a blank canvas with no errors.
            .header(
                "Access-Control-Expose-Headers",
                "x-tile-width, x-tile-height",
            );
        if status == 200 {
            builder = builder
                .header("x-tile-width", w.to_string())
                .header("x-tile-height", h.to_string());
        }
        builder
            .body(body)
            .expect("static response headers are valid")
    };
    let respond_png = |status: u16, body: Vec<u8>| {
        tauri::http::Response::builder()
            .status(status)
            .header("Content-Type", "image/png")
            .header("Access-Control-Allow-Origin", "*")
            .body(body)
            .expect("static response headers are valid")
    };
    let Some((layer, id, level, tx, ty)) = parse_tile_path(path) else {
        #[cfg(debug_assertions)]
        eprintln!("[tiles] 400 malformed path: {path}");
        return respond(400, Vec::new(), 0, 0);
    };
    match layer {
        Layer::Thumb => {
            let index = id as usize;
            let Ok(roll_guard) = roll.lock() else {
                return respond_png(500, Vec::new());
            };
            let Some(roll) = roll_guard.as_ref() else {
                #[cfg(debug_assertions)]
                eprintln!("[tiles] 404 thumb {path}: no roll open");
                return respond_png(404, Vec::new());
            };
            let Some(frame) = roll.frames.get(index) else {
                #[cfg(debug_assertions)]
                eprintln!(
                    "[tiles] 404 thumb {path}: index out of range ({} frames)",
                    roll.frames.len()
                );
                return respond_png(404, Vec::new());
            };
            let thumb_path = crate::roll::thumb_path(&roll.dir, &frame.file_name);
            // Drop the roll lock before touching the filesystem: `fs::read`
            // can block on I/O, and holding the mutex across it would stall
            // every other roll command (activate_frame, approve, threshold
            // edits) for the duration of a slow disk read.
            drop(roll_guard);
            match std::fs::read(&thumb_path) {
                Ok(bytes) => respond_png(200, bytes),
                Err(_) => {
                    #[cfg(debug_assertions)]
                    eprintln!(
                        "[tiles] 404 thumb {path}: {} not yet written",
                        thumb_path.display()
                    );
                    respond_png(404, Vec::new())
                }
            }
        }
        // Only the lookup holds the registry lock: a copy of up to 1 MB per
        // tile would make every other user of the registry wait.
        Layer::Rgba | Layer::Healed { .. } => {
            let Ok(pyramid) = images.lock().map(|images| match layer {
                Layer::Healed { rev } => images.healed_pyramid(id, rev),
                _ => images.pyramid(id),
            }) else {
                return respond(500, Vec::new(), 0, 0);
            };
            match pyramid.and_then(|p| p.tile(level, tx, ty)) {
                Some(tile) => respond(200, tile.rgba, tile.width, tile.height),
                None => {
                    #[cfg(debug_assertions)]
                    eprintln!("[tiles] 404 {path}: closed, replaced or out of range");
                    respond(404, Vec::new(), 0, 0)
                }
            }
        }
        Layer::Probs { rev } => {
            let Ok(probs) = images.lock().map(|images| images.prob_layers(id, rev)) else {
                return respond(500, Vec::new(), 0, 0);
            };
            match probs.and_then(|p| prob_tile(&p, level, tx, ty)) {
                Some((w, h, bytes)) => respond(200, bytes, w, h),
                None => {
                    // Expected when a re-detect just landed; still logged in dev so
                    // blank-canvas sessions can tell harmless probs 404s from real
                    // rgba ones.
                    #[cfg(debug_assertions)]
                    eprintln!("[tiles] 404 probs {path} (not the current detection)");
                    respond(404, Vec::new(), 0, 0)
                }
            }
        }
    }
}

/// Answers a tiles:// request from a worker thread. The webview calls the
/// scheme handler on the main thread, where a tile copy, a thumbnail read or
/// a wait for the registry lock would all stall the window.
///
/// Every request gets an answer: one left open would keep its tile marked as
/// loading in the viewer for good.
pub fn serve<R: tauri::Runtime>(
    app: tauri::AppHandle<R>,
    path: String,
    respond: impl FnOnce(tauri::http::Response<Vec<u8>>) + Send + 'static,
) {
    tauri::async_runtime::spawn_blocking(move || {
        respond(answer(|| {
            let images = app.state::<Mutex<Images>>();
            let roll = app.state::<crate::roll::RollState>();
            tile_response(&images, &roll.roll, &path)
        }));
    });
}

/// `work`'s response, or a bare 500 if it panics.
fn answer(work: impl FnOnce() -> tauri::http::Response<Vec<u8>>) -> tauri::http::Response<Vec<u8>> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).unwrap_or_else(|_| {
        let mut failed = tauri::http::Response::new(Vec::new());
        *failed.status_mut() = tauri::http::StatusCode::INTERNAL_SERVER_ERROR;
        failed
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_valid_paths() {
        assert_eq!(parse_tile_path("/3/1/7/2"), Some((Layer::Rgba, 3, 1, 7, 2)));
        assert_eq!(parse_tile_path("3/1/7/2"), Some((Layer::Rgba, 3, 1, 7, 2)));
    }

    #[test]
    fn rejects_garbage() {
        assert_eq!(parse_tile_path("/3/1/7"), None);
        assert_eq!(parse_tile_path("/3/1/7/2/9"), None);
        assert_eq!(parse_tile_path("/a/b/c/d"), None);
        assert_eq!(parse_tile_path(""), None);
        assert_eq!(parse_tile_path("/-1/0/0/0"), None);
    }

    #[test]
    fn parses_probs_layer() {
        assert_eq!(
            parse_tile_path("/probs/3/9/1/7/2"),
            Some((Layer::Probs { rev: 9 }, 3, 1, 7, 2))
        );
        assert_eq!(parse_tile_path("/3/1/7/2"), Some((Layer::Rgba, 3, 1, 7, 2)));
        assert_eq!(parse_tile_path("/probs/3/1/7/2"), None);
        assert_eq!(parse_tile_path("/unknown/3/1/7/2"), None);
    }

    #[test]
    fn parses_thumb_layer() {
        assert_eq!(
            parse_tile_path("/thumb/7"),
            Some((Layer::Thumb, 7, 0, 0, 0))
        );
        assert_eq!(parse_tile_path("thumb/0"), Some((Layer::Thumb, 0, 0, 0, 0)));
        assert_eq!(parse_tile_path("/thumb/"), None);
        assert_eq!(parse_tile_path("/thumb/x"), None);
        assert_eq!(parse_tile_path("/thumb/7/8"), None);
    }

    #[test]
    fn missing_tile_is_404_and_malformed_is_400() {
        let images = Mutex::new(Images::default());
        let roll = Mutex::new(None);
        assert_eq!(tile_response(&images, &roll, "/1/0/0/0").status(), 404);
        assert_eq!(tile_response(&images, &roll, "/nope").status(), 400);
    }

    /// A registry holding one 1100x600 grey image, id 1: three levels, the
    /// first with a 3x2 grid.
    fn one_image() -> Images {
        let image = std::sync::Arc::new(fd_io::ImageBuf {
            width: 1100,
            height: 600,
            channels: 1,
            data: fd_io::PixelData::U8(vec![7; 1100 * 600]),
            icc: None,
            exif: None,
        });
        let mut images = Images::default();
        let info = images.insert(crate::images::Prepared {
            pyramid: Images::pyramid_stage(&image),
            image,
            stamp: None,
            meta: Default::default(),
            source: "scan.png".into(),
        });
        assert_eq!(info.id, 1);
        assert!(images.set_probs(1, vec![9; 1100 * 600]));
        images
    }

    #[test]
    fn tiles_outside_the_image_are_clean_errors() {
        let images = Mutex::new(one_image());
        let roll = Mutex::new(None);
        let status = |path: &str| tile_response(&images, &roll, path).status().as_u16();
        let edge = tile_response(&images, &roll, "/1/0/2/1");
        assert_eq!(edge.status(), 200);
        assert_eq!(edge.body().len(), (1100 - 1024) * (600 - 512) * 4);
        assert_eq!(edge.headers()["x-tile-width"], "76");
        assert_eq!(edge.headers()["x-tile-height"], "88");
        assert_eq!(status("/probs/1/1/0/2/1"), 200);
        for path in [
            "/1/0/3/0",
            "/1/0/0/2",
            "/1/3/0/0",
            "/1/255/0/0",
            "/1/0/4294967295/4294967295",
            "/2/0/0/0",
            "/probs/1/1/0/3/0",
            "/probs/1/1/255/0/0",
            "/probs/1/1/0/4294967295/4294967295",
            "/probs/1/2/0/0/0",
            "/healed/1/0/0/0/0",
            "/healed/1/1/0/0/0",
        ] {
            assert_eq!(status(path), 404, "{path}");
        }
        for path in [
            "/1/256/0/0",
            "/1/0/4294967296/0",
            "/1/0/-1/0",
            "/1/0/0/0/",
            "/1/0/0/%30",
            "/18446744073709551616/0/0/0",
            "/probs/1/x/0/0/0",
            "//",
        ] {
            assert_eq!(status(path), 400, "{path}");
        }
    }

    #[test]
    fn requests_are_answered_off_the_calling_thread() {
        // The webview calls the handler on the main thread. Holding the
        // registry lock here stands in for a main thread that is busy: the
        // call must return at once, and the answer come from elsewhere.
        let app = tauri::test::mock_app();
        app.manage(Mutex::new(one_image()));
        app.manage(crate::roll::RollState::default());
        let (tx, rx) = std::sync::mpsc::channel();
        {
            let state = app.state::<Mutex<Images>>();
            let _busy = state.lock().unwrap();
            for path in ["/1/2/0/0", "/thumb/0", "/nope"] {
                let tx = tx.clone();
                serve(app.handle().clone(), path.to_string(), move |response| {
                    tx.send((
                        path,
                        response.status().as_u16(),
                        std::thread::current().id(),
                    ))
                    .unwrap();
                });
            }
        }
        let mut answers: Vec<_> = (0..3)
            .map(|_| rx.recv_timeout(std::time::Duration::from_secs(30)).unwrap())
            .map(|(path, status, thread)| {
                assert_ne!(thread, std::thread::current().id());
                (path, status)
            })
            .collect();
        answers.sort();
        assert_eq!(
            answers,
            [("/1/2/0/0", 200), ("/nope", 400), ("/thumb/0", 404)]
        );
    }

    #[test]
    fn a_panic_still_gets_an_answer() {
        assert_eq!(answer(|| panic!("on purpose")).status(), 500);
    }

    #[test]
    fn probs_tile_404_before_detection() {
        let images = Mutex::new(Images::default());
        let roll = Mutex::new(None);
        assert_eq!(
            tile_response(&images, &roll, "/probs/1/0/0/0/0").status(),
            404
        );
    }

    #[test]
    fn thumb_404_when_no_roll_open() {
        let images = Mutex::new(Images::default());
        let roll = Mutex::new(None);
        assert_eq!(tile_response(&images, &roll, "/thumb/0").status(), 404);
    }

    #[test]
    fn thumb_404_when_file_not_yet_written() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.tif"), b"x").unwrap();
        let images = Mutex::new(Images::default());
        let opened = crate::roll::Roll::open(dir.path()).unwrap();
        let roll = Mutex::new(Some(opened));
        // frame 0 exists but its thumbnail was never written by the queue
        assert_eq!(tile_response(&images, &roll, "/thumb/0").status(), 404);
        // out-of-range index also 404s, not a panic
        assert_eq!(tile_response(&images, &roll, "/thumb/9").status(), 404);
    }

    #[test]
    fn thumb_200_serves_png_bytes_with_the_right_content_type() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.tif"), b"x").unwrap();
        let opened = crate::roll::Roll::open(dir.path()).unwrap();
        let thumb_path = crate::roll::thumb_path(&opened.dir, &opened.frames[0].file_name);
        let rgba = vec![10u8, 20, 30, 255];
        crate::roll::write_thumbnail(&rgba, 1, 1, &thumb_path).unwrap();
        let images = Mutex::new(Images::default());
        let roll = Mutex::new(Some(opened));
        let resp = tile_response(&images, &roll, "/thumb/0");
        assert_eq!(resp.status(), 200);
        assert_eq!(resp.headers().get("Content-Type").unwrap(), "image/png");
        assert!(!resp.body().is_empty());
    }

    #[test]
    fn thumb_stays_matched_to_its_file_after_indices_shift() {
        // Regression for thumbnails keyed by index: if a file is added
        // between sessions and shifts every later frame's index by one, an
        // index-keyed thumbnail would silently serve the wrong image for
        // every frame after the insertion point. Name-keyed thumbnails must
        // not have this problem.
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("b.tif"), b"x").unwrap();
        let first_open = crate::roll::Roll::open(dir.path()).unwrap();
        assert_eq!(first_open.frames[0].file_name, "b.tif");
        let b_thumb = crate::roll::thumb_path(&first_open.dir, "b.tif");
        crate::roll::write_thumbnail(&[1, 2, 3, 4], 1, 1, &b_thumb).unwrap();

        // A new file sorts before "b.tif" and shifts it from index 0 to 1.
        std::fs::write(dir.path().join("a.tif"), b"x").unwrap();
        let reopened = crate::roll::Roll::open(dir.path()).unwrap();
        assert_eq!(reopened.frames[1].file_name, "b.tif");

        let images = Mutex::new(Images::default());
        let roll = Mutex::new(Some(reopened));
        // Index 1 now resolves to b.tif's thumbnail, not whatever an
        // index-keyed scheme would have stored under key 1 (nothing, here,
        // since b.tif was scanned back when it was still index 0).
        let resp = tile_response(&images, &roll, "/thumb/1");
        assert_eq!(resp.status(), 200);
        assert!(!resp.body().is_empty());

        // The new file at index 0 has no thumbnail yet -- 404, not a's
        // content borrowed from wherever index 0 used to point.
        let images2 = Mutex::new(Images::default());
        let roll2_dir = crate::roll::Roll::open(dir.path()).unwrap();
        let roll2 = Mutex::new(Some(roll2_dir));
        assert_eq!(tile_response(&images2, &roll2, "/thumb/0").status(), 404);
    }

    #[test]
    fn parses_healed_layer() {
        assert_eq!(
            parse_tile_path("/healed/3/9/1/7/2"),
            Some((Layer::Healed { rev: 9 }, 3, 1, 7, 2))
        );
        assert_eq!(parse_tile_path("/healed/3/1/7/2"), None);
        assert_eq!(parse_tile_path("/healed/3/9/1/7/2/9"), None);
    }

    #[test]
    fn healed_tile_404_before_heal() {
        let images = Mutex::new(Images::default());
        let roll = Mutex::new(None);
        assert_eq!(
            tile_response(&images, &roll, "/healed/1/0/0/0/0").status(),
            404
        );
    }

    /// Resident memory of this process in MB, as the system sees it.
    fn resident_mb() -> i64 {
        let ps = std::process::Command::new("ps")
            .args(["-o", "rss=", "-p", &std::process::id().to_string()])
            .output()
            .unwrap();
        let kb = String::from_utf8(ps.stdout).unwrap();
        kb.trim().parse::<i64>().unwrap() / 1024
    }

    fn millis(since: std::time::Instant) -> f64 {
        since.elapsed().as_secs_f64() * 1000.0
    }

    /// Prints what a frame costs in time and memory; asserts nothing.
    /// cargo test --release -p unduster-app measure_frame_cost -- --ignored --nocapture
    #[test]
    #[ignore = "a measurement: slow, and needs about 4 GB"]
    fn measure_frame_cost() {
        use std::sync::Arc;
        use std::time::Instant;
        for (width, height) in [(6000u32, 4000u32), (12240, 8160)] {
            let pixels = width as usize * height as usize;
            println!("{width}x{height} RGB16, {} MP", pixels / 1_000_000);
            let start_mb = resident_mb();
            let data = (0..pixels * 3)
                .map(|i| (i.wrapping_mul(2654435761) >> 7) as u16)
                .collect();
            let image = Arc::new(fd_io::ImageBuf {
                width,
                height,
                channels: 3,
                data: fd_io::PixelData::U16(data),
                icc: None,
                exif: None,
            });
            for _ in 0..3 {
                let t = Instant::now();
                std::hint::black_box(Images::pyramid_stage(&image));
                println!("  pyramid build        {:8.1} ms", millis(t));
            }
            let mut images = Images::default();
            let id = images
                .insert(crate::images::Prepared {
                    pyramid: Images::pyramid_stage(&image),
                    image: image.clone(),
                    stamp: None,
                    meta: Default::default(),
                    source: "scan.tif".into(),
                })
                .id;
            let report = |images: &Images, what: &str| {
                println!(
                    "  {what:20} {:5} MB counted, {:5} MB resident",
                    images.retained_bytes(id).unwrap() / (1024 * 1024),
                    resident_mb() - start_mb
                );
            };
            report(&images, "opened");
            let t = Instant::now();
            assert!(images.set_probs(id, (0..pixels).map(|i| (i % 251) as u8).collect()));
            println!("  probabilities stored {:8.1} ms", millis(t));
            report(&images, "detected");
            let healed = Arc::new((*image).clone());
            let pyramid = fd_tiles::Pyramid::build(&healed);
            assert!(images.set_healed(id, healed, pyramid, Arc::new(vec![true; pixels]), None));
            report(&images, "healed");

            let images = Mutex::new(images);
            let roll = Mutex::new(None);
            let mut times = Vec::new();
            for ty in 0..height.div_ceil(512) {
                for tx in 0..width.div_ceil(512) {
                    let t = Instant::now();
                    let tile = tile_response(&images, &roll, &format!("/{id}/0/{tx}/{ty}"));
                    times.push(millis(t));
                    assert_eq!(tile.status(), 200);
                }
            }
            times.sort_by(f64::total_cmp);
            println!(
                "  {} tiles: median {:.3} ms, 95% {:.3} ms, all {:.1} ms",
                times.len(),
                times[times.len() / 2],
                times[times.len() * 95 / 100],
                times.iter().sum::<f64>()
            );
            // Last, because its copy of the frame would blur the memory above.
            let mut tagged = (*image).clone();
            tagged.icc = Some(moxcms::ColorProfile::new_adobe_rgb().encode().unwrap());
            let t = Instant::now();
            std::hint::black_box(fd_tiles::Pyramid::build(&tagged));
            println!("  build with a profile {:8.1} ms", millis(t));
        }
    }
}
