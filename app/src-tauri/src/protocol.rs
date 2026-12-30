use std::sync::Mutex;

use crate::images::Images;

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
        Layer::Rgba | Layer::Probs { .. } | Layer::Healed { .. } => {
            let Ok(images) = images.lock() else {
                return respond(500, Vec::new(), 0, 0);
            };
            match layer {
                Layer::Rgba => match images.tile(id, level, tx, ty) {
                    Some(tile) => respond(200, tile.rgba, tile.width, tile.height),
                    None => {
                        #[cfg(debug_assertions)]
                        eprintln!(
                            "[tiles] 404 rgba {path}: known image ids {:?}",
                            images.known_ids()
                        );
                        respond(404, Vec::new(), 0, 0)
                    }
                },
                Layer::Probs { rev } => match images.prob_tile(id, rev, level, tx, ty) {
                    Some((w, h, bytes)) => respond(200, bytes, w, h),
                    None => {
                        // Expected when a re-detect just landed; still logged in dev so
                        // blank-canvas sessions can tell harmless probs 404s from real
                        // rgba ones.
                        #[cfg(debug_assertions)]
                        eprintln!("[tiles] 404 probs {path} (not the current detection)");
                        respond(404, Vec::new(), 0, 0)
                    }
                },
                Layer::Healed { rev } => match images.healed_tile(id, rev, level, tx, ty) {
                    Some(tile) => respond(200, tile.rgba, tile.width, tile.height),
                    None => {
                        #[cfg(debug_assertions)]
                        eprintln!("[tiles] 404 healed {path} (not the current heal)");
                        respond(404, Vec::new(), 0, 0)
                    }
                },
                Layer::Thumb => unreachable!(),
            }
        }
    }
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
        }
    }
}
