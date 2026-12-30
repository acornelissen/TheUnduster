//! The whole job path on a small roll: the real commands, queue, worker and
//! caches, on Tauri's mock runtime with the fixture models. Exports are
//! compared with a heal worked out here, straight from the source file.

use std::path::{Path, PathBuf};
use std::sync::{mpsc, Mutex};
use std::time::Duration;

use fd_io::{ExportFormat, ImageBuf, PixelData};
use moxcms::ColorProfile;
use serde_json::Value;
use tauri::{Listener, Manager};

use crate::detect::Film;
use crate::export_commands::{enqueue_exports, export_frame, ExportEnqueueOutcome, SingleExport};
use crate::heal_pipeline::HealInputs;
use crate::images::{self, Images};
use crate::jobs::{JobKind, JobQueue};
use crate::masks::{self, Stroke};
use crate::roll::{RollInfo, RollState};
use crate::{
    activation, detect, image_commands, job_worker, models, roll_commands, scan, DetectorLoadError,
};

const W: usize = 96;
const H: usize = 64;
/// Middle of the bright speck drawn into every scan, which the demo detector
/// finds.
const SPECK: [f32; 2] = [33.0, 23.0];

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../engine/fixtures")
        .join(name)
}

/// Grey with a little texture and one bright speck.
fn grey_level(i: usize) -> u8 {
    let (x, y) = (i % W, i / W);
    let texture = (i * 37 % 5) as u8;
    let speck = (30..36).contains(&x) && (20..26).contains(&y);
    texture + if speck { 250 } else { 120 }
}

struct Session {
    app: tauri::App<tauri::test::MockRuntime>,
    events: mpsc::Receiver<(&'static str, Value)>,
    /// The frames that got a thumbnail.
    thumbs: mpsc::Receiver<u64>,
    roll: tempfile::TempDir,
    out: tempfile::TempDir,
    /// The choice for JPEG scans.
    format: std::cell::Cell<ExportFormat>,
    strokes_seq: std::cell::Cell<u64>,
}

impl Session {
    /// A roll with a 16-bit colour TIFF and an 8-bit grey PNG.
    fn new() -> Session {
        let roll = tempfile::tempdir().unwrap();
        let deep = (0..W * H * 3)
            .map(|i| grey_level(i / 3) as u16 * 257 + (i % 3) as u16)
            .collect();
        let grey = (0..W * H).map(grey_level).collect();
        for (name, channels, data) in [
            ("raw0.tif", 3, PixelData::U16(deep)),
            ("raw1.png", 1, PixelData::U8(grey)),
        ] {
            let img = ImageBuf {
                width: W as u32,
                height: H as u32,
                channels,
                data,
                icc: None,
                exif: None,
            };
            fd_io::encode(&roll.path().join(name), &img).unwrap();
        }

        let app = tauri::test::mock_app();
        app.manage(Mutex::new(Images::default()));
        app.manage(detect::DetectorState::default());
        app.manage(DetectorLoadError::default());
        app.manage(detect::InpainterState::default());
        app.manage(models::ModelStore::default());
        app.manage(RollState::default());
        app.manage(JobQueue::default());
        app.state::<detect::InpainterState>()
            .load_fixture(&fixture("tiny-inpaint.onnx"))
            .unwrap();
        let (tx, events) = mpsc::channel();
        for name in [
            "roll-revised",
            "roll-progress",
            "roll-frame-error",
            "roll-done",
            "export-held",
            "job-done",
            "job-error",
        ] {
            let tx = tx.clone();
            app.listen(name, move |e| {
                let _ = tx.send((name, serde_json::from_str(e.payload()).unwrap()));
            });
        }
        let (tx, thumbs) = mpsc::channel();
        app.listen("roll-thumb", move |e| {
            let event: Value = serde_json::from_str(e.payload()).unwrap();
            let _ = tx.send(event["index"].as_u64().unwrap());
        });
        Session {
            app,
            events,
            thumbs,
            roll,
            out: tempfile::tempdir().unwrap(),
            format: Default::default(),
            strokes_seq: Default::default(),
        }
    }

    fn with_detector() -> Session {
        let session = Session::new();
        session.load_detector("demo-detector.onnx");
        session
    }

    fn load_detector(&self, name: &str) {
        let detector = self.app.state::<detect::DetectorState>();
        detector.load_fixture(&fixture(name)).unwrap();
    }

    /// The next event called `name`, and everything that came before it.
    fn wait_for(&self, name: &str) -> (Value, Vec<(&'static str, Value)>) {
        let mut earlier = Vec::new();
        loop {
            let event = self
                .events
                .recv_timeout(Duration::from_secs(120))
                .unwrap_or_else(|_| panic!("no {name}; got {earlier:?}"));
            if event.0 == name {
                return (event.1, earlier);
            }
            assert_ne!(event.0, "job-error", "{}", event.1);
            earlier.push(event);
        }
    }

    /// Opens the roll as inverted negatives, unless it is known already.
    fn open(&self) -> RollInfo {
        let info = self.open_unasked();
        if info.film.is_none() {
            self.set_film(None, Film::Negative);
        }
        info
    }

    fn set_film(&self, index: Option<usize>, film: Film) {
        let generation = self.app.state::<RollState>().generation();
        roll_commands::set_film(self.app.state(), index, film, generation).unwrap();
    }

    fn open_unasked(&self) -> RollInfo {
        let dir = self.roll.path().display().to_string();
        roll_commands::open_roll(self.app.state(), self.app.state(), self.app.state(), dir).unwrap()
    }

    /// Scans the open roll; returns roll-done and the events before it, apart
    /// from the roll being handed to the detector.
    fn scan(&self) -> (Value, Vec<(&'static str, Value)>) {
        scan::scan_roll(self.app.handle().clone(), self.app.state()).unwrap();
        let (done, mut events) = self.wait_for("roll-done");
        events.retain(|(name, _)| *name != "roll-revised");
        (done, events)
    }

    fn activate(&self, index: usize) -> u64 {
        let info = tauri::async_runtime::block_on(activation::activate_frame(
            self.app.handle().clone(),
            self.app.state(),
            self.app.state(),
            index,
            self.app.state::<RollState>().generation(),
        ));
        info.unwrap().unwrap().id
    }

    fn paint(&self, index: usize, strokes: &[Stroke]) {
        let seq = self.strokes_seq.get() + 1;
        self.strokes_seq.set(seq);
        roll_commands::set_frame_strokes(
            self.app.state(),
            index,
            strokes.to_vec(),
            vec![],
            seq,
            self.app.state::<RollState>().generation(),
        )
        .unwrap();
    }

    fn approve(&self, index: usize) {
        let generation = self.app.state::<RollState>().generation();
        roll_commands::approve_frame(self.app.state(), index, true, generation).unwrap();
    }

    fn enqueue_heal(&self, index: usize) {
        self.enqueue(JobKind::Heal, index);
    }

    fn enqueue(&self, kind: JobKind, index: usize) {
        let app = self.app.handle().clone();
        job_worker::enqueue_job(app, self.app.state(), self.app.state(), kind, index, true)
            .unwrap();
    }

    /// Runs a prefetch and returns whether the frame is resident after it.
    fn prefetch(&self, index: usize) -> bool {
        job_worker::enqueue_job(
            self.app.handle().clone(),
            self.app.state(),
            self.app.state(),
            JobKind::Prefetch,
            index,
            false,
        )
        .unwrap();
        self.wait_for("job-done");
        let roll = self.app.state::<RollState>();
        roll.image_id(index).unwrap().is_some()
    }

    fn heal(&self, index: usize) {
        self.enqueue_heal(index);
        let (done, _) = self.wait_for("job-done");
        assert_eq!(
            (&done["kind"], &done["index"]),
            (&"heal".into(), &index.into())
        );
    }

    /// What the viewer reports when it shows the healed frame.
    fn look_at_heal(&self, id: u64) {
        let revs = self
            .app
            .state::<Mutex<Images>>()
            .lock()
            .unwrap()
            .tile_revs(id);
        let rev = revs.unwrap().healed;
        roll_commands::heal_shown(self.app.state(), self.app.state(), id, rev).unwrap();
    }

    fn export_anyway(&self, held: Vec<usize>) {
        let generation = self.app.state::<RollState>().generation();
        roll_commands::accept_held_heals(self.app.state(), held, generation).unwrap();
    }

    /// Exports the approved frames, waits for them, and returns how many were
    /// exported and how many skipped as up to date. None may be held.
    fn export(&self) -> (usize, usize) {
        let (written, skipped, held) = self.try_export();
        assert!(held.is_empty(), "held for review: {held:?}");
        (written, skipped)
    }

    fn enqueue_export(
        &self,
        folder: &Path,
        replace: &[&str],
    ) -> Result<ExportEnqueueOutcome, String> {
        enqueue_exports(
            self.app.handle().clone(),
            self.app.state(),
            self.app.state(),
            folder.display().to_string(),
            false,
            replace.iter().map(|name| name.to_string()).collect(),
            self.format.get(),
        )
    }

    /// Like `export`, and also returns the frames held for review.
    fn try_export(&self) -> (usize, usize, Vec<usize>) {
        let outcome = self.enqueue_export(self.out.path(), &[]);
        let ExportEnqueueOutcome::Queued { queued, skipped } = outcome.unwrap() else {
            panic!("the export asked a question");
        };
        let mut held = Vec::new();
        for _ in 0..queued {
            let (done, earlier) = self.wait_for("job-done");
            assert_eq!(done["kind"], "export");
            for (name, event) in earlier {
                assert_eq!(name, "export-held");
                held.push(event["index"].as_u64().unwrap() as usize);
            }
        }
        (queued - held.len(), skipped, held)
    }

    fn healed_badges(&self) -> Vec<bool> {
        tauri::async_runtime::block_on(roll_commands::healed_cached_all(
            self.app.handle().clone(),
            self.app.state(),
        ))
        .unwrap()
    }

    fn sources(&self) -> Vec<Vec<u8>> {
        ["raw0.tif", "raw1.png"]
            .map(|name| std::fs::read(self.roll.path().join(name)).unwrap())
            .to_vec()
    }

    /// Checks the exported `name` against a heal made here from the source
    /// file with models of its own, and that nothing else moved.
    fn check_export(&self, name: &str, threshold: f32, strokes: &[Stroke]) {
        self.check_export_as(name, name, threshold, strokes);
    }

    /// The same for a scan exported under another name.
    fn check_export_as(&self, name: &str, exported: &str, threshold: f32, strokes: &[Stroke]) {
        let original = fd_io::decode(&self.roll.path().join(name)).unwrap();
        let detector = detect::DetectorState::default();
        detector
            .load_fixture(&fixture("demo-detector.onnx"))
            .unwrap();
        let probs = detector.detect(&original).unwrap();
        let detected = images::threshold_mask_from_probs(&probs, threshold);
        let (w, h) = (original.width, original.height);
        let mask = masks::compose_heal_mask(detected, w, h, 2, strokes).unwrap();
        let mut expected = original.clone();
        let mut inpainter = fd_heal::Inpainter::load(
            &detect::test_env(),
            &std::fs::read(fixture("tiny-inpaint.onnx")).unwrap(),
            fd_heal::OutputRange::ZeroToOne,
        )
        .unwrap();
        fd_heal::heal(&mut expected, &mask, Some(&mut inpainter)).unwrap();

        let exported = fd_io::decode(&self.out.path().join(exported)).unwrap();
        assert_eq!(
            exported.data, expected.data,
            "{name} is not the heal of its inputs"
        );
        let (before, after) = (original.to_f32(), exported.to_f32());
        let channels = original.channels as usize;
        for (i, &healed) in mask.iter().enumerate() {
            let pixel = i * channels..(i + 1) * channels;
            assert!(
                healed || before[pixel.clone()] == after[pixel],
                "{name}: pixel {i}"
            );
        }
    }

    /// Whether the export of `name` differs from the scan at a point.
    fn changed(&self, name: &str, at: [f32; 2]) -> bool {
        let pixel = |dir: &Path| {
            let img = fd_io::decode(&dir.join(name)).unwrap();
            let i = (at[1] as usize * W + at[0] as usize) * img.channels as usize;
            img.to_f32()[i]
        };
        pixel(self.roll.path()) != pixel(self.out.path())
    }
}

fn dab(at: [f32; 2], erase: bool) -> Stroke {
    Stroke {
        erase,
        radius: 9.0,
        points: vec![at],
        boxes: false,
        radii: vec![],
    }
}

#[test]
fn a_roll_from_open_to_export_and_back() {
    let session = Session::with_detector();
    let sources = session.sources();
    let info = session.open();
    assert_eq!(info.frames.len(), 2);

    // Scan: both specks found, nothing failed.
    let (done, events) = session.scan();
    assert_eq!(done["detector_problem"], Value::Null);
    let counts: Vec<_> = events
        .iter()
        .map(|(name, e)| (*name, &e["count"]))
        .collect();
    assert_eq!(counts, [("roll-progress", &1.into()); 2]);

    // Stroke and heal the frame on screen.
    let id = session.activate(0);
    let first = [dab([70.0, 50.0], false)];
    session.paint(0, &first);
    session.heal(0);
    assert_eq!(session.healed_badges(), [true, false]);

    // Frame 1 was never healed, so its export has to, and then waits for
    // somebody to look at the result.
    session.look_at_heal(id);
    for index in 0..2 {
        session.approve(index);
    }
    assert_eq!(session.try_export(), (1, 0, vec![1]));
    assert_eq!(session.healed_badges(), [true, true]);
    assert!(!session.out.path().join("raw1.png").exists());
    assert_eq!(session.try_export(), (0, 1, vec![1]), "still not seen");
    session.export_anyway(vec![1]);
    assert_eq!(session.export(), (1, 1));
    session.check_export("raw0.tif", 0.5, &first);
    session.check_export("raw1.png", 0.5, &[]);
    assert!(session.changed("raw0.tif", SPECK));
    assert!(session.changed("raw0.tif", [70.0, 50.0]));

    // Change the strokes and export at once: the heal on screen is not it,
    // and the new one takes its place there to be looked at.
    let second = [dab([15.0, 50.0], false)];
    session.paint(0, &second);
    assert_eq!(session.healed_badges(), [false, true]);
    assert_eq!(session.try_export(), (0, 1, vec![0]));
    session.check_export("raw0.tif", 0.5, &first);
    session.look_at_heal(id);
    assert_eq!(session.export(), (1, 1));
    session.check_export("raw0.tif", 0.5, &second);
    assert!(!session.changed("raw0.tif", [70.0, 50.0]));

    // Protect the speck, heal again, and look at the screen's own pixels.
    let third = [dab([15.0, 50.0], false), dab(SPECK, true)];
    session.paint(0, &third);
    session.heal(0);
    session.look_at_heal(id);
    let shown = {
        let images = session.app.state::<Mutex<Images>>();
        let images = images.lock().unwrap();
        let inputs = HealInputs {
            film: Some(Film::Negative),
            filter: images::MarkFilter {
                threshold: 0.5,
                min_area: 0,
            },
            strokes: third.to_vec(),
        };
        let stamp = images.source_stamp(id).unwrap();
        let digest = models(session.app.handle()).current_digest(&inputs, &stamp);
        images.healed_parts(id, &digest).unwrap().1
    };
    assert_eq!(session.export(), (1, 1));
    session.check_export("raw0.tif", 0.5, &third);
    assert!(!session.changed("raw0.tif", SPECK));
    let exported = fd_io::decode(&session.out.path().join("raw0.tif")).unwrap();
    assert_eq!(shown.data, exported.data);

    // Reopened, the roll knows all of it: nothing to scan, heal or export.
    let info = session.open();
    assert_eq!(info.notice, None);
    assert_eq!(info.frames[0].strokes, third);
    assert_eq!(info.frames[1].defect_count, Some(1));
    let (_, events) = session.scan();
    assert!(events.is_empty(), "scanned again: {events:?}");
    assert_eq!(session.healed_badges(), [true, true]);
    assert_eq!(session.export(), (0, 2));

    assert!(session.sources() == sources, "a scan was changed");
}

#[test]
fn a_colour_profile_changes_the_screen_and_nothing_else() {
    // The same samples with and without a profile, through scan, heal and
    // export.
    let run = |tagged: bool| {
        let session = Session::with_detector();
        if tagged {
            for (name, profile) in [
                ("raw0.tif", ColorProfile::new_pro_photo_rgb()),
                ("raw1.png", ColorProfile::new_gray_with_gamma(1.0)),
            ] {
                let path = session.roll.path().join(name);
                let mut scan = fd_io::decode(&path).unwrap();
                scan.icc = Some(profile.encode().unwrap());
                fd_io::encode(&path, &scan).unwrap();
            }
        }
        session.open();
        session.scan();
        ["raw0.tif", "raw1.png"].map(|name| {
            let index = (name == "raw1.png") as usize;
            let id = session.activate(index);
            session.heal(index);
            session.look_at_heal(id);
            session.approve(index);
            assert_eq!(session.export().0, 1);
            session.check_export(name, 0.5, &[]);

            let images = session.app.state::<Mutex<Images>>();
            let images = images.lock().unwrap();
            let revs = images.tile_revs(id).unwrap();
            let (probs, _, _) = images.probs_snapshot(id).unwrap();
            let original = images.pyramid(id).unwrap();
            let healed = images.healed_pyramid(id, revs.healed).unwrap();
            assert!(!original.profile_ignored);
            // Side by side, only what was healed may look different.
            for (a, b) in [(0, 0), (90, 60), (50, 10)].map(|(x, y)| {
                let at = (y * W + x) * 4;
                let pixel = at..at + 4;
                (
                    &original.levels[0].rgba[pixel.clone()],
                    &healed.levels[0].rgba[pixel],
                )
            }) {
                assert_eq!(a, b);
            }
            let exported = fd_io::decode(&session.out.path().join(name)).unwrap();
            let on_screen = original.levels[0].rgba.clone();
            (exported.data, probs, images.image(id).unwrap(), on_screen)
        })
    };
    for (plain, tagged) in run(false).into_iter().zip(run(true)) {
        assert!(plain.0 == tagged.0, "exported pixels");
        assert!(plain.1 == tagged.1, "detected probabilities");
        assert!(plain.2.data == tagged.2.data, "samples given to a heal");
        assert!(plain.2.icc.is_none() && tagged.2.icc.is_some());
        assert!(plain.3 != tagged.3, "the profile never reached the screen");
    }
}

#[test]
fn a_scan_on_its_side_is_shown_upright_and_exported_as_stored() {
    let session = Session::with_detector();
    let path = session.roll.path().join("raw0.tif");
    let turned = fd_io::Metadata {
        orientation: Some(6),
        ..Default::default()
    };
    fd_io::encode_with(&path, &fd_io::decode(&path).unwrap(), &turned).unwrap();
    session.open();
    let rescan = || {
        let (_, events) = session.scan();
        (session.thumbs.try_iter().collect::<Vec<_>>(), events.len())
    };
    assert_eq!(rescan(), (vec![0, 1], 2));
    let size_of = |name: &str| {
        let thumb = fd_io::decode(&crate::roll::thumb_path(session.roll.path(), name)).unwrap();
        (thumb.width as usize, thumb.height as usize)
    };
    assert_eq!(size_of("raw0.tif"), (H, W));
    assert_eq!(size_of("raw1.png"), (W, H));

    // Thumbnails as older versions left them, for frames counted long ago.
    for name in ["raw0.tif", "raw1.png"] {
        let old = fd_io::ImageBuf {
            width: W as u32,
            height: H as u32,
            channels: 3,
            data: PixelData::U8(vec![90; W * H * 3]),
            icc: None,
            exif: None,
        };
        fd_io::encode(&crate::roll::thumb_path(session.roll.path(), name), &old).unwrap();
    }
    session.open();
    assert_eq!(rescan(), (vec![0], 0), "counts stay");
    assert_eq!(size_of("raw0.tif"), (H, W));
    session.open();
    assert_eq!(rescan(), (vec![], 0), "only once");

    let id = session.activate(0);
    let info = {
        let images = session.app.state::<Mutex<Images>>();
        let images = images.lock().unwrap();
        images.info(id).unwrap()
    };
    assert_eq!((info.orientation, info.width as usize), (6, W));
    session.heal(0);
    session.look_at_heal(id);
    session.approve(0);
    session.export();
    session.check_export("raw0.tif", 0.5, &[]);
}

#[test]
fn a_scan_brings_its_detection_to_a_frame_that_is_already_open() {
    let session = Session::with_detector();
    session.open();
    let id = session.activate(0);
    let marks = || {
        let filter = images::MarkFilter {
            threshold: 0.5,
            min_area: 0,
        };
        let images = session.app.state::<Mutex<Images>>();
        let marks = images.lock().unwrap().components(id, filter);
        marks.map(|marks| marks.total)
    };
    assert_eq!(marks(), None);
    session.scan();
    assert_eq!(marks(), Some(1));
}

#[test]
fn a_prefetch_for_a_frame_the_operator_has_left_is_dropped() {
    let session = Session::with_detector();
    for name in ["raw2.png", "raw3.png"] {
        std::fs::copy(
            session.roll.path().join("raw1.png"),
            session.roll.path().join(name),
        )
        .unwrap();
    }
    session.open();
    session.activate(0);
    assert!(session.prefetch(1));
    assert!(!session.prefetch(3), "decoded for nothing");
    session.activate(2);
    assert!(session.prefetch(3));
}

#[test]
fn a_rescan_counts_at_the_frames_own_sensitivity() {
    let session = Session::with_detector();
    let info = session.open();
    session.scan();
    // Nothing is above 1.0. No image is resident, so the count is unknown.
    let roll = session.app.state::<RollState>();
    let all = images::MarkFilter {
        threshold: 1.0,
        min_area: 0,
    };
    roll.set_filter_and_components(info.generation, 0, all, None, None)
        .unwrap();
    session.open();
    let (_, events) = session.scan();
    assert_eq!(events.len(), 1, "only the uncounted frame: {events:?}");
    assert_eq!(events[0].1["index"], 0);
    assert_eq!(events[0].1["count"], 0);
}

#[test]
fn a_roll_without_a_detector_heals_what_is_painted() {
    let session = Session::new();
    std::fs::write(session.roll.path().join("raw2.png"), b"not an image").unwrap();
    let info = session.open();
    let (done, events) = session.scan();
    // Only the broken frame is an error. No detector is none.
    assert_eq!(done["detector_problem"], Value::Null);
    assert_eq!(events.len(), 1, "{events:?}");
    let (name, error) = &events[0];
    assert_eq!((*name, &error["index"]), ("roll-frame-error", &2.into()));
    assert_eq!(error["generation"], info.generation);

    session.paint(0, &[dab([70.0, 50.0], false)]);
    session.heal(0);
    assert_eq!(session.healed_badges(), [true, false, false]);
    session.enqueue_heal(1);
    let error = loop {
        let (name, event) = session
            .events
            .recv_timeout(Duration::from_secs(120))
            .unwrap();
        if name == "job-error" {
            break event;
        }
    };
    let message = error["message"].as_str().unwrap();
    assert!(message.contains("No dust detector"), "said: {message}");

    // One that is there and broken is, and is said once for the roll.
    let error = Some("bad file".to_string());
    session.app.state::<DetectorLoadError>().set(error);
    let (done, _) = session.scan();
    let problem = done["detector_problem"].as_str().unwrap();
    assert!(problem.contains("bad file"), "said: {problem}");
}

#[test]
fn the_last_of_many_rolls_opened_during_scans_is_scanned() {
    // Each scan_roll below finds the scan before it still running and is
    // turned away, so the running one has to pick up every new roll. The
    // listener is called by the scan itself, which cannot end first.
    let session = Session::with_detector();
    let app = session.app.handle().clone();
    let dir = session.roll.path().display().to_string();
    let reopened = std::sync::atomic::AtomicU64::new(0);
    session.app.listen("roll-done", move |_| {
        if reopened.fetch_add(1, std::sync::atomic::Ordering::SeqCst) < 6 {
            roll_commands::open_roll(app.state(), app.state(), app.state(), dir.clone()).unwrap();
            scan::scan_roll(app.clone(), app.state()).unwrap();
        }
    });
    let first = session.open().generation;
    for generation in first..=first + 6 {
        let (done, _) = if generation == first {
            session.scan()
        } else {
            session.wait_for("roll-done")
        };
        assert_eq!(done["generation"], generation);
    }
}

#[test]
fn a_detection_of_the_old_scan_does_not_land_on_the_one_that_replaced_it() {
    let session = Session::with_detector();
    session.open();
    let old_id = session.activate(1);

    // Replaced and opened again while the detector is working on the old one.
    let source = session.roll.path().join("raw1.png");
    let app = session.app.handle().clone();
    let (tx, reopened) = mpsc::channel();
    session.app.once_any("detect-progress", move |_| {
        let mut image = fd_io::decode(&source).unwrap();
        image.data = PixelData::U8(vec![120; W * H]);
        fd_io::encode(&source, &image).unwrap();
        let info = tauri::async_runtime::block_on(activation::activate_frame(
            app.clone(),
            app.state(),
            app.state(),
            1,
            app.state::<RollState>().generation(),
        ));
        tx.send(info.unwrap().unwrap().id).unwrap();
    });
    session.enqueue(JobKind::Detect, 1);
    // Said, because the frame on screen is still undetected.
    let (error, _) = session.wait_for("job-error");
    assert!(error["message"].as_str().unwrap().contains("replaced"));

    let new_id = reopened.try_recv().unwrap();
    assert_ne!(new_id, old_id);
    let images = session.app.state::<Mutex<Images>>();
    let images = images.lock().unwrap();
    assert!(images.probs_snapshot(new_id).is_none());
}

#[test]
fn a_scan_replaced_while_open_is_exported_and_checked_anew() {
    let session = Session::with_detector();
    session.open();
    session.scan();
    let id = session.activate(1);
    session.heal(1);
    session.look_at_heal(id);
    session.approve(1);
    assert_eq!(session.export(), (1, 0));
    let thumb = crate::roll::thumb_path(session.roll.path(), "raw1.png");
    let old_thumb = std::fs::read(&thumb).unwrap();

    // Scanned again, darker, while the old pixels are still on screen.
    let source = session.roll.path().join("raw1.png");
    let mut image = fd_io::decode(&source).unwrap();
    image.data = PixelData::U8((0..W * H).map(|i| grey_level(i) / 2).collect());
    fd_io::encode(&source, &image).unwrap();
    assert_eq!(session.try_export(), (0, 0, vec![1]), "a heal nobody saw");
    {
        let images = session.app.state::<Mutex<Images>>();
        let rev = images.lock().unwrap().tile_revs(id).unwrap().healed;
        assert_eq!(rev, 1, "the new scan's heal is shown over the old scan");
    }
    let new_id = session.activate(1);
    assert_ne!(new_id, id, "the old scan is still on screen");
    session.heal(1);
    session.look_at_heal(new_id);
    assert_eq!(session.export(), (1, 0));
    session.check_export("raw1.png", 0.5, &[]);

    // The thumbnail and the count belong to the old scan too.
    session.open();
    let (_, events) = session.scan();
    assert_eq!(events.len(), 1, "only the replaced frame: {events:?}");
    assert_eq!(events[0].1["index"], 1);
    assert_ne!(std::fs::read(&thumb).unwrap(), old_thumb);
}

/// Another detector is installed for a roll that is half finished.
#[test]
fn a_new_detector_starts_the_marks_over_and_keeps_the_operators_work() {
    let session = Session::with_detector();
    let generation = session.open().generation;
    session.scan();
    let id = session.activate(0);
    let strokes = [dab([70.0, 50.0], false)];
    session.paint(0, &strokes);
    session.heal(0);
    session.look_at_heal(id);
    session.approve(0);
    assert_eq!(session.export(), (1, 0));
    session.enqueue(JobKind::Detect, 0);
    session.wait_for("job-done");

    session.load_detector("tiny-detector.onnx");
    scan::scan_roll(session.app.handle().clone(), session.app.state()).unwrap();
    let (revised, _) = session.wait_for("roll-revised");
    assert_eq!(revised["generation"], generation);
    let frames = revised["frames"].as_array().unwrap();
    assert_eq!(frames.len(), 2);
    assert_eq!(frames[0]["look_again"], true);
    assert_eq!(frames[1]["look_again"], false, "it was never approved");
    {
        let images = session.app.state::<Mutex<Images>>();
        let images = images.lock().unwrap();
        assert!(images.probs_snapshot(id).is_none(), "the old marks show");
    }
    let (_, events) = session.wait_for("roll-done");
    assert_eq!(events.len(), 2, "both counted again: {events:?}");

    // Exported before, but this is not the heal that was looked at.
    assert_eq!(session.try_export(), (0, 0, vec![0]));
    session.look_at_heal(id);
    assert_eq!(session.export(), (1, 0));

    let info = session.open();
    assert!(info.frames[0].approved && !info.frames[0].look_again);
    assert_eq!(info.frames[0].strokes, strokes);
    let (_, events) = session.scan();
    assert!(events.is_empty(), "scanned again: {events:?}");
}

#[test]
fn a_scan_that_is_running_makes_way_for_a_new_detector() {
    let session = Session::with_detector();
    session.open();
    let app = session.app.handle().clone();
    session.app.once_any("roll-progress", move |_| {
        let detector = app.state::<detect::DetectorState>();
        detector
            .load_fixture(&fixture("tiny-detector.onnx"))
            .unwrap();
        scan::scan_roll(app.clone(), app.state()).unwrap();
    });
    let (_, events) = session.scan();
    // One count from the first detector, then both from the second.
    let counted: Vec<_> = events.iter().map(|(_, e)| &e["index"]).collect();
    assert_eq!(counted, [&0, &0, &1], "{events:?}");
    let later = session.events.recv_timeout(Duration::from_millis(300));
    assert!(later.is_err(), "a second roll-done: {later:?}");
    let (_, events) = session.scan();
    assert!(events.is_empty(), "scanned again: {events:?}");
}

/// The detector finds nothing any more, so there is nothing to heal. The
/// approval was still given for a picture with marks on it.
#[test]
fn an_old_approval_is_not_exported_unseen_even_with_nothing_to_heal() {
    let session = Session::with_detector();
    let generation = session.open().generation;
    session.scan();
    session.approve(1);
    session.load_detector("tiny-detector.onnx");
    session.scan();
    // Above everything it can find.
    let nothing = images::MarkFilter {
        threshold: 1.0,
        min_area: 0,
    };
    let roll = session.app.state::<RollState>();
    roll.set_filter_and_components(generation, 1, nothing, None, None)
        .unwrap();
    assert_eq!(session.try_export(), (0, 0, vec![1]));
    session.approve(1);
    assert_eq!(session.export(), (1, 0));
}

#[test]
fn nothing_is_looked_for_before_the_film_type_is_known() {
    let session = Session::with_detector();
    assert_eq!(session.open_unasked().film, None);
    let (done, events) = session.scan();
    assert!(events.is_empty(), "{events:?}");
    assert_eq!(done["detector_problem"], Value::Null);
    let thumbs = crate::roll::thumbs_dir(session.roll.path());
    assert_eq!(std::fs::read_dir(thumbs).unwrap().count(), 2);

    // Painting works all the same.
    session.activate(0);
    session.paint(0, &[dab([70.0, 50.0], false)]);
    session.heal(0);
    assert_eq!(session.healed_badges(), [true, false]);
    session.enqueue(JobKind::Heal, 1);
    let error = session.events.recv_timeout(Duration::from_secs(120));
    let (name, error) = error.unwrap();
    assert_eq!(name, "job-error");
    let message = error["message"].as_str().unwrap();
    assert!(message.contains("film type"), "{message}");

    session.set_film(None, Film::Negative);
    let (_, events) = session.scan();
    assert_eq!(events.len(), 2, "{events:?}");
    assert_eq!(session.open_unasked().film, Some(Film::Negative));
}

/// Light and dark specks are different finds, even by one detector.
#[test]
fn another_film_type_starts_the_marks_over_for_the_frames_it_is_set_on() {
    let session = Session::with_detector();
    session.open();
    session.scan();
    let id = session.activate(0);
    session.approve(0);
    session.enqueue(JobKind::Detect, 0);
    session.wait_for("job-done");

    session.set_film(Some(0), Film::Slide);
    scan::scan_roll(session.app.handle().clone(), session.app.state()).unwrap();
    let (revised, _) = session.wait_for("roll-revised");
    let frames = revised["frames"].as_array().unwrap();
    assert_eq!(frames.len(), 1);
    assert_eq!(
        (&frames[0]["index"], &frames[0]["look_again"]),
        (&0.into(), &true.into())
    );
    let images = session.app.state::<Mutex<Images>>();
    assert!(images.lock().unwrap().probs_snapshot(id).is_none());
    let (_, events) = session.wait_for("roll-done");
    assert_eq!(events.len(), 1, "{events:?}");

    // One type for the roll is one type for all of it.
    session.set_film(None, Film::Slide);
    let (_, events) = session.scan();
    let counted: Vec<_> = events.iter().map(|(_, e)| &e["index"]).collect();
    assert_eq!(counted, [&1], "frame 0 was looked at as a slide already");
    let info = session.open_unasked();
    assert_eq!(info.film, Some(Film::Slide));
    assert!(info.frames.iter().all(|frame| frame.film.is_none()));
}

/// A frame can be in memory without its marks: it was prefetched, or let go
/// of those of another film type. Stepping to it has to bring them back, or
/// the circles stand still while the slider moves what heals.
#[test]
fn stepping_to_a_frame_in_memory_brings_its_marks() {
    let session = Session::with_detector();
    session.open();
    session.scan();
    let has_marks = |id: u64| {
        let images = session.app.state::<Mutex<Images>>();
        (0..100).any(|_| {
            std::thread::sleep(Duration::from_millis(50));
            images.lock().unwrap().probs_snapshot(id).is_some()
        })
    };
    session.activate(0);
    assert!(session.prefetch(1));
    let id = session.activate(1);
    assert!(has_marks(id), "after a prefetch");

    session.activate(0);
    session.set_film(None, Film::Slide);
    session.scan();
    assert_eq!(session.activate(1), id, "still in memory");
    assert!(has_marks(id), "after another film type");
}

#[test]
fn a_single_scan_forgets_what_was_found_as_another_film_type() {
    let session = Session::with_detector();
    let images = session.app.state::<Mutex<Images>>();
    let path = session.roll.path().join("raw1.png");
    let id = images.lock().unwrap().open(&path).unwrap().id;
    let set_film = |film| {
        let app = session.app.handle().clone();
        image_commands::set_image_film(app, session.app.state(), id, film).unwrap();
    };
    set_film(Film::Negative);
    {
        let mut images = images.lock().unwrap();
        let dims = images.level_dims(id).unwrap();
        let probs = vec![200; W * H];
        let pyramid = images::build_prob_pyramid_u8(&probs, &dims);
        let detector = session.app.state::<detect::DetectorState>();
        let key = detector.key(images.film(id)).unwrap();
        assert!(images.set_probs_built(id, probs, pyramid, key));
    }
    let detected = || images.lock().unwrap().probs_snapshot(id).is_some();
    set_film(Film::Negative);
    assert!(detected(), "nothing changed");
    set_film(Film::Slide);
    assert!(!detected());
}

/// Times every step on a 24 megapixel scan with tens of thousands of specks.
/// Needs the real models, so it only runs when asked:
///
/// UNDUSTER_DETECTOR=film-dust.onnx UNDUSTER_LAMA=lama.onnx cargo test \
///   --release -p unduster-app many_marks -- --ignored --nocapture
#[test]
#[ignore = "needs the real models"]
fn many_marks_keep_the_app_usable() {
    let model = |variable: &str| {
        let path = std::env::var_os(variable)?;
        Some(models::ModelBytes::read(Path::new(&path)).unwrap())
    };
    let session = Session::new();
    let detector = model("UNDUSTER_DETECTOR").expect("UNDUSTER_DETECTOR names the model");
    let state = session.app.state::<detect::DetectorState>();
    state.load(&detector, fd_infer::FILM_DUST).unwrap();
    if let Some(lama) = model("UNDUSTER_LAMA") {
        let state = session.app.state::<detect::InpainterState>();
        state.load(&lama, fd_heal::OutputRange::ZeroTo255).unwrap();
    }
    for entry in std::fs::read_dir(session.roll.path()).unwrap() {
        std::fs::remove_file(entry.unwrap().path()).unwrap();
    }
    let scan = dusty_scan(6000, 4000);
    fd_io::encode(&session.roll.path().join("big.tif"), &scan).unwrap();
    let progress = std::sync::Arc::new(Mutex::new(Vec::new()));
    let events = progress.clone();
    session.app.listen("heal-progress", move |e| {
        let event: Value = serde_json::from_str(e.payload()).unwrap();
        let steps = ["done", "total"].map(|key| event[key].as_u64().unwrap());
        events
            .lock()
            .unwrap()
            .push((std::time::Instant::now(), steps));
    });

    let timed = |what: &str, step: &mut dyn FnMut()| {
        let start = std::time::Instant::now();
        step();
        println!("{what:<28} {:>8.2} s", start.elapsed().as_secs_f32());
    };
    session.open();
    timed("open the frame", &mut || {
        session.activate(0);
    });
    timed("scan the roll", &mut || {
        session.scan();
    });
    timed("load the marks", &mut || {
        session.enqueue(JobKind::Detect, 0);
        session.wait_for("job-done");
    });
    let id = session.app.state::<RollState>().image_id(0).unwrap();
    let id = id.unwrap();
    let list = |threshold| {
        let images = session.app.state();
        let marks = image_commands::components(images, id, threshold, 0, Vec::new());
        tauri::async_runtime::block_on(marks).unwrap()
    };
    let mut total = 0;
    timed("list the marks", &mut || total = list(0.5).total);
    timed("list them after a slider", &mut || {
        list(0.45);
    });
    assert!(total >= 20_000, "only {total} marks");

    // Moving around and stepping on while the heal runs.
    let done = std::sync::atomic::AtomicBool::new(false);
    let app = session.app.handle().clone();
    std::thread::scope(|scope| {
        let done = &done;
        let viewer = scope.spawn(move || {
            let mut slowest = Duration::ZERO;
            let mut tiles = 0;
            while !done.load(std::sync::atomic::Ordering::Relaxed) {
                for layer in ["", "/probs"] {
                    let images = app.state::<Mutex<Images>>();
                    let start = std::time::Instant::now();
                    let revs = images.lock().unwrap().tile_revs(id).unwrap();
                    let path = match layer {
                        "" => format!("/{id}/0/{}/3", tiles % 10),
                        _ => format!("/probs/{id}/{}/0/{}/3", revs.probs, tiles % 10),
                    };
                    let roll = app.state::<RollState>();
                    let tile = crate::protocol::tile_response(&images, &roll.roll, &path);
                    assert_eq!(tile.status(), 200, "{path}");
                    slowest = slowest.max(start.elapsed());
                    tiles += 1;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            (tiles, slowest)
        });
        timed("heal", &mut || {
            session.enqueue_heal(0);
            // Minutes with a real model, more than `heal` waits for.
            let start = std::time::Instant::now();
            loop {
                let event = session.events.recv_timeout(Duration::from_secs(1800));
                match event {
                    Ok(("job-done", _)) => break,
                    Ok((name, _)) => println!("{name}"),
                    Err(_) => break println!("no end after {:?}", start.elapsed()),
                }
            }
        });
        done.store(true, std::sync::atomic::Ordering::Relaxed);
        let (tiles, slowest) = viewer.join().unwrap();
        println!("{tiles} tiles meanwhile, slowest {slowest:?}");
    });
    let progress = progress.lock().unwrap();
    println!("{total} marks, {} progress events", progress.len());
    // The count starts again when the model takes over.
    for steps in progress.chunk_by(|a, b| a.1[1] == b.1[1]) {
        let (first, last) = (steps[0], steps[steps.len() - 1]);
        let took = last.0 - first.0;
        println!("  {:?} to {:?} in {took:?}", first.1, last.1);
    }
}

/// Film grain on a slow gradient, with a light speck in every 30 px square
/// and a hair here and there.
fn dusty_scan(width: usize, height: usize) -> ImageBuf {
    let mut state = 1u32;
    let mut random = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state as f32 / u32::MAX as f32
    };
    let mut grey: Vec<f32> = (0..width * height)
        .map(|i| {
            let (x, y) = (i % width, i / width);
            let tone = 0.2 + 0.2 * (x as f32 / 900.0).sin() * (y as f32 / 700.0).cos();
            tone + 0.02 * (random() + random() - 1.0)
        })
        .collect();
    let mut dab = |cx: f32, cy: f32, radius: f32| {
        for y in (cy - radius - 1.0) as usize..=(cy + radius + 1.0) as usize {
            for x in (cx - radius - 1.0) as usize..=(cx + radius + 1.0) as usize {
                let distance = (x as f32 - cx).hypot(y as f32 - cy);
                let cover = (radius + 0.5 - distance).clamp(0.0, 1.0);
                if let Some(v) = grey.get_mut(y * width + x) {
                    *v += (0.9 - *v) * cover;
                }
            }
        }
    };
    for row in 0..height / 30 {
        for column in 0..width / 30 {
            let at = |cell: usize, r: f32| cell as f32 * 30.0 + 8.0 + 14.0 * r;
            let (x, y) = (at(column, random()), at(row, random()));
            dab(x, y, 1.0 + 2.0 * random());
            if (row * 200 + column) % 400 == 0 {
                for step in 0..40 {
                    dab(
                        x + step as f32,
                        y + (step as f32 / 9.0).sin() * 6.0 + 8.0,
                        1.5,
                    );
                }
            }
        }
    }
    let samples = grey.iter().map(|v| (v.clamp(0.0, 1.0) * 65535.0) as u16);
    ImageBuf {
        width: width as u32,
        height: height as u32,
        channels: 3,
        data: PixelData::U16(samples.flat_map(|v| [v; 3]).collect()),
        icc: None,
        exif: None,
    }
}

/// Writes `name` again with an orientation, a resolution and a copyright line.
fn tag_scan(path: &Path, orientation: u8) -> fd_io::Metadata {
    let r = fd_io::Rational { n: 2400, d: 1 };
    let unit = fd_io::DensityUnit::Inch;
    let meta = fd_io::Metadata {
        orientation: Some(orientation),
        density: Some(fd_io::Density { x: r, y: r, unit }),
        text: vec![(33432, "\u{a9} 2026 Ren\u{e9}e".to_string())],
        ..fd_io::Metadata::default()
    };
    let scan = fd_io::decode(path).unwrap();
    fd_io::encode_with(path, &scan, &meta).unwrap();
    meta
}

#[test]
fn an_export_carries_the_metadata_read_with_its_pixels() {
    let session = Session::with_detector();
    let source = session.roll.path().join("raw0.tif");
    let meta = tag_scan(&source, 6);
    session.open();
    let id = session.activate(0);
    session.heal(0);
    session.look_at_heal(id);
    session.approve(0);
    assert_eq!(session.export(), (1, 0));
    let out = session.out.path().join("raw0.tif");
    assert_eq!(fd_io::read_metadata(&out).unwrap(), meta);

    // The drive is unplugged, and the frame on screen exported once more.
    std::fs::remove_file(&out).unwrap();
    std::fs::remove_file(&source).unwrap();
    assert_eq!(session.export(), (1, 0));
    assert_eq!(fd_io::read_metadata(&out).unwrap(), meta);
}

impl Session {
    /// Adds a JPEG copy of the grey scan to the roll folder.
    fn add_jpeg(&self, name: &str) {
        let scan = fd_io::decode(&self.roll.path().join("raw1.png")).unwrap();
        fd_io::encode(&self.roll.path().join(name), &scan).unwrap();
    }

    /// Approves these frames and accepts their heals unseen.
    fn approve_unseen(&self, indices: &[usize]) {
        for &index in indices {
            let id = self.activate(index);
            self.heal(index);
            self.look_at_heal(id);
            self.approve(index);
        }
    }

    fn exported_names(&self) -> Vec<String> {
        let entries = std::fs::read_dir(self.out.path()).unwrap();
        let mut names: Vec<_> = entries
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        names
    }
}

#[test]
fn a_jpeg_scan_is_asked_about_and_kept_track_of_under_its_new_name() {
    let session = Session::with_detector();
    session.add_jpeg("raw2.jpg");
    session.open();
    session.approve_unseen(&[2]);
    session.format.set(ExportFormat::Tiff);
    let stranger = session.out.path().join("raw2.tif");
    std::fs::write(&stranger, b"someone else's work").unwrap();
    for agreed in [&[][..], &["raw2.jpg"]] {
        match session.enqueue_export(session.out.path(), agreed).unwrap() {
            ExportEnqueueOutcome::Conflicts { files } => assert_eq!(files, ["raw2.tif"]),
            _ => panic!("not asked about the file that is there"),
        }
    }
    let agreed = session.enqueue_export(session.out.path(), &["raw2.tif"]);
    assert!(matches!(
        agreed.unwrap(),
        ExportEnqueueOutcome::Queued { queued: 1, .. }
    ));
    session.wait_for("job-done");
    assert_eq!(session.exported_names(), ["raw2.tif"]);
    session.check_export_as("raw2.jpg", "raw2.tif", 0.5, &[]);

    // Up to date, until another kind of file is wanted.
    assert_eq!(session.export(), (0, 1));
    session.format.set(ExportFormat::Png);
    assert_eq!(session.export(), (1, 0));
    session.check_export_as("raw2.jpg", "raw2.png", 0.5, &[]);
    assert_eq!(session.export(), (0, 1));
    session.format.set(ExportFormat::KeepSource);
    assert_eq!(session.export(), (1, 0));
    assert_eq!(
        session.exported_names(),
        ["raw2.jpg", "raw2.png", "raw2.tif"]
    );
}

#[test]
fn two_frames_never_go_into_one_file() {
    let session = Session::with_detector();
    session.add_jpeg("RAW0.jpg");
    let info = session.open();
    let names: Vec<_> = info.frames.iter().map(|f| f.file_name.as_str()).collect();
    assert_eq!(names, ["RAW0.jpg", "raw0.tif", "raw1.png"]);
    session.approve_unseen(&[0, 1, 2]);
    // One of the two went out before: that must not hide the other.
    session.export();
    std::fs::remove_file(session.out.path().join("RAW0.jpg")).unwrap();
    let before = session.exported_names();

    session.format.set(ExportFormat::Tiff);
    let Err(error) = session.enqueue_export(session.out.path(), &["raw0.tif", "RAW0.tif"]) else {
        panic!("accepted");
    };
    assert!(
        error.contains("RAW0.jpg") && error.contains("raw0.tif"),
        "{error}"
    );
    assert_eq!(session.exported_names(), before);

    session.format.set(ExportFormat::Png);
    assert_eq!(session.export(), (1, 2));
}

#[test]
fn the_rolls_own_folder_takes_no_exports_under_any_name() {
    let session = Session::with_detector();
    session.add_jpeg("raw2.jpg");
    session.open();
    session.approve_unseen(&[2]);
    // raw2.tif is not a scan, but it would be one the next time.
    session.format.set(ExportFormat::Tiff);
    let outcome = session.enqueue_export(session.roll.path(), &[]).unwrap();
    assert!(matches!(outcome, ExportEnqueueOutcome::HoldsScans { .. }));
}

#[test]
fn a_single_scan_is_not_written_before_its_heal_was_seen() {
    let session = Session::with_detector();
    let source = session.roll.path().join("raw1.png");
    let meta = tag_scan(&source, 8);
    let id = {
        let images = session.app.state::<Mutex<Images>>();
        let id = images.lock().unwrap().open(&source).unwrap().id;
        id
    };
    let app = session.app.handle().clone();
    image_commands::set_image_film(app, session.app.state(), id, Film::Negative).unwrap();
    // Its drive is unplugged: what an export needs was read with the pixels.
    std::fs::remove_file(&source).unwrap();
    let out = session.out.path().join("one.png");
    let export = |threshold: f32, strokes: &[Stroke], seen: Option<u64>| {
        let app = session.app.handle().clone();
        let dest = out.display().to_string();
        tauri::async_runtime::block_on(export_frame(
            app,
            id,
            dest,
            threshold,
            0,
            strokes.to_vec(),
            seen,
        ))
        .unwrap()
    };
    let held = |outcome| match outcome {
        SingleExport::Held { rev } => rev,
        SingleExport::Written { .. } => panic!("written unseen"),
    };
    let written = |outcome| match outcome {
        SingleExport::Written { changed_pixels, .. } => changed_pixels,
        SingleExport::Held { .. } => panic!("held"),
    };

    // Healed just now, or before and never looked at.
    assert_eq!(held(export(0.5, &[], None)), 1);
    assert_eq!(held(export(0.5, &[], None)), 1);
    assert!(!out.exists());
    assert!(written(export(0.5, &[], Some(1))) > 0);
    let first = std::fs::read(&out).unwrap();
    let carried = fd_io::read_metadata(&out).unwrap();
    assert_eq!(
        (carried.orientation, carried.text),
        (meta.orientation, meta.text)
    );

    // Another stroke makes another heal, which nobody has seen either.
    let strokes = [dab([70.0, 50.0], false)];
    assert_eq!(held(export(0.5, &strokes, Some(1))), 2);
    assert_eq!(std::fs::read(&out).unwrap(), first);
    assert!(written(export(0.5, &strokes, Some(2))) > 0);
    assert_ne!(std::fs::read(&out).unwrap(), first);

    // Nothing healed: nothing to look at.
    assert_eq!(written(export(1.0, &[], None)), 0);
}

#[test]
fn a_detector_that_is_gone_does_not_undo_an_export_unasked() {
    let before = Session::with_detector();
    before.open();
    before.paint(0, &[dab([70.0, 50.0], false)]);
    before.approve_unseen(&[0, 1]);
    assert_eq!(before.export(), (2, 0));
    let fuller = std::fs::read(before.out.path().join("raw0.tif")).unwrap();

    // The same roll on another day, without the detector.
    let session = Session {
        roll: before.roll,
        out: before.out,
        ..Session::new()
    };
    session.open();
    let id = session.activate(0);
    session.heal(0);
    session.look_at_heal(id);
    // The other frame has no strokes: it cannot be healed, so its file is safe.
    match session.enqueue_export(session.out.path(), &[]).unwrap() {
        ExportEnqueueOutcome::WithoutDetector { files } => assert_eq!(files, ["raw0.tif"]),
        _ => panic!("not asked"),
    }
    let exported = || std::fs::read(session.out.path().join("raw0.tif")).unwrap();
    assert!(exported() == fuller);

    let roll = session.app.state::<RollState>();
    roll.set_approved(roll.generation(), 1, false).unwrap();
    session
        .enqueue_export(session.out.path(), &["raw0.tif"])
        .unwrap();
    session.wait_for("job-done");
    assert!(exported() != fuller);
    assert!(!session.changed("raw0.tif", SPECK));

    // Asked once: the file there now was made without a detector as well.
    session.paint(0, &[dab([15.0, 50.0], false)]);
    session.heal(0);
    session.look_at_heal(id);
    assert_eq!(session.export(), (1, 0));
}

/// Stands for the small picture of the unhealed scan in an EXIF block.
const THUMBNAIL: &[u8] = b"the scan as it was, dust and all";

/// An EXIF block with an orientation, a copyright line and, in a second
/// directory, a thumbnail.
fn exif_with_thumbnail(orientation: u16, copyright: &str) -> Vec<u8> {
    let entry = |tag: u16, kind: u16, count: usize, value: usize| {
        let mut entry = [tag.to_le_bytes(), kind.to_le_bytes()].concat();
        entry.extend((count as u32).to_le_bytes());
        entry.extend((value as u32).to_le_bytes());
        entry
    };
    let (ascii, short, long) = (2, 3, 4);
    let copyright = format!("{copyright}\0");
    // Header, then the directories: 2 bytes, 12 for each entry, and 4.
    let second = 8 + 2 + 2 * 12 + 4;
    let text_at = second + 2 + 2 * 12 + 4;
    let thumbnail_at = text_at + copyright.len();
    [
        b"II*\0\x08\0\0\0".to_vec(),
        2u16.to_le_bytes().into(),
        entry(0x112, short, 1, orientation.into()),
        entry(0x8298, ascii, copyright.len(), text_at),
        (second as u32).to_le_bytes().into(),
        2u16.to_le_bytes().into(),
        entry(0x201, long, 1, thumbnail_at),
        entry(0x202, long, 1, THUMBNAIL.len()),
        0u32.to_le_bytes().into(),
        copyright.into_bytes(),
        THUMBNAIL.to_vec(),
    ]
    .concat()
}

#[test]
fn every_kind_of_scan_keeps_what_it_carried() {
    let session = Session::with_detector();
    session.add_jpeg("raw2.jpg");
    let path = |name: &str| session.roll.path().join(name);
    let holds_thumbnail = |path: &Path| {
        let bytes = std::fs::read(path).unwrap();
        bytes.windows(THUMBNAIL.len()).any(|w| w == THUMBNAIL)
    };
    let scans = [("raw0.tif", 6u8), ("raw1.png", 8), ("raw2.jpg", 3)];
    let mut carried = Vec::new();
    for (name, orientation) in scans {
        let mut meta = tag_scan(&path(name), orientation);
        let mut scan = fd_io::decode(&path(name)).unwrap();
        let profile = match scan.channels {
            1 => moxcms::ColorProfile::new_gray_with_gamma(1.8),
            _ => moxcms::ColorProfile::new_adobe_rgb(),
        };
        scan.icc = Some(profile.encode().unwrap());
        scan.exif = None;
        if name != "raw0.tif" {
            meta.exif = Some(exif_with_thumbnail(orientation.into(), &meta.text[0].1));
        }
        fd_io::encode_with(&path(name), &scan, &meta).unwrap();
        assert_eq!(holds_thumbnail(&path(name)), name != "raw0.tif", "{name}");
        carried.push((meta, scan.icc));
    }
    session.open();
    session.approve_unseen(&[0, 1, 2]);

    for (format, jpeg_name) in [
        (ExportFormat::Tiff, "raw2.tif"),
        (ExportFormat::Png, "raw2.png"),
        (ExportFormat::KeepSource, "raw2.jpg"),
    ] {
        session.format.set(format);
        session.export();
        for ((name, _), (meta, icc)) in scans.iter().zip(&carried) {
            let exported = if *name == "raw2.jpg" { jpeg_name } else { name };
            let file = session.out.path().join(exported);
            let back = fd_io::read_metadata(&file).unwrap();
            assert_eq!(back.orientation, meta.orientation, "{exported}");
            assert_eq!(back.text, meta.text, "{exported}");
            // A PNG counts in whole pixels per metre.
            let dpi = |m: &fd_io::Metadata| {
                let density = m.density.unwrap();
                let per_unit = f64::from(density.x.n) / f64::from(density.x.d);
                match density.unit {
                    fd_io::DensityUnit::Cm => per_unit * 2.54,
                    _ => per_unit,
                }
            };
            assert!((dpi(&back) - 2400.0).abs() < 0.05, "{exported}");
            assert_eq!(&fd_io::decode(&file).unwrap().icc, icc, "{exported}");
            assert!(!holds_thumbnail(&file), "{exported}");
        }
    }
}
