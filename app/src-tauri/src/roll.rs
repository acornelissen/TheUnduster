//! Roll state and sidecar persistence, plus the `RollState` wrapper that
//! Tauri commands drive.

use std::collections::HashSet;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;

use serde::{Deserialize, Serialize};

use crate::cache::SourceStamp;
use crate::detect::{DetectorId, Film};
use crate::heal_pipeline::HealInputs;
use crate::images::MarkFilter;

/// Roll-relative sidecar and thumbnail directory, e.g. `<roll_dir>/.unduster/`.
const SIDECAR_SUBDIR: &str = ".unduster";
const SIDECAR_FILE: &str = "roll.json";
const CURRENT_VERSION: u32 = 1;

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Frame {
    pub file_name: String,
    #[serde(default = "default_threshold")]
    pub threshold: f32,
    /// Detected marks of fewer pixels are neither shown nor healed.
    #[serde(default)]
    pub min_area: u32,
    /// What the app set `min_area` to after the first detection. A frame that
    /// still has it was never adjusted. None before, and in a sidecar from
    /// before frames got one.
    #[serde(default)]
    starting_min_area: Option<u32>,
    #[serde(default)]
    pub approved: bool,
    #[serde(default)]
    pub exported: bool,
    /// Of all marks; `bboxes` may hold fewer, see `images::MarkList`.
    #[serde(default)]
    pub defect_count: Option<usize>,
    #[serde(default)]
    pub bboxes: Option<Vec<[u32; 4]>>,
    /// What the last successful count was made from. The probabilities cache
    /// cannot answer that: a heal or an export that has to detect rewrites
    /// it without counting.
    #[serde(default)]
    pub counted_from: Option<CountSource>,
    /// The detection that sensitivity and approval were decided on. None
    /// before the first, and in a sidecar from before this was kept.
    #[serde(default)]
    detection: Option<Detection>,
    /// Approved on another detection than the current one. Still approved, but
    /// an export asks first; see `hold_unless_seen`.
    #[serde(default)]
    pub look_again: bool,
    /// Set only where it differs from the roll's.
    #[serde(default)]
    pub film: Option<Film>,
    #[serde(default)]
    pub strokes: Vec<crate::masks::Stroke>,
    #[serde(default)]
    pub redo_strokes: Vec<crate::masks::Stroke>,
    /// Hex heal-provenance recorded when this frame last exported
    /// successfully -- the memory behind "Export approved" skipping frames
    /// whose inputs (threshold, strokes, model hashes, source stamp) have
    /// not changed since. None when never exported, or when the exporting
    /// job could not compute provenance (unstattable source): both mean
    /// "cannot prove it is up to date", so the frame exports again.
    #[serde(default)]
    pub export_provenance: Option<String>,
    /// Size and mtime of the file this frame's last export wrote. A file at
    /// the destination with this stamp is our own and may be replaced
    /// without asking; any other (a scan from another roll, an export the
    /// operator has since retouched) may not. Stamp rather than path, so a
    /// shared roll folder never carries the operator's directory names.
    #[serde(default)]
    pub export_stamp: Option<SourceStamp>,
    /// Whether that file has what a detector found repaired, not only what
    /// was painted. An export without a detector asks before replacing it.
    #[serde(default)]
    pub exported_with_detector: bool,
    /// Hex provenance of the heal the operator last looked at, or chose to
    /// export without looking. An export writes no other; see
    /// `RollState::hold_unless_seen`.
    #[serde(default)]
    seen_heal: Option<String>,
    /// The heal an export held back for the operator to look at. Runtime-only:
    /// the next export after a restart finds out again.
    #[serde(skip)]
    held_heal: Option<String>,
    /// Registry id while the frame's pixels are activated. Runtime-only:
    /// a fresh process has no registry entries, so persisting this would
    /// point at nothing after restart.
    #[serde(skip)]
    pub image_id: Option<u64>,
    /// The number of the newest stroke list taken, see `set_strokes`.
    #[serde(skip)]
    strokes_seq: u64,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
struct Detection {
    /// Hex detection key.
    key: String,
    /// The sensitivity this detector starts with. A frame that still has it
    /// was never adjusted.
    threshold: f32,
}

/// The detection behind a stored defect count.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct CountSource {
    algo_version: u32,
    /// Hex detection key (`detect::DetectorId::key`). Versions before it
    /// existed wrote the detector's file hash, which matches no key.
    detector: String,
    stamp: SourceStamp,
}

impl CountSource {
    pub fn new(detection: &[u8; 32], stamp: SourceStamp) -> CountSource {
        CountSource {
            algo_version: crate::cache::DETECT_ALGO_VERSION,
            detector: crate::export_commands::hex(detection),
            stamp,
        }
    }
}

/// The sensitivity of a frame no detector has been at.
fn default_threshold() -> f32 {
    0.5
}

impl Frame {
    fn fresh(file_name: String) -> Frame {
        Frame {
            file_name,
            threshold: default_threshold(),
            min_area: 0,
            starting_min_area: None,
            approved: false,
            exported: false,
            defect_count: None,
            bboxes: None,
            counted_from: None,
            detection: None,
            look_again: false,
            film: None,
            strokes: Vec::new(),
            redo_strokes: Vec::new(),
            export_provenance: None,
            export_stamp: None,
            exported_with_detector: false,
            seen_heal: None,
            held_heal: None,
            image_id: None,
            strokes_seq: 0,
        }
    }
}

#[derive(Serialize, Deserialize)]
struct SidecarEnvelope {
    version: u32,
    #[serde(default)]
    film: Option<Film>,
    frames: Vec<Frame>,
}

#[derive(Debug)]
pub struct Roll {
    pub dir: PathBuf,
    /// None until the operator said so; see `Film`.
    pub film: Option<Film>,
    pub frames: Vec<Frame>,
    /// What went wrong reading the remembered state, for the operator.
    notice: Option<String>,
}

const IMAGE_EXTENSIONS: &[&str] = &["tif", "tiff", "png", "jpg", "jpeg"];

/// Pub for the delete-roll-data command (TheUnduster-vem), which removes
/// this whole directory after closing the roll.
pub fn sidecar_dir(dir: &Path) -> PathBuf {
    dir.join(SIDECAR_SUBDIR)
}

fn sidecar_path(dir: &Path) -> PathBuf {
    sidecar_dir(dir).join(SIDECAR_FILE)
}

pub fn thumbs_dir(dir: &Path) -> PathBuf {
    sidecar_dir(dir).join("thumbs")
}

/// Downscales an already-built RGBA level (coarsest pyramid level, typically
/// already small) to at most 128px on its longest edge via repeated 2x2
/// box-average downsampling, then writes it as an RGB PNG thumbnail. Alpha
/// is dropped (tiles are always opaque -- see fd_tiles::pyramid::base_rgba).
/// The caller has turned it upright; the file says so, which sets it apart
/// from those of older versions (see `scan::thumbnail_is_upright`).
pub fn write_thumbnail(
    rgba: &[u8],
    width: u32,
    height: u32,
    out_path: &Path,
) -> Result<(), String> {
    const MAX_EDGE: u32 = 128;
    let (mut w, mut h) = (width, height);
    let mut buf = rgba.to_vec();
    while w.max(h) > MAX_EDGE {
        let (next, nw, nh) = fd_tiles::downsample_2x(&buf, w, h);
        buf = next;
        w = nw;
        h = nh;
    }
    let n = (w * h) as usize;
    let mut rgb = Vec::with_capacity(n * 3);
    for px in buf.chunks_exact(4).take(n) {
        rgb.extend_from_slice(&px[..3]);
    }
    let img = fd_io::ImageBuf {
        width: w,
        height: h,
        channels: 3,
        data: fd_io::PixelData::U8(rgb),
        icc: None,
        exif: None,
    };
    crate::cache::write_via_temp(out_path, |tmp, _| {
        let upright = fd_io::Metadata {
            orientation: Some(1),
            ..Default::default()
        };
        fd_io::encode_with(tmp, &img, &upright).map_err(|e| e.to_string())
    })
}

/// Thumbnail path for a frame, keyed by its full file name (including
/// extension, e.g. `raw0001.tiff.png`) rather than its index -- indices shift
/// when files are added/removed between sessions (`merge` in this module),
/// which would otherwise silently pair a frame with a stale thumbnail for a
/// different image. The extension is kept in the key (not stripped to the
/// stem) to avoid collisions between same-stem files of different formats.
pub fn thumb_path(dir: &Path, file_name: &str) -> PathBuf {
    thumbs_dir(dir).join(format!("{file_name}.png"))
}

pub fn cache_dir(dir: &Path) -> PathBuf {
    sidecar_dir(dir).join("cache")
}

pub fn probs_cache_path(dir: &Path, file_name: &str) -> PathBuf {
    cache_dir(dir).join(format!("{file_name}.probs"))
}

pub fn heal_cache_path(dir: &Path, file_name: &str) -> PathBuf {
    cache_dir(dir).join(format!("{file_name}.heal"))
}

/// Display-pyramid disk cache path, next to `probs_cache_path`/
/// `heal_cache_path`: `.unduster/cache/<file_name>.pyr`. Consumed by
/// `decode_and_insert` in `activation.rs`.
pub fn pyramid_cache_path(dir: &Path, file_name: &str) -> PathBuf {
    cache_dir(dir).join(format!("{file_name}.pyr"))
}

fn list_image_files(dir: &Path) -> Result<Vec<String>, String> {
    let read = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut names: Vec<String> = Vec::new();
    for entry in read {
        let entry = entry.map_err(|e| e.to_string())?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
            continue;
        };
        if IMAGE_EXTENSIONS.iter().any(|e| e.eq_ignore_ascii_case(ext)) {
            // Dot files are not scans: macOS leaves '._scan.tif' companions on
            // exFAT and network drives, and a crashed export its temp file.
            if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                if !name.starts_with('.') {
                    names.push(name.to_string());
                }
            }
        }
    }
    names.sort_by_key(|n| n.to_lowercase());
    Ok(names)
}

/// Refuses a roll whose data folders are symlinks: everything below them
/// would be written, swept and deleted wherever the links point, and a roll
/// folder can come from someone else.
fn ensure_no_linked_dirs(dir: &Path) -> Result<(), String> {
    for folder in [sidecar_dir(dir), cache_dir(dir), thumbs_dir(dir)] {
        if std::fs::symlink_metadata(&folder).is_ok_and(|m| m.is_symlink()) {
            return Err(format!(
                "{} is a link to another folder. Remove it, then open the roll again.",
                folder.display()
            ));
        }
    }
    Ok(())
}

/// What a sidecar file holds.
enum Sidecar {
    Missing,
    Read(SidecarEnvelope),
    Damaged,
}

/// Err means "leave the file alone": it cannot be read right now, or a newer
/// app wrote it.
fn read_sidecar(path: &Path) -> Result<Sidecar, String> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.is_file() => {}
        // A link or a device could hang the read or point anywhere.
        Ok(_) => return Ok(Sidecar::Damaged),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Sidecar::Missing),
        Err(e) => return Err(format!("{}: {e}", path.display())),
    }
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;

    // The version on its own first: a newer one may have frames that do not
    // parse here, and must not pass for damage.
    #[derive(Deserialize)]
    struct Version {
        version: u32,
    }
    if let Ok(Version { version }) = serde_json::from_slice(&bytes) {
        if version > CURRENT_VERSION {
            return Err(format!(
                "{} was saved by a newer version of the app (sidecar version {version}, this app \
                 reads {CURRENT_VERSION}). Update the app to open this roll.",
                path.display()
            ));
        }
    }
    match serde_json::from_slice::<SidecarEnvelope>(&bytes) {
        Ok(envelope) if envelope.version == CURRENT_VERSION => Ok(Sidecar::Read(envelope)),
        _ => Ok(Sidecar::Damaged),
    }
}

/// Moves a damaged sidecar out of the way of the next save, under a name that
/// is free. Best effort: where nothing can be renamed, nothing will be
/// overwritten either.
fn set_aside(path: &Path) {
    let mut time = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let target = loop {
        let target = path.with_file_name(format!("{name}.unreadable-{time}"));
        if std::fs::symlink_metadata(&target).is_err() {
            break target;
        }
        time += 1;
    };
    let _ = std::fs::rename(path, target);
}

/// Loads what is remembered of a roll, and a notice for the operator when some
/// of it was lost. `roll.json.bak` steps in when `roll.json` is missing or
/// damaged; missing is what a crash between a save's renames leaves behind,
/// and costs nothing worth reporting.
fn load_sidecar(dir: &Path) -> Result<(SidecarEnvelope, Option<String>), String> {
    let path = sidecar_path(dir);
    let main = read_sidecar(&path)?;
    if let Sidecar::Read(envelope) = main {
        return Ok((envelope, None));
    }
    // Both are read before either is moved: a backup from a newer app stops
    // the open with everything still in place.
    let bak = path.with_extension("json.bak");
    let backup = read_sidecar(&bak)?;
    let damaged = matches!(main, Sidecar::Damaged);
    if damaged {
        set_aside(&path);
    }
    let fresh = SidecarEnvelope {
        version: CURRENT_VERSION,
        film: None,
        frames: Vec::new(),
    };
    match backup {
        Sidecar::Read(envelope) => Ok((
            envelope,
            damaged.then(|| {
                "This roll's saved decisions were damaged, so the backup was used. The last \
                 change may be missing. The damaged file is kept in .unduster."
                    .to_string()
            }),
        )),
        Sidecar::Missing if !damaged => Ok((fresh, None)), // a roll never opened before
        Sidecar::Missing | Sidecar::Damaged => {
            if matches!(backup, Sidecar::Damaged) {
                set_aside(&bak);
            }
            Ok((
                fresh,
                Some(
                    "This roll's saved decisions were damaged and there was no usable backup, so \
                     every frame starts fresh. The damaged file is kept in .unduster."
                        .to_string(),
                ),
            ))
        }
    }
}

/// Reconciles the sidecar's remembered frames with what is actually on disk:
/// files with no sidecar entry become fresh frames (appended, so newly added
/// scans land at the end); sidecar entries whose files vanished are dropped.
fn merge(on_disk: Vec<String>, mut remembered: Vec<Frame>) -> Vec<Frame> {
    let mut out: Vec<Frame> = Vec::with_capacity(on_disk.len());
    for name in on_disk {
        if let Some(pos) = remembered.iter().position(|f| f.file_name == name) {
            out.push(remembered.remove(pos));
        } else {
            out.push(Frame::fresh(name));
        }
    }
    out
}

impl Roll {
    /// Lists image files in `dir`, loads and merges the sidecar (missing or
    /// damaged = fresh roll), does no decoding. Files not in the sidecar are
    /// appended as fresh frames; sidecar entries for files no longer on disk
    /// are dropped.
    pub fn open(dir: &Path) -> Result<Roll, String> {
        ensure_no_linked_dirs(dir)?;
        let on_disk = list_image_files(dir)?;
        let (remembered, mut notice) = load_sidecar(dir)?;
        let mut frames = merge(on_disk, remembered.frames);

        // Validate strokes at frame materialization: invalid lists are replaced
        // with empty vectors. Strokes and redo_strokes are validated independently.
        let mut dropped: Vec<&str> = Vec::new();
        for frame in &mut frames {
            // Would become a sensitivity.
            if frame
                .detection
                .as_ref()
                .is_some_and(|d| !(0.0..=1.0).contains(&d.threshold))
            {
                frame.detection = None;
            }
            if crate::masks::validate_strokes(&frame.strokes).is_err() {
                frame.strokes = Vec::new();
                dropped.push(&frame.file_name);
            }
            if crate::masks::validate_strokes(&frame.redo_strokes).is_err() {
                frame.redo_strokes = Vec::new(); // undone marks: no loss to report
            }
        }
        if !dropped.is_empty() {
            let lost = format!(
                "The brush strokes saved for {} could not be read and were removed.",
                dropped.join(", ")
            );
            notice = Some(match notice {
                Some(notice) => format!("{notice} {lost}"),
                None => lost,
            });
        }

        // Best-effort: a crash mid-cache-write orphans its temp file (a
        // pyramid temp is hundreds of MB), and roll open is the natural
        // moment to reclaim the space. The hour age gate keeps a straggler
        // job's in-flight write safe -- see sweep_stale_temps.
        for folder in [sidecar_dir(dir), cache_dir(dir), thumbs_dir(dir)] {
            crate::cache::sweep_stale_temps(&folder, std::time::Duration::from_secs(3600));
        }

        Ok(Roll {
            dir: dir.to_path_buf(),
            film: remembered.film,
            frames,
            notice,
        })
    }

    /// Serializes the sidecar envelope to bytes -- the in-lock half of a
    /// save. Cheap relative to the file I/O it used to be welded to; see
    /// `RollState::snapshot_sidecar` for why the two halves are split.
    fn serialize_sidecar(&self) -> Result<Vec<u8>, String> {
        let envelope = SidecarEnvelope {
            version: CURRENT_VERSION,
            film: self.film,
            frames: self.frames.clone(),
        };
        serde_json::to_vec_pretty(&envelope).map_err(|e| e.to_string())
    }

    /// Atomic sidecar write: new content written to a temp file, the previous
    /// file (if any) renamed to `.bak`, the temp renamed into place. A crash
    /// between these steps leaves either the old file, the `.bak`, or the
    /// new file intact -- never a half-written `roll.json`.
    ///
    /// No production caller since TheUnduster-vd5: every RollState setter
    /// now snapshots under the lock and writes outside it (see
    /// `snapshot_sidecar`/`commit_sidecar`). Kept as the one-call form the
    /// Roll-level persistence tests exercise.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn save(&self) -> Result<(), String> {
        write_sidecar_bytes(&self.dir, &self.serialize_sidecar()?)
    }
}

/// The out-of-lock half of a save: the temp/`.bak`/rename dance on
/// already-serialized bytes. Free function -- it must be callable without
/// holding any reference into the roll.
fn write_sidecar_bytes(roll_dir: &Path, bytes: &[u8]) -> Result<(), String> {
    ensure_no_linked_dirs(roll_dir)?;
    let path = sidecar_path(roll_dir);
    let bak = path.with_extension("json.bak");
    crate::cache::write_via_temp(&path, |tmp, file| {
        file.write_all(bytes)
            .map_err(|e| format!("{}: {e}", tmp.display()))?;
        match std::fs::rename(&path, &bak) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                Err(format!("{}: {e}", bak.display()))
            }
            _ => Ok(()), // NotFound: this is the first save
        }
    })
}

/// One serialized-but-unwritten sidecar state: the bytes, where they go, and
/// the order they were taken in. Produced under the roll lock by
/// `RollState::snapshot_sidecar`, consumed outside it by `commit_sidecar`.
pub struct PendingSave {
    roll_dir: PathBuf,
    bytes: Vec<u8>,
    seq: u64,
}

/// `(file_name, inputs)` -- the subset of a frame's fields the healed-cache
/// batch probe needs, returned by `RollState::frames_meta_snapshot`.
pub type FrameMeta = (String, HealInputs);

/// One approved frame's export-decision inputs, returned by
/// `RollState::approved_export_snapshot`: everything `enqueue_exports`
/// needs to compute the frame's current heal provenance (inputs, file name
/// for the stamp) and compare it against what the last successful export
/// recorded (exported + export_provenance).
#[derive(Clone, Debug)]
pub struct ExportCandidate {
    pub index: usize,
    pub file_name: String,
    pub inputs: HealInputs,
    pub exported: bool,
    pub export_provenance: Option<String>,
    pub export_stamp: Option<SourceStamp>,
    pub exported_with_detector: bool,
}

/// One roll scan's work, all of it from the same roll.
#[derive(Clone, Debug)]
pub struct ScanPlan {
    pub dir: PathBuf,
    pub generation: u64,
    pub epoch: u64,
    pub frames: Vec<ScanFrame>,
}

#[derive(Clone, Debug)]
pub struct ScanFrame {
    pub index: usize,
    pub file_name: String,
    /// None: nothing to look for yet, but its thumbnail is due.
    pub film: Option<Film>,
    /// The file is not the one last counted, so its thumbnail is out of date
    /// as well.
    pub replaced: bool,
}

/// Where the current export batch goes, and what it may replace there.
#[derive(Clone, Debug, PartialEq)]
pub struct ExportDest {
    pub dir: PathBuf,
    /// Names of files in `dir` the operator agreed to replace when asked
    /// about this batch.
    pub replace: HashSet<String>,
    /// What JPEG scans are written as.
    pub format: fd_io::ExportFormat,
}

impl ExportDest {
    /// The name the scan `file_name` is exported under. Every check on a
    /// destination has to go by this one, not by the scan's own.
    pub fn name_for(&self, file_name: &str) -> String {
        let name = self.format.destination(Path::new(file_name));
        name.to_string_lossy().into_owned()
    }
}

#[derive(Serialize, Clone, Debug, PartialEq)]
pub struct FrameInfo {
    pub index: usize,
    pub file_name: String,
    pub threshold: f32,
    pub min_area: u32,
    pub approved: bool,
    /// See `Frame::film`.
    pub film: Option<Film>,
    /// See `Frame::look_again`.
    pub look_again: bool,
    pub exported: bool,
    pub defect_count: Option<usize>,
    pub bboxes: Option<Vec<[u32; 4]>>,
    pub strokes: Vec<crate::masks::Stroke>,
    pub redo_strokes: Vec<crate::masks::Stroke>,
}

/// What is left of a frame's record when another detection takes over: no
/// count and no marks, and these.
#[derive(Serialize, Clone, Debug, PartialEq)]
pub struct FrameRevision {
    pub index: usize,
    pub threshold: f32,
    pub min_area: u32,
    pub look_again: bool,
    /// The registry entry to clear of the old detection.
    #[serde(skip)]
    pub image_id: Option<u64>,
    /// Key of the new detection.
    #[serde(skip)]
    pub key: [u8; 32],
}

impl Frame {
    /// The sensitivity this frame starts with.
    fn initial_threshold(&self) -> f32 {
        self.detection
            .as_ref()
            .map_or_else(default_threshold, |d| d.threshold)
    }

    /// The smallest mark this frame starts with.
    fn initial_min_area(&self) -> u32 {
        self.starting_min_area.unwrap_or(0)
    }

    /// Counted by a version that started every frame with marks of any size,
    /// and nobody has done anything with it since.
    fn is_untouched_old_count(&self) -> bool {
        self.defect_count.is_some()
            && self.starting_min_area.is_none()
            && self.min_area == 0
            && self.threshold == self.initial_threshold()
            && !self.approved
            && !self.exported
            && self.seen_heal.is_none()
            && self.strokes.is_empty()
            && self.redo_strokes.is_empty()
    }

    /// Makes room for what `detector` finds. The count and the marks were
    /// another detection's, and so were a sensitivity and a smallest mark
    /// nobody touched. What the operator did stays: strokes, what they set, and
    /// the approval, which was given for another picture and says so from now
    /// on. False if the frame goes by this detection already.
    fn adopt(&mut self, key: &[u8; 32], detector: &DetectorId) -> bool {
        let detection = Detection {
            key: crate::export_commands::hex(key),
            threshold: detector.threshold(),
        };
        if self.detection.as_ref() == Some(&detection) {
            let recount = self.is_untouched_old_count();
            if recount {
                self.defect_count = None;
                self.bboxes = None;
            }
            return recount;
        }
        if self.threshold == self.initial_threshold() {
            self.threshold = detection.threshold;
        }
        if self.min_area == self.initial_min_area() {
            self.min_area = 0;
            self.starting_min_area = None;
        }
        self.defect_count = None;
        self.bboxes = None;
        self.look_again |= self.approved;
        self.detection = Some(detection);
        true
    }

    fn filter(&self) -> MarkFilter {
        MarkFilter {
            threshold: self.threshold,
            min_area: self.min_area,
        }
    }

    fn info(&self, index: usize) -> FrameInfo {
        FrameInfo {
            index,
            file_name: self.file_name.clone(),
            threshold: self.threshold,
            min_area: self.min_area,
            approved: self.approved,
            film: self.film,
            look_again: self.look_again,
            exported: self.exported,
            defect_count: self.defect_count,
            bboxes: self.bboxes.clone(),
            strokes: self.strokes.clone(),
            redo_strokes: self.redo_strokes.clone(),
        }
    }
}

#[derive(Serialize, Clone, Debug)]
pub struct RollInfo {
    pub dir: String,
    pub film: Option<Film>,
    pub frames: Vec<FrameInfo>,
    /// The `RollState` generation this roll was opened under. `Roll::info`
    /// cannot populate this itself -- generation is `RollState` bookkeeping,
    /// not `Roll` state -- so `RollState::open` fills it in after the
    /// generation bump. The frontend threads this back on every job event so
    /// it can drop events from a roll that has since been swapped out.
    pub generation: u64,
    /// Set when the remembered decisions could not (all) be read, for the
    /// frontend to show until dismissed.
    pub notice: Option<String>,
}

impl Roll {
    fn heal_inputs(&self, frame: &Frame) -> HealInputs {
        HealInputs {
            film: frame.film.or(self.film),
            filter: frame.filter(),
            strokes: frame.strokes.clone(),
        }
    }

    /// `generation` is 0 here; `Roll` has no notion of `RollState`
    /// generation. `RollState::open` overwrites it with the post-bump value
    /// before returning -- see `RollInfo::generation`'s doc comment.
    pub fn info(&self) -> RollInfo {
        RollInfo {
            dir: self.dir.display().to_string(),
            film: self.film,
            frames: self
                .frames
                .iter()
                .enumerate()
                .map(|(i, f)| f.info(i))
                .collect(),
            generation: 0,
            notice: self.notice.clone(),
        }
    }
}

/// Shared roll handle managed by Tauri; commands lock it for the duration of
/// a single frame mutation only (never across a decode).
#[derive(Default)]
pub struct RollState {
    pub roll: Mutex<Option<Roll>>,
    /// Guards against double-spawning the background scan task if `scan_roll`
    /// is invoked twice (e.g. a second "Open roll" or an eager retry).
    pub scanning: AtomicBool,
    /// Incremented on every `open` and `close` (i.e. every roll swap/
    /// teardown), inside the `roll` lock's critical section so generation
    /// and roll contents always change together (see the comment in
    /// `open`). `scan_roll` captures this value when it spawns its
    /// background queue task and re-checks it before processing each frame
    /// via `generation()` -- see that function's doc comment for where the
    /// enforcement actually happens.
    pub generation: AtomicU64,
    /// Incremented by every `scan_roll`, so that a scan already running makes
    /// way for one with another detector.
    pub scan_epoch: AtomicU64,
    /// Frame view recency (most recent last), driving byte-budget eviction:
    /// least-recently-viewed frames release their pixels first.
    lru: Mutex<Vec<usize>>,
    /// Destination for queued export jobs. Set by `enqueue_exports`
    /// each time the operator picks a directory; export jobs read it at run
    /// time, so re-queuing with a new directory redirects still-queued jobs.
    pub export_dest: Mutex<Option<ExportDest>>,
    /// Order stamp for sidecar snapshots, bumped under the roll lock by
    /// `snapshot_sidecar`. Together with `sidecar_written` it lets the file
    /// write happen OUTSIDE the roll lock (the write used to block tile and
    /// thumb serving behind disk I/O -- TheUnduster-vd5) while still
    /// guaranteeing last-serialized wins on disk.
    save_seq: AtomicU64,
    /// The seq of the newest snapshot actually written. `commit_sidecar`
    /// holds this lock across the write, so writes are serial and a
    /// superseded snapshot (its seq below this) is skipped instead of
    /// clobbering newer bytes.
    sidecar_written: Mutex<u64>,
}

/// Outcome of `RollState::set_image_id`: either the write landed (carrying
/// whatever id it superseded, if any), or it was discarded because
/// `generation` no longer matched the live roll. Distinct from a plain
/// `Option<Option<u64>>` so call sites read as "written vs lost" rather than
/// a doubly-nested `None`.
#[derive(Debug, PartialEq, Eq)]
pub enum SetImageId {
    /// The id was recorded. Carries the id it replaced, if any -- the
    /// caller must close that superseded image or it leaks.
    Written(Option<u64>),
    /// `generation` no longer matched the live roll; nothing was written.
    /// The caller must close its own freshly-produced image (there is
    /// nothing else to close -- the frame this generation pointed at may
    /// not even exist anymore).
    GenerationLost,
}

impl RollState {
    /// The in-lock half of a setter's save: serialize the roll's current
    /// state and stamp it with the next seq. The caller then DROPS the roll
    /// guard and hands the snapshot to `commit_sidecar` -- the disk write no
    /// longer holds the roll mutex hostage (a large-bbox sidecar write used
    /// to stall tile/thumb serving behind it, TheUnduster-vd5).
    fn snapshot_sidecar(&self, roll: &Roll) -> Result<PendingSave, String> {
        Ok(PendingSave {
            roll_dir: roll.dir.clone(),
            bytes: roll.serialize_sidecar()?,
            // fetch_add under the roll lock: seq order == serialization
            // order, which is the whole guarantee commit_sidecar enforces.
            seq: self.save_seq.fetch_add(1, Ordering::SeqCst) + 1,
        })
    }

    /// The out-of-lock half: writes `pending` unless a newer snapshot
    /// already landed. Holding `sidecar_written` across the write keeps
    /// writes serial; a superseded snapshot returns Ok as a no-op -- its
    /// state is fully contained in the newer bytes already on disk.
    pub fn commit_sidecar(&self, pending: PendingSave) -> Result<(), String> {
        let mut written = self.sidecar_written.lock().map_err(|e| e.to_string())?;
        if *written >= pending.seq {
            return Ok(());
        }
        write_sidecar_bytes(&pending.roll_dir, &pending.bytes)?;
        *written = pending.seq;
        Ok(())
    }

    /// Opens `dir` as the new roll, replacing whatever roll was previously
    /// held. Returns the fresh roll's info alongside any `image_id`s that
    /// were still live on the *old* roll's frames -- the wholesale
    /// replacement means those ids would otherwise never be closed in
    /// `Images`, leaking activated frames across roll switches. Callers must
    /// close the returned ids.
    pub fn open(&self, dir: &Path) -> Result<(RollInfo, Vec<u64>), String> {
        let roll = Roll::open(dir)?;
        let mut info = roll.info();
        let mut guard = self.roll.lock().map_err(|e| e.to_string())?;
        let stale_ids = guard
            .take()
            .map(|old| {
                old.frames
                    .iter()
                    .filter_map(|f| f.image_id)
                    .collect::<Vec<u64>>()
            })
            .unwrap_or_default();
        *guard = Some(roll);
        // The generation bump happens INSIDE the roll-lock critical section,
        // before the guard drops: every generation-checked setter
        // (set_exported, record_scan_result, set_filter_and_components,
        // set_image_id, set_image_id_if_absent) re-checks the generation
        // while holding this same lock, so bumping after the drop would
        // leave a window where a stale setter acquires the lock, reads the
        // OLD (not-yet-bumped) generation, matches, and writes into the
        // roll just installed above. Bumping under the lock makes
        // roll-contents and generation a single atomic transition. This
        // ordering can't be pinned by a unit test (it's a preemption window
        // between two lock acquisitions); the setter-side stale-generation
        // tests cover the check itself, and this comment guards the
        // ordering.
        //
        // `info.generation` must reflect the generation THIS open produced,
        // not whatever was live before it -- read post-bump so a caller
        // (open_roll, then the frontend) can gate on "does this job event
        // belong to the roll I just opened."
        info.generation = self.generation.fetch_add(1, Ordering::SeqCst) + 1;
        drop(guard);
        if let Ok(mut lru) = self.lru.lock() {
            lru.clear();
        }
        Ok((info, stale_ids))
    }

    /// Closes the current roll (if any), returning any `image_id`s still
    /// live on its frames so the caller can close them in `Images`. Used for
    /// the "open a single scan while a roll was open" path, where there is
    /// no replacement roll to fold the teardown into.
    pub fn close(&self) -> Result<Vec<u64>, String> {
        let mut guard = self.roll.lock().map_err(|e| e.to_string())?;
        let stale_ids = guard
            .take()
            .map(|old| {
                old.frames
                    .iter()
                    .filter_map(|f| f.image_id)
                    .collect::<Vec<u64>>()
            })
            .unwrap_or_default();
        // Bumped inside the roll-lock critical section for the same reason
        // as in `open`: a stale generation-checked setter acquiring the lock
        // after the roll is torn down but before a post-drop bump would read
        // the old generation and pass its check. (Its "no roll open" error
        // would still stop the write here, but the invariant "generation and
        // roll contents change together, under the lock" is what all the
        // setters reason from -- keep it uniform.)
        self.generation.fetch_add(1, Ordering::SeqCst);
        drop(guard);
        if let Ok(mut lru) = self.lru.lock() {
            lru.clear();
        }
        Ok(stale_ids)
    }

    /// Frame indices whose `image_id` should stay activated around `keep`:
    /// keep-1, keep, keep+1 (clamped to the frame count, so edge frames
    /// don't need special-casing by callers).
    fn keep_window(len: usize, keep: usize) -> std::ops::Range<usize> {
        let start = keep.saturating_sub(1);
        let end = (keep + 2).min(len);
        start..end
    }

    /// Activated frames (index, image_id) ordered least-recently-viewed
    /// first, excluding the keep window around `keep`. The caller pairs this
    /// with per-image sizes from `Images` and a byte budget to decide what
    /// actually gets closed -- eviction never touches the registry from
    /// here; `RollState` only owns frame bookkeeping.
    pub fn eviction_candidates(&self, keep: usize) -> Result<Vec<(usize, u64)>, String> {
        let guard = self.roll.lock().map_err(|e| e.to_string())?;
        let roll = guard.as_ref().ok_or("no roll open")?;
        let window = Self::keep_window(roll.frames.len(), keep);
        let lru = self.lru.lock().map_err(|e| e.to_string())?;
        let recency = |i: &usize| lru.iter().position(|x| x == i).unwrap_or(0);
        let mut out: Vec<(usize, u64)> = roll
            .frames
            .iter()
            .enumerate()
            .filter(|(i, f)| !window.contains(i) && f.image_id.is_some())
            .map(|(i, f)| (i, f.image_id.unwrap()))
            .collect();
        out.sort_by_key(|(i, _)| recency(i));
        Ok(out)
    }

    /// Records that `index` was just viewed (most recent last).
    pub fn touch(&self, index: usize) -> Result<(), String> {
        let mut lru = self.lru.lock().map_err(|e| e.to_string())?;
        lru.retain(|&i| i != index);
        lru.push(index);
        Ok(())
    }

    /// The most recently touched frame index -- i.e. the frame actually on
    /// screen, as opposed to a job's own `index`, which for a prefetch job is
    /// a neighbor rather than the displayed frame. `evict_over_budget` must
    /// go by this value (not the prefetch job's index) so the
    /// keep-window it derives protects the real current frame, never a
    /// neighbor being warmed in the background. None before any frame has
    /// ever been activated this roll.
    pub fn current_index(&self) -> Result<Option<usize>, String> {
        let lru = self.lru.lock().map_err(|e| e.to_string())?;
        Ok(lru.last().copied())
    }

    pub fn clear_image_id(&self, index: usize) -> Result<(), String> {
        let mut guard = self.roll.lock().map_err(|e| e.to_string())?;
        let roll = guard.as_mut().ok_or("no roll open")?;
        let frame = roll
            .frames
            .get_mut(index)
            .ok_or_else(|| format!("no frame {index}"))?;
        frame.image_id = None;
        Ok(())
    }

    pub fn image_id(&self, index: usize) -> Result<Option<u64>, String> {
        let guard = self.roll.lock().map_err(|e| e.to_string())?;
        let roll = guard.as_ref().ok_or("no roll open")?;
        Ok(roll
            .frames
            .get(index)
            .ok_or_else(|| format!("no frame {index}"))?
            .image_id)
    }

    /// Records the frame's live registry id, but only if `generation` still
    /// matches the live roll -- re-checked under the same lock that guards
    /// the write, `set_exported`-style: a decode already in flight when the
    /// operator opens a new roll must not register its (old-roll) pixels
    /// into the new roll's same-index frame just because that frame's
    /// `image_id` starts out `None`. The closure is complete because
    /// `open`/`close` bump the generation INSIDE this same lock (see the
    /// comment in `open`), so this check can never observe a new roll paired
    /// with an old generation.
    ///
    /// On a landed write, returns the id it replaces (if any) so the caller
    /// can close it: concurrent activations of the same frame each decode
    /// independently, and the superseded image would otherwise be orphaned
    /// in the registry -- roughly a gigabyte of leaked pixels per rapid
    /// re-click on a large scan.
    pub fn set_image_id(
        &self,
        generation: u64,
        index: usize,
        id: u64,
    ) -> Result<SetImageId, String> {
        let mut guard = self.roll.lock().map_err(|e| e.to_string())?;
        if self.generation.load(Ordering::SeqCst) != generation {
            return Ok(SetImageId::GenerationLost);
        }
        let roll = guard.as_mut().ok_or("no roll open")?;
        let frame = roll
            .frames
            .get_mut(index)
            .ok_or_else(|| format!("no frame {index}"))?;
        let previous = frame.image_id.filter(|&old| old != id);
        frame.image_id = Some(id);
        Ok(SetImageId::Written(previous))
    }

    /// Records the frame's live registry id only if the frame has none AND
    /// `generation` still matches the live roll. Returns true when the id
    /// was recorded, false otherwise -- the caller lost the race (to
    /// another racer OR to a roll swap) and must close its own image either
    /// way, so both loss modes collapse to the same `false`. Check and set
    /// are one operation under the roll lock, so two racers can never both
    /// believe they won, and a stale generation can never claim an empty
    /// slot that belongs to a different roll.
    ///
    /// Prefetch-only counterpart to `set_image_id`: a background warm-up
    /// racing an activation of the same frame must LOSE the tie, never
    /// supersede -- superseding would close the image the activation just
    /// put on screen. Activation keeps `set_image_id`'s supersede semantics
    /// (latest activation wins, superseded image closed) unchanged.
    pub fn set_image_id_if_absent(
        &self,
        generation: u64,
        index: usize,
        id: u64,
    ) -> Result<bool, String> {
        let mut guard = self.roll.lock().map_err(|e| e.to_string())?;
        if self.generation.load(Ordering::SeqCst) != generation {
            return Ok(false);
        }
        let roll = guard.as_mut().ok_or("no roll open")?;
        let frame = roll
            .frames
            .get_mut(index)
            .ok_or_else(|| format!("no frame {index}"))?;
        if frame.image_id.is_some() {
            return Ok(false);
        }
        frame.image_id = Some(id);
        Ok(true)
    }

    pub fn frame_path(&self, index: usize) -> Result<PathBuf, String> {
        let guard = self.roll.lock().map_err(|e| e.to_string())?;
        let roll = guard.as_ref().ok_or("no roll open")?;
        let frame = roll
            .frames
            .get(index)
            .ok_or_else(|| format!("no frame {index}"))?;
        Ok(roll.dir.join(&frame.file_name))
    }

    /// Path, file name and heal inputs of a frame, read under a single lock
    /// acquisition: the transient export pipeline needs all of them together
    /// (path to decode, file name to name the destination file, inputs to
    /// build the mask), and reading them separately would risk observing an
    /// inconsistent frame across two lock windows.
    pub fn export_frame_meta(&self, index: usize) -> Result<(PathBuf, String, HealInputs), String> {
        let guard = self.roll.lock().map_err(|e| e.to_string())?;
        let roll = guard.as_ref().ok_or("no roll open")?;
        let frame = roll
            .frames
            .get(index)
            .ok_or_else(|| format!("no frame {index}"))?;
        Ok((
            roll.dir.join(&frame.file_name),
            frame.file_name.clone(),
            roll.heal_inputs(frame),
        ))
    }

    /// Frame `index`'s mark filter, for counting its defects at the values the
    /// filmstrip and status bar show beside the count.
    pub fn mark_filter(&self, generation: u64, index: usize) -> Result<MarkFilter, String> {
        let guard = self.roll.lock().map_err(|e| e.to_string())?;
        if self.generation() != generation {
            return Err("roll changed during detection; result discarded".to_string());
        }
        let roll = guard.as_ref().ok_or("no roll open")?;
        let frame = roll.frames.get(index);
        Ok(frame.ok_or_else(|| format!("no frame {index}"))?.filter())
    }

    /// Gives frame `index` the smallest mark it starts with, unless it was
    /// counted before or the operator has set one. Returns the filter to count
    /// with.
    pub fn start_min_area(
        &self,
        generation: u64,
        index: usize,
        min_area: u32,
    ) -> Result<MarkFilter, String> {
        let mut guard = self.roll.lock().map_err(|e| e.to_string())?;
        if self.generation() != generation {
            return Err("roll changed during detection; result discarded".to_string());
        }
        let roll = guard.as_mut().ok_or("no roll open")?;
        let frame = roll.frames.get_mut(index);
        let frame = frame.ok_or_else(|| format!("no frame {index}"))?;
        if frame.defect_count.is_none() && frame.starting_min_area.is_none() && frame.min_area == 0
        {
            frame.min_area = min_area;
            frame.starting_min_area = Some(min_area);
        }
        Ok(frame.filter())
    }

    /// Sets a frame's threshold and smallest mark together with the recomputed
    /// component count and boxes, in one sidecar write. The sole setter for a
    /// frame's threshold: the operator's sliders only have fresh counts/bboxes
    /// to offer when the frame's image is registry-resident with probabilities
    /// (`set_frame_threshold` resolves that and passes `None` otherwise) --
    /// writing threshold there too keeps this a single seam instead of a
    /// second call racing the first.
    ///
    /// `generation` is re-checked under the same lock that guards the write,
    /// like `record_scan_result`/`set_exported`: the calling command spans
    /// several separate lock acquisitions (image-id lookup, components
    /// computation, this write) with nothing held across them, and
    /// `open_roll` is free to swap the roll between any two of them -- a
    /// threshold and count computed against roll A must never land in roll
    /// B's sidecar just because the swap won the race.
    ///
    /// A mismatch returns `Ok(false)` (write discarded) rather than
    /// `set_exported`'s `Err`: this setter's caller is the interactive
    /// slider save, where a lost race against a roll swap is a benign no-op
    /// the operator should never see an error toast for -- not a queue task
    /// whose discards are logged. Returning the discard as data keeps the
    /// caller from string-matching an error message to tell "benign race"
    /// from real failures.
    pub fn set_filter_and_components(
        &self,
        generation: u64,
        index: usize,
        filter: MarkFilter,
        count: Option<usize>,
        bboxes: Option<Vec<[u32; 4]>>,
    ) -> Result<bool, String> {
        filter.validate()?;
        let mut guard = self.roll.lock().map_err(|e| e.to_string())?;
        if self.generation.load(Ordering::SeqCst) != generation {
            return Ok(false);
        }
        let roll = guard.as_mut().ok_or("no roll open")?;
        let frame = roll
            .frames
            .get_mut(index)
            .ok_or_else(|| format!("no frame {index}"))?;
        frame.threshold = filter.threshold;
        frame.min_area = filter.min_area;
        frame.defect_count = count;
        frame.bboxes = bboxes;
        let pending = self.snapshot_sidecar(roll)?;
        drop(guard); // the disk write below must not hold the roll lock
        self.commit_sidecar(pending)?;
        Ok(true)
    }

    /// Does nothing when the roll the operator was looking at is gone; see
    /// `set_filter_and_components`.
    pub fn set_approved(
        &self,
        generation: u64,
        index: usize,
        approved: bool,
    ) -> Result<(), String> {
        let mut guard = self.roll.lock().map_err(|e| e.to_string())?;
        if self.generation.load(Ordering::SeqCst) != generation {
            return Ok(());
        }
        let roll = guard.as_mut().ok_or("no roll open")?;
        let frame = roll
            .frames
            .get_mut(index)
            .ok_or_else(|| format!("no frame {index}"))?;
        frame.approved = approved;
        frame.look_again = false;
        let pending = self.snapshot_sidecar(roll)?;
        drop(guard); // the disk write below must not hold the roll lock
        self.commit_sidecar(pending)
    }

    /// Replaces a frame's stroke lists, unless the roll was replaced or a
    /// newer list is already here. The frontend sends the whole list after
    /// every stroke and numbers the lists (`seq`) as they are drawn: two quick
    /// strokes are two calls, and nothing promises they arrive in order.
    pub fn set_strokes(
        &self,
        generation: u64,
        index: usize,
        seq: u64,
        strokes: Vec<crate::masks::Stroke>,
        redo_strokes: Vec<crate::masks::Stroke>,
    ) -> Result<(), String> {
        let mut guard = self.roll.lock().map_err(|e| e.to_string())?;
        if self.generation.load(Ordering::SeqCst) != generation {
            return Ok(());
        }
        let roll = guard.as_mut().ok_or("no roll open")?;
        let frame = roll
            .frames
            .get_mut(index)
            .ok_or_else(|| format!("no frame {index}"))?;
        if seq <= frame.strokes_seq {
            return Ok(());
        }
        frame.strokes_seq = seq;
        frame.strokes = strokes;
        frame.redo_strokes = redo_strokes;
        let pending = self.snapshot_sidecar(roll)?;
        drop(guard); // the disk write below must not hold the roll lock
        self.commit_sidecar(pending)
    }

    /// Sets the film type of the roll, or with `index` of one frame that is
    /// not like the others. The roll's goes for every frame, also for those.
    pub fn set_film(
        &self,
        generation: u64,
        index: Option<usize>,
        film: Film,
    ) -> Result<(), String> {
        let mut guard = self.roll.lock().map_err(|e| e.to_string())?;
        if self.generation() != generation {
            return Ok(());
        }
        let roll = guard.as_mut().ok_or("no roll open")?;
        if let Some(index) = index {
            let frame = roll.frames.get_mut(index);
            let frame = frame.ok_or_else(|| format!("no frame {index}"))?;
            frame.film = (roll.film != Some(film)).then_some(film);
        } else {
            roll.film = Some(film);
            for frame in &mut roll.frames {
                frame.film = None;
            }
        }
        let pending = self.snapshot_sidecar(roll)?;
        drop(guard); // the disk write below must not hold the roll lock
        self.commit_sidecar(pending)
    }

    /// The film type of the frame shown as image `id`; None as well when no
    /// frame is.
    pub fn film_for_image(&self, id: u64) -> Result<Option<Film>, String> {
        let guard = self.roll.lock().map_err(|e| e.to_string())?;
        let Some(roll) = guard.as_ref() else {
            return Ok(None);
        };
        let frame = roll.frames.iter().find(|f| f.image_id == Some(id));
        Ok(frame.and_then(|frame| frame.film.or(roll.film)))
    }

    /// Hands the open roll over to `detector` (see `Frame::adopt`), apart from
    /// frames of an unknown film type. Returns the roll's generation and the
    /// frames that changed. What is in the registry has to follow, and the
    /// sidecar has to be saved with `commit_sidecar`.
    pub fn adopt_detector(
        &self,
        detector: &DetectorId,
    ) -> Result<(u64, Vec<FrameRevision>, PendingSave), String> {
        let mut guard = self.roll.lock().map_err(|e| e.to_string())?;
        let roll = guard.as_mut().ok_or("no roll open")?;
        let mut revised = Vec::new();
        for (index, frame) in roll.frames.iter_mut().enumerate() {
            let Some(film) = frame.film.or(roll.film) else {
                continue;
            };
            let key = detector.key(film);
            if frame.adopt(&key, detector) {
                revised.push(FrameRevision {
                    index,
                    threshold: frame.threshold,
                    min_area: frame.min_area,
                    look_again: frame.look_again,
                    image_id: frame.image_id,
                    key,
                });
            }
        }
        Ok((self.generation(), revised, self.snapshot_sidecar(roll)?))
    }

    /// Whether a detection with this key may go on frame `index`: not when the
    /// frame was handed over to another while it ran. Ask with the `Images`
    /// lock held, or the answer is old by the time the pixels land.
    pub fn takes_detection(&self, index: usize, key: &[u8; 32]) -> Result<bool, String> {
        let guard = self.roll.lock().map_err(|e| e.to_string())?;
        let roll = guard.as_ref().ok_or("no roll open")?;
        let frame = roll.frames.get(index);
        let frame = frame.ok_or_else(|| format!("no frame {index}"))?;
        let key = crate::export_commands::hex(key);
        Ok(frame.detection.as_ref().is_none_or(|d| d.key == key))
    }

    /// The frames the roll scan has to visit, in order: those without a
    /// defect count, those counted by another detector or from another file
    /// than the ones here now, and those whose probabilities are not cached
    /// (any more). With no detector, or an unknown film type, there is nothing
    /// to compare against, and old counts stand.
    pub fn scan_plan(&self, detector: Option<DetectorId>) -> Result<ScanPlan, String> {
        let epoch = self.scan_epoch.load(Ordering::SeqCst);
        let (dir, generation, frames) = {
            let guard = self.roll.lock().map_err(|e| e.to_string())?;
            let roll = guard.as_ref().ok_or("no roll open")?;
            let frames: Vec<_> = roll
                .frames
                .iter()
                .map(|f| {
                    // Older versions stopped counting here, so this many
                    // can mean any number more.
                    let cap = crate::images::MAX_COMPONENTS;
                    let counted = f.defect_count.is_some_and(|count| count != cap);
                    let film = f.film.or(roll.film);
                    (f.file_name.clone(), film, counted, f.counted_from.clone())
                })
                .collect();
            (roll.dir.clone(), self.generation(), frames)
        }; // the file reads below must not hold the roll lock
        let mut to_scan = Vec::new();
        for (index, (file_name, film, counted, counted_from)) in frames.into_iter().enumerate() {
            let stamp = crate::stamp_or_skip(&dir.join(&file_name));
            let current = match (detector.zip(film).map(|(d, film)| d.key(film)), stamp) {
                (None, _) => true,
                (Some(_), None) => false,
                (Some(key), Some(stamp)) => {
                    let cached = crate::cache::probs_cache_key(&probs_cache_path(&dir, &file_name));
                    counted_from == Some(CountSource::new(&key, stamp))
                        && cached == Some((key, stamp))
                }
            };
            if !counted || !current {
                to_scan.push(ScanFrame {
                    index,
                    file_name,
                    film,
                    replaced: counted_from.is_some_and(|from| Some(from.stamp) != stamp),
                });
            }
        }
        Ok(ScanPlan {
            dir,
            generation,
            epoch,
            frames: to_scan,
        })
    }

    /// Approved frames (in order, exported frames INCLUDED -- whether an
    /// exported frame runs again is `enqueue_exports`' provenance decision,
    /// not this accessor's), the roll dir, AND the roll generation, all read
    /// under one lock acquisition. The single-acquisition shape matters for
    /// the same reason as `frame_snapshot`: a roll swap between separate
    /// indices/generation reads would tag the OLD roll's indices with the
    /// NEW generation, and the worker's per-job generation check -- which
    /// trusts the tag, not the indices' actual origin -- would wave those
    /// jobs through against the wrong roll.
    pub fn approved_export_snapshot(&self) -> Result<(PathBuf, Vec<ExportCandidate>, u64), String> {
        let guard = self.roll.lock().map_err(|e| e.to_string())?;
        let roll = guard.as_ref().ok_or("no roll open")?;
        let candidates = roll
            .frames
            .iter()
            .enumerate()
            .filter(|(_, f)| f.approved)
            .map(|(index, f)| ExportCandidate {
                index,
                file_name: f.file_name.clone(),
                inputs: roll.heal_inputs(f),
                exported: f.exported,
                export_provenance: f.export_provenance.clone(),
                export_stamp: f.export_stamp,
                exported_with_detector: f.exported_with_detector,
            })
            .collect();
        Ok((
            roll.dir.clone(),
            candidates,
            self.generation.load(Ordering::SeqCst),
        ))
    }

    /// The stamp of the file frame `index` last exported, if any.
    pub fn export_stamp(&self, index: usize) -> Result<Option<SourceStamp>, String> {
        let guard = self.roll.lock().map_err(|e| e.to_string())?;
        let roll = guard.as_ref().ok_or("no roll open")?;
        Ok(roll
            .frames
            .get(index)
            .ok_or_else(|| format!("no frame {index}"))?
            .export_stamp)
    }

    /// Every scan in the roll, approved or not: the files an export must
    /// never write over. Checked against `generation` under the roll lock so
    /// an export can never be guarded by another roll's file list.
    pub fn source_paths(&self, generation: u64) -> Result<Vec<PathBuf>, String> {
        let guard = self.roll.lock().map_err(|e| e.to_string())?;
        if self.generation.load(Ordering::SeqCst) != generation {
            return Err("roll changed before export; nothing written".to_string());
        }
        let roll = guard.as_ref().ok_or("no roll open")?;
        Ok(roll
            .frames
            .iter()
            .map(|f| roll.dir.join(&f.file_name))
            .collect())
    }

    /// Every frame's `(file_name, inputs)` plus the roll's own
    /// directory, read under one lock acquisition -- the healed-cache batch
    /// probe (`healed_cached_all`) needs exactly these fields for
    /// every frame to compute each one's heal provenance, and grabbing them
    /// one frame at a time (N separate `roll.lock()` round-trips for an
    /// N-frame roll) buys nothing: nothing else mutates frame state between
    /// them that the probe needs to observe consistently, unlike
    /// `approved_snapshot`'s indices+generation pairing.
    pub fn frames_meta_snapshot(&self) -> Result<(PathBuf, Vec<FrameMeta>), String> {
        let guard = self.roll.lock().map_err(|e| e.to_string())?;
        let roll = guard.as_ref().ok_or("no roll open")?;
        let frames = roll
            .frames
            .iter()
            .map(|f| (f.file_name.clone(), roll.heal_inputs(f)))
            .collect();
        Ok((roll.dir.clone(), frames))
    }

    /// A single frame's `image_id` presence AND the roll generation, read
    /// under one lock acquisition. `enqueue_job`'s validation shape used to
    /// be `roll.image_id(index)?` (bounds/roll-open check, discarding the
    /// id) followed by a separate `roll.generation()` call; the same
    /// two-lock race as `approved_snapshot` applies -- a swap between the
    /// two calls could tag a validated-against-the-OLD-roll index with the
    /// NEW generation. Validation semantics are unchanged: errors when no
    /// roll is open or `index` is out of range.
    pub fn frame_snapshot(&self, index: usize) -> Result<(Option<u64>, u64), String> {
        let guard = self.roll.lock().map_err(|e| e.to_string())?;
        let roll = guard.as_ref().ok_or("no roll open")?;
        let image_id = roll
            .frames
            .get(index)
            .ok_or_else(|| format!("no frame {index}"))?
            .image_id;
        Ok((image_id, self.generation.load(Ordering::SeqCst)))
    }

    /// Records a queue result, but only if the roll the scan started against
    /// is still the live one: a frame decoded against roll A must never land
    /// in roll B's sidecar when a swap happens mid-decode. The generation is
    /// re-checked under the same lock that guards the write, closing the
    /// window between the queue loop's top-of-iteration check and this write.
    /// `counted_from` is None for a failure, or when the source could not be
    /// statted; the frame then stays due for a scan.
    pub fn record_scan_result(
        &self,
        generation: u64,
        index: usize,
        count: Option<usize>,
        bboxes: Option<Vec<[u32; 4]>>,
        counted_from: Option<CountSource>,
    ) -> Result<(), String> {
        let mut guard = self.roll.lock().map_err(|e| e.to_string())?;
        if self.generation.load(Ordering::SeqCst) != generation {
            return Err("roll changed during scan; result discarded".to_string());
        }
        let roll = guard.as_mut().ok_or("no roll open")?;
        let frame = roll
            .frames
            .get_mut(index)
            .ok_or_else(|| format!("no frame {index}"))?;
        frame.defect_count = count;
        frame.bboxes = bboxes;
        if counted_from.is_some() {
            frame.counted_from = counted_from;
        }
        let pending = self.snapshot_sidecar(roll)?;
        drop(guard); // the disk write below must not hold the roll lock
        self.commit_sidecar(pending)
    }

    /// Records that a frame was exported -- flag plus the heal provenance
    /// the export ran under (see `Frame::export_provenance`) -- but only if
    /// the roll the export started against is still the live one: mirrors
    /// `record_scan_result`'s generation re-check under the same lock that
    /// guards the write, so a frame exported against roll A never marks
    /// roll B's sidecar done. A `None` provenance overwrites any previous
    /// value: keeping a stale one would wrongly skip the frame next run.
    /// `stamp` is the written file's, see `Frame::export_stamp`, as is
    /// `with_detector`, see `Frame::exported_with_detector`.
    pub fn set_exported(
        &self,
        generation: u64,
        index: usize,
        provenance: Option<String>,
        stamp: Option<SourceStamp>,
        with_detector: bool,
    ) -> Result<(), String> {
        let mut guard = self.roll.lock().map_err(|e| e.to_string())?;
        if self.generation.load(Ordering::SeqCst) != generation {
            return Err("roll changed during export; result discarded".to_string());
        }
        let roll = guard.as_mut().ok_or("no roll open")?;
        let frame = roll
            .frames
            .get_mut(index)
            .ok_or_else(|| format!("no frame {index}"))?;
        frame.exported = true;
        frame.look_again = false;
        frame.export_provenance = provenance;
        frame.export_stamp = stamp;
        frame.exported_with_detector = with_detector;
        let pending = self.snapshot_sidecar(roll)?;
        drop(guard); // the disk write below must not hold the roll lock
        self.commit_sidecar(pending)
    }

    /// Whether an export has to hold frame `index` back: `heal` is neither one
    /// the operator has seen nor one that was exported before. Remembers it as
    /// held if so. Asked after the heal, which leaves time to look.
    pub fn hold_unless_seen(
        &self,
        generation: u64,
        index: usize,
        heal: &[u8; 32],
    ) -> Result<bool, String> {
        let mut guard = self.roll.lock().map_err(|e| e.to_string())?;
        if self.generation() != generation {
            return Err("roll changed before export; nothing written".to_string());
        }
        let roll = guard.as_mut().ok_or("no roll open")?;
        let frame = roll
            .frames
            .get_mut(index)
            .ok_or_else(|| format!("no frame {index}"))?;
        let heal = Some(crate::export_commands::hex(heal));
        let known = frame.seen_heal == heal || frame.export_provenance == heal;
        frame.held_heal = if known { None } else { heal };
        Ok(!known)
    }

    /// Whether frame `index` was approved on another detection; see
    /// `Frame::look_again`.
    pub fn look_again(&self, index: usize) -> Result<bool, String> {
        let guard = self.roll.lock().map_err(|e| e.to_string())?;
        let roll = guard.as_ref().ok_or("no roll open")?;
        let frame = roll.frames.get(index);
        Ok(frame.ok_or_else(|| format!("no frame {index}"))?.look_again)
    }

    /// Records that the operator is looking at `heal` on the frame activated
    /// as `image_id`. Nothing happens when no frame is.
    pub fn set_heal_seen(&self, image_id: u64, heal: &[u8; 32]) -> Result<(), String> {
        let mut guard = self.roll.lock().map_err(|e| e.to_string())?;
        let Some(roll) = guard.as_mut() else {
            return Ok(());
        };
        let Some(frame) = roll
            .frames
            .iter_mut()
            .find(|f| f.image_id == Some(image_id))
        else {
            return Ok(());
        };
        let heal = Some(crate::export_commands::hex(heal));
        frame.held_heal = None; // looked at, or no longer the current one
        if frame.seen_heal == heal {
            return Ok(());
        }
        frame.seen_heal = heal;
        let pending = self.snapshot_sidecar(roll)?;
        drop(guard); // the disk write below must not hold the roll lock
        self.commit_sidecar(pending)
    }

    /// The operator exports the held heals of these frames without looking.
    /// Only what was held counts: anything healed since is held again.
    pub fn accept_held(&self, generation: u64, indices: &[usize]) -> Result<(), String> {
        let mut guard = self.roll.lock().map_err(|e| e.to_string())?;
        if self.generation() != generation {
            return Ok(());
        }
        let roll = guard.as_mut().ok_or("no roll open")?;
        for &index in indices {
            let frame = roll
                .frames
                .get_mut(index)
                .ok_or_else(|| format!("no frame {index}"))?;
            if let Some(heal) = frame.held_heal.take() {
                frame.seen_heal = Some(heal);
            }
        }
        let pending = self.snapshot_sidecar(roll)?;
        drop(guard); // the disk write below must not hold the roll lock
        self.commit_sidecar(pending)
    }

    pub fn dir(&self) -> Result<PathBuf, String> {
        let guard = self.roll.lock().map_err(|e| e.to_string())?;
        Ok(guard.as_ref().ok_or("no roll open")?.dir.clone())
    }

    /// Clears every frame's operator decisions -- threshold, smallest mark, approval,
    /// strokes, exported flag and provenance -- while KEEPING scan results.
    /// Only a count made with another filter goes with that filter; the
    /// scan on reopening counts again from the cached probabilities. The export
    /// stamp stays too: which file we wrote is a fact, not a decision, and
    /// without it the next export would ask about our own files. Backs the
    /// "Reset roll decisions" menu action (TheUnduster-vem); the caller
    /// reopens the roll afterwards so in-memory state reloads coherently.
    pub fn reset_decisions(&self) -> Result<(), String> {
        let mut guard = self.roll.lock().map_err(|e| e.to_string())?;
        let roll = guard.as_mut().ok_or("no roll open")?;
        for frame in &mut roll.frames {
            let initial = (frame.initial_threshold(), frame.initial_min_area());
            if (frame.threshold, frame.min_area) != initial {
                (frame.threshold, frame.min_area) = initial;
                frame.defect_count = None;
                frame.bboxes = None;
            }
            frame.approved = false;
            frame.look_again = false;
            frame.exported = false;
            frame.export_provenance = None;
            frame.seen_heal = None;
            frame.held_heal = None;
            frame.strokes = Vec::new();
            frame.redo_strokes = Vec::new();
        }
        let pending = self.snapshot_sidecar(roll)?;
        drop(guard); // the disk write below must not hold the roll lock
        self.commit_sidecar(pending)
    }

    pub fn set_export_dest(&self, dest: ExportDest) -> Result<(), String> {
        let mut guard = self.export_dest.lock().map_err(|e| e.to_string())?;
        *guard = Some(dest);
        Ok(())
    }

    pub fn export_dest(&self) -> Result<Option<ExportDest>, String> {
        let guard = self.export_dest.lock().map_err(|e| e.to_string())?;
        Ok(guard.clone())
    }

    /// Clears the in-progress scan flag. Pulled out as its own method so the
    /// `scan_roll` task's drop guard has a single, testable reset authority
    /// -- one line, called unconditionally (including on panic unwind).
    pub fn clear_scanning(&self) {
        self.scanning.store(false, Ordering::SeqCst);
    }

    /// Current roll generation. `scan_roll` snapshots this when its queue
    /// task spawns and compares against it before processing each frame
    /// (see `scan::scan_roll`); a mismatch means the roll was replaced or
    /// closed mid-scan, and the task breaks out rather than writing stale
    /// thumbnails/results into the wrong roll's directory or sidecar.
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::SeqCst)
    }

    /// Maps a registry image id back to its roll directory and file name.
    /// Returns Ok(None) when no frame has this id -- either no roll is open
    /// (a normal cache-miss condition, not an error) or the frame was evicted.
    /// This deviates from sibling accessors: "no roll" is Ok(None), not Err,
    /// because id-keyed commands (detect, heal) expect closed rolls to be
    /// a benign cache-miss, not a failure.
    pub fn frame_for_image(&self, id: u64) -> Result<Option<(PathBuf, String)>, String> {
        let guard = self.roll.lock().map_err(|e| e.to_string())?;
        let roll = match guard.as_ref() {
            Some(r) => r,
            None => return Ok(None),
        };
        for frame in &roll.frames {
            if frame.image_id == Some(id) {
                return Ok(Some((roll.dir.clone(), frame.file_name.clone())));
            }
        }
        Ok(None)
    }
}

#[cfg(test)]
mod state_tests {
    use super::*;

    fn first_detection(state: &RollState, min_area: u32, count: usize) {
        let generation = state.generation();
        state.start_min_area(generation, 0, min_area).unwrap();
        state
            .record_scan_result(generation, 0, Some(count), Some(vec![]), None)
            .unwrap();
    }

    fn one_frame_roll() -> (tempfile::TempDir, RollState) {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.png"), b"x").unwrap();
        let state = RollState::default();
        state.open(dir.path()).unwrap();
        state
            .set_film(state.generation(), None, Film::Negative)
            .unwrap();
        state.adopt_detector(&DetectorId::numbered(1, 0.5)).unwrap();
        (dir, state)
    }

    fn min_area(state: &RollState) -> u32 {
        state.mark_filter(state.generation(), 0).unwrap().min_area
    }

    fn set_min_area(state: &RollState, min_area: u32) {
        let filter = MarkFilter {
            threshold: default_threshold(),
            min_area,
        };
        let set = state.set_filter_and_components(state.generation(), 0, filter, Some(1), None);
        assert!(set.unwrap());
    }

    #[test]
    fn the_first_detection_sets_the_smallest_mark_and_later_ones_leave_it() {
        let (dir, state) = one_frame_roll();
        first_detection(&state, 32, 80);
        assert_eq!(min_area(&state), 32);
        first_detection(&state, 8, 300);
        assert_eq!(min_area(&state), 32);

        // Any size is a choice like every other, also after a restart.
        set_min_area(&state, 0);
        state.open(dir.path()).unwrap();
        first_detection(&state, 32, 80);
        assert_eq!(min_area(&state), 0);

        state.reset_decisions().unwrap();
        assert_eq!(min_area(&state), 32);
    }

    #[test]
    fn a_new_detector_starts_over_with_a_smallest_mark_nobody_touched() {
        let (_dir, state) = one_frame_roll();
        first_detection(&state, 32, 80);
        let (_, revised, _) = state.adopt_detector(&DetectorId::numbered(2, 0.5)).unwrap();
        assert_eq!(revised[0].min_area, 0);
        first_detection(&state, 16, 80);
        assert_eq!(min_area(&state), 16);

        set_min_area(&state, 64);
        let (_, revised, _) = state.adopt_detector(&DetectorId::numbered(3, 0.5)).unwrap();
        assert_eq!(revised[0].min_area, 64);
        first_detection(&state, 16, 80);
        assert_eq!(min_area(&state), 64);
    }

    /// Frames counted before there was a starting size have hundreds of marks.
    #[test]
    fn an_old_count_is_made_again_unless_the_frame_was_worked_on() {
        let detector = DetectorId::numbered(1, 0.5);
        let counted = || {
            let (dir, state) = one_frame_roll();
            let generation = state.generation();
            state
                .record_scan_result(generation, 0, Some(900), Some(vec![]), None)
                .unwrap();
            (dir, state)
        };
        let revised = |state: &RollState| state.adopt_detector(&detector).unwrap().1.len();

        let (_dir, state) = counted();
        assert_eq!(revised(&state), 1);
        first_detection(&state, 32, 80);
        assert_eq!(min_area(&state), 32);
        assert_eq!(revised(&state), 0);

        let (_dir, state) = counted();
        state.set_approved(state.generation(), 0, true).unwrap();
        assert_eq!(revised(&state), 0);

        let (_dir, state) = counted();
        set_min_area(&state, 8);
        assert_eq!(revised(&state), 0);
    }

    /// A sidecar as the versions before film-dust wrote it: counted by one of
    /// the repo's own detectors, named by its file hash.
    #[test]
    fn a_roll_from_an_older_version_is_handed_to_the_new_detector() {
        let dir = tempfile::tempdir().unwrap();
        for name in ["adjusted.png", "approved.png", "new.png", "plain.png"] {
            std::fs::write(dir.path().join(name), b"x").unwrap();
        }
        let old_frame = |name: &str, threshold: f32, approved: bool| {
            serde_json::json!({
                "file_name": name,
                "threshold": threshold,
                "min_area": 12,
                "approved": approved,
                "exported": false,
                "defect_count": 3,
                "bboxes": [[1, 2, 3, 4]],
                "counted_from": {
                    "algo_version": 2,
                    "detector": "ab".repeat(32),
                    "stamp": { "size": 1, "mtime_nanos": 5 },
                },
                "strokes": [{ "erase": false, "radius": 4.0, "points": [[1.0, 1.0]] }],
                "redo_strokes": [],
                "export_provenance": null,
                "export_stamp": null,
                "seen_heal": "cd".repeat(32),
            })
        };
        let sidecar = serde_json::json!({
            "version": 1,
            "frames": [
                old_frame("adjusted.png", 0.7, false),
                old_frame("approved.png", 0.5, true),
                old_frame("plain.png", 0.5, false),
            ],
        });
        std::fs::create_dir(sidecar_dir(dir.path())).unwrap();
        std::fs::write(sidecar_path(dir.path()), sidecar.to_string()).unwrap();

        let state = RollState::default();
        let (info, _) = state.open(dir.path()).unwrap();
        assert_eq!(info.notice, None);
        // Without a detector the old counts are the best there is.
        assert_eq!(info.frames[0].defect_count, Some(3));
        assert!(info.frames.iter().all(|f| !f.look_again));

        let detector = DetectorId::numbered(1, 0.4);
        // Not before the film type is known.
        let (generation, revised, _) = state.adopt_detector(&detector).unwrap();
        assert!(revised.is_empty());
        state.set_film(generation, None, Film::Negative).unwrap();
        let (_, revised, save) = state.adopt_detector(&detector).unwrap();
        state.commit_sidecar(save).unwrap();
        assert_eq!(revised.len(), 4);
        let (info, _) = state.open(dir.path()).unwrap();
        let frame = |name: &str| info.frames.iter().find(|f| f.file_name == name).unwrap();
        for f in &info.frames {
            assert_eq!((f.defect_count, &f.bboxes), (None, &None), "{f:?}");
        }
        assert_eq!(frame("adjusted.png").threshold, 0.7);
        for untouched in ["approved.png", "new.png", "plain.png"] {
            assert_eq!(frame(untouched).threshold, 0.4, "{untouched}");
        }
        assert_eq!(frame("plain.png").min_area, 12);
        assert_eq!(frame("plain.png").strokes.len(), 1);
        assert!(frame("approved.png").approved && frame("approved.png").look_again);
        assert!(!frame("plain.png").look_again);

        // Once is enough, and approving again is the second look.
        let (_, revised, _) = state.adopt_detector(&detector).unwrap();
        assert!(revised.is_empty());
        let index = frame("approved.png").index;
        state.set_approved(info.generation, index, true).unwrap();
        assert!(!state.look_again(index).unwrap());
        // "Reset" goes back to this detector's sensitivity, not the old one.
        state.reset_decisions().unwrap();
        let (info, _) = state.open(dir.path()).unwrap();
        assert!(info.frames.iter().all(|f| f.threshold == 0.4));
    }

    #[test]
    fn a_detection_lands_only_while_the_frame_goes_by_it() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.png"), b"x").unwrap();
        let state = RollState::default();
        state.open(dir.path()).unwrap();
        state
            .set_film(state.generation(), None, Film::Negative)
            .unwrap();
        let [old, new] = [1, 2].map(|n| DetectorId::numbered(n, 0.5));
        let (old_key, new_key) = (old.key(Film::Negative), new.key(Film::Negative));
        // Detected before the first scan got to it.
        assert!(state.takes_detection(0, &old_key).unwrap());
        state.adopt_detector(&old).unwrap();
        assert!(state.takes_detection(0, &old_key).unwrap());
        state.adopt_detector(&new).unwrap();
        assert!(!state.takes_detection(0, &old_key).unwrap());
        assert!(state.takes_detection(0, &new_key).unwrap());
    }

    fn at(threshold: f32) -> MarkFilter {
        MarkFilter {
            threshold,
            min_area: 0,
        }
    }

    const STAMP: SourceStamp = SourceStamp {
        size: 7,
        mtime_nanos: 1_700_000_000_123_456_789,
    };

    fn touch(dir: &Path, name: &str) {
        std::fs::write(dir.join(name), b"marker").unwrap();
    }

    fn opened_state(dir: &Path, n: usize) -> RollState {
        for i in 0..n {
            touch(dir, &format!("f{i:02}.tif"));
        }
        let state = RollState::default();
        state.open(dir).unwrap();
        state
    }

    #[test]
    fn open_returns_the_previous_rolls_live_ids_and_reflects_the_new_roll() {
        let dir_a = tempfile::tempdir().unwrap();
        let dir_b = tempfile::tempdir().unwrap();
        touch(dir_b.path(), "g00.tif");
        let state = opened_state(dir_a.path(), 3);
        let gen = state.generation();
        state.set_image_id(gen, 0, 100).unwrap();
        state.set_image_id(gen, 1, 101).unwrap();
        // frame 2 never activated -- must not appear in the stale ids.

        let (info, mut stale_ids) = state.open(dir_b.path()).unwrap();
        stale_ids.sort();
        assert_eq!(stale_ids, vec![100, 101]);

        // The state now reflects roll B, not leftover A bookkeeping.
        assert_eq!(info.dir, dir_b.path().display().to_string());
        assert_eq!(state.dir().unwrap(), dir_b.path());
        assert_eq!(state.image_id(0).unwrap(), None);
    }

    #[test]
    fn only_a_heal_somebody_saw_may_be_exported() {
        let dir = tempfile::tempdir().unwrap();
        let state = opened_state(dir.path(), 2);
        let gen = state.generation();
        let held = |index, heal: u8| {
            let gen = state.generation();
            state.hold_unless_seen(gen, index, &[heal; 32]).unwrap()
        };
        state.set_image_id(gen, 0, 40).unwrap();

        assert!(held(0, 1), "never looked at");
        state.set_heal_seen(40, &[1; 32]).unwrap();
        assert!(!held(0, 1));
        assert!(held(0, 2), "healed anew since");

        // Accepting covers what was held, not what comes after it.
        state.accept_held(gen, &[0]).unwrap();
        assert!(!held(0, 2));
        assert!(held(0, 3));

        // Having looked at a newer heal, the held one no longer matters.
        state.set_heal_seen(40, &[4; 32]).unwrap();
        state.accept_held(gen, &[0]).unwrap();
        assert!(!held(0, 4));

        // Frames exported before anything recorded who looked.
        let shipped = Some(crate::export_commands::hex(&[5; 32]));
        state.set_exported(gen, 1, shipped, None, false).unwrap();
        assert!(!held(1, 5));

        // Unknown images, old generations.
        state.set_heal_seen(99, &[6; 32]).unwrap();
        assert!(state.hold_unless_seen(gen + 1, 0, &[4; 32]).is_err());
        state.accept_held(gen + 1, &[0]).unwrap();

        // Remembered across a restart, gone with the other decisions.
        state.open(dir.path()).unwrap();
        assert!(!held(0, 4));
        state.reset_decisions().unwrap();
        assert!(held(0, 4));
    }

    #[test]
    fn open_on_a_fresh_state_returns_no_stale_ids() {
        let dir = tempfile::tempdir().unwrap();
        let state = RollState::default();
        let (_, stale_ids) = state.open(dir.path()).unwrap();
        assert!(stale_ids.is_empty());
    }

    #[test]
    fn close_returns_live_ids_and_clears_the_roll() {
        let dir = tempfile::tempdir().unwrap();
        let state = opened_state(dir.path(), 2);
        state.set_image_id(state.generation(), 0, 5).unwrap();

        let stale_ids = state.close().unwrap();
        assert_eq!(stale_ids, vec![5]);
        assert!(state.dir().is_err()); // no roll open anymore
    }

    #[test]
    fn close_on_a_fresh_state_returns_no_ids() {
        let state = RollState::default();
        assert_eq!(state.close().unwrap(), Vec::<u64>::new());
    }

    #[test]
    fn roll_info_carries_the_generation() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.png"), b"x").unwrap();
        let state = RollState::default();
        let (info, _) = state.open(dir.path()).unwrap();
        assert_eq!(info.generation, state.generation());
        let (info2, _) = state.open(dir.path()).unwrap();
        assert!(info2.generation > info.generation);
    }

    #[test]
    fn generation_increments_on_open_and_close() {
        // Pins the enforcement mechanism scan_roll relies on: every roll
        // swap or teardown must be observable to an in-flight scan task via
        // a generation bump, so it can detect "the roll I was scanning is
        // gone" and stop before writing into the wrong roll's files.
        let dir_a = tempfile::tempdir().unwrap();
        let dir_b = tempfile::tempdir().unwrap();
        let state = RollState::default();
        let g0 = state.generation();
        state.open(dir_a.path()).unwrap();
        let g1 = state.generation();
        assert!(g1 > g0);
        state.open(dir_b.path()).unwrap();
        let g2 = state.generation();
        assert!(g2 > g1);
        state.close().unwrap();
        let g3 = state.generation();
        assert!(g3 > g2);
    }

    #[test]
    fn keep_window_clamps_at_both_edges() {
        assert_eq!(RollState::keep_window(5, 0), 0..2);
        assert_eq!(RollState::keep_window(5, 2), 1..4);
        assert_eq!(RollState::keep_window(5, 4), 3..5);
    }

    #[test]
    fn eviction_candidates_order_least_recently_viewed_first() {
        let dir = tempfile::tempdir().unwrap();
        for n in ["a.png", "b.png", "c.png", "d.png", "e.png"] {
            std::fs::write(dir.path().join(n), b"x").unwrap();
        }
        let state = RollState::default();
        state.open(dir.path()).unwrap();
        let gen = state.generation();
        for (i, id) in [(0, 10), (1, 11), (3, 13), (4, 14)] {
            state.set_image_id(gen, i, id).unwrap();
        }
        // view order: 0, 4, 3, 1 -> among candidates outside window(1)={0,1,2},
        // frame 4 was viewed before 3, but 0 is oldest... 0 is inside window.
        for i in [0, 4, 3, 1] {
            state.touch(i).unwrap();
        }
        let candidates = state.eviction_candidates(1).unwrap();
        // outside window {0,1,2}: frames 4 and 3; 4 viewed before 3
        assert_eq!(candidates, vec![(4, 14), (3, 13)]);
    }

    #[test]
    fn lru_clears_on_roll_swap() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.png"), b"x").unwrap();
        let state = RollState::default();
        state.open(dir.path()).unwrap();
        state.touch(0).unwrap();
        state.open(dir.path()).unwrap(); // swap clears recency
        state.set_image_id(state.generation(), 0, 5).unwrap();
        // frame 0 activated but inside every window; no candidates, no panic
        assert!(state.eviction_candidates(0).unwrap().is_empty());
    }

    #[test]
    fn ids_to_evict_only_returns_activated_frames_outside_the_window() {
        let dir = tempfile::tempdir().unwrap();
        let state = opened_state(dir.path(), 5);
        let gen = state.generation();
        state.set_image_id(gen, 0, 10).unwrap();
        state.set_image_id(gen, 1, 11).unwrap();
        state.set_image_id(gen, 2, 12).unwrap();
        state.set_image_id(gen, 4, 14).unwrap();
        // window around 2 is {1,2,3}: frame 0 and frame 4 are activated but
        // outside it, frame 3 is inside the window but was never activated.
        let mut evict = state.eviction_candidates(2).unwrap();
        evict.sort();
        assert_eq!(evict, vec![(0, 10), (4, 14)]);
    }

    #[test]
    fn set_threshold_and_approved_persist_via_save() {
        let dir = tempfile::tempdir().unwrap();
        let state = opened_state(dir.path(), 2);
        state
            .set_filter_and_components(state.generation(), 0, at(0.33), None, None)
            .unwrap();
        state.set_approved(state.generation(), 1, true).unwrap();
        let reopened = Roll::open(dir.path()).unwrap();
        assert_eq!(reopened.frames[0].threshold, 0.33);
        assert!(reopened.frames[1].approved);
    }

    #[test]
    fn set_filter_and_components_rejects_non_finite_or_out_of_range_values() {
        let dir = tempfile::tempdir().unwrap();
        let state = opened_state(dir.path(), 1);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.01, 1.01] {
            let err = state
                .set_filter_and_components(state.generation(), 0, at(bad), None, None)
                .unwrap_err();
            assert!(err.contains("threshold"), "error was: {err}");
        }
        // Valid boundary values are accepted.
        state
            .set_filter_and_components(state.generation(), 0, at(0.0), None, None)
            .unwrap();
        state
            .set_filter_and_components(state.generation(), 0, at(1.0), None, None)
            .unwrap();
    }

    #[test]
    fn set_filter_and_components_persists_all_three_together() {
        let dir = tempfile::tempdir().unwrap();
        let state = opened_state(dir.path(), 1);
        let written = state
            .set_filter_and_components(
                state.generation(),
                0,
                at(0.72),
                Some(2),
                Some(vec![[1, 2, 3, 4], [5, 6, 7, 8]]),
            )
            .unwrap();
        assert!(written);
        let reopened = Roll::open(dir.path()).unwrap();
        assert_eq!(reopened.frames[0].threshold, 0.72);
        assert_eq!(reopened.frames[0].defect_count, Some(2));
        assert_eq!(
            reopened.frames[0].bboxes,
            Some(vec![[1, 2, 3, 4], [5, 6, 7, 8]])
        );
    }

    #[test]
    fn set_filter_and_components_accepts_none_when_not_resident() {
        let dir = tempfile::tempdir().unwrap();
        let state = opened_state(dir.path(), 1);
        // Seed a prior count/bboxes, then move the threshold with no fresh
        // components (the not-resident/no-probs case) -- the frame's stale
        // count and boxes are cleared, not left dangling under the new
        // threshold they no longer match.
        state
            .set_filter_and_components(
                state.generation(),
                0,
                at(0.4),
                Some(3),
                Some(vec![[0, 0, 1, 1]]),
            )
            .unwrap();
        state
            .set_filter_and_components(state.generation(), 0, at(0.6), None, None)
            .unwrap();
        let reopened = Roll::open(dir.path()).unwrap();
        assert_eq!(reopened.frames[0].threshold, 0.6);
        assert_eq!(reopened.frames[0].defect_count, None);
        assert_eq!(reopened.frames[0].bboxes, None);
    }

    #[test]
    fn set_filter_and_components_discards_a_stale_generation_write() {
        let dir = tempfile::tempdir().unwrap();
        let state = opened_state(dir.path(), 1);
        state
            .set_filter_and_components(
                state.generation(),
                0,
                at(0.4),
                Some(3),
                Some(vec![[0, 0, 1, 1]]),
            )
            .unwrap();
        let stale = state.generation();
        state.open(dir.path()).unwrap(); // bumps generation, reloads sidecar
        let written = state
            .set_filter_and_components(stale, 0, at(0.9), Some(9), Some(vec![[9, 9, 9, 9]]))
            .unwrap();
        assert!(!written);
        // The stale write left threshold, count, and bboxes all untouched.
        let reopened = Roll::open(dir.path()).unwrap();
        assert_eq!(reopened.frames[0].threshold, 0.4);
        assert_eq!(reopened.frames[0].defect_count, Some(3));
        assert_eq!(reopened.frames[0].bboxes, Some(vec![[0, 0, 1, 1]]));
    }

    #[test]
    fn dir_returns_the_open_rolls_directory() {
        let dir = tempfile::tempdir().unwrap();
        let state = opened_state(dir.path(), 1);
        assert_eq!(state.dir().unwrap(), dir.path());
    }

    #[test]
    fn frame_path_joins_roll_dir() {
        let dir = tempfile::tempdir().unwrap();
        let state = opened_state(dir.path(), 1);
        assert_eq!(state.frame_path(0).unwrap(), dir.path().join("f00.tif"));
        assert!(state.frame_path(5).is_err());
    }

    #[test]
    fn approved_export_snapshot_returns_only_approved_frames_with_the_live_generation() {
        // Pins the bead-caw contract: candidates and generation must come
        // from ONE lock acquisition, so a roll swap between reading them
        // (the old two-call shape) can never tag old-roll indices with the
        // new generation.
        let dir = tempfile::tempdir().unwrap();
        for n in ["a.png", "b.png", "c.png", "d.png"] {
            std::fs::write(dir.path().join(n), b"x").unwrap();
        }
        let state = RollState::default();
        state.open(dir.path()).unwrap();
        state.set_approved(state.generation(), 1, true).unwrap();
        state.set_approved(state.generation(), 3, true).unwrap();
        // exported frames stay included -- the skip decision is the
        // caller's, made against the provenance
        state
            .set_exported(
                state.generation(),
                1,
                Some("abc123".to_string()),
                None,
                false,
            )
            .unwrap();
        let (returned_dir, candidates, generation) = state.approved_export_snapshot().unwrap();
        assert_eq!(returned_dir, dir.path());
        assert_eq!(generation, state.generation());
        assert_eq!(candidates.len(), 2);
        assert_eq!(candidates[0].index, 1);
        assert_eq!(candidates[0].file_name, "b.png");
        assert!(candidates[0].exported);
        assert_eq!(candidates[0].export_provenance.as_deref(), Some("abc123"));
        assert_eq!(candidates[1].index, 3);
        assert!(!candidates[1].exported);
        assert_eq!(candidates[1].export_provenance, None);
    }

    #[test]
    fn approved_export_snapshot_errors_when_no_roll_open() {
        let state = RollState::default();
        assert!(state
            .approved_export_snapshot()
            .unwrap_err()
            .contains("no roll"));
    }

    #[test]
    fn a_threshold_applies_even_when_the_sidecar_cannot_be_saved() {
        // Heal and export jobs still run after a failed save (a roll on a
        // read-only drive), and they must run at the value on screen.
        let dir = tempfile::tempdir().unwrap();
        touch(dir.path(), "a.png");
        let state = RollState::default();
        state.open(dir.path()).unwrap();
        std::fs::write(sidecar_dir(dir.path()), b"in the way").unwrap();
        assert!(state
            .set_filter_and_components(state.generation(), 0, at(0.8), None, None)
            .is_err());
        let (_, frames) = state.frames_meta_snapshot().unwrap();
        assert_eq!(frames[0].1.filter, at(0.8));
    }

    #[test]
    fn source_paths_lists_every_scan_and_rejects_a_stale_generation() {
        let dir = tempfile::tempdir().unwrap();
        let state = opened_state(dir.path(), 2);
        let generation = state.generation();
        let paths = state.source_paths(generation).unwrap();
        assert_eq!(paths.len(), 2);
        assert!(paths.iter().all(|p| p.is_file()));
        state.close().unwrap();
        assert!(state
            .source_paths(generation)
            .unwrap_err()
            .contains("roll changed"));
    }

    #[test]
    fn frames_meta_snapshot_returns_dir_and_every_frames_threshold_and_strokes() {
        let dir = tempfile::tempdir().unwrap();
        for n in ["a.png", "b.png"] {
            std::fs::write(dir.path().join(n), b"x").unwrap();
        }
        let state = RollState::default();
        state.open(dir.path()).unwrap();
        state
            .set_filter_and_components(state.generation(), 1, at(0.75), None, None)
            .unwrap();
        let stroke = crate::masks::Stroke {
            erase: false,
            radius: 5.0,
            points: vec![[1.0, 2.0]],
            boxes: false,
            radii: vec![],
        };
        state
            .set_strokes(state.generation(), 1, 1, vec![stroke.clone()], Vec::new())
            .unwrap();

        let (returned_dir, frames) = state.frames_meta_snapshot().unwrap();
        assert_eq!(returned_dir, dir.path());
        assert_eq!(frames.len(), 2);
        let inputs = |threshold, strokes| HealInputs {
            film: None,
            filter: at(threshold),
            strokes,
        };
        assert_eq!(
            frames[0],
            ("a.png".to_string(), inputs(default_threshold(), vec![]))
        );
        assert_eq!(frames[1], ("b.png".to_string(), inputs(0.75, vec![stroke])));
    }

    #[test]
    fn frames_meta_snapshot_errors_when_no_roll_open() {
        let state = RollState::default();
        assert!(state
            .frames_meta_snapshot()
            .unwrap_err()
            .contains("no roll"));
    }

    #[test]
    fn frame_snapshot_returns_image_id_presence_and_generation_together() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.png"), b"x").unwrap();
        let state = RollState::default();
        state.open(dir.path()).unwrap();
        let gen = state.generation();
        let (image_id, generation) = state.frame_snapshot(0).unwrap();
        assert_eq!(image_id, None);
        assert_eq!(generation, gen);
        state.set_image_id(gen, 0, 7).unwrap();
        let (image_id, generation) = state.frame_snapshot(0).unwrap();
        assert_eq!(image_id, Some(7));
        assert_eq!(generation, gen);
    }

    #[test]
    fn frame_snapshot_errors_on_bad_index_and_no_roll() {
        let state = RollState::default();
        assert!(state.frame_snapshot(0).unwrap_err().contains("no roll"));
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.png"), b"x").unwrap();
        state.open(dir.path()).unwrap();
        assert!(state.frame_snapshot(5).unwrap_err().contains("no frame"));
    }

    #[test]
    fn reset_decisions_clears_operator_state_but_keeps_scan_results() {
        // The "Reset roll decisions" menu action (TheUnduster-vem):
        // thresholds, approvals, strokes, exported flags and provenance all
        // go; defect counts and bboxes are SCAN results, not decisions, and
        // survive unless they belong to a threshold that does not.
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.png"), b"x").unwrap();
        std::fs::write(dir.path().join("b.png"), b"x").unwrap();
        let state = RollState::default();
        state.open(dir.path()).unwrap();
        let generation = state.generation();
        for (index, threshold) in [(0, 0.8), (1, 0.5)] {
            let boxes = Some(vec![[1, 1, 2, 2]]);
            state
                .set_filter_and_components(generation, index, at(threshold), Some(4), boxes)
                .unwrap();
        }
        state.set_approved(state.generation(), 0, true).unwrap();
        state
            .set_exported(generation, 0, Some("cafe01".to_string()), Some(STAMP), true)
            .unwrap();
        let stroke = crate::masks::Stroke {
            erase: false,
            radius: 5.0,
            points: vec![[1.0, 2.0]],
            boxes: false,
            radii: vec![],
        };
        state
            .set_strokes(state.generation(), 0, 1, vec![stroke], Vec::new())
            .unwrap();

        state.reset_decisions().unwrap();

        // Persisted: reopen from disk and inspect.
        let (info, _) = state.open(dir.path()).unwrap();
        let f = &info.frames[0];
        assert_eq!(f.threshold, default_threshold());
        assert!(!f.approved);
        assert!(!f.exported);
        assert!(f.strokes.is_empty());
        assert!(f.redo_strokes.is_empty());
        assert_eq!(f.defect_count, None, "counted at 0.8, shown at 0.5");
        assert_eq!(f.bboxes, None);
        let untouched = &info.frames[1];
        assert_eq!(untouched.defect_count, Some(4), "scan results must survive");
        assert_eq!(untouched.bboxes.as_deref(), Some(&[[1, 1, 2, 2]][..]));
        // Export provenance cleared too: a reset frame must never be
        // skipped by the next "Export approved".
        let mut guard = state.roll.lock().unwrap();
        let roll = guard.as_mut().unwrap();
        assert_eq!(roll.frames[0].export_provenance, None);
        // ...but we still know which file is ours, so re-exporting over it
        // needs no question.
        assert_eq!(roll.frames[0].export_stamp, Some(STAMP));
        assert!(roll.frames[0].exported_with_detector);
    }

    #[test]
    fn reset_decisions_errors_when_no_roll_open() {
        let state = RollState::default();
        assert!(state.reset_decisions().unwrap_err().contains("no roll"));
    }

    #[test]
    fn a_superseded_sidecar_snapshot_never_clobbers_a_newer_write() {
        // The sidecar write happens OUTSIDE the roll lock (vd5): two
        // commands can snapshot in order but reach the file writer in the
        // opposite order. The seq guard must make the stale write a no-op
        // -- last-serialized wins, never last-scheduled.
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.png"), b"x").unwrap();
        let state = RollState::default();
        state.open(dir.path()).unwrap();
        let (older, newer) = {
            let mut guard = state.roll.lock().unwrap();
            let roll = guard.as_mut().unwrap();
            roll.frames[0].approved = true;
            let older = state.snapshot_sidecar(roll).unwrap();
            roll.frames[0].approved = false;
            let newer = state.snapshot_sidecar(roll).unwrap();
            (older, newer)
        };
        state.commit_sidecar(newer).unwrap();
        state.commit_sidecar(older).unwrap(); // superseded: must not write
        state.open(dir.path()).unwrap(); // reload from disk
        let guard = state.roll.lock().unwrap();
        assert!(
            !guard.as_ref().unwrap().frames[0].approved,
            "stale snapshot clobbered the newer write"
        );
    }

    #[test]
    fn set_exported_rejects_a_stale_generation_and_persists() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.png"), b"x").unwrap();
        let state = RollState::default();
        state.open(dir.path()).unwrap();
        let stale = state.generation();
        state
            .set_exported(
                state.generation(),
                0,
                Some("cafe01".to_string()),
                Some(STAMP),
                true,
            )
            .unwrap();
        state.open(dir.path()).unwrap(); // bumps generation, reloads sidecar
        assert!(state
            .set_exported(stale, 0, None, None, false)
            .unwrap_err()
            .contains("roll changed"));
        // Flag AND provenance persisted across a reopen (the sidecar is the
        // skip decision's memory between sessions).
        state.open(dir.path()).unwrap();
        let (_, candidates, _) = {
            state.set_approved(state.generation(), 0, true).unwrap();
            state.approved_export_snapshot().unwrap()
        };
        assert!(candidates[0].exported);
        assert_eq!(candidates[0].export_provenance.as_deref(), Some("cafe01"));
        assert_eq!(candidates[0].export_stamp, Some(STAMP));
        assert_eq!(state.export_stamp(0).unwrap(), Some(STAMP));
    }

    #[test]
    fn set_exported_without_provenance_clears_a_stale_one() {
        // An export that could not compute provenance (unstattable source)
        // must not leave the previous export's provenance behind: a stale
        // match would wrongly skip the frame on the next run.
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.png"), b"x").unwrap();
        let state = RollState::default();
        state.open(dir.path()).unwrap();
        state.set_approved(state.generation(), 0, true).unwrap();
        state
            .set_exported(
                state.generation(),
                0,
                Some("cafe01".to_string()),
                Some(STAMP),
                true,
            )
            .unwrap();
        state
            .set_exported(state.generation(), 0, None, None, false)
            .unwrap();
        let (_, candidates, _) = state.approved_export_snapshot().unwrap();
        assert_eq!(candidates[0].export_provenance, None);
    }

    #[test]
    fn operations_before_open_error_clearly() {
        let state = RollState::default();
        assert!(state
            .set_filter_and_components(state.generation(), 0, at(0.5), None, None)
            .unwrap_err()
            .contains("no roll"));
        assert!(state
            .eviction_candidates(0)
            .unwrap_err()
            .contains("no roll"));
    }

    #[test]
    fn set_image_id_returns_the_id_it_replaces() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.png"), b"x").unwrap();
        let state = RollState::default();
        state.open(dir.path()).unwrap();
        let gen = state.generation();
        assert_eq!(
            state.set_image_id(gen, 0, 7).unwrap(),
            SetImageId::Written(None)
        );
        assert_eq!(
            state.set_image_id(gen, 0, 9).unwrap(),
            SetImageId::Written(Some(7))
        ); // superseded
        assert_eq!(
            state.set_image_id(gen, 0, 9).unwrap(),
            SetImageId::Written(None)
        ); // same id: nothing to close
        assert_eq!(state.image_id(0).unwrap(), Some(9));
    }

    #[test]
    fn set_image_id_loses_a_stale_generation_and_leaves_image_id_untouched() {
        // Pins the bead-619 gap: a decode already running when the operator
        // swaps rolls must not register its pixels into the new roll's
        // same-index frame just because that frame's image_id started None.
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.png"), b"x").unwrap();
        let state = RollState::default();
        state.open(dir.path()).unwrap();
        let stale = state.generation();
        state.open(dir.path()).unwrap(); // swap bumps generation, clears image_id
        assert_eq!(
            state.set_image_id(stale, 0, 999).unwrap(),
            SetImageId::GenerationLost
        );
        // The stale write left the fresh roll's frame untouched.
        assert_eq!(state.image_id(0).unwrap(), None);
    }

    #[test]
    fn set_image_id_if_absent_loses_to_an_existing_id() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.png"), b"x").unwrap();
        let state = RollState::default();
        state.open(dir.path()).unwrap();
        let gen = state.generation();
        // Empty slot: the if-absent set wins and records the id.
        assert!(state.set_image_id_if_absent(gen, 0, 7).unwrap());
        assert_eq!(state.image_id(0).unwrap(), Some(7));
        // Occupied slot: the if-absent set loses -- the existing id stays,
        // never superseded. This is the prefetch tie-loss contract: an
        // activation that landed first keeps its (displayed) image.
        assert!(!state.set_image_id_if_absent(gen, 0, 9).unwrap());
        assert_eq!(state.image_id(0).unwrap(), Some(7));
        // Bad index still errors rather than reading as a lost tie.
        assert!(state
            .set_image_id_if_absent(gen, 5, 1)
            .unwrap_err()
            .contains("no frame"));
    }

    #[test]
    fn set_image_id_if_absent_loses_a_stale_generation_and_leaves_image_id_untouched() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.png"), b"x").unwrap();
        let state = RollState::default();
        state.open(dir.path()).unwrap();
        let stale = state.generation();
        state.open(dir.path()).unwrap(); // swap bumps generation, clears image_id
                                         // Even though the fresh roll's frame 0 has no image_id (an empty
                                         // slot the if-absent check would otherwise happily claim), the
                                         // stale generation must lose -- false, same as a tied race.
        assert!(!state.set_image_id_if_absent(stale, 0, 999).unwrap());
        assert_eq!(state.image_id(0).unwrap(), None);
    }

    #[test]
    fn scan_flag_clears_when_setup_fails_before_spawn() {
        // scan_roll's sync body must clear the flag it just set when no roll
        // is open; this pins the RollState pieces that path relies on.
        let state = RollState::default();
        assert!(state.dir().is_err());
        assert!(state.scan_plan(None).is_err());
    }

    #[test]
    fn clear_scanning_resets_the_flag() {
        let state = RollState::default();
        state.scanning.store(true, Ordering::SeqCst);
        state.clear_scanning();
        assert!(!state.scanning.load(Ordering::SeqCst));
    }

    #[test]
    fn strokes_persist_in_the_sidecar() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.png"), b"x").unwrap();
        let state = RollState::default();
        state.open(dir.path()).unwrap();
        let strokes = vec![crate::masks::Stroke {
            erase: false,
            radius: 12.0,
            points: vec![[100.0, 200.0], [110.0, 210.0]],
            boxes: false,
            radii: vec![],
        }];
        let redo = vec![crate::masks::Stroke {
            erase: true,
            radius: 8.0,
            points: vec![[5.0, 5.0]],
            boxes: false,
            radii: vec![],
        }];
        state
            .set_strokes(state.generation(), 0, 1, strokes.clone(), redo.clone())
            .unwrap();
        // reopen from disk: both lists survive
        let (info, _) = state.open(dir.path()).unwrap();
        assert_eq!(info.frames[0].strokes, strokes);
        assert_eq!(info.frames[0].redo_strokes, redo);
    }

    #[test]
    fn stroke_lists_that_arrive_out_of_order_leave_the_newest() {
        let dir = tempfile::tempdir().unwrap();
        let state = opened_state(dir.path(), 1);
        let generation = state.generation();
        let list = |n: usize| {
            let stroke = crate::masks::Stroke {
                erase: false,
                radius: 4.0,
                points: vec![[1.0, 1.0]],
                boxes: false,
                radii: vec![],
            };
            vec![stroke; n]
        };
        state
            .set_strokes(generation, 0, 2, list(2), vec![])
            .unwrap();
        state
            .set_strokes(generation, 0, 1, list(1), vec![])
            .unwrap();
        assert_eq!(state.export_frame_meta(0).unwrap().2.strokes.len(), 2);
        assert_eq!(Roll::open(dir.path()).unwrap().frames[0].strokes.len(), 2);
    }

    #[test]
    fn decisions_made_on_a_replaced_roll_do_not_reach_the_new_one() {
        let dir = tempfile::tempdir().unwrap();
        let state = opened_state(dir.path(), 1);
        let gone = state.generation();
        state.open(dir.path()).unwrap();
        let stroke = crate::masks::Stroke {
            erase: true,
            radius: 4.0,
            points: vec![[1.0, 1.0]],
            boxes: false,
            radii: vec![],
        };
        state.set_strokes(gone, 0, 9, vec![stroke], vec![]).unwrap();
        state.set_approved(gone, 0, true).unwrap();
        let frame = &Roll::open(dir.path()).unwrap().frames[0];
        assert!(frame.strokes.is_empty() && !frame.approved);
    }

    #[test]
    fn set_strokes_rejects_bad_index() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.png"), b"x").unwrap();
        let state = RollState::default();
        state.open(dir.path()).unwrap();
        assert!(state
            .set_strokes(state.generation(), 5, 1, vec![], vec![])
            .is_err());
    }

    #[test]
    fn export_frame_meta_carries_strokes() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.png"), b"x").unwrap();
        let state = RollState::default();
        state.open(dir.path()).unwrap();
        let strokes = vec![crate::masks::Stroke {
            erase: false,
            radius: 4.0,
            points: vec![[1.0, 1.0]],
            boxes: false,
            radii: vec![],
        }];
        state
            .set_strokes(state.generation(), 0, 1, strokes.clone(), vec![])
            .unwrap();
        let (_, _, inputs) = state.export_frame_meta(0).unwrap();
        assert_eq!(inputs.strokes, strokes);
    }

    #[test]
    fn export_dest_round_trips_and_defaults_to_none() {
        let state = RollState::default();
        assert_eq!(state.export_dest().unwrap(), None);
        let dest = ExportDest {
            dir: std::path::PathBuf::from("/tmp/out"),
            replace: HashSet::from(["a.tif".to_string()]),
            format: fd_io::ExportFormat::Tiff,
        };
        state.set_export_dest(dest.clone()).unwrap();
        assert_eq!(state.export_dest().unwrap(), Some(dest));
    }

    #[test]
    fn frame_for_image_maps_ids_to_files() {
        let dir = tempfile::tempdir().unwrap();
        for n in ["a.png", "b.png"] {
            std::fs::write(dir.path().join(n), b"x").unwrap();
        }
        let state = RollState::default();
        state.open(dir.path()).unwrap();
        state.set_image_id(state.generation(), 1, 42).unwrap();
        let (d, name) = state.frame_for_image(42).unwrap().expect("mapped");
        assert_eq!(d, dir.path());
        assert_eq!(name, "b.png");
        assert!(state.frame_for_image(7).unwrap().is_none());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn touch(dir: &Path, name: &str) {
        std::fs::write(dir.join(name), b"not a real image, just a marker").unwrap();
    }

    #[test]
    fn write_thumbnail_downscales_below_max_edge_and_is_a_valid_png() {
        let dir = tempfile::tempdir().unwrap();
        let (w, h) = (600u32, 400u32);
        let rgba = vec![128u8; (w * h * 4) as usize];
        let out = thumb_path(dir.path(), "raw0001.tiff");
        write_thumbnail(&rgba, w, h, &out).unwrap();
        assert!(out.exists());
        assert_eq!(out.file_name().unwrap(), "raw0001.tiff.png");
        let decoded = fd_io::decode(&out).unwrap();
        assert!(decoded.width <= 128 && decoded.height <= 128);
        assert_eq!(decoded.channels, 3);
    }

    #[test]
    fn thumb_path_keeps_extension_to_avoid_stem_collisions() {
        // Two files with the same stem but different formats must not
        // collide on the same thumbnail path.
        let dir = tempfile::tempdir().unwrap();
        let tiff = thumb_path(dir.path(), "raw0001.tiff");
        let png = thumb_path(dir.path(), "raw0001.png");
        assert_ne!(tiff, png);
        assert_eq!(tiff.file_name().unwrap(), "raw0001.tiff.png");
        assert_eq!(png.file_name().unwrap(), "raw0001.png.png");
    }

    #[test]
    fn pyramid_cache_path_is_dot_pyr_beside_its_siblings() {
        let dir = tempfile::tempdir().unwrap();
        let pyr = pyramid_cache_path(dir.path(), "raw0001.tiff");
        assert_eq!(pyr.file_name().unwrap(), "raw0001.tiff.pyr");
        assert_eq!(pyr.parent().unwrap(), cache_dir(dir.path()));
        // Same cache dir as probs/heal, distinct extension -- three codecs,
        // one directory, no collisions between them for the same frame.
        assert_eq!(
            probs_cache_path(dir.path(), "raw0001.tiff").parent(),
            pyr.parent()
        );
        assert_ne!(pyr, probs_cache_path(dir.path(), "raw0001.tiff"));
        assert_ne!(pyr, heal_cache_path(dir.path(), "raw0001.tiff"));
    }

    #[test]
    fn open_lists_image_files_sorted_case_insensitively() {
        let dir = tempfile::tempdir().unwrap();
        touch(dir.path(), "b.PNG");
        touch(dir.path(), "a.tif");
        touch(dir.path(), "c.jpeg");
        touch(dir.path(), "notes.txt");
        let roll = Roll::open(dir.path()).unwrap();
        let names: Vec<&str> = roll.frames.iter().map(|f| f.file_name.as_str()).collect();
        assert_eq!(names, vec!["a.tif", "b.PNG", "c.jpeg"]);
        for f in &roll.frames {
            assert_eq!(f.threshold, 0.5);
            assert!(!f.approved);
            assert_eq!(f.defect_count, None);
            assert_eq!(f.image_id, None);
        }
    }

    #[test]
    fn open_on_missing_sidecar_is_a_fresh_roll() {
        let dir = tempfile::tempdir().unwrap();
        touch(dir.path(), "a.tif");
        let roll = Roll::open(dir.path()).unwrap();
        assert_eq!(roll.frames.len(), 1);
    }

    #[test]
    fn save_then_open_round_trips_frame_state() {
        let dir = tempfile::tempdir().unwrap();
        touch(dir.path(), "a.tif");
        touch(dir.path(), "b.tif");
        let mut roll = Roll::open(dir.path()).unwrap();
        roll.frames[0].threshold = 0.72;
        roll.frames[0].approved = true;
        roll.frames[0].defect_count = Some(3);
        roll.frames[0].bboxes = Some(vec![[1, 2, 3, 4]]);
        roll.save().unwrap();

        let reopened = Roll::open(dir.path()).unwrap();
        assert_eq!(reopened.frames[0].threshold, 0.72);
        assert!(reopened.frames[0].approved);
        assert_eq!(reopened.frames[0].defect_count, Some(3));
        assert_eq!(reopened.frames[0].bboxes, Some(vec![[1, 2, 3, 4]]));
        // image_id is never persisted, even if it happened to be set.
        assert_eq!(reopened.frames[0].image_id, None);
        assert_eq!(reopened.frames[1].threshold, 0.5);
    }

    #[test]
    fn save_writes_bak_on_second_save() {
        let dir = tempfile::tempdir().unwrap();
        touch(dir.path(), "a.tif");
        let mut roll = Roll::open(dir.path()).unwrap();
        roll.save().unwrap();
        assert!(!thumbs_dir(dir.path())
            .parent()
            .unwrap()
            .join("roll.json.bak")
            .exists());
        roll.frames[0].approved = true;
        roll.save().unwrap();
        let bak = sidecar_dir(dir.path()).join("roll.json.bak");
        assert!(bak.exists());
        let reopened = Roll::open(dir.path()).unwrap();
        assert!(reopened.frames[0].approved);
    }

    #[test]
    fn open_after_crash_between_save_renames_recovers_from_bak() {
        let dir = tempfile::tempdir().unwrap();
        touch(dir.path(), "a.tif");
        let mut roll = Roll::open(dir.path()).unwrap();
        roll.frames[0].approved = true;
        roll.frames[0].threshold = 0.9;
        roll.save().unwrap(); // first save: writes roll.json, no .bak yet
        roll.frames[0].defect_count = Some(7);
        roll.save().unwrap(); // second save: roll.json -> roll.json.bak, then .tmp -> roll.json

        // Simulate a crash in the window after roll.json was renamed to
        // .bak but before .tmp was renamed into place: delete roll.json,
        // leaving only roll.json.bak.
        std::fs::remove_file(sidecar_path(dir.path())).unwrap();
        assert!(sidecar_dir(dir.path()).join("roll.json.bak").exists());

        let reopened = Roll::open(dir.path()).unwrap();
        assert!(reopened.frames[0].approved);
        assert_eq!(reopened.frames[0].threshold, 0.9);
    }

    #[test]
    fn open_merges_new_file_between_two_surviving_frames() {
        let dir = tempfile::tempdir().unwrap();
        touch(dir.path(), "a.tif");
        touch(dir.path(), "c.tif");
        let mut roll = Roll::open(dir.path()).unwrap();
        roll.frames[0].approved = true; // a.tif
        roll.frames[1].threshold = 0.8; // c.tif
        roll.save().unwrap();

        touch(dir.path(), "b.tif");
        let reopened = Roll::open(dir.path()).unwrap();
        let names: Vec<&str> = reopened
            .frames
            .iter()
            .map(|f| f.file_name.as_str())
            .collect();
        assert_eq!(names, vec!["a.tif", "b.tif", "c.tif"]);
        assert!(reopened.frames[0].approved); // a.tif's state survived
        assert!(!reopened.frames[1].approved); // b.tif is fresh
        assert_eq!(reopened.frames[1].threshold, 0.5);
        assert_eq!(reopened.frames[2].threshold, 0.8); // c.tif's state survived
    }

    #[test]
    fn open_merges_new_files_and_drops_vanished_ones() {
        let dir = tempfile::tempdir().unwrap();
        touch(dir.path(), "a.tif");
        touch(dir.path(), "b.tif");
        let mut roll = Roll::open(dir.path()).unwrap();
        roll.frames[1].approved = true;
        roll.save().unwrap();

        std::fs::remove_file(dir.path().join("a.tif")).unwrap();
        touch(dir.path(), "c.tif");
        let reopened = Roll::open(dir.path()).unwrap();
        let names: Vec<&str> = reopened
            .frames
            .iter()
            .map(|f| f.file_name.as_str())
            .collect();
        assert_eq!(names, vec!["b.tif", "c.tif"]);
        assert!(reopened.frames[0].approved); // b.tif's state survived
        assert!(!reopened.frames[1].approved); // c.tif is fresh
    }

    #[test]
    fn open_rejects_unknown_sidecar_version() {
        let dir = tempfile::tempdir().unwrap();
        touch(dir.path(), "a.tif");
        std::fs::create_dir_all(sidecar_dir(dir.path())).unwrap();
        std::fs::write(
            sidecar_path(dir.path()),
            br#"{"version": 99, "frames": []}"#,
        )
        .unwrap();
        let err = Roll::open(dir.path()).unwrap_err();
        assert!(err.contains("version"), "error was: {err}");
        assert!(err.contains("99"), "error was: {err}");
    }

    #[test]
    fn invalid_sidecar_strokes_are_dropped_at_load() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.png"), b"x").unwrap();
        let state = RollState::default();
        state.open(dir.path()).unwrap();
        // persist a valid stroke, then corrupt it on disk to out-of-range coords
        state
            .set_strokes(
                state.generation(),
                0,
                1,
                vec![crate::masks::Stroke {
                    erase: false,
                    radius: 5.0,
                    points: vec![[1.0, 1.0]],
                    boxes: false,
                    radii: vec![],
                }],
                vec![],
            )
            .unwrap();
        let sidecar = dir.path().join(".unduster/roll.json");
        let text = std::fs::read_to_string(&sidecar).unwrap();
        let text = text.replace("1.0", "1e30"); // out of coordinate range
        std::fs::write(&sidecar, text).unwrap();
        // Verify the corruption actually landed
        let corrupted = std::fs::read_to_string(&sidecar).unwrap();
        assert!(
            corrupted.contains("1e30"),
            "corruption must be present in file"
        );
        let (info, _) = state.open(dir.path()).unwrap();
        assert!(
            info.frames[0].strokes.is_empty(),
            "invalid strokes must be dropped, not wedge the frame"
        );
        assert!(info.notice.is_some_and(|n| n.contains("a.png")));
    }
    /// A roll saved twice, so roll.json and roll.json.bak both exist: the
    /// first has frame 0 approved, the second (current) also has 0.9.
    fn saved_twice(dir: &Path) {
        touch(dir, "a.tif");
        let mut roll = Roll::open(dir).unwrap();
        roll.frames[0].approved = true;
        roll.save().unwrap();
        roll.frames[0].threshold = 0.9;
        roll.save().unwrap();
    }

    fn set_aside(dir: &Path) -> Vec<PathBuf> {
        std::fs::read_dir(sidecar_dir(dir))
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.to_string_lossy().contains(".unreadable-"))
            .collect()
    }

    #[test]
    fn a_damaged_sidecar_is_set_aside_and_the_backup_used() {
        let dir = tempfile::tempdir().unwrap();
        saved_twice(dir.path());
        let good = std::fs::read(sidecar_path(dir.path())).unwrap();
        let cut = &good[..good.len() / 2];
        std::fs::write(sidecar_path(dir.path()), cut).unwrap();

        let mut roll = Roll::open(dir.path()).unwrap();
        assert!(roll.frames[0].approved);
        assert_eq!(roll.frames[0].threshold, 0.5); // the one save it is behind
        let notice = roll.info().notice.unwrap();
        assert!(notice.contains("backup"), "notice was: {notice}");
        let kept = set_aside(dir.path());
        assert_eq!(kept.len(), 1);
        assert_eq!(std::fs::read(&kept[0]).unwrap(), cut);

        // Saving works again, and the next open has nothing to report.
        roll.frames[0].threshold = 0.7;
        roll.save().unwrap();
        let reopened = Roll::open(dir.path()).unwrap();
        assert_eq!(reopened.frames[0].threshold, 0.7);
        assert_eq!(reopened.info().notice, None);
    }

    #[test]
    fn a_damaged_sidecar_and_backup_start_fresh_and_are_both_kept() {
        let dir = tempfile::tempdir().unwrap();
        saved_twice(dir.path());
        std::fs::write(sidecar_path(dir.path()), b"{").unwrap();
        std::fs::write(sidecar_dir(dir.path()).join("roll.json.bak"), b"").unwrap();
        let roll = Roll::open(dir.path()).unwrap();
        assert!(!roll.frames[0].approved);
        assert!(roll.info().notice.is_some());
        assert_eq!(set_aside(dir.path()).len(), 2);
    }

    #[test]
    fn a_newer_sidecar_or_backup_is_left_exactly_as_it_was() {
        // Its frames may not even parse here, so the version decides alone.
        let newer = br#"{"version": 2, "rolls": "unknown shape"}"#;
        for name in ["roll.json", "roll.json.bak"] {
            let dir = tempfile::tempdir().unwrap();
            saved_twice(dir.path());
            std::fs::write(sidecar_path(dir.path()), b"{").unwrap();
            let path = sidecar_dir(dir.path()).join(name);
            std::fs::write(&path, newer).unwrap();
            let err = Roll::open(dir.path()).unwrap_err();
            assert!(err.contains("newer version"), "error was: {err}");
            assert_eq!(std::fs::read(&path).unwrap(), newer);
            assert!(set_aside(dir.path()).is_empty());
        }
    }

    #[test]
    fn hidden_files_are_not_frames() {
        // macOS writes '._' companions on exFAT and network drives, and a
        // crashed export leaves '.unduster-tmp-' files.
        let dir = tempfile::tempdir().unwrap();
        for name in ["a.tif", "._a.tif", ".unduster-tmp-1-0.tif"] {
            touch(dir.path(), name);
        }
        assert_eq!(list_image_files(dir.path()).unwrap(), vec!["a.tif"]);
    }

    #[cfg(unix)]
    #[test]
    fn saving_never_writes_through_a_planted_link() {
        use std::os::unix::fs::symlink;
        let dir = tempfile::tempdir().unwrap();
        touch(dir.path(), "a.tif");
        let victim = dir.path().join("victim.txt");
        std::fs::write(&victim, b"precious").unwrap();
        std::fs::create_dir_all(thumbs_dir(dir.path())).unwrap();
        let sidecar = sidecar_dir(dir.path());
        for name in ["roll.json", "roll.json.tmp", "roll.json.bak"] {
            symlink(&victim, sidecar.join(name)).unwrap();
        }
        let thumb = thumb_path(dir.path(), "a.tif");
        symlink(&victim, &thumb).unwrap();

        let mut roll = Roll::open(dir.path()).unwrap();
        roll.frames[0].approved = true;
        roll.save().unwrap();
        roll.save().unwrap();
        write_thumbnail(&[255; 4], 1, 1, &thumb).unwrap();
        assert_eq!(std::fs::read(&victim).unwrap(), b"precious");
        assert!(Roll::open(dir.path()).unwrap().frames[0].approved);
    }

    #[cfg(unix)]
    #[test]
    fn a_linked_data_folder_is_refused() {
        // Everything below .unduster would be written, swept and deleted in
        // a folder of the sender's choosing.
        let elsewhere = tempfile::tempdir().unwrap();
        for name in [".unduster", ".unduster/cache", ".unduster/thumbs"] {
            let dir = tempfile::tempdir().unwrap();
            touch(dir.path(), "a.tif");
            let link = dir.path().join(name);
            std::fs::create_dir_all(link.parent().unwrap()).unwrap();
            std::os::unix::fs::symlink(elsewhere.path(), &link).unwrap();
            let err = Roll::open(dir.path()).unwrap_err();
            assert!(err.contains("link"), "error was: {err}");
        }
        // Planted after the roll was opened: the save itself refuses.
        let dir = tempfile::tempdir().unwrap();
        touch(dir.path(), "a.tif");
        let roll = Roll::open(dir.path()).unwrap();
        std::os::unix::fs::symlink(elsewhere.path(), sidecar_dir(dir.path())).unwrap();
        assert!(roll.save().is_err());
        assert_eq!(std::fs::read_dir(elsewhere.path()).unwrap().count(), 0);
    }
}
