//! Healed-file export: the spec's untouched-pixel guarantee is enforced
//! here, at write time, not merely trusted from the heal step.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

use fd_io::{ImageBuf, PixelData};

use crate::cache::{source_stamp, SourceStamp};
use crate::roll::{ExportCandidate, ExportDest};

/// The folder offered inside the roll when the operator picks the roll
/// folder itself, so refusing to write over the scans is not a dead end.
pub const EXPORT_SUBFOLDER: &str = "Unduster export";

#[derive(Debug)]
pub struct ExportReport {
    pub changed_pixels: usize,
    /// Identifies the written file later as our own; see
    /// `Frame::export_stamp`.
    pub stamp: Option<SourceStamp>,
}

/// What an export may do with a file already at its destination. Original
/// scans are never replaced, whatever this says.
#[derive(Clone, Copy)]
pub enum Replace {
    /// The operator agreed, in the save dialog or when asked about a batch.
    Confirmed,
    /// Only the file this frame's last export left there.
    OwnExport(Option<SourceStamp>),
}

/// True when the file at `dest` is the one `last_export` describes.
pub fn is_own_export(dest: &Path, last_export: Option<SourceStamp>) -> bool {
    last_export.is_some() && source_stamp(dest).ok() == last_export
}

/// False when `dest` holds a file that `replace` does not cover.
fn may_write(dest: &Path, replace: Replace) -> bool {
    match replace {
        Replace::Confirmed => true,
        // symlink_metadata, so a dangling symlink counts as something there.
        Replace::OwnExport(last) => dest.symlink_metadata().is_err() || is_own_export(dest, last),
    }
}

/// Names of files at `dest` that exporting `frames` would replace without the
/// roll having written them, minus those the operator already agreed to.
pub fn unconfirmed_replacements(dest: &ExportDest, frames: &[ExportCandidate]) -> Vec<String> {
    frames
        .iter()
        .map(|f| (dest.name_for(&f.file_name), f.export_stamp))
        .filter(|(name, _)| !dest.replace.contains(name))
        .filter(|(name, last)| !may_write(&dest.dir.join(name), Replace::OwnExport(*last)))
        .map(|(name, _)| name)
        .collect()
}

/// Names of the roll's own files at `dest` that were healed with a detector
/// and that a heal of the strokes alone would replace, minus those the
/// operator already agreed to. For frames that cannot be detected right now.
pub fn poorer_replacements(dest: &ExportDest, frames: &[ExportCandidate]) -> Vec<String> {
    frames
        .iter()
        .filter(|f| f.exported_with_detector)
        // Without strokes there is nothing to heal, and the job says so.
        .filter(|f| f.inputs.strokes.iter().any(|s| !s.erase))
        .map(|f| (dest.name_for(&f.file_name), f.export_stamp))
        .filter(|(name, _)| !dest.replace.contains(name))
        .filter(|(name, last)| is_own_export(&dest.dir.join(name), *last))
        .map(|(name, _)| name)
        .collect()
}

/// An error when two of `frames` would be exported under one name, as a.jpg
/// and a.tif are when JPEG scans become TIFF: the second would replace the
/// first. Names that differ in letter case only are one name on most Macs.
pub fn ensure_own_names(dest: &ExportDest, frames: &[ExportCandidate]) -> Result<(), String> {
    let mut taken: HashMap<String, &str> = HashMap::new();
    for frame in frames {
        let name = dest.name_for(&frame.file_name);
        if let Some(other) = taken.insert(name.to_lowercase(), &frame.file_name) {
            return Err(format!(
                "{other} and {} would both be exported as {name}, so nothing was exported. Choose another format for JPEG scans, or export one of the two on its own to another folder.",
                frame.file_name
            ));
        }
    }
    Ok(())
}

/// Whether `a` and `b` are one folder, whatever links lead there.
pub fn is_same_folder(a: &Path, b: &Path) -> bool {
    file_id(a).is_some_and(|id| file_id(b) == Some(id))
}

/// The original scans an export must never replace, known both by path and
/// by file identity. Identity catches what paths cannot: symlinks, hard
/// links, and the same name in other letter case on a case-insensitive
/// volume (the APFS default).
pub struct SourceScans {
    paths: HashSet<PathBuf>,
    ids: HashSet<FileId>,
}

#[cfg(unix)]
type FileId = (u64, u64);
#[cfg(not(unix))]
type FileId = PathBuf;

/// None when nothing exists at `path`.
#[cfg(unix)]
fn file_id(path: &Path) -> Option<FileId> {
    use std::os::unix::fs::MetadataExt;
    let meta = std::fs::metadata(path).ok()?;
    Some((meta.dev(), meta.ino()))
}
#[cfg(not(unix))]
fn file_id(path: &Path) -> Option<FileId> {
    std::fs::canonicalize(path).ok()
}

/// `path` with its folder's symlinks resolved. The last component stays as
/// written: a rename replaces that directory entry, not what it points at.
fn resolve_folder(path: &Path) -> PathBuf {
    match (path.parent().map(std::fs::canonicalize), path.file_name()) {
        (Some(Ok(dir)), Some(name)) => dir.join(name),
        _ => path.to_path_buf(),
    }
}

impl SourceScans {
    pub fn identify(sources: &[PathBuf]) -> SourceScans {
        SourceScans {
            paths: sources.iter().map(|p| resolve_folder(p)).collect(),
            ids: sources.iter().filter_map(|p| file_id(p)).collect(),
        }
    }

    /// The one overwrite check: an error when writing `dest` would replace
    /// an original scan.
    pub fn ensure_not_source(&self, dest: &Path) -> Result<(), String> {
        if self.paths.contains(&resolve_folder(dest))
            || file_id(dest).is_some_and(|id| self.ids.contains(&id))
        {
            let name = dest.file_name().unwrap_or_default().to_string_lossy();
            return Err(format!(
                "{name} is an original scan and will not be replaced; choose a different folder or file name"
            ));
        }
        Ok(())
    }
}

fn temp_name(pid: u32, seq: u64, ext: &str) -> String {
    format!(".unduster-tmp-{pid}-{seq}.{ext}")
}

/// Whether `name` is exactly what [`temp_name`] makes for a kind of file this
/// app writes.
fn is_temp_name(name: &str) -> bool {
    let parts = || {
        let (numbers, ext) = name.strip_prefix(".unduster-tmp-")?.split_once('.')?;
        let (pid, seq) = numbers.split_once('-')?;
        Some((pid.parse().ok()?, seq.parse().ok()?, ext))
    };
    parts().is_some_and(|(pid, seq, ext)| {
        let written = ["tif", "tiff", "png", "jpg", "jpeg"];
        written.iter().any(|w| ext.eq_ignore_ascii_case(w)) && temp_name(pid, seq, ext) == name
    })
}

/// Long enough that no export can still be writing the file, also when the
/// clock of a network drive is off.
const STALE_TEMP_AGE: Duration = Duration::from_secs(24 * 60 * 60);

/// Removes the temp files a crash left in `folder`, each as large as a scan
/// and hidden in Finder. What cannot be read or removed stays: this must
/// never be the reason an export fails.
fn sweep_stale_temps(folder: &Path, now: SystemTime) {
    let Ok(entries) = std::fs::read_dir(folder) else {
        return;
    };
    for entry in entries.flatten() {
        if !entry.file_name().to_str().is_some_and(is_temp_name) {
            continue;
        }
        let path = entry.path();
        // Not following links: only a file we made ourselves is ours.
        let is_stale = std::fs::symlink_metadata(&path).is_ok_and(|meta| {
            let age = meta.modified().map(|modified| now.duration_since(modified));
            meta.is_file() && matches!(age, Ok(Ok(age)) if age > STALE_TEMP_AGE)
        });
        if is_stale {
            let _ = std::fs::remove_file(&path);
        }
    }
}

/// Creates an empty temp file beside `dest` that belongs to this call alone:
/// pid plus counter in the name, and `create_new` so an existing file (or a
/// symlink planted there) is never opened. A taken name is a crash leftover
/// from an earlier process with this pid; the next number is tried, and
/// [`sweep_stale_temps`] removes the leftover once it is old enough. `dest`'s
/// extension is kept because `fd_io::encode` picks the format from it.
fn create_temp(dest: &Path) -> Result<(PathBuf, std::fs::File), String> {
    static WRITE_SEQ: AtomicU64 = AtomicU64::new(0);
    let pid = std::process::id();
    let ext = dest.extension().unwrap_or_default().to_string_lossy();
    loop {
        let seq = WRITE_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = dest.with_file_name(temp_name(pid, seq, &ext));
        match std::fs::File::create_new(&tmp) {
            Ok(file) => return Ok((tmp, file)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("{}: {e}", tmp.display())),
        }
    }
}

/// Flushes the file to disk so the rename can never put a name on bytes a
/// power cut would lose. Network and some external volumes reject the full
/// sync macOS asks for; that must not make them unusable as export folders.
fn sync_file(file: &std::fs::File) -> std::io::Result<()> {
    match file.sync_all() {
        Err(e) if sync_unsupported(&e) => Ok(()),
        other => other,
    }
}

/// True for "this volume cannot sync", as opposed to a real write failure.
fn sync_unsupported(e: &std::io::Error) -> bool {
    use std::io::ErrorKind;
    // macOS ENOTTY and ENOTSUP, which std leaves uncategorized. The numbers
    // mean other things elsewhere.
    let macos = cfg!(target_os = "macos") && matches!(e.raw_os_error(), Some(25 | 45));
    macos || matches!(e.kind(), ErrorKind::Unsupported | ErrorKind::InvalidInput)
}

/// Verifies the healed copy differs from the original ONLY inside the mask,
/// then writes it atomically to `dest` (temp sibling + rename). Any
/// outside-mask difference aborts before `dest` is touched, and so does a
/// `dest` that is one of `sources` or holds a file `replace` does not cover.
///
/// A TIFF or PNG is decoded again after it is written and must match: pixels
/// outside the mask the scan, pixels inside the heal, and the ICC profile.
/// Otherwise the temp file is deleted and the export fails.
///
/// `meta` is what was read from the scan together with its pixels. The kind
/// of file follows from the extension of `dest`.
pub fn export_healed_with(
    original: &ImageBuf,
    healed: &ImageBuf,
    mask: &[bool],
    dest: &Path,
    sources: &[PathBuf],
    replace: Replace,
    meta: &fd_io::Metadata,
) -> Result<ExportReport, String> {
    if original.width != healed.width
        || original.height != healed.height
        || original.channels != healed.channels
    {
        return Err("healed dimensions do not match the original".to_string());
    }
    let px = (original.width as usize) * (original.height as usize);
    if mask.len() != px {
        return Err("mask length does not match the image".to_string());
    }
    let ch = original.channels as usize;
    let mut changed = 0usize;
    let mut check = |i: usize, differs: bool| -> Result<(), String> {
        if differs {
            if mask[i] {
                changed += 1;
            } else {
                let (x, y) = (i % original.width as usize, i / original.width as usize);
                return Err(format!(
                    "untouched-pixel guarantee violated at ({x}, {y}); export aborted"
                ));
            }
        }
        Ok(())
    };
    match (&original.data, &healed.data) {
        (PixelData::U8(a), PixelData::U8(b)) => {
            if a.len() != px * ch || b.len() != px * ch {
                return Err("pixel buffer length does not match dimensions".to_string());
            }
            for i in 0..px {
                check(i, a[i * ch..(i + 1) * ch] != b[i * ch..(i + 1) * ch])?;
            }
        }
        (PixelData::U16(a), PixelData::U16(b)) => {
            if a.len() != px * ch || b.len() != px * ch {
                return Err("pixel buffer length does not match dimensions".to_string());
            }
            for i in 0..px {
                check(i, a[i * ch..(i + 1) * ch] != b[i * ch..(i + 1) * ch])?;
            }
        }
        _ => return Err("healed bit depth does not match the original".to_string()),
    }

    let folder = dest
        .file_name()
        .and(dest.parent())
        .ok_or_else(|| format!("bad destination: {}", dest.display()))?;
    std::fs::create_dir_all(folder).map_err(|e| format!("{}: {e}", folder.display()))?;
    sweep_stale_temps(folder, SystemTime::now());
    let (tmp, file) = create_temp(dest)?;
    let written = fd_io::encode_with(&tmp, healed, meta)
        .map_err(|e| e.to_string())
        .and_then(|()| sync_file(&file).map_err(|e| format!("{}: {e}", tmp.display())))
        .and_then(|()| verify_written(&tmp, original, healed, mask, meta))
        // Checked here as well as at enqueue: minutes of healing can sit
        // between the two, and the rename below is the only step that can
        // destroy a file.
        .and_then(|()| SourceScans::identify(sources).ensure_not_source(dest))
        .and_then(|()| {
            if may_write(dest, replace) {
                return Ok(());
            }
            Err(format!(
                "{} already exists and this roll did not write it; export again to decide whether to replace it",
                dest.display()
            ))
        })
        .and_then(|()| {
            let stamp = source_stamp(&tmp).ok();
            std::fs::rename(&tmp, dest)
                .map(|()| stamp)
                .map_err(|e| format!("{}: {e}", dest.display()))
        });
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    let stamp = written?;
    // Makes the rename itself survive a power cut. Best effort: the export
    // is complete and in place, and not every volume can sync a folder.
    if let Ok(folder) = std::fs::File::open(folder) {
        let _ = folder.sync_all();
    }
    Ok(ExportReport {
        changed_pixels: changed,
        stamp,
    })
}

/// Decodes the file just written and compares it with what should be in it.
/// A JPEG is lossy and has nothing to compare. The decoded copy is dropped
/// as soon as the comparison is done.
fn verify_written(
    written: &Path,
    original: &ImageBuf,
    healed: &ImageBuf,
    mask: &[bool],
    meta: &fd_io::Metadata,
) -> Result<(), String> {
    if !fd_io::is_lossless(written) {
        return Ok(());
    }
    let wrong = |what: &str| format!("the exported file does not match ({what}); export aborted");
    let back = fd_io::decode(written)
        .map_err(|e| format!("the exported file cannot be read back: {e}"))?;
    if (back.width, back.height, back.channels) != (healed.width, healed.height, healed.channels) {
        return Err(wrong("size"));
    }
    if profile(&back) != profile(original) {
        return Err(wrong("ICC profile"));
    }
    let ch = healed.channels as usize;
    let first_difference = match (&back.data, &original.data, &healed.data) {
        (PixelData::U8(b), PixelData::U8(o), PixelData::U8(h)) => differs(b, o, h, mask, ch),
        (PixelData::U16(b), PixelData::U16(o), PixelData::U16(h)) => differs(b, o, h, mask, ch),
        _ => return Err(wrong("bit depth")),
    };
    if let Some(i) = first_difference {
        let (x, y) = (i % healed.width as usize, i / healed.width as usize);
        let place = if mask[i] { "inside" } else { "outside" };
        return Err(wrong(&format!("pixel ({x}, {y}), {place} the mask")));
    }
    drop(back);
    // Orientation is what a viewer would apply twice if it were lost or kept
    // in two places.
    let orientation = fd_io::probe_orientation(written).map_err(|e| e.to_string())?;
    if orientation != meta.orientation {
        return Err(wrong("orientation"));
    }
    Ok(())
}

/// The ICC profile. An empty one says nothing, and the PNG encoder leaves
/// it out, so it counts as none.
fn profile(img: &ImageBuf) -> Option<&[u8]> {
    img.icc.as_deref().filter(|icc| !icc.is_empty())
}

/// The first pixel where `written` is not the scan (outside the mask) or the
/// heal (inside it).
fn differs<T: PartialEq>(
    written: &[T],
    original: &[T],
    healed: &[T],
    mask: &[bool],
    ch: usize,
) -> Option<usize> {
    let pixels = written.chunks_exact(ch).zip(original.chunks_exact(ch));
    pixels
        .zip(healed.chunks_exact(ch))
        .zip(mask)
        .position(|(((w, o), h), &inside)| w != if inside { h } else { o })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An export with nothing to carry over.
    fn export_healed(
        original: &ImageBuf,
        healed: &ImageBuf,
        mask: &[bool],
        dest: &Path,
        sources: &[PathBuf],
        replace: Replace,
    ) -> Result<ExportReport, String> {
        let meta = fd_io::Metadata::default();
        export_healed_with(original, healed, mask, dest, sources, replace, &meta)
    }

    fn img(w: u32, h: u32, fill: u8) -> ImageBuf {
        ImageBuf {
            width: w,
            height: h,
            channels: 1,
            data: PixelData::U8(vec![fill; (w * h) as usize]),
            icc: Some(vec![1, 2, 3]),
            exif: None,
        }
    }

    fn temp_files(dir: &Path) -> usize {
        std::fs::read_dir(dir)
            .unwrap()
            .filter(|e| {
                let name = e.as_ref().unwrap().file_name();
                name.to_string_lossy().starts_with(".unduster-tmp-")
            })
            .count()
    }

    #[test]
    fn concurrent_exports_to_one_name_use_their_own_temp_files() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("out.png");
        let (first, _a) = create_temp(&dest).unwrap();
        let (second, _b) = create_temp(&dest).unwrap();
        assert_ne!(first, second);
        assert!(first.is_file() && second.is_file());
        assert_eq!(first.extension(), dest.extension());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn only_a_volume_that_cannot_sync_is_forgiven() {
        let error = std::io::Error::from_raw_os_error;
        for unsupported in [22, 25, 45, 102] {
            assert!(sync_unsupported(&error(unsupported)), "{unsupported}");
        }
        for real_failure in [5, 28] {
            // EIO, ENOSPC
            assert!(!sync_unsupported(&error(real_failure)), "{real_failure}");
        }
    }

    #[test]
    fn a_failed_export_removes_only_its_own_temp_file() {
        let dir = tempfile::tempdir().unwrap();
        let (other, _file) = create_temp(&dir.path().join("other.png")).unwrap();
        let source = dir.path().join("a.png");
        assert_refused(&source, &source);
        assert!(other.exists(), "another export's temp file was removed");
        assert_eq!(temp_files(dir.path()), 1);
    }

    #[test]
    fn exports_a_valid_heal_atomically() {
        let dir = tempfile::tempdir().unwrap();
        let original = img(16, 16, 100);
        let mut healed = original.clone();
        let mut mask = vec![false; 256];
        mask[17] = true;
        if let PixelData::U8(v) = &mut healed.data {
            v[17] = 200;
        }
        let dest = dir.path().join("out.png");
        let report =
            export_healed(&original, &healed, &mask, &dest, &[], Replace::Confirmed).unwrap();
        assert_eq!(report.changed_pixels, 1);
        assert!(dest.exists());
        assert_eq!(temp_files(dir.path()), 0);
        let back = fd_io::decode(&dest).unwrap();
        assert_eq!(back.icc.as_deref(), Some([1u8, 2, 3].as_slice())); // metadata rode along
    }

    #[test]
    fn refuses_an_outside_mask_difference() {
        let dir = tempfile::tempdir().unwrap();
        let original = img(16, 16, 100);
        let mut healed = original.clone();
        if let PixelData::U8(v) = &mut healed.data {
            v[5] = 42; // tampered OUTSIDE the (empty) mask
        }
        let mask = vec![false; 256];
        let dest = dir.path().join("out.png");
        let err =
            export_healed(&original, &healed, &mask, &dest, &[], Replace::Confirmed).unwrap_err();
        assert!(err.contains("untouched-pixel"));
        assert!(err.contains("(5, 0)"));
        assert!(!dest.exists()); // nothing written
    }

    #[test]
    fn end_to_end_with_a_real_heal() {
        // heal with the classical tier, then export: the engine guarantee
        // and the export verification must agree.
        let dir = tempfile::tempdir().unwrap();
        let mut noisy = img(64, 64, 0);
        if let PixelData::U8(v) = &mut noisy.data {
            for (i, p) in v.iter_mut().enumerate() {
                *p = ((i * 37) % 251) as u8;
            }
        }
        let original = noisy.clone();
        let mut mask = vec![false; 64 * 64];
        for y in 30..33 {
            for x in 30..33 {
                mask[y * 64 + x] = true;
            }
        }
        fd_heal::heal(&mut noisy, &mask, None).unwrap();
        let dest = dir.path().join("healed.tif");
        let report =
            export_healed(&original, &noisy, &mask, &dest, &[], Replace::Confirmed).unwrap();
        assert!(report.changed_pixels > 0);
        assert!(dest.exists());
    }

    #[test]
    fn refuses_a_short_pixel_buffer() {
        let dir = tempfile::tempdir().unwrap();
        let original = img(16, 16, 100);
        let mut healed = original.clone();
        let mask = vec![false; 256];
        if let PixelData::U8(v) = &mut healed.data {
            v.pop(); // truncate the healed buffer
        }
        let dest = dir.path().join("out.png");
        let err =
            export_healed(&original, &healed, &mask, &dest, &[], Replace::Confirmed).unwrap_err();
        assert!(
            err.contains("length"),
            "Expected 'length' in error message, got: {}",
            err
        );
        assert!(!dest.exists(), "Destination should not exist after error");
    }

    #[test]
    fn cleans_up_temp_when_rename_fails() {
        let dir = tempfile::tempdir().unwrap();
        // Create the destination as a directory so rename will fail
        let dest = dir.path().join("out.png");
        std::fs::create_dir(&dest).unwrap();

        let original = img(16, 16, 100);
        let mut healed = original.clone();
        let mut mask = vec![false; 256];
        mask[42] = true;
        if let PixelData::U8(v) = &mut healed.data {
            v[42] = 200;
        }
        let err =
            export_healed(&original, &healed, &mask, &dest, &[], Replace::Confirmed).unwrap_err();
        assert!(
            err.contains("out.png"),
            "Expected destination in error message"
        );
        // Check that the temp file does not exist (cleanup succeeded)
        assert_eq!(
            temp_files(dir.path()),
            0,
            "Temp file should be cleaned up after rename failure"
        );
    }

    /// A 3-channel scan at `depth` bits with a patterned picture, an ICC
    /// profile and a one-pixel heal, written at `path` with orientation 6 and
    /// a copyright line so the export has something to carry.
    fn rich_scan(path: &Path, depth: u8) -> (ImageBuf, ImageBuf, Vec<bool>) {
        let n = 16 * 16 * 3;
        let data = if depth == 8 {
            PixelData::U8((0..n).map(|i| (i * 7 % 251) as u8).collect())
        } else {
            PixelData::U16((0..n).map(|i| (i * 40503 % 65521) as u16).collect())
        };
        let original = ImageBuf::new(16, 16, 3, data, Some(vec![9; 150]), None).unwrap();
        let meta = fd_io::Metadata {
            orientation: Some(6),
            text: vec![(33432, "Copyright test".to_string())],
            ..fd_io::Metadata::default()
        };
        fd_io::encode_with(path, &original, &meta).unwrap();
        let mut healed = original.clone();
        let mut mask = vec![false; 256];
        mask[17] = true;
        match &mut healed.data {
            PixelData::U8(v) => v[17 * 3] = v[17 * 3].wrapping_add(50),
            PixelData::U16(v) => v[17 * 3] = v[17 * 3].wrapping_add(5000),
        }
        (original, healed, mask)
    }

    #[test]
    fn metadata_of_the_scan_reaches_the_export_in_every_format_and_depth() {
        let dir = tempfile::tempdir().unwrap();
        let cases = [("tif", 8), ("tif", 16), ("png", 8), ("png", 16), ("jpg", 8)];
        for (ext, depth) in cases {
            let source = dir.path().join(format!("scan{depth}.{ext}"));
            let (original, healed, mask) = rich_scan(&source, depth);
            let dest = dir.path().join("out").join(format!("scan{depth}.{ext}"));
            let meta = fd_io::read_metadata(&source).unwrap();
            let sources = [source.clone()];
            export_healed_with(
                &original,
                &healed,
                &mask,
                &dest,
                &sources,
                Replace::Confirmed,
                &meta,
            )
            .unwrap();
            let meta = fd_io::read_metadata(&dest).unwrap();
            assert_eq!(meta.orientation, Some(6), "{ext} {depth}");
            let line = (33432, "Copyright test".to_string());
            assert_eq!(meta.text, [line], "{ext} {depth}");
            let back = fd_io::decode(&dest).unwrap();
            assert_eq!(back.icc, healed.icc, "{ext} {depth}");
            // The tag is carried and the pixels are not rotated.
            assert_eq!((back.width, back.height), (16, 16));
            if ext != "jpg" {
                assert_eq!(back.data, healed.data, "{ext} {depth}");
            }
            assert_eq!(temp_files(dest.parent().unwrap()), 0);
        }
    }

    #[test]
    fn a_jpeg_scan_can_be_exported_as_a_lossless_file() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("scan.jpg");
        // Decoded as the app would: what the JPEG holds, not what was encoded.
        let (_, _, mask) = rich_scan(&source, 8);
        let original = fd_io::decode(&source).unwrap();
        let mut healed = original.clone();
        if let PixelData::U8(v) = &mut healed.data {
            v[17 * 3] = v[17 * 3].wrapping_add(50);
        }
        for (format, ext) in [
            (fd_io::ExportFormat::Tiff, "tif"),
            (fd_io::ExportFormat::Png, "png"),
        ] {
            let dest = format.destination(&dir.path().join("out").join("scan.jpg"));
            assert_eq!(dest.extension().unwrap(), ext);
            export_healed_with(
                &original,
                &healed,
                &mask,
                &dest,
                std::slice::from_ref(&source),
                Replace::Confirmed,
                &fd_io::read_metadata(&source).unwrap(),
            )
            .unwrap();
            let back = fd_io::decode(&dest).unwrap();
            assert_eq!(back.data, healed.data);
            assert_eq!(fd_io::probe_orientation(&dest).unwrap(), Some(6), "{ext}");
        }
    }

    #[test]
    fn a_written_file_that_is_not_the_heal_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("w.tif");
        let (original, healed, mask) = rich_scan(&path, 16);
        let meta = fd_io::read_metadata(&path).unwrap();
        // The file holds the scan, not the heal: wrong inside the mask.
        let err = verify_written(&path, &original, &healed, &mask, &meta).unwrap_err();
        assert!(err.contains("(1, 1), inside the mask"), "{err}");

        // The file holds the heal: right, until the scan is not what was
        // meant to be outside the mask.
        fd_io::encode_with(&path, &healed, &meta).unwrap();
        verify_written(&path, &original, &healed, &mask, &meta).unwrap();
        let mut other = original.clone();
        if let PixelData::U16(v) = &mut other.data {
            v[40 * 3] ^= 1;
        }
        let err = verify_written(&path, &other, &healed, &mask, &meta).unwrap_err();
        assert!(err.contains("outside the mask"), "{err}");

        // A lost profile or orientation is a mismatch too.
        let mut bare = healed.clone();
        bare.icc = None;
        fd_io::encode_with(&path, &bare, &meta).unwrap();
        let err = verify_written(&path, &original, &healed, &mask, &meta).unwrap_err();
        assert!(err.contains("ICC"), "{err}");
        fd_io::encode_with(&path, &healed, &fd_io::Metadata::default()).unwrap();
        let err = verify_written(&path, &original, &healed, &mask, &meta).unwrap_err();
        assert!(err.contains("orientation"), "{err}");
    }

    /// The PNG decoder refuses a profile this size and the encoder does not,
    /// so the file on disk really is not what was meant to be written.
    #[test]
    fn an_export_that_does_not_read_back_leaves_no_file() {
        let dir = tempfile::tempdir().unwrap();
        let mut original = img(2, 2, 10);
        original.icc = Some(vec![0; 65 * 1024 * 1024]);
        let dest = dir.path().join("out.png");
        let err = export_healed(
            &original,
            &original,
            &[false; 4],
            &dest,
            &[],
            Replace::Confirmed,
        )
        .unwrap_err();
        assert!(err.contains("exported file"), "{err}");
        assert!(!dest.exists());
        assert_eq!(temp_files(dir.path()), 0);
    }

    #[test]
    fn an_empty_icc_profile_does_not_fail_the_export() {
        let dir = tempfile::tempdir().unwrap();
        let mut original = img(2, 2, 10);
        original.icc = Some(Vec::new());
        for ext in ["png", "tif"] {
            let dest = dir.path().join(format!("out.{ext}"));
            let replace = Replace::Confirmed;
            export_healed(&original, &original, &[false; 4], &dest, &[], replace).unwrap();
        }
    }

    /// Encodes a scan at `path` and returns an export of it with one healed
    /// pixel, so any write over the scan changes its bytes.
    fn scan_and_heal(path: &Path) -> (ImageBuf, ImageBuf, Vec<bool>) {
        let original = img(16, 16, 100);
        fd_io::encode(path, &original).unwrap();
        let mut healed = original.clone();
        let mut mask = vec![false; 256];
        mask[17] = true;
        if let PixelData::U8(v) = &mut healed.data {
            v[17] = 200;
        }
        (original, healed, mask)
    }

    /// Exports to `dest` and asserts the scan at `source` survived untouched
    /// and that no temp file was left beside `dest`.
    fn assert_refused(source: &Path, dest: &Path) {
        let (original, healed, mask) = scan_and_heal(source);
        let before = std::fs::read(source).unwrap();
        let entries = || std::fs::read_dir(dest.parent().unwrap()).unwrap().count();
        let entries_before = entries();
        let err = export_healed(
            &original,
            &healed,
            &mask,
            dest,
            &[source.to_path_buf()],
            Replace::Confirmed,
        )
        .expect_err("writing over a scan must be refused");
        assert!(err.contains("original scan"), "{err}");
        assert_eq!(std::fs::read(source).unwrap(), before);
        assert_eq!(entries(), entries_before);
    }

    #[test]
    fn refuses_to_write_over_the_source_scan() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("a.png");
        assert_refused(&source, &source);
    }

    #[cfg(unix)]
    #[test]
    fn refuses_the_source_reached_through_a_symlinked_folder() {
        let dir = tempfile::tempdir().unwrap();
        let link = dir.path().join("link");
        let roll = dir.path().join("roll");
        std::fs::create_dir(&roll).unwrap();
        std::os::unix::fs::symlink(&roll, &link).unwrap();
        assert_refused(&roll.join("a.png"), &link.join("a.png"));
        // And the other way round: the roll was opened through the link.
        assert_refused(&link.join("b.png"), &roll.join("b.png"));
    }

    #[test]
    fn refuses_a_hard_link_to_the_source() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("a.png");
        let dest = dir.path().join("out.png");
        std::fs::write(&source, b"x").unwrap();
        std::fs::hard_link(&source, &dest).unwrap();
        assert_refused(&source, &dest);
    }

    #[test]
    fn refuses_the_source_name_in_other_letter_case() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("a.png");
        let dest = dir.path().join("A.PNG");
        std::fs::write(&source, b"x").unwrap();
        if !dest.exists() {
            return; // case-sensitive volume: a different file, nothing to refuse
        }
        assert_refused(&source, &dest);
    }

    #[test]
    fn a_subfolder_of_the_roll_is_not_a_source() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("a.png");
        let (original, healed, mask) = scan_and_heal(&source);
        let before = std::fs::read(&source).unwrap();
        let dest = dir.path().join(EXPORT_SUBFOLDER).join("a.png");
        export_healed(
            &original,
            &healed,
            &mask,
            &dest,
            std::slice::from_ref(&source),
            Replace::Confirmed,
        )
        .unwrap();
        assert!(dest.exists());
        assert_eq!(std::fs::read(&source).unwrap(), before);
    }

    fn candidate(file_name: &str, export_stamp: Option<SourceStamp>) -> ExportCandidate {
        ExportCandidate {
            index: 0,
            file_name: file_name.to_string(),
            inputs: crate::heal_pipeline::HealInputs {
                film: None,
                filter: crate::images::MarkFilter {
                    threshold: 0.5,
                    min_area: 0,
                },
                strokes: Vec::new(),
            },
            exported: export_stamp.is_some(),
            export_provenance: None,
            export_stamp,
            exported_with_detector: false,
        }
    }

    #[test]
    fn a_file_the_roll_did_not_write_is_not_replaced_unasked() {
        let dir = tempfile::tempdir().unwrap();
        let (original, healed, mask) = scan_and_heal(&dir.path().join("a.png"));
        let dest = dir.path().join("out.png");
        std::fs::write(&dest, b"someone else's file").unwrap();
        let export = |replace| export_healed(&original, &healed, &mask, &dest, &[], replace);

        assert!(export(Replace::OwnExport(None))
            .unwrap_err()
            .contains("already exists"));
        assert_eq!(std::fs::read(&dest).unwrap(), b"someone else's file");
        assert_eq!(temp_files(dir.path()), 0);

        // Agreed to: written, and from then on known as our own.
        let first = export(Replace::Confirmed).unwrap();
        assert!(first.stamp.is_some());
        export(Replace::OwnExport(first.stamp)).unwrap();
    }

    #[test]
    fn a_batch_reports_only_files_it_neither_wrote_nor_was_allowed_to_replace() {
        let dir = tempfile::tempdir().unwrap();
        for name in ["ours.png", "foreign.png", "retouched.png"] {
            std::fs::write(dir.path().join(name), name).unwrap();
        }
        let ours = source_stamp(&dir.path().join("ours.png")).unwrap();
        let retouched = SourceStamp {
            size: 1, // what we wrote; the operator has edited it since
            ..source_stamp(&dir.path().join("retouched.png")).unwrap()
        };
        let frames = [
            candidate("ours.png", Some(ours)),
            candidate("foreign.png", None),
            candidate("retouched.png", Some(retouched)),
            candidate("new.png", None),
        ];
        let ask = |confirmed: &[&str]| {
            let dest = ExportDest {
                dir: dir.path().to_path_buf(),
                replace: confirmed.iter().map(|n| n.to_string()).collect(),
                format: fd_io::ExportFormat::KeepSource,
            };
            unconfirmed_replacements(&dest, &frames)
        };
        assert_eq!(ask(&[]), ["foreign.png", "retouched.png"]);
        assert_eq!(ask(&["foreign.png"]), ["retouched.png"]);
        assert!(ask(&["foreign.png", "retouched.png"]).is_empty());
    }

    #[test]
    fn only_a_fuller_export_that_would_be_replaced_is_asked_about() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("a.tif");
        std::fs::write(&file, b"x").unwrap();
        let painted = crate::masks::Stroke {
            erase: false,
            radius: 3.0,
            points: vec![[1.0, 1.0]],
            boxes: false,
            radii: Vec::new(),
        };
        let mut fuller = candidate("a.tif", source_stamp(&file).ok());
        fuller.exported_with_detector = true;
        fuller.inputs.strokes = vec![painted];
        let ask = |folder: &Path, replace: &[&str]| {
            let dest = ExportDest {
                dir: folder.to_path_buf(),
                replace: replace.iter().map(|n| n.to_string()).collect(),
                format: fd_io::ExportFormat::KeepSource,
            };
            poorer_replacements(&dest, std::slice::from_ref(&fuller))
        };
        assert_eq!(ask(dir.path(), &[]), ["a.tif"]);
        assert!(ask(dir.path(), &["a.tif"]).is_empty());
        assert!(ask(&dir.path().join("elsewhere"), &[]).is_empty());
    }

    #[test]
    fn a_crash_leaves_no_temp_files_for_good() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("out");
        std::fs::create_dir(&out).unwrap();
        let now = std::time::SystemTime::now();
        let hour = std::time::Duration::from_secs(3600);
        let put = |name: &str, age: u32| {
            let file = std::fs::File::create_new(out.join(name)).unwrap();
            file.set_modified(now - hour * age).unwrap();
        };
        put(".unduster-tmp-12-0.tif", 25);
        put(".unduster-tmp-4294967295-18446744073709551615.JPEG", 9999);
        // Perhaps still being written, by another copy of the app or from
        // another machine.
        put(".unduster-tmp-12-1.tif", 23);
        // Close, but no name of ours.
        let others = [
            "unduster-tmp-1-0.tif",
            ".unduster-tmp-1-0.tif.bak",
            ".unduster-tmp-1-0.txt",
            ".unduster-tmp-1-0",
            ".unduster-tmp-1.tif",
            ".unduster-tmp-+1-0.tif",
            ".unduster-tmp-01-0.tif",
            ".unduster-tmp-1-0-0.tif",
            ".unduster-tmp-a-0.tif",
            ".unduster-tmp-1-0.x.tif",
            "scan.tif",
        ];
        for name in others {
            put(name, 9999);
        }
        std::fs::create_dir(out.join(".unduster-tmp-1-7.tif")).unwrap();
        let old = std::fs::File::open(out.join(".unduster-tmp-1-7.tif")).unwrap();
        old.set_modified(now - hour * 9999).unwrap();

        let scan = img(4, 4, 9);
        let dest = out.join("new.png");
        export_healed(&scan, &scan, &[false; 16], &dest, &[], Replace::Confirmed).unwrap();

        assert!(!out.join(".unduster-tmp-12-0.tif").exists());
        assert!(!out
            .join(".unduster-tmp-4294967295-18446744073709551615.JPEG")
            .exists());
        for name in [".unduster-tmp-12-1.tif", ".unduster-tmp-1-7.tif", "new.png"] {
            assert!(out.join(name).exists(), "{name}");
        }
        for name in others {
            assert!(out.join(name).exists(), "{name}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_link_named_like_a_temp_file_stays() {
        let dir = tempfile::tempdir().unwrap();
        let precious = dir.path().join("precious.tif");
        std::fs::write(&precious, b"x").unwrap();
        let link = dir.path().join(".unduster-tmp-1-0.tif");
        std::os::unix::fs::symlink(&precious, &link).unwrap();
        let ours = dir.path().join(".unduster-tmp-1-1.tif");
        std::fs::write(&ours, b"x").unwrap();
        // A link cannot be made to look old, so look at it from next week.
        let next_week = SystemTime::now() + STALE_TEMP_AGE * 7;
        sweep_stale_temps(dir.path(), next_week);
        assert!(!ours.exists());
        assert!(precious.exists());
        assert!(link.symlink_metadata().is_ok());
    }
}
