//! Healed-file export: the spec's untouched-pixel guarantee is enforced
//! here, at write time, not merely trusted from the heal step.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use fd_io::{ImageBuf, PixelData};

/// The folder offered inside the roll when the operator picks the roll
/// folder itself, so refusing to write over the scans is not a dead end.
pub const EXPORT_SUBFOLDER: &str = "Unduster export";

#[derive(Debug)]
pub struct ExportReport {
    pub changed_pixels: usize,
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

/// Creates an empty temp file beside `dest` that belongs to this call alone:
/// pid plus counter in the name, and `create_new` so an existing file (or a
/// symlink planted there) is never opened. A taken name is a crash leftover
/// from an earlier process with this pid; it is left alone and the next
/// number tried. `dest`'s extension is kept because `fd_io::encode` picks the
/// format from it.
fn create_temp(dest: &Path) -> Result<(PathBuf, std::fs::File), String> {
    static WRITE_SEQ: AtomicU64 = AtomicU64::new(0);
    let pid = std::process::id();
    let ext = dest.extension().unwrap_or_default().to_string_lossy();
    loop {
        let seq = WRITE_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = dest.with_file_name(format!(".unduster-tmp-{pid}-{seq}.{ext}"));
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
/// outside-mask difference aborts before anything is written, and so does a
/// `dest` that is one of `sources`.
pub fn export_healed(
    original: &ImageBuf,
    healed: &ImageBuf,
    mask: &[bool],
    dest: &Path,
    sources: &[PathBuf],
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
    let (tmp, file) = create_temp(dest)?;
    let written = fd_io::encode(&tmp, healed)
        .map_err(|e| e.to_string())
        .and_then(|()| sync_file(&file).map_err(|e| format!("{}: {e}", tmp.display())))
        // Checked here as well as at enqueue: minutes of healing can sit
        // between the two, and the rename below is the only step that can
        // destroy a scan.
        .and_then(|()| SourceScans::identify(sources).ensure_not_source(dest))
        .and_then(|()| std::fs::rename(&tmp, dest).map_err(|e| format!("{}: {e}", dest.display())));
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    written?;
    // Makes the rename itself survive a power cut. Best effort: the export
    // is complete and in place, and not every volume can sync a folder.
    if let Ok(folder) = std::fs::File::open(folder) {
        let _ = folder.sync_all();
    }
    Ok(ExportReport {
        changed_pixels: changed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let report = export_healed(&original, &healed, &mask, &dest, &[]).unwrap();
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
        let err = export_healed(&original, &healed, &mask, &dest, &[]).unwrap_err();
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
        let report = export_healed(&original, &noisy, &mask, &dest, &[]).unwrap();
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
        let err = export_healed(&original, &healed, &mask, &dest, &[]).unwrap_err();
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
        let err = export_healed(&original, &healed, &mask, &dest, &[]).unwrap_err();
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
        let err = export_healed(&original, &healed, &mask, dest, &[source.to_path_buf()])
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
        )
        .unwrap();
        assert!(dest.exists());
        assert_eq!(std::fs::read(&source).unwrap(), before);
    }
}
