//! Image I/O: native-depth pixel buffers, decode/encode, metadata passthrough.

mod buf;
mod ifd;
mod limits;
mod metadata;
mod png_jpeg;
mod tiff_io;
mod tiff_layout;

pub use buf::{ImageBuf, PixelData};
pub use metadata::{Density, DensityUnit, Metadata, Rational};
pub use tiff_layout::ExtraSample;

use std::path::Path;

#[derive(Debug, thiserror::Error)]
pub enum IoError {
    #[error("cannot read image {path}: {reason}")]
    Decode { path: String, reason: String },
    #[error("cannot write image {path}: {reason}")]
    Encode { path: String, reason: String },
    #[error("unsupported format: {0}")]
    Unsupported(String),
    #[error("pixel data does not match the image size: {0}")]
    InvalidBuffer(String),
}

fn ext_of(path: &Path) -> String {
    path.extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase()
}

pub fn decode(path: &Path) -> Result<ImageBuf, IoError> {
    no_panic(path, || match ext_of(path).as_str() {
        "png" | "jpg" | "jpeg" => png_jpeg::decode(path),
        "tif" | "tiff" => tiff_io::decode(path),
        other => Err(IoError::Unsupported(other.to_string())),
    })
}

/// The image crate warns that decoders may panic on malicious input. The
/// checks in this crate should come first; this is for what they miss.
fn no_panic<T>(path: &Path, read: impl FnOnce() -> Result<T, IoError>) -> Result<T, IoError> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(read))
        .unwrap_or_else(|_| Err(decode_err(path, "the file is damaged")))
}

/// Whether a file has a fourth sample per pixel that `decode` drops, and what
/// it is labelled as. Reads the header only. Always `None` for PNG and JPEG,
/// where a fourth sample can only be transparency.
pub fn probe_extra_sample(path: &Path) -> Result<Option<ExtraSample>, IoError> {
    no_panic(path, || match ext_of(path).as_str() {
        "tif" | "tiff" => tiff_io::extra_sample(path),
        "png" | "jpg" | "jpeg" => Ok(None),
        other => Err(IoError::Unsupported(other.to_string())),
    })
}

/// Writes `img` with its ICC profile and EXIF block, and nothing else.
pub fn encode(path: &Path, img: &ImageBuf) -> Result<(), IoError> {
    encode_with(path, img, &Metadata::from_image(img))
}

/// Writes `img` with its ICC profile and the metadata in `meta`, normally
/// read from the scan it came from by `read_metadata`. Metadata that cannot
/// be written is an error, never silently left out. The exception is IPTC,
/// which has no place of its own in a PNG or JPEG and goes into a TIFF only.
pub fn encode_with(path: &Path, img: &ImageBuf, meta: &Metadata) -> Result<(), IoError> {
    match ext_of(path).as_str() {
        "png" | "jpg" | "jpeg" => png_jpeg::encode(path, img, meta),
        "tif" | "tiff" => tiff_io::encode(path, img, meta),
        other => Err(IoError::Unsupported(other.to_string())),
    }
}

/// The metadata an export carries from the file at `path`: orientation,
/// resolution, common text tags, EXIF (JPEG and PNG), XMP and IPTC. Bad
/// values are left out; only a file that cannot be opened is an error.
pub fn read_metadata(path: &Path) -> Result<Metadata, IoError> {
    no_panic(path, || match ext_of(path).as_str() {
        "png" | "jpg" | "jpeg" => png_jpeg::read_metadata(path).map_err(|e| decode_err(path, e)),
        "tif" | "tiff" => tiff_io::read_metadata(path),
        other => Err(IoError::Unsupported(other.to_string())),
    })
}

/// The orientation (1 to 8, as in EXIF) a viewer should apply to the pixels
/// of the file at `path`, if it states one. `decode` never rotates.
pub fn probe_orientation(path: &Path) -> Result<Option<u8>, IoError> {
    Ok(read_metadata(path)?.orientation)
}

/// Whether writing and reading back a file of this name gives the same
/// pixels. False for JPEG.
pub fn is_lossless(path: &Path) -> bool {
    matches!(ext_of(path).as_str(), "png" | "tif" | "tiff")
}

/// What to write when the scan is a JPEG. Re-compressing a JPEG changes
/// every pixel, so lossless files are on offer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExportFormat {
    /// The same kind of file as the scan.
    #[default]
    KeepSource,
    Tiff,
    Png,
}

impl ExportFormat {
    /// `dest` as it should be named for this choice. Only a JPEG name
    /// changes, and only its extension.
    pub fn destination(self, dest: &Path) -> std::path::PathBuf {
        match (self, ext_of(dest).as_str()) {
            (ExportFormat::Tiff, "jpg" | "jpeg") => dest.with_extension("tif"),
            (ExportFormat::Png, "jpg" | "jpeg") => dest.with_extension("png"),
            _ => dest.to_path_buf(),
        }
    }
}

pub(crate) fn decode_err(path: &Path, reason: impl ToString) -> IoError {
    IoError::Decode {
        path: path.display().to_string(),
        reason: reason.to_string(),
    }
}

pub(crate) fn encode_err(path: &Path, reason: impl ToString) -> IoError {
    IoError::Encode {
        path: path.display().to_string(),
        reason: reason.to_string(),
    }
}
