//! Image I/O: native-depth pixel buffers, decode/encode, metadata passthrough.

mod buf;
mod limits;
mod metadata;
mod png_jpeg;
mod tiff_io;
mod tiff_layout;

pub use buf::{ImageBuf, PixelData};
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

pub fn encode(path: &Path, img: &ImageBuf) -> Result<(), IoError> {
    match ext_of(path).as_str() {
        "png" | "jpg" | "jpeg" => png_jpeg::encode(path, img),
        "tif" | "tiff" => tiff_io::encode(path, img),
        other => Err(IoError::Unsupported(other.to_string())),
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
