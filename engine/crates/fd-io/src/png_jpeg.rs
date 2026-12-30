use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use image::{ColorType, DynamicImage, ImageDecoder, ImageEncoder, ImageFormat};

use crate::limits::{check_file_len, check_size, MAX_DECODED_BYTES};
use crate::{decode_err, encode_err, ImageBuf, IoError, PixelData};

/// Bounds what the PNG decoder allocates besides the pixels: one row, and
/// profiles and text that a small file can inflate without end.
const MAX_SIDE_BYTES: u64 = 64 * 1024 * 1024;

/// Whether an end-of-image marker follows the start of the picture data. The
/// decoder fills whatever is missing from a truncated file with grey and
/// reports success, so this has to be checked here.
fn jpeg_has_end(bytes: &[u8]) -> bool {
    // Step over the header segments by their length: an embedded thumbnail
    // has an end marker of its own.
    let mut at = 2;
    while let Some(&[lead, marker, hi, lo]) = bytes.get(at..at + 4) {
        match (lead, marker) {
            (0xff, 0xda) => return bytes[at..].windows(2).any(|m| m == [0xff, 0xd9]),
            // Padding or stray bytes, which the decoder skips as well.
            (0..=0xfe, _) | (_, 0 | 0xff) => at += 1,
            _ => at += 2 + usize::from(u16::from_be_bytes([hi, lo])),
        }
    }
    false
}

/// Bits per pixel as the PNG at `path` stores them. The decoder expands small
/// samples to a byte and a palette to RGB, and only reports the result.
fn png_stored_bits(path: &Path) -> std::io::Result<u64> {
    // The header chunk always comes first: bit depth at 24, colour type at 25.
    let mut start = [0; 26];
    File::open(path)?.read_exact(&mut start)?;
    let channels = match start[25] {
        2 => 3, // RGB
        4 => 2, // grey and alpha
        6 => 4, // RGB and alpha
        _ => 1, // grey, palette
    };
    Ok(u64::from(start[24]) * channels)
}

pub fn decode(path: &Path) -> Result<ImageBuf, IoError> {
    let file = File::open(path).map_err(|e| decode_err(path, e))?;
    let file_len = file.metadata().map_err(|e| decode_err(path, e))?.len();
    let mut reader = image::ImageReader::new(BufReader::new(file))
        .with_guessed_format()
        .map_err(|e| decode_err(path, e))?;
    let is_png = reader.format() == Some(ImageFormat::Png);
    // The JPEG decoder starts by reading the whole file into memory.
    if reader.format() == Some(ImageFormat::Jpeg) {
        if file_len > MAX_DECODED_BYTES {
            return Err(decode_err(path, "the file is too large for a JPEG"));
        }
        let bytes = std::fs::read(path).map_err(|e| decode_err(path, e))?;
        if !jpeg_has_end(&bytes) {
            return Err(decode_err(
                path,
                "the file is cut short: no end-of-image marker",
            ));
        }
    }
    let mut limits = image::Limits::default();
    limits.max_alloc = Some(MAX_SIDE_BYTES);
    reader.limits(limits);
    let mut decoder = reader.into_decoder().map_err(|e| decode_err(path, e))?;
    // from_decoder allocates whatever the header claims, limits or not.
    let (width, height) = decoder.dimensions();
    let bytes_per_pixel = decoder.color_type().bytes_per_pixel().into();
    check_size(width, height, bytes_per_pixel).map_err(|e| decode_err(path, e))?;
    let stored_bits = if is_png {
        png_stored_bits(path).map_err(|e| decode_err(path, e))?
    } else {
        bytes_per_pixel * 8
    };
    check_file_len(width, height, stored_bits, file_len).map_err(|e| decode_err(path, e))?;
    let icc = decoder.icc_profile().ok().flatten();
    let exif = decoder.exif_metadata().ok().flatten();
    let dyn_img = DynamicImage::from_decoder(decoder).map_err(|e| decode_err(path, e))?;
    let (channels, data) = match dyn_img {
        DynamicImage::ImageLuma8(b) => (1, PixelData::U8(b.into_raw())),
        DynamicImage::ImageRgb8(b) => (3, PixelData::U8(b.into_raw())),
        DynamicImage::ImageLuma16(b) => (1, PixelData::U16(b.into_raw())),
        DynamicImage::ImageRgb16(b) => (3, PixelData::U16(b.into_raw())),
        // Alpha and exotic layouts: normalize to RGB at matching depth.
        other => {
            let c = other.color();
            let bytes_per_channel = c.bytes_per_pixel() / c.channel_count();
            match bytes_per_channel {
                2 => (3, PixelData::U16(other.into_rgb16().into_raw())),
                _ => (3, PixelData::U8(other.into_rgb8().into_raw())),
            }
        }
    };
    ImageBuf::new(width, height, channels, data, icc, exif).map_err(|e| decode_err(path, e))
}

pub fn encode(path: &Path, img: &ImageBuf) -> Result<(), IoError> {
    let ext = crate::ext_of(path);
    let mut raw: Vec<u8> = Vec::new();
    {
        let w = std::io::Cursor::new(&mut raw);
        let color = match (img.channels, &img.data) {
            (1, PixelData::U8(_)) => ColorType::L8,
            (3, PixelData::U8(_)) => ColorType::Rgb8,
            (1, PixelData::U16(_)) => ColorType::L16,
            (3, PixelData::U16(_)) => ColorType::Rgb16,
            _ => return Err(IoError::Unsupported(format!("{} channels", img.channels))),
        };
        match (ext.as_str(), &img.data) {
            ("png", PixelData::U8(v)) => image::codecs::png::PngEncoder::new(w)
                .write_image(v, img.width, img.height, color.into())
                .map_err(|e| encode_err(path, e))?,
            ("png", PixelData::U16(v)) => {
                // image's encoders take 16-bit samples as native-endian bytes
                let bytes: Vec<u8> = v.iter().flat_map(|p| p.to_ne_bytes()).collect();
                image::codecs::png::PngEncoder::new(w)
                    .write_image(&bytes, img.width, img.height, color.into())
                    .map_err(|e| encode_err(path, e))?
            }
            ("jpg" | "jpeg", PixelData::U8(v)) => {
                image::codecs::jpeg::JpegEncoder::new_with_quality(w, 95)
                    .write_image(v, img.width, img.height, color.into())
                    .map_err(|e| encode_err(path, e))?
            }
            ("jpg" | "jpeg", PixelData::U16(_)) => {
                return Err(IoError::Unsupported("16-bit JPEG".to_string()))
            }
            _ => return Err(IoError::Unsupported(ext)),
        }
    }
    let final_bytes = match ext.as_str() {
        "jpg" | "jpeg" if img.icc.is_some() || img.exif.is_some() => {
            crate::metadata::attach_jpeg(raw, img.icc.as_deref(), img.exif.as_deref())
        }
        "png" if img.icc.is_some() => crate::metadata::attach_png(raw, img.icc.as_deref()),
        _ => raw,
    };
    std::fs::write(path, final_bytes).map_err(|e| encode_err(path, e))
}
