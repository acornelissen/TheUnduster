use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use image::codecs::jpeg::{PixelDensity, PixelDensityUnit};
use image::{ColorType, DynamicImage, ImageDecoder, ImageEncoder, ImageFormat};
use img_parts::png::{Png, PngChunk};
use img_parts::{jpeg::Jpeg, jpeg::JpegSegment, Bytes};

use crate::limits::{check_file_len, check_size, MAX_DECODED_BYTES};
use crate::metadata::{
    strip_exif_prefix, Density, DensityUnit, Metadata, Rational, MAX_EXIF, MAX_EXIF_READ, MAX_XMP,
};
use crate::{decode_err, encode_err, ImageBuf, IoError, PixelData};

const XMP_JPEG_HEADER: &[u8] = b"http://ns.adobe.com/xap/1.0/\0";
const XMP_PNG_KEYWORD: &[u8] = b"XML:com.adobe.xmp";
/// What one JPEG segment holds after its two length bytes.
const MAX_JPEG_SEGMENT: usize = 65_533;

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

/// The EXIF block, XMP packet and pixel density of a JPEG or PNG file, found
/// without decoding it. Goes by the content like `decode`, not by the name.
/// A file that is cut short yields what was found before the damage.
pub fn read_metadata(path: &Path) -> std::io::Result<Metadata> {
    let mut reader = BufReader::new(File::open(path)?);
    let len = reader.get_ref().metadata()?.len();
    let mut found = scan_png(&mut reader, len);
    if found.is_none() {
        reader.rewind()?;
        found = scan_jpeg(&mut reader);
    }
    Ok(found.unwrap_or_default())
}

/// Combines what a scan found: the container's own density wins over the
/// one inside the EXIF block.
fn assemble(exif: Option<Vec<u8>>, xmp: Option<Vec<u8>>, density: Option<Density>) -> Metadata {
    let mut m = Metadata {
        density,
        xmp: xmp.filter(|x| x.len() <= MAX_XMP),
        ..Metadata::default()
    };
    if let Some(block) = exif {
        m.fill_from(Metadata::from_exif_block(&block));
    }
    m.limit_total();
    m
}

fn scan_jpeg<R: Read + Seek>(r: &mut R) -> Option<Metadata> {
    let mut byte = [0u8; 1];
    let mut soi = [0u8; 2];
    r.read_exact(&mut soi).ok()?;
    if soi != [0xff, 0xd8] {
        return None;
    }
    let (mut exif, mut xmp, mut density) = (None, None, None);
    // Header segments only; the picture data starts at the scan.
    for _ in 0..1024 {
        r.read_exact(&mut byte).ok()?;
        if byte[0] != 0xff {
            break;
        }
        let mut marker = 0xff;
        while marker == 0xff {
            r.read_exact(&mut byte).ok()?;
            marker = byte[0];
        }
        match marker {
            0x00 | 0x01 | 0xd0..=0xd8 => continue,
            0xd9 | 0xda => break,
            _ => {}
        }
        let mut length = [0u8; 2];
        r.read_exact(&mut length).ok()?;
        let body = (usize::from(u16::from_be_bytes(length))).checked_sub(2)?;
        let wanted = matches!(marker, 0xe0 | 0xe1);
        if !wanted {
            r.seek(SeekFrom::Current(body as i64)).ok()?;
            continue;
        }
        let mut data = vec![0u8; body];
        r.read_exact(&mut data).ok()?;
        match (marker, &data) {
            (0xe0, d) if d.starts_with(b"JFIF\0") && d.len() >= 12 && density.is_none() => {
                let unit = match d[7] {
                    1 => Some(DensityUnit::Inch),
                    2 => Some(DensityUnit::Cm),
                    _ => None,
                };
                let (x, y) = (
                    u32::from(u16::from_be_bytes([d[8], d[9]])),
                    u32::from(u16::from_be_bytes([d[10], d[11]])),
                );
                if let (Some(unit), true) = (unit, x > 0 && y > 0) {
                    density = Some(Density {
                        x: Rational { n: x, d: 1 },
                        y: Rational { n: y, d: 1 },
                        unit,
                    });
                }
            }
            (0xe1, d) if d.starts_with(b"Exif\0\0") && exif.is_none() => {
                exif = Some(d[6..].to_vec());
            }
            (0xe1, d) if d.starts_with(XMP_JPEG_HEADER) && xmp.is_none() => {
                xmp = Some(d[XMP_JPEG_HEADER.len()..].to_vec());
            }
            _ => {}
        }
    }
    Some(assemble(exif, xmp, density))
}

fn scan_png<R: Read + Seek>(r: &mut R, len: u64) -> Option<Metadata> {
    let mut sig = [0u8; 8];
    r.read_exact(&mut sig).ok()?;
    if sig != *b"\x89PNG\r\n\x1a\n" {
        return None;
    }
    let (mut exif, mut xmp, mut density) = (None, None, None);
    let mut at = 8u64;
    // Each chunk is at least twelve bytes, so the file length bounds the loop.
    while at + 12 <= len {
        let mut head = [0u8; 8];
        r.read_exact(&mut head).ok()?;
        let size = u64::from(u32::from_be_bytes([head[0], head[1], head[2], head[3]]));
        let kind = [head[4], head[5], head[6], head[7]];
        let next = at + 12 + size;
        if size > 0x7fff_ffff || next > len || &kind == b"IEND" {
            break;
        }
        let take = match &kind {
            b"eXIf" if exif.is_none() => size <= MAX_EXIF_READ as u64,
            b"iTXt" if xmp.is_none() => size <= (MAX_XMP + 1024) as u64,
            b"pHYs" if density.is_none() => size == 9,
            _ => false,
        };
        if take {
            let mut data = vec![0u8; size as usize];
            r.read_exact(&mut data).ok()?;
            r.seek(SeekFrom::Current(4)).ok()?; // CRC
            match &kind {
                b"eXIf" => exif = Some(data),
                b"iTXt" => xmp = xmp_of_itxt(&data),
                _ => density = density_of_phys(&data),
            }
        } else {
            r.seek(SeekFrom::Start(next)).ok()?;
        }
        at = next;
    }
    Some(assemble(exif, xmp, density))
}

/// The text of an uncompressed iTXt chunk whose keyword marks it as XMP.
fn xmp_of_itxt(data: &[u8]) -> Option<Vec<u8>> {
    let keyword_end = data.iter().position(|&b| b == 0)?;
    if &data[..keyword_end] != XMP_PNG_KEYWORD || *data.get(keyword_end + 1)? != 0 {
        return None;
    }
    // Compression flag and method, then the language tag and the translated
    // keyword, each ended by a zero.
    let rest = data.get(keyword_end + 3..)?;
    let language_end = rest.iter().position(|&b| b == 0)?;
    let rest = &rest[language_end + 1..];
    let translated_end = rest.iter().position(|&b| b == 0)?;
    Some(rest[translated_end + 1..].to_vec())
}

fn density_of_phys(data: &[u8]) -> Option<Density> {
    let x = u32::from_be_bytes(data[0..4].try_into().ok()?);
    let y = u32::from_be_bytes(data[4..8].try_into().ok()?);
    // Per metre; unit 0 only states a ratio, which says nothing about dpi.
    if data[8] != 1 || x == 0 || y == 0 {
        return None;
    }
    Some(Density {
        x: Rational { n: x, d: 100 },
        y: Rational { n: y, d: 100 },
        unit: DensityUnit::Cm,
    })
}

/// A block that has to fit one JPEG segment, or the error to report.
fn exif_for_jpeg(path: &Path, meta: &Metadata) -> Result<Option<Vec<u8>>, IoError> {
    let block = meta.exif_block();
    match &block {
        Some(b) if b.len() > MAX_EXIF => {
            Err(encode_err(path, "the EXIF block is too large for a JPEG"))
        }
        _ => Ok(block.map(|b| strip_exif_prefix(&b).to_vec())),
    }
}

pub fn encode(path: &Path, img: &ImageBuf, meta: &Metadata) -> Result<(), IoError> {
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
        // Each of these refuses a metadata block that does not fit, and the
        // refusal is the export's error.
        let meta_err = |e: image::error::UnsupportedError| encode_err(path, e);
        match (ext.as_str(), &img.data) {
            ("png", data) => {
                let mut enc = image::codecs::png::PngEncoder::new(w);
                if let Some(icc) = &img.icc {
                    enc.set_icc_profile(icc.clone()).map_err(meta_err)?;
                }
                if let Some(block) = meta.exif_block() {
                    enc.set_exif_metadata(strip_exif_prefix(&block).to_vec())
                        .map_err(meta_err)?;
                }
                match data {
                    PixelData::U8(v) => enc.write_image(v, img.width, img.height, color.into()),
                    PixelData::U16(v) => {
                        // image's encoders take 16-bit samples as native-endian bytes
                        let bytes: Vec<u8> = v.iter().flat_map(|p| p.to_ne_bytes()).collect();
                        enc.write_image(&bytes, img.width, img.height, color.into())
                    }
                }
                .map_err(|e| encode_err(path, e))?
            }
            ("jpg" | "jpeg", PixelData::U8(v)) => {
                let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(w, 95);
                if let Some(((x, y), unit)) = meta.density.as_ref().and_then(Density::jfif) {
                    enc.set_pixel_density(PixelDensity {
                        density: (x, y),
                        unit: match unit {
                            DensityUnit::None => PixelDensityUnit::PixelAspectRatio,
                            DensityUnit::Inch => PixelDensityUnit::Inches,
                            DensityUnit::Cm => PixelDensityUnit::Centimeters,
                        },
                    });
                }
                if let Some(icc) = &img.icc {
                    enc.set_icc_profile(icc.clone()).map_err(meta_err)?;
                }
                if let Some(block) = exif_for_jpeg(path, meta)? {
                    enc.set_exif_metadata(block).map_err(meta_err)?;
                }
                enc.write_image(v, img.width, img.height, color.into())
                    .map_err(|e| encode_err(path, e))?
            }
            ("jpg" | "jpeg", PixelData::U16(_)) => {
                return Err(IoError::Unsupported("16-bit JPEG".to_string()))
            }
            _ => return Err(IoError::Unsupported(ext)),
        }
    }
    match ext.as_str() {
        "png" => add_png_chunks(raw, meta, path),
        _ => add_jpeg_xmp(raw, meta, path),
    }
}

/// Writes parts to the file, with no further copy of the picture in memory.
fn write_to_file(
    path: &Path,
    write: impl FnOnce(&mut std::io::BufWriter<File>) -> std::io::Result<u64>,
) -> Result<(), IoError> {
    let mut out = std::io::BufWriter::new(File::create(path).map_err(|e| encode_err(path, e))?);
    write(&mut out).map_err(|e| encode_err(path, e))?;
    std::io::Write::flush(&mut out).map_err(|e| encode_err(path, e))
}

/// Adds pixel density and XMP, which the image crate cannot write, ahead of
/// the picture data.
fn add_png_chunks(raw: Vec<u8>, meta: &Metadata, path: &Path) -> Result<(), IoError> {
    let phys = meta.density.as_ref().and_then(Density::png);
    if phys.is_none() && meta.xmp.is_none() {
        return std::fs::write(path, raw).map_err(|e| encode_err(path, e));
    }
    let mut png = Png::from_bytes(Bytes::from(raw)).map_err(|e| encode_err(path, e))?;
    let first_data = png
        .chunks()
        .iter()
        .position(|c| &c.kind() == b"IDAT")
        .ok_or_else(|| encode_err(path, "the encoded PNG has no picture data"))?;
    let mut chunks = Vec::new();
    if let Some((x, y, unit)) = phys {
        let mut body = x.to_be_bytes().to_vec();
        body.extend(y.to_be_bytes());
        body.push(unit);
        chunks.push(PngChunk::new(*b"pHYs", Bytes::from(body)));
    }
    if let Some(xmp) = &meta.xmp {
        // Keyword, no compression, no language, no translated keyword.
        let mut body = XMP_PNG_KEYWORD.to_vec();
        body.extend([0, 0, 0, 0, 0]);
        body.extend(xmp);
        chunks.push(PngChunk::new(*b"iTXt", Bytes::from(body)));
    }
    for (i, chunk) in chunks.into_iter().enumerate() {
        png.chunks_mut().insert(first_data + i, chunk);
    }
    write_to_file(path, |out| png.encoder().write_to(out))
}

/// Adds the XMP packet ahead of the frame header, after the other header
/// segments the encoder wrote.
fn add_jpeg_xmp(raw: Vec<u8>, meta: &Metadata, path: &Path) -> Result<(), IoError> {
    let Some(xmp) = &meta.xmp else {
        return std::fs::write(path, raw).map_err(|e| encode_err(path, e));
    };
    if XMP_JPEG_HEADER.len() + xmp.len() > MAX_JPEG_SEGMENT {
        return Err(encode_err(path, "the XMP packet is too large for a JPEG"));
    }
    let mut jpeg = Jpeg::from_bytes(Bytes::from(raw)).map_err(|e| encode_err(path, e))?;
    let at = jpeg
        .segments()
        .iter()
        .position(|s| !(0xe0..=0xef).contains(&s.marker()))
        .ok_or_else(|| encode_err(path, "the encoded JPEG has no picture data"))?;
    let mut body = XMP_JPEG_HEADER.to_vec();
    body.extend(xmp);
    jpeg.segments_mut()
        .insert(at, JpegSegment::new_with_contents(0xe1, Bytes::from(body)));
    write_to_file(path, |out| jpeg.encoder().write_to(out))
}
