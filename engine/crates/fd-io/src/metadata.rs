//! The metadata an export carries over from its source: an allowlist, read
//! with every value checked, because the source is untrusted. A tag that
//! fails a check is dropped and the rest are kept. Pixel layout tags, offsets
//! and Photoshop resources (34377) are never on the list, so they cannot be
//! copied by accident.
//!
//! Not carried: the EXIF sub-IFD and GPS directory of a TIFF source. The tiff
//! crate 0.9.1 encoder cannot write a directory that another tag points to.
//! JPEG and PNG sources keep their EXIF block, but for the thumbnail in it.

use std::io::{Cursor, Read, Seek};
use std::ops::Range;

use crate::ifd::Ifd;

pub(crate) const ORIENTATION: u16 = 274;
const X_RESOLUTION: u16 = 282;
const Y_RESOLUTION: u16 = 283;
const RESOLUTION_UNIT: u16 = 296;
const XMP: u16 = 700;
const IPTC: u16 = 33723;

/// Tags holding one line or paragraph of text, in the order written.
pub(crate) const TEXT_TAGS: [u16; 7] = [270, 271, 272, 305, 306, 315, 33432];
const DATE_TIME: u16 = 306;

/// One text tag, such as the camera model. Real values are far shorter.
const MAX_TEXT: usize = 4096;
/// An XMP packet. Editors pad them, so they can be large.
pub(crate) const MAX_XMP: usize = 1024 * 1024;
const MAX_IPTC: usize = 256 * 1024;
/// An EXIF block as read, to find the tags in it.
pub(crate) const MAX_EXIF_READ: usize = 1024 * 1024;
/// An EXIF block as kept: what fits in one JPEG segment after its header.
pub(crate) const MAX_EXIF: usize = 65_527;
/// Everything together, so that a file cannot make every export huge.
const MAX_TOTAL: usize = 1280 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rational {
    pub n: u32,
    pub d: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DensityUnit {
    /// Only the ratio between the two values means anything.
    None,
    Inch,
    Cm,
}

/// Pixels per unit, as a TIFF states it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Density {
    pub x: Rational,
    pub y: Rational,
    pub unit: DensityUnit,
}

impl Density {
    fn per_unit(r: Rational) -> f64 {
        f64::from(r.n) / f64::from(r.d)
    }

    /// Whole pixels per metre as PNG stores them, with the unit byte. None
    /// when the value cannot be written.
    pub(crate) fn png(&self) -> Option<(u32, u32, u8)> {
        let scale = match self.unit {
            DensityUnit::None => 1.0,
            DensityUnit::Cm => 100.0,
            DensityUnit::Inch => 1.0 / 0.0254,
        };
        let to = |r| {
            let v = (Self::per_unit(r) * scale).round();
            (1.0..=f64::from(u32::MAX)).contains(&v).then_some(v as u32)
        };
        let unit = u8::from(self.unit != DensityUnit::None);
        Some((to(self.x)?, to(self.y)?, unit))
    }

    /// Whole pixels per unit as JFIF stores them. None when the value cannot
    /// be written.
    pub(crate) fn jfif(&self) -> Option<((u16, u16), DensityUnit)> {
        let to = |r| {
            let v = Self::per_unit(r).round();
            (1.0..=f64::from(u16::MAX)).contains(&v).then_some(v as u16)
        };
        Some(((to(self.x)?, to(self.y)?), self.unit))
    }
}

/// What an export may carry from its source. Built by `read_metadata`; the
/// ICC profile travels in the `ImageBuf` itself.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Metadata {
    /// 1 to 8, as in the TIFF and EXIF tag. Pixels are never rotated, so a
    /// viewer applies this and an export carries it.
    pub orientation: Option<u8>,
    pub density: Option<Density>,
    /// Text by tag number: description, make, model, software,
    /// date and time, artist, copyright.
    pub text: Vec<(u16, String)>,
    /// The EXIF block of a JPEG or PNG source, without the "Exif\0\0" prefix
    /// and without its thumbnail.
    pub exif: Option<Vec<u8>>,
    pub xmp: Option<Vec<u8>>,
    pub iptc: Option<Vec<u8>>,
}

impl Metadata {
    /// What `encode` carries: the EXIF block of the buffer, as given.
    pub fn from_image(img: &crate::ImageBuf) -> Metadata {
        // Over this size the block would not be found again in the file.
        let block = img.exif.as_deref().filter(|b| b.len() <= MAX_EXIF_READ);
        let Some(block) = block else {
            return Metadata::default();
        };
        let block = strip_exif_prefix(block);
        let readable = Ifd::open(&mut Cursor::new(block), block.len() as u64, &[]).is_some();
        Metadata {
            exif: if readable {
                without_thumbnail(block)
            } else {
                Some(block.to_vec())
            },
            ..Metadata::from_exif_block(block)
        }
    }

    /// The tags of an EXIF block or the first directory of a TIFF file.
    pub(crate) fn from_ifd<R: Read + Seek>(ifd: &mut Ifd<R>) -> Metadata {
        let mut m = Metadata {
            orientation: ifd
                .short(ORIENTATION)
                .filter(|o| (1..=8).contains(o))
                .map(|o| o as u8),
            ..Metadata::default()
        };
        m.density = density_of(ifd);
        for tag in TEXT_TAGS {
            let Some(raw) = ifd.ascii(tag, MAX_TEXT) else {
                continue;
            };
            let text = clean_text(&raw);
            if !text.is_empty() && (tag != DATE_TIME || is_date_time(&text)) {
                m.text.push((tag, text));
            }
        }
        m
    }

    /// The tags and blocks of a TIFF file's first directory.
    pub(crate) fn from_tiff<R: Read + Seek>(reader: &mut R, len: u64) -> Metadata {
        let mut want = block_tags();
        want.extend([XMP, IPTC]);
        let Some(mut ifd) = Ifd::open(reader, len, &want) else {
            return Metadata::default();
        };
        let mut m = Metadata::from_ifd(&mut ifd);
        m.xmp = ifd.bytes(XMP, MAX_XMP, false);
        m.iptc = ifd.bytes(IPTC, MAX_IPTC, true);
        m.limit_total();
        m
    }

    /// Keeps the tags and the EXIF block of a JPEG or PNG source. The block
    /// itself is kept only if one JPEG segment can hold it; the tags are
    /// kept either way.
    pub(crate) fn from_exif_block(block: &[u8]) -> Metadata {
        let block = strip_exif_prefix(block);
        let mut reader = Cursor::new(block);
        let mut m = match Ifd::open(&mut reader, block.len() as u64, &block_tags()) {
            Some(mut ifd) => Metadata::from_ifd(&mut ifd),
            None => return Metadata::default(),
        };
        if block.len() <= MAX_EXIF {
            m.exif = without_thumbnail(block);
        }
        m
    }

    /// Fills what `other` knows and this does not.
    pub(crate) fn fill_from(&mut self, other: Metadata) {
        self.orientation = self.orientation.or(other.orientation);
        self.density = self.density.or(other.density);
        if self.text.is_empty() {
            self.text = other.text;
        }
        self.exif = self.exif.take().or(other.exif);
        self.xmp = self.xmp.take().or(other.xmp);
        self.iptc = self.iptc.take().or(other.iptc);
        self.limit_total();
    }

    /// Drops blocks, biggest source of bloat first, until the total fits.
    pub(crate) fn limit_total(&mut self) {
        let size = |m: &Metadata| {
            let blob = |b: &Option<Vec<u8>>| b.as_ref().map_or(0, Vec::len);
            blob(&m.exif)
                + blob(&m.xmp)
                + blob(&m.iptc)
                + m.text.iter().map(|(_, t)| t.len()).sum::<usize>()
        };
        if size(self) > MAX_TOTAL {
            self.iptc = None;
        }
        if size(self) > MAX_TOTAL {
            self.xmp = None;
        }
        if size(self) > MAX_TOTAL {
            self.exif = None;
        }
    }

    /// The EXIF block to write into a JPEG or PNG: the source's own, or one
    /// built from the tags when the source was a TIFF.
    pub(crate) fn exif_block(&self) -> Option<Vec<u8>> {
        if let Some(block) = &self.exif {
            return Some(block.clone());
        }
        let mut tags: Vec<(u16, u16, Vec<u8>, u32)> = Vec::new(); // tag, type, bytes, count
        let short = |v: u16| (3, v.to_le_bytes().to_vec(), 1);
        let rational = |r: Rational| {
            let mut b = r.n.to_le_bytes().to_vec();
            b.extend(r.d.to_le_bytes());
            (5, b, 1)
        };
        if let Some(o) = self.orientation {
            let (kind, bytes, count) = short(o.into());
            tags.push((ORIENTATION, kind, bytes, count));
        }
        if let Some(d) = &self.density {
            let unit = match d.unit {
                DensityUnit::None => 1,
                DensityUnit::Inch => 2,
                DensityUnit::Cm => 3,
            };
            for (tag, (kind, bytes, count)) in [
                (X_RESOLUTION, rational(d.x)),
                (Y_RESOLUTION, rational(d.y)),
                (RESOLUTION_UNIT, short(unit)),
            ] {
                tags.push((tag, kind, bytes, count));
            }
        }
        for (tag, text) in &self.text {
            let mut bytes = text.as_bytes().to_vec();
            bytes.push(0);
            let count = bytes.len() as u32;
            tags.push((*tag, 2, bytes, count));
        }
        if tags.is_empty() {
            return None;
        }
        tags.sort_by_key(|t| t.0);

        let mut out = b"II*\0\x08\0\0\0".to_vec();
        out.extend((tags.len() as u16).to_le_bytes());
        let mut data_at = 8 + 2 + tags.len() * 12 + 4;
        let mut data = Vec::new();
        for (tag, kind, bytes, count) in &tags {
            out.extend(tag.to_le_bytes());
            out.extend(kind.to_le_bytes());
            out.extend(count.to_le_bytes());
            if bytes.len() <= 4 {
                out.extend(bytes);
                out.extend(std::iter::repeat_n(0, 4 - bytes.len()));
            } else {
                out.extend((data_at as u32).to_le_bytes());
                data.extend(bytes);
                if bytes.len() % 2 == 1 {
                    data.push(0);
                }
                data_at = 8 + 2 + tags.len() * 12 + 4 + data.len();
            }
        }
        out.extend([0; 4]); // no next directory
        out.extend(data);
        Some(out)
    }
}

/// The tags `Metadata::from_ifd` reads.
fn block_tags() -> Vec<u16> {
    let mut tags = vec![ORIENTATION, X_RESOLUTION, Y_RESOLUTION, RESOLUTION_UNIT];
    tags.extend(TEXT_TAGS);
    tags
}

pub(crate) fn strip_exif_prefix(block: &[u8]) -> &[u8] {
    block.strip_prefix(b"Exif\0\0").unwrap_or(block)
}

/// `block` without its thumbnail, which shows the picture before healing. The
/// second directory describes the thumbnail and nothing else, so the link to
/// it is cut and the thumbnail's bytes are cleared. Nothing moves: camera
/// makers store offsets in ways only they know.
///
/// None when that cannot be done, which a real block never causes: the block
/// is not a TIFF structure, or it says its thumbnail is where its tags are.
fn without_thumbnail(block: &[u8]) -> Option<Vec<u8>> {
    // Offset and length: of a JPEG, and of an uncompressed picture.
    const PLACES: [(u16, u16); 2] = [(513, 514), (273, 279)];
    let mut reader = Cursor::new(block);
    let mut ifd = Ifd::open(&mut reader, block.len() as u64, &[])?;
    let mut out = block.to_vec();
    let Some((directory, link)) = ifd.place() else {
        return Some(out); // ends right after its only directory
    };
    out[link].fill(0);
    if ifd
        .follow_link(&PLACES.map(|(at, len)| [at, len]).concat())
        .is_none()
    {
        return Some(out);
    }
    for (at, len) in PLACES {
        let (Some(at), Some(len)) = (ifd.number(at), ifd.number(len)) else {
            continue;
        };
        let place = at as usize..(at + len) as usize;
        let Some(thumbnail) = out.get_mut(place.clone()) else {
            continue; // points outside the block
        };
        let over = |r: &Range<usize>| place.start < r.end && r.start < place.end;
        if over(&(0..8)) || over(&directory) {
            return None;
        }
        thumbnail.fill(0);
    }
    let tags = |block: &[u8]| {
        let ifd = &mut Cursor::new(block);
        Ifd::open(ifd, block.len() as u64, &block_tags())
            .map(|mut ifd| Metadata::from_ifd(&mut ifd))
    };
    (tags(&out) == tags(block)).then_some(out)
}

fn density_of<R: Read + Seek>(ifd: &mut Ifd<R>) -> Option<Density> {
    let rational = |r: Option<(u32, u32)>| r.map(|(n, d)| Rational { n, d });
    let x = rational(ifd.rational(X_RESOLUTION));
    let y = rational(ifd.rational(Y_RESOLUTION));
    // A missing unit means inches. 1 means no unit, 3 centimetres; anything
    // else is not a unit.
    let unit = match ifd.short(RESOLUTION_UNIT).unwrap_or(2) {
        1 => DensityUnit::None,
        2 => DensityUnit::Inch,
        3 => DensityUnit::Cm,
        _ => return None,
    };
    let (x, y) = (x.or(y)?, y.or(x)?);
    // 1 by 1 with no unit is what encoders write when they have nothing to say.
    let unstated = Rational { n: 1, d: 1 };
    if unit == DensityUnit::None && x == unstated && y == unstated {
        return None;
    }
    Some(Density { x, y, unit })
}

/// Printable text and line breaks. The tags are ASCII by the letter, but
/// names and copyright signs are in there anyway: as UTF-8, or one byte per
/// character in files from older software.
fn clean_text(raw: &[u8]) -> String {
    let text = match std::str::from_utf8(raw) {
        Ok(text) => text.to_string(),
        Err(_) => raw.iter().map(|&b| char::from(b)).collect(),
    };
    text.chars()
        .filter(|c| !c.is_control() || matches!(c, '\n' | '\t'))
        .collect::<String>()
        .trim()
        .to_string()
}

/// "YYYY:MM:DD HH:MM:SS", as EXIF and TIFF define it.
fn is_date_time(text: &str) -> bool {
    text.len() == 19
        && text.bytes().enumerate().all(|(i, b)| match i {
            4 | 7 => b == b':',
            10 => b == b' ',
            13 | 16 => b == b':',
            _ => b.is_ascii_digit(),
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_built_exif_block_reads_back() {
        let m = Metadata {
            orientation: Some(6),
            density: Some(Density {
                x: Rational { n: 300, d: 1 },
                y: Rational { n: 300, d: 1 },
                unit: DensityUnit::Inch,
            }),
            text: vec![(271, "Maker".into()), (272, "Model number 1".into())],
            ..Metadata::default()
        };
        let block = m.exif_block().unwrap();
        let back = Metadata::from_exif_block(&block);
        assert_eq!(back.orientation, m.orientation);
        assert_eq!(back.density, m.density);
        assert_eq!(back.text, m.text);
    }

    #[test]
    fn density_converts_between_units() {
        let d = Density {
            x: Rational { n: 300, d: 1 },
            y: Rational { n: 300, d: 1 },
            unit: DensityUnit::Inch,
        };
        assert_eq!(d.png(), Some((11811, 11811, 1)));
        let zero = Density {
            x: Rational { n: 1, d: u32::MAX },
            ..d
        };
        assert_eq!(zero.png(), None);
        assert_eq!(zero.jfif(), None);
    }

    #[test]
    fn dates_must_have_the_exif_shape() {
        assert!(is_date_time("2024:05:06 07:08:09"));
        assert!(!is_date_time("2024-05-06 07:08:09"));
        assert!(!is_date_time("yesterday"));
    }
}
