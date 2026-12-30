use std::borrow::Cow;
use std::fs::File;
use std::io::{BufReader, Read, Seek, Write};
use std::path::Path;

use tiff::decoder::{Decoder, DecodingResult};
use tiff::encoder::{colortype, DirectoryEncoder, Rational, TiffEncoder, TiffKind, TiffValue};
use tiff::tags::{Tag, Type};
use tiff::{ColorType, TiffFormatError, TiffResult};

use crate::limits::MAX_DECODED_BYTES;
use crate::metadata::{DensityUnit, Metadata, ORIENTATION};
use crate::tiff_layout::{ExtraSample, Layout};
use crate::{decode_err, encode_err, ImageBuf, IoError, PixelData};

fn drop_alpha<T: Copy>(data: &[T]) -> Vec<T> {
    let mut out = Vec::with_capacity(data.len() / 4 * 3);
    for px in data.chunks_exact(4) {
        out.extend_from_slice(&px[..3]);
    }
    out
}

/// Reads the first three planes of a file that stores all red strips, then
/// all green, then all blue, into interleaved RGB. Later planes are extra
/// samples and stay unread.
fn read_planes<R: Read + Seek>(d: &mut Decoder<R>, layout: &Layout) -> TiffResult<PixelData> {
    let pixels = layout.width as usize * layout.height as usize;
    let mut out = match layout.bits {
        8 => PixelData::U8(vec![0; pixels * 3]),
        _ => PixelData::U16(vec![0; pixels * 3]),
    };
    let mut strip = 0;
    for plane in 0..3 {
        let mut done = 0;
        while done < pixels {
            let at = done * 3 + plane;
            done += match (&mut out, d.read_chunk(strip)?) {
                (PixelData::U8(out), DecodingResult::U8(v)) => spread(&mut out[at..], &v),
                (PixelData::U16(out), DecodingResult::U16(v)) => spread(&mut out[at..], &v),
                _ => return Err(TiffFormatError::InconsistentSizesEncountered.into()),
            };
            strip += 1;
        }
    }
    Ok(out)
}

/// Writes one plane's samples to every third slot; returns how many.
fn spread<T: Copy>(out: &mut [T], samples: &[T]) -> usize {
    for (slot, &v) in out.iter_mut().step_by(3).zip(samples) {
        *slot = v;
    }
    samples.len()
}

fn open(path: &Path) -> Result<(Decoder<BufReader<File>>, Layout), IoError> {
    let file = File::open(path).map_err(|e| decode_err(path, e))?;
    let file_len = file.metadata().map_err(|e| decode_err(path, e))?.len();
    let mut d = Decoder::new(BufReader::new(file)).map_err(|e| decode_err(path, e))?;
    let layout = Layout::read(&mut d).map_err(|e| decode_err(path, e))?;
    layout.check(file_len).map_err(|e| decode_err(path, e))?;
    Ok((d, layout))
}

pub fn extra_sample(path: &Path) -> Result<Option<ExtraSample>, IoError> {
    Ok(open(path)?.1.extra_sample())
}

pub fn decode(path: &Path) -> Result<ImageBuf, IoError> {
    let (mut d, layout) = open(path)?;
    let color = d.colortype().map_err(|e| decode_err(path, e))?;
    // The tiff crate may hand the ICC tag back as bytes or as a list of
    // unsigned values depending on how it was written; accept both.
    let icc = d
        .get_tag_u8_vec(tiff::tags::Tag::Unknown(34675))
        .ok()
        .or_else(|| {
            let value = d.get_tag(tiff::tags::Tag::Unknown(34675)).ok()?;
            match value {
                tiff::decoder::ifd::Value::List(vals) => vals
                    .into_iter()
                    .map(|v| v.into_u32().ok().map(|u| u as u8))
                    .collect::<Option<Vec<u8>>>(),
                other => other.into_u32().ok().map(|u| vec![u as u8]),
            }
        });
    // Scanner software often writes the whole image as ONE strip; a 100MP
    // 16-bit scan then needs a ~600MB decode buffer, far past the tiff
    // crate's defaults. Raised only now, because the tags above are read
    // under the same limit and never need this much.
    let mut limits = tiff::decoder::Limits::default();
    limits.decoding_buffer_size = MAX_DECODED_BYTES as usize;
    limits.intermediate_buffer_size = MAX_DECODED_BYTES as usize;
    let mut d = d.with_limits(limits);
    let (channels, data) = if layout.planar && layout.samples > 1 {
        (
            3,
            read_planes(&mut d, &layout).map_err(|e| decode_err(path, e))?,
        )
    } else {
        let result = d.read_image().map_err(|e| decode_err(path, e))?;
        match (color, result) {
            (ColorType::Gray(8), DecodingResult::U8(v)) => (1, PixelData::U8(v)),
            (ColorType::Gray(16), DecodingResult::U16(v)) => (1, PixelData::U16(v)),
            (ColorType::RGB(8), DecodingResult::U8(v)) => (3, PixelData::U8(v)),
            (ColorType::RGB(16), DecodingResult::U16(v)) => (3, PixelData::U16(v)),
            (ColorType::RGBA(8), DecodingResult::U8(v)) => (3, PixelData::U8(drop_alpha(&v))),
            (ColorType::RGBA(16), DecodingResult::U16(v)) => (3, PixelData::U16(drop_alpha(&v))),
            (c, _) => {
                return Err(decode_err(path, format!("unsupported TIFF layout: {c:?}")));
            }
        }
    };
    ImageBuf::new(layout.width, layout.height, channels, data, icc, None)
        .map_err(|e| decode_err(path, e))
}

/// Text as TIFF stores it, ended by a zero. The encoder refuses a `str` that
/// is not ASCII, which would lose names and copyright signs that the scan
/// itself holds as UTF-8.
struct Text<'a>(&'a str);

impl TiffValue for Text<'_> {
    const BYTE_LEN: u8 = 1;
    const FIELD_TYPE: Type = Type::ASCII;

    fn count(&self) -> usize {
        self.0.len() + 1
    }

    fn data(&self) -> Cow<'_, [u8]> {
        Cow::Owned([self.0.as_bytes(), &[0]].concat())
    }
}

/// Writes the allowlisted tags into the directory of the image being
/// encoded. Everything here has been checked on the way in, so a failure is
/// the encoder refusing and is the export's error.
fn write_meta_tags<W: Write + Seek, K: TiffKind>(
    dir: &mut DirectoryEncoder<'_, W, K>,
    meta: &Metadata,
) -> TiffResult<()> {
    if let Some(o) = meta.orientation {
        dir.write_tag(Tag::Unknown(ORIENTATION), u16::from(o))?;
    }
    if let Some(d) = &meta.density {
        let unit = match d.unit {
            DensityUnit::None => 1u16,
            DensityUnit::Inch => 2,
            DensityUnit::Cm => 3,
        };
        dir.write_tag(Tag::XResolution, Rational { n: d.x.n, d: d.x.d })?;
        dir.write_tag(Tag::YResolution, Rational { n: d.y.n, d: d.y.d })?;
        dir.write_tag(Tag::ResolutionUnit, unit)?;
    }
    for (tag, text) in &meta.text {
        dir.write_tag(Tag::Unknown(*tag), Text(text))?;
    }
    if let Some(xmp) = &meta.xmp {
        dir.write_tag(Tag::Unknown(700), xmp.as_slice())?;
    }
    if let Some(iptc) = &meta.iptc {
        dir.write_tag(Tag::Unknown(33723), iptc.as_slice())?;
    }
    Ok(())
}

fn write_image<C: colortype::ColorType>(
    t: &mut TiffEncoder<File>,
    path: &Path,
    img: &ImageBuf,
    data: &[C::Inner],
    meta: &Metadata,
) -> Result<(), IoError>
where
    [C::Inner]: tiff::encoder::TiffValue,
{
    let mut image = t
        .new_image::<C>(img.width, img.height)
        .map_err(|e| encode_err(path, e))?;
    if let Some(icc) = &img.icc {
        image
            .encoder()
            .write_tag(Tag::Unknown(34675), icc.as_slice())
            .map_err(|e| encode_err(path, e))?;
    }
    write_meta_tags(image.encoder(), meta).map_err(|e| encode_err(path, e))?;
    image.write_data(data).map_err(|e| encode_err(path, e))
}

pub fn encode(path: &Path, img: &ImageBuf, meta: &Metadata) -> Result<(), IoError> {
    let file = File::create(path).map_err(|e| encode_err(path, e))?;
    let mut t = TiffEncoder::new(file).map_err(|e| encode_err(path, e))?;
    match (img.channels, &img.data) {
        (1, PixelData::U8(v)) => write_image::<colortype::Gray8>(&mut t, path, img, v, meta),
        (1, PixelData::U16(v)) => write_image::<colortype::Gray16>(&mut t, path, img, v, meta),
        (3, PixelData::U8(v)) => write_image::<colortype::RGB8>(&mut t, path, img, v, meta),
        (3, PixelData::U16(v)) => write_image::<colortype::RGB16>(&mut t, path, img, v, meta),
        _ => Err(IoError::Unsupported(format!("{} channels", img.channels))),
    }
}

/// The allowlisted tags of a TIFF file's first directory.
pub fn read_metadata(path: &Path) -> Result<Metadata, IoError> {
    let file = File::open(path).map_err(|e| decode_err(path, e))?;
    let len = file.metadata().map_err(|e| decode_err(path, e))?.len();
    Ok(Metadata::from_tiff(&mut BufReader::new(file), len))
}
