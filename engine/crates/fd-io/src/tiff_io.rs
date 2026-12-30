use std::fs::File;
use std::io::{BufReader, Read, Seek};
use std::path::Path;

use tiff::decoder::{Decoder, DecodingResult};
use tiff::encoder::{colortype, TiffEncoder};
use tiff::{ColorType, TiffFormatError, TiffResult};

use crate::limits::MAX_DECODED_BYTES;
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

fn write_with_icc<C: colortype::ColorType>(
    t: &mut TiffEncoder<File>,
    path: &Path,
    w: u32,
    h: u32,
    data: &[C::Inner],
    icc: Option<&[u8]>,
) -> Result<(), IoError>
where
    [C::Inner]: tiff::encoder::TiffValue,
{
    let mut image = t.new_image::<C>(w, h).map_err(|e| encode_err(path, e))?;
    if let Some(icc) = icc {
        image
            .encoder()
            .write_tag(tiff::tags::Tag::Unknown(34675), icc)
            .map_err(|e| encode_err(path, e))?;
    }
    image.write_data(data).map_err(|e| encode_err(path, e))
}

pub fn encode(path: &Path, img: &ImageBuf) -> Result<(), IoError> {
    let file = File::create(path).map_err(|e| encode_err(path, e))?;
    let mut t = TiffEncoder::new(file).map_err(|e| encode_err(path, e))?;
    let (w, h) = (img.width, img.height);
    let icc = img.icc.as_deref();
    match (img.channels, &img.data) {
        (1, PixelData::U8(v)) => write_with_icc::<colortype::Gray8>(&mut t, path, w, h, v, icc),
        (1, PixelData::U16(v)) => write_with_icc::<colortype::Gray16>(&mut t, path, w, h, v, icc),
        (3, PixelData::U8(v)) => write_with_icc::<colortype::RGB8>(&mut t, path, w, h, v, icc),
        (3, PixelData::U16(v)) => write_with_icc::<colortype::RGB16>(&mut t, path, w, h, v, icc),
        _ => Err(IoError::Unsupported(format!("{} channels", img.channels))),
    }
}
