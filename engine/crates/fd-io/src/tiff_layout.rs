//! How a TIFF stores its pixels, read from the tags before any pixel is
//! decoded. TIFF allows far more layouts than scanners write; the ones not
//! listed here are refused by name rather than handed to the decoder.

use std::io::{Read, Seek};

use tiff::decoder::Decoder;
use tiff::tags::Tag;
use tiff::TiffResult;

use crate::limits::{check_file_len, check_size};

/// Writers store a small image as one full tile, so a tile may be larger than
/// the image, but none is known to use tiles beyond this size.
const LARGEST_COMMON_TILE: u32 = 4096;

/// What a TIFF says about the fourth sample of its RGB pixels. `decode` drops
/// that sample either way.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtraSample {
    /// Not labelled, or labelled as unspecified. Scanners store infrared here.
    Unspecified,
    /// Labelled as transparency.
    Alpha,
}

pub(crate) struct Layout {
    pub width: u32,
    pub height: u32,
    /// Samples per pixel as stored, extra samples included.
    pub samples: u16,
    pub bits: u16,
    pub planar: bool,
    sample_format: u16,
    photometric: u16,
    compression: u16,
    predictor: u16,
    fill_order: u16,
    tile: Option<(u32, u32)>,
    extra_samples: Vec<u16>,
}

impl Layout {
    pub fn read<R: Read + Seek>(d: &mut Decoder<R>) -> TiffResult<Layout> {
        let (width, height) = d.dimensions()?;
        // The tiff crate has already refused files whose samples differ in
        // depth or format, so the first value speaks for all of them.
        let mut first = |tag, default| -> TiffResult<u16> {
            let values: Option<Vec<u16>> = d.find_tag_unsigned_vec(tag)?;
            Ok(values.and_then(|v| v.first().copied()).unwrap_or(default))
        };
        let samples = first(Tag::SamplesPerPixel, 1)?;
        let bits = first(Tag::BitsPerSample, 1)?;
        let planar = first(Tag::PlanarConfiguration, 1)? == 2;
        let sample_format = first(Tag::SampleFormat, 1)?;
        let photometric = first(Tag::PhotometricInterpretation, 0)?;
        let compression = first(Tag::Compression, 1)?;
        let predictor = first(Tag::Predictor, 1)?;
        let fill_order = first(Tag::FillOrder, 1)?;
        let tile = match (
            d.find_tag_unsigned(Tag::TileWidth)?,
            d.find_tag_unsigned(Tag::TileLength)?,
        ) {
            (Some(w), Some(h)) => Some((w, h)),
            _ => None,
        };
        let extra_samples = d.find_tag_unsigned_vec(Tag::ExtraSamples)?;
        Ok(Layout {
            width,
            height,
            samples,
            bits,
            planar,
            sample_format,
            photometric,
            compression,
            predictor,
            fill_order,
            tile,
            extra_samples: extra_samples.unwrap_or_default(),
        })
    }

    pub fn extra_sample(&self) -> Option<ExtraSample> {
        match (self.samples, self.extra_samples.first()) {
            (4, Some(1 | 2)) => Some(ExtraSample::Alpha),
            (4, _) => Some(ExtraSample::Unspecified),
            _ => None,
        }
    }

    /// Names the first thing about this file that decode does not support.
    pub fn check(&self, file_len: u64) -> Result<(), String> {
        let unsupported = |what| format!("unsupported TIFF layout: {what}");
        self.check_format().map_err(unsupported)?;
        let bits_per_pixel = u64::from(self.samples) * u64::from(self.bits);
        check_size(self.width, self.height, bits_per_pixel / 8)?;
        check_file_len(self.width, self.height, bits_per_pixel, file_len)?;
        self.check_tiles().map_err(unsupported)
    }

    /// The tiff crate allocates whole tile rows without a limit, and a tile
    /// has no reason to be larger than the image rounded up to the multiple
    /// of 16 that TIFF asks for.
    fn check_tiles(&self) -> Result<(), String> {
        let largest = |side: u32| side.next_multiple_of(16).max(LARGEST_COMMON_TILE);
        match self.tile {
            Some((w, h)) if w > largest(self.width) || h > largest(self.height) => {
                Err(format!("{w}x{h} tiles"))
            }
            _ => Ok(()),
        }
    }

    fn check_format(&self) -> Result<(), String> {
        let samples = self.samples;
        match (self.photometric, samples) {
            (0 | 1, 1) | (2, 3 | 4) => {}
            (0..=2, _) => return Err(format!("{samples} samples per pixel")),
            (3, _) => return Err("palette colours".into()),
            (5, _) => return Err("CMYK colours".into()),
            (6, _) => return Err("YCbCr colours".into()),
            (8..=10, _) => return Err("Lab colours".into()),
            (other, _) => return Err(format!("colour space {other}")),
        }
        // A missing tag is common and means the fourth sample is unlabelled.
        let labelled = self.extra_samples.len();
        if self.photometric == 2 && labelled != 0 && labelled != usize::from(samples) - 3 {
            return Err(format!(
                "ExtraSamples lists {labelled} of {samples} samples"
            ));
        }
        match self.sample_format {
            1 => {}
            2 => return Err("signed samples".into()),
            3 => return Err("floating-point samples".into()),
            other => return Err(format!("sample format {other}")),
        }
        if !matches!(self.bits, 8 | 16) {
            return Err(format!("{}-bit samples", self.bits));
        }
        match self.compression {
            // None, LZW, Deflate (new and old number), PackBits
            1 | 5 | 8 | 32946 | 32773 => {}
            // Each strip is a JPEG with a size and colour count of its own.
            // The tiff crate does not compare them with the tags, so a
            // mismatch would decode to wrong pixels without an error.
            6 | 7 => return Err("JPEG compression".into()),
            other => return Err(format!("compression method {other}")),
        }
        if !matches!(self.predictor, 1 | 2) {
            return Err(format!("predictor {}", self.predictor));
        }
        // The tag belongs to LZW and Deflate. Other readers ignore it on other
        // files, but the tiff crate undoes differences that were never taken.
        if self.predictor == 2 && matches!(self.compression, 1 | 32773) {
            return Err("a predictor without LZW or Deflate".into());
        }
        // The tiff crate ignores this tag and would return mirrored bytes.
        if self.fill_order != 1 {
            return Err("reversed bit order".into());
        }
        // The tiff crate panics on these.
        if self.planar && samples > 1 && self.tile.is_some() {
            return Err("tiles with separate colour planes".into());
        }
        Ok(())
    }
}
