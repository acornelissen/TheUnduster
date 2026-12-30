use crate::IoError;

#[derive(Debug, Clone, PartialEq)]
pub enum PixelData {
    U8(Vec<u8>),
    U16(Vec<u16>),
}

/// Pixels in native depth. f32 views are derived; native data is the
/// source of truth for the bit-exactness guarantee.
#[derive(Debug, Clone)]
pub struct ImageBuf {
    pub width: u32,
    pub height: u32,
    pub channels: u8, // 1 = grey, 3 = RGB
    pub data: PixelData,
    pub icc: Option<Vec<u8>>,
    pub exif: Option<Vec<u8>>,
}

impl ImageBuf {
    /// Checks that `data` holds exactly width * height * channels samples.
    /// Everything downstream indexes by those numbers, so every decoder must
    /// build its result here rather than with a struct literal.
    pub fn new(
        width: u32,
        height: u32,
        channels: u8,
        data: PixelData,
        icc: Option<Vec<u8>>,
        exif: Option<Vec<u8>>,
    ) -> Result<ImageBuf, IoError> {
        let len = match &data {
            PixelData::U8(v) => v.len(),
            PixelData::U16(v) => v.len(),
        };
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(channels as usize));
        if width == 0 || height == 0 || !matches!(channels, 1 | 3) || expected != Some(len) {
            return Err(IoError::InvalidBuffer(format!(
                "{len} samples for {width}x{height} with {channels} channels"
            )));
        }
        Ok(ImageBuf {
            width,
            height,
            channels,
            data,
            icc,
            exif,
        })
    }

    pub fn pixel_count(&self) -> usize {
        self.width as usize * self.height as usize * self.channels as usize
    }

    /// Interleaved f32 in [0, 1]. 255 or 65535 maps to 1.0.
    pub fn to_f32(&self) -> Vec<f32> {
        match &self.data {
            PixelData::U8(v) => v.iter().map(|&p| p as f32 / 255.0).collect(),
            PixelData::U16(v) => v.iter().map(|&p| p as f32 / 65535.0).collect(),
        }
    }
}
