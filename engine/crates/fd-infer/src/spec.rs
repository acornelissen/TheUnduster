//! What a detector file expects and returns. The file itself does not say, and
//! a wrong guess finds nothing without any error.

use fd_io::{ImageBuf, PixelData};

/// How to feed one particular detector and read its answer. The default is what
/// this repo's own training pipeline exports.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DetectorSpec {
    pub input: InputMapping,
    pub output: OutputKind,
    /// A pixel is part of a defect above this probability, unless the operator
    /// moves the slider.
    pub threshold: f32,
    /// Detections with less contrast than this, in standard deviations of the
    /// grain around them, are lowered to just below `threshold`: hidden at
    /// first, but one step of the slider away. Needs `FilmTransmission`, the
    /// only mapping that says which way dust stands out.
    pub min_contrast: Option<f32>,
}

impl Default for DetectorSpec {
    fn default() -> Self {
        DetectorSpec {
            input: InputMapping::Byte255,
            output: OutputKind::Logits,
            threshold: 0.5,
            min_contrast: None,
        }
    }
}

/// film-dust v8, fed scans that are not linear, which is what this app opens.
/// The numbers were tuned on public film pairs; training/README.md says how and
/// what they give.
pub const FILM_DUST: DetectorSpec = DetectorSpec {
    input: InputMapping::FilmTransmission { floor: 0.03 },
    output: OutputKind::Probability,
    threshold: 0.5,
    min_contrast: Some(2.5),
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum InputMapping {
    /// The scan's own values from 0 to 1 (a byte divided by 255), whichever way
    /// the dust stands out.
    Byte255,
    /// The light that passed the film, linear and with dust always dark, as
    /// film-dust was trained on: `floor + (1 - floor) * srgb_to_linear(v)`.
    /// The floor keeps the deepest tones away from 0, where the model takes
    /// clean blown-out areas for dust.
    FilmTransmission { floor: f32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputKind {
    Logits,
    /// The model ends in a sigmoid of its own.
    Probability,
}

/// How dust stands out from the picture. The wrong one finds nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dust {
    /// Lighter than the picture, as on a negative that was inverted.
    Light,
    /// Darker than the picture: a slide, or a negative as scanned.
    Dark,
}

impl InputMapping {
    /// What the model should see for every value a sample can have.
    pub(crate) fn table(self, img: &ImageBuf, dust: Dust) -> Vec<f32> {
        let max = match img.data {
            PixelData::U8(_) => u8::MAX as u32,
            PixelData::U16(_) => u16::MAX as u32,
        };
        match self {
            InputMapping::Byte255 => (0..=max).map(|v| v as f32 / max as f32).collect(),
            InputMapping::FilmTransmission { floor } => (0..=max)
                .map(|v| {
                    let v = v as f64 / max as f64;
                    let v = if dust == Dust::Light { 1.0 - v } else { v };
                    let floor = floor as f64;
                    (floor + (1.0 - floor) * srgb_to_linear(v)) as f32
                })
                .collect(),
        }
    }
}

fn srgb_to_linear(v: f64) -> f64 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(data: PixelData, dust: Dust) -> Vec<f32> {
        let img = ImageBuf::new(1, 1, 1, data, None, None).unwrap();
        InputMapping::FilmTransmission { floor: 0.03 }.table(&img, dust)
    }

    #[test]
    fn film_transmission_is_linear_light_above_the_floor() {
        let dark = table(PixelData::U8(vec![0]), Dust::Dark);
        assert_eq!(dark.len(), 256);
        assert!((dark[0] - 0.03).abs() < 1e-6);
        assert!((dark[255] - 1.0).abs() < 1e-6);
        // 128 is 0.2159 in linear light, by the sRGB standard's own formula.
        assert!((dark[128] - (0.03 + 0.97 * 0.21586)).abs() < 1e-5);
    }

    /// Light dust is made dark: that is the only dust the model knows.
    #[test]
    fn light_dust_is_turned_dark() {
        let dark = table(PixelData::U16(vec![0]), Dust::Dark);
        let light = table(PixelData::U16(vec![0]), Dust::Light);
        assert_eq!(dark.len(), 65536);
        assert!(light.windows(2).all(|p| p[0] >= p[1]));
        for v in [0, 1, 700, 32768, 65535] {
            assert!((light[v] - dark[65535 - v]).abs() < 1e-6, "{v}");
        }
    }

    /// The same picture gives the same input at either depth.
    #[test]
    fn eight_and_sixteen_bits_agree() {
        let eight = table(PixelData::U8(vec![0]), Dust::Light);
        let sixteen = table(PixelData::U16(vec![0]), Dust::Light);
        for v in 0..256 {
            assert!((eight[v] - sixteen[v * 257]).abs() < 1e-6, "{v}");
        }
    }
}
