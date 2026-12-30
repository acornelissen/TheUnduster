//! The preview's conversion from a scan's colour profile to sRGB.

use fd_io::{ImageBuf, PixelData};
use fd_tiles::Pyramid;
use moxcms::{curve_from_gamma, ColorProfile};

fn row(channels: u8, data: PixelData, icc: Option<Vec<u8>>) -> ImageBuf {
    let samples = match &data {
        PixelData::U8(v) => v.len(),
        PixelData::U16(v) => v.len(),
    };
    let width = (samples / channels as usize) as u32;
    ImageBuf::new(width, 1, channels, data, icc, None).unwrap()
}

fn shown(img: &ImageBuf) -> Vec<[u8; 3]> {
    let pyramid = Pyramid::build(img);
    pyramid.levels[0]
        .rgba
        .chunks_exact(4)
        .map(|p| {
            assert_eq!(p[3], 255);
            [p[0], p[1], p[2]]
        })
        .collect()
}

/// sRGB primaries without the gamma, as raw scanner files have.
fn linear() -> ColorProfile {
    let mut profile = ColorProfile::new_srgb();
    profile.cicp = None;
    let curve = Some(curve_from_gamma(1.0));
    profile.red_trc = curve.clone();
    profile.green_trc = curve.clone();
    profile.blue_trc = curve;
    profile
}

#[test]
fn colours_match_littlecms() {
    // References: transicc 5.1 (LittleCMS 2.20), relative colorimetric, from
    // these same profiles to its built-in sRGB.
    let colours: [[u16; 3]; 5] = [
        [10000, 30000, 50000],
        [40000, 25000, 12000],
        [2000, 1500, 1000],
        [20000, 20000, 20000],
        [65535, 65535, 65535],
    ];
    let check = |img: ImageBuf, expected: &[[f64; 3]]| {
        assert!(!Pyramid::build(&img).profile_ignored);
        for (got, want) in shown(&img).iter().zip(expected) {
            for c in 0..3 {
                assert!(
                    (got[c] as f64 - want[c]).abs() <= 1.0,
                    "{got:?}, LittleCMS has {want:?}"
                );
            }
        }
    };
    for (profile, expected) in [
        (
            ColorProfile::new_adobe_rgb(),
            [
                [0.0, 117.44, 198.47],
                [174.18, 97.22, 38.47],
                [1.82, 0.81, 0.31],
                [76.64, 76.65, 76.66],
                [255.0; 3],
            ],
        ),
        (
            ColorProfile::new_pro_photo_rgb(),
            [
                [0.0, 147.06, 214.53],
                [216.93, 98.34, 42.94],
                [9.30, 3.10, 1.44],
                [96.39, 96.39, 96.41],
                [255.0; 3],
            ],
        ),
        (
            linear(),
            [
                [108.93, 180.24, 226.35],
                [204.96, 166.03, 118.62],
                [48.83, 41.73, 33.07],
                [150.04, 150.04, 150.07],
                [255.0; 3],
            ],
        ),
    ] {
        let icc = profile.encode().unwrap();
        check(
            row(3, PixelData::U16(colours.concat()), Some(icc)),
            &expected,
        );
    }
    let grey = ColorProfile::new_gray_with_gamma(1.8).encode().unwrap();
    check(
        row(
            1,
            PixelData::U16(vec![0, 300, 5000, 30000, 65535]),
            Some(grey),
        ),
        &[[0.0; 3], [0.2; 3], [25.0; 3], [135.66; 3], [255.0; 3]],
    );
}

#[test]
fn an_srgb_scan_looks_the_same_with_and_without_its_profile() {
    let srgb = ColorProfile::new_srgb().encode().unwrap();
    let bytes: Vec<u8> = (0..=255).flat_map(|v| [v, 255 - v, v / 2]).collect();
    let untagged = shown(&row(3, PixelData::U8(bytes.clone()), None));
    assert_eq!(untagged.concat(), bytes, "no profile means sRGB, untouched");
    let tagged = shown(&row(3, PixelData::U8(bytes), Some(srgb)));
    assert_eq!(tagged, untagged);
}

#[test]
fn shadows_of_a_linear_scan_do_not_band() {
    // The darkest 1/256th of a linear scan holds the 13 darkest sRGB values.
    // Cut to 8 bits before the conversion, only 0 and 13 would be left.
    let shadows = PixelData::U16((0..=256).flat_map(|v| [v; 3]).collect());
    let mut reds: Vec<u8> = shown(&row(3, shadows, Some(linear().encode().unwrap())))
        .iter()
        .map(|p| p[0])
        .collect();
    reds.dedup();
    assert_eq!(reds, (0..=13).collect::<Vec<u8>>());
}

#[test]
fn a_profile_that_cannot_be_used_is_ignored_and_reported() {
    let samples: Vec<u8> = (0..=254).collect();
    let rgb = ColorProfile::new_adobe_rgb().encode().unwrap();
    let grey = ColorProfile::new_gray_with_gamma(1.8).encode().unwrap();
    let mut cmyk = rgb.clone();
    cmyk[16..20].copy_from_slice(b"CMYK");
    let mut huge = rgb.clone();
    huge.resize(5 * 1024 * 1024, 0);
    for (what, channels, icc) in [
        ("text", 3, b"not a profile".repeat(50)),
        ("header only", 3, rgb[..128].to_vec()),
        ("cut short", 3, rgb[..rgb.len() / 2].to_vec()),
        ("CMYK", 3, cmyk),
        ("over the size cap", 3, huge),
        ("grey profile on a colour scan", 3, grey),
        ("colour profile on a grey scan", 1, rgb),
    ] {
        let plain = row(channels, PixelData::U8(samples.clone()), None);
        let tagged = row(channels, PixelData::U8(samples.clone()), Some(icc));
        assert!(!Pyramid::build(&plain).profile_ignored);
        assert!(Pyramid::build(&tagged).profile_ignored, "{what}");
        assert_eq!(shown(&tagged), shown(&plain), "{what}");
    }
}

#[test]
fn an_empty_profile_is_no_profile() {
    let samples: Vec<u8> = (0..=254).collect();
    let plain = row(3, PixelData::U8(samples.clone()), None);
    let tagged = row(3, PixelData::U8(samples), Some(vec![]));
    assert!(!Pyramid::build(&tagged).profile_ignored);
    assert_eq!(shown(&tagged), shown(&plain));
}

#[test]
fn a_damaged_profile_never_stops_the_picture() {
    // Whatever each damaged profile turns into, the scan still opens.
    let samples: Vec<u16> = (0..300).map(|v| v * 218).collect();
    for (channels, profile) in [
        (3, ColorProfile::new_adobe_rgb()),
        (3, ColorProfile::new_srgb()),
        (1, ColorProfile::new_gray_with_gamma(2.2)),
    ] {
        let good = profile.encode().unwrap();
        for at in 0..good.len() {
            for value in [0, 0x7f, 0xff] {
                let mut icc = good.clone();
                icc[at] = value;
                let img = row(channels, PixelData::U16(samples.clone()), Some(icc));
                assert_eq!(shown(&img).len(), 300 / channels as usize);
            }
        }
    }
}
