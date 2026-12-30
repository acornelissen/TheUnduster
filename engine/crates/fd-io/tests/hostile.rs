//! Opening a folder decodes every file in it, so a damaged or hostile file
//! must come back as an error with a reason.

mod common;

use common::{decode_bytes, Tiff};
use fd_io::{decode, encode, ImageBuf, PixelData};

/// The decode error text; panics when the file was accepted.
fn refusal(ext: &str, bytes: &[u8]) -> String {
    match decode_bytes(ext, bytes) {
        Ok(img) => panic!("decoded as {}x{}", img.width, img.height),
        Err(e) => e.to_string(),
    }
}

/// A small valid PNG or JPEG with a metadata block, as this crate writes it.
fn encoded(ext: &str) -> Vec<u8> {
    let (w, h) = (40u32, 30u32);
    let data = (0..w * h * 3).map(|i| (i * 7 % 251) as u8).collect();
    let icc = Some(vec![7; 300]);
    let img = ImageBuf::new(w, h, 3, PixelData::U8(data), icc, None).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join(format!("out.{ext}"));
    encode(&path, &img).unwrap();
    std::fs::read(&path).unwrap()
}

#[test]
fn pixel_buffer_must_match_its_dimensions() {
    let new = |w, h, ch, len| ImageBuf::new(w, h, ch, PixelData::U8(vec![0; len]), None, None);
    assert!(new(4, 2, 3, 24).is_ok());
    assert!(new(4, 2, 1, 8).is_ok());
    assert!(new(4, 2, 3, 8).is_err(), "one plane of three");
    assert!(new(4, 2, 3, 25).is_err());
    assert!(new(4, 2, 4, 32).is_err(), "only grey and RGB exist");
    assert!(new(0, 2, 3, 0).is_err());
    assert!(new(u32::MAX, u32::MAX, 3, 24).is_err());
}

#[test]
fn png_claiming_a_huge_size_is_refused_before_decoding() {
    let reason = refusal("png", &common::png(100_000, 100_000, &[0; 64]));
    assert!(reason.contains("100000x100000 is too large"), "{reason}");
}

#[test]
fn tiff_claiming_a_huge_size_is_refused_before_decoding() {
    let mut file = Tiff::rgb(8, 8, 8);
    file.rows_per_strip = 100_000;
    file.tags = vec![(256, vec![100_000]), (257, vec![100_000])];
    let reason = refusal("tif", &file.build());
    assert!(reason.contains("100000x100000 is too large"), "{reason}");
}

#[test]
fn jpeg_file_of_absurd_length_is_not_loaded_into_memory() {
    // Sparse, so it costs no disk. The JPEG decoder reads the whole file
    // into memory before it looks at anything.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("in.jpg");
    std::fs::write(&path, [0xff, 0xd8, 0xff, 0xe0]).unwrap();
    let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
    file.set_len(3 << 30).unwrap();
    let reason = decode(&path).unwrap_err().to_string();
    assert!(reason.contains("file is too large"), "{reason}");
}

#[test]
fn truncated_files_are_refused() {
    let tiff = |compression| {
        Tiff {
            compression,
            ..Tiff::rgb(40, 30, 16)
        }
        .build()
    };
    let mut accepted = Vec::new();
    for (name, ext, bytes) in [
        ("png", "png", encoded("png")),
        ("jpeg", "jpg", encoded("jpg")),
        ("raw tiff", "tif", tiff(common::NONE)),
        ("lzw tiff", "tif", tiff(common::LZW)),
        ("deflate tiff", "tif", tiff(common::DEFLATE)),
    ] {
        assert!(decode_bytes(ext, &bytes).is_ok(), "{name}");
        for tenths in 0..10 {
            let cut = &bytes[..bytes.len() * tenths / 10];
            if decode_bytes(ext, cut).is_ok() {
                accepted.push(format!("{name} cut at {tenths}/10"));
            }
        }
    }
    assert!(accepted.is_empty(), "{accepted:?}");
}

#[test]
fn a_jpeg_with_stray_bytes_between_segments_still_opens() {
    // Some writers leave padding there, and decoders skip it.
    let clean = encoded("jpg");
    let frame = clean.windows(2).position(|m| m == [0xff, 0xc0]).unwrap();
    for stray in [&[0, 0, 0][..], &[0xff, 0xff], &[0xff, 0]] {
        let padded = [&clean[..frame], stray, &clean[frame..]].concat();
        let img = decode_bytes("jpg", &padded).unwrap();
        assert_eq!(img.data, decode_bytes("jpg", &clean).unwrap().data);
    }
}

#[test]
fn a_small_file_claiming_a_big_image_is_refused() {
    // All three are within the size limits. The JPEG decoder would paint the
    // missing 289 megapixels grey and report success.
    let side = 17_000u32;
    let mut jpeg = encoded("jpg");
    let frame = jpeg.windows(2).position(|m| m == [0xff, 0xc0]).unwrap();
    let short_side = (side as u16).to_be_bytes();
    jpeg[frame + 5..frame + 9].copy_from_slice(&[short_side, short_side].concat());
    let mut tiff = Tiff::rgb(8, 8, 8);
    tiff.rows_per_strip = side;
    tiff.tags = vec![(256, vec![side.into()]), (257, vec![side.into()])];

    for (ext, bytes) in [
        ("jpg", jpeg),
        ("png", common::png(side, side, &[0; 64])),
        ("tif", tiff.build()),
    ] {
        let reason = refusal(ext, &bytes);
        assert!(reason.contains("cannot hold 17000x17000"), "{reason}");
    }
}

#[test]
fn blank_frames_that_compress_extremely_well_still_open() {
    let (w, h) = (3000u32, 2000u32);
    for compression in [common::LZW, common::DEFLATE, common::PACKBITS] {
        let file = Tiff {
            compression,
            rows_per_strip: h,
            ..Tiff::rgb(w, h, 16)
        };
        let blank = vec![0; (w * h * 3) as usize];
        decode_bytes("tif", &file.build_with(&blank)).unwrap();
    }
    let scanlines = vec![0; ((w * 3 + 1) * h) as usize];
    decode_bytes("png", &common::png(w, h, &scanlines)).unwrap();
    let blank = PixelData::U8(vec![0; (w * h * 3) as usize]);
    let img = ImageBuf::new(w, h, 3, blank, None, None).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("blank.jpg");
    encode(&path, &img).unwrap();
    decode(&path).unwrap();
}

#[test]
fn a_blank_png_with_packed_pixels_still_opens() {
    // Eight pixels to a byte before compression, so 24 times fewer bytes than
    // the RGB the decoder expands a palette to. 0 = grey, 3 = palette.
    let (w, h) = (4000u32, 4000u32);
    let scanlines = vec![0; ((w / 8 + 1) * h) as usize];
    for (colour_type, channels) in [(0, 1), (3, 3)] {
        let file = common::png_of(1, colour_type, w, h, &scanlines);
        let img = decode_bytes("png", &file).unwrap();
        assert_eq!((img.width, img.height, img.channels), (w, h, channels));
    }
}

#[test]
fn a_panic_inside_a_decoder_becomes_an_error() {
    // The tiff crate multiplies these strip and plane counts in u32, which
    // panics on overflow in debug builds.
    let mut file = Tiff::rgb(8, 8, 8);
    file.planar = true;
    file.tags = vec![
        (257, vec![u32::MAX.into()]),
        (258, vec![8]),
        (277, vec![65_535]),
        (278, vec![1]),
    ];
    refusal("tif", &file.build());
}
