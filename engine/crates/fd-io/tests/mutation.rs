//! Damages valid files in a repeatable way and checks that decode always
//! returns. Damaged pixels may still decode; a panic or a wrong-sized buffer
//! may not.

mod common;

use std::sync::Mutex;

use common::{Tiff, DEFLATE, LZW};
use fd_io::{decode, encode_with, read_metadata, ImageBuf, Metadata, PixelData};

/// Xorshift: the same damage on every run, so a failure can be repeated.
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

fn damaged(original: &[u8], rng: &mut Rng) -> Vec<u8> {
    let mut bytes = original.to_vec();
    if rng.below(8) == 0 {
        bytes.truncate(rng.below(bytes.len()));
        return bytes;
    }
    for _ in 0..1 + rng.below(4) {
        // Headers decide sizes and offsets, so half the damage goes there.
        let range = if rng.below(2) == 0 { 300 } else { bytes.len() };
        let at = rng.below(range.min(bytes.len()));
        // Whole-byte extremes find overflows, single bits find near misses.
        bytes[at] = match rng.below(4) {
            0 => 0,
            1 => 0xff,
            2 => rng.below(256) as u8,
            _ => bytes[at] ^ (1 << rng.below(8)),
        };
    }
    bytes
}

fn encoded(ext: &str, sixteen: bool) -> Vec<u8> {
    encoded_with(ext, sixteen, &Metadata::default())
}

fn encoded_with(ext: &str, sixteen: bool, meta: &Metadata) -> Vec<u8> {
    let n = 40 * 30 * 3;
    let data = if sixteen {
        PixelData::U16((0..n).map(|i| (i * 40503 % 65521) as u16).collect())
    } else {
        PixelData::U8((0..n).map(|i| (i * 7 % 251) as u8).collect())
    };
    let img = ImageBuf::new(40, 30, 3, data, Some(vec![7; 300]), None).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join(format!("out.{ext}"));
    encode_with(&path, &img, meta).unwrap();
    std::fs::read(&path).unwrap()
}

#[test]
fn damaged_files_never_panic() {
    let rgb = Tiff::rgb(37, 21, 16);
    let meta = Metadata {
        orientation: Some(6),
        text: vec![(271, "Scanner Maker".into()), (315, "A. Name".into())],
        xmp: Some(b"<x:xmpmeta/>".to_vec()),
        ..Metadata::default()
    };
    // A first directory with an orientation and a second with a thumbnail.
    let mut block = b"II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x06\0\0\0\x1a\0\0\0".to_vec();
    block.extend(
        b"\x02\0\x01\x02\x04\0\x01\0\0\0\x38\0\0\0\x02\x02\x04\0\x01\0\0\0\x28\0\0\0\0\0\0\0",
    );
    block.extend([0xaa; 40]);
    let with_thumbnail = Metadata {
        exif: Some(block),
        ..Metadata::default()
    };
    let files = [
        ("8-bit PNG", "png", encoded("png", false)),
        ("16-bit PNG", "png", encoded("png", true)),
        ("JPEG", "jpg", encoded("jpg", false)),
        ("raw TIFF", "tif", rgb.build()),
        (
            "LZW TIFF with predictor and infrared",
            "tif",
            Tiff {
                samples: 4,
                extra_samples: Some(vec![0]),
                compression: LZW,
                predictor: true,
                ..rgb.clone()
            }
            .build(),
        ),
        (
            "tiled big-endian Deflate TIFF",
            "tif",
            Tiff {
                tile: Some((16, 16)),
                compression: DEFLATE,
                big_endian: true,
                ..rgb.clone()
            }
            .build(),
        ),
        (
            "planar BigTIFF",
            "tif",
            Tiff {
                planar: true,
                big_tiff: true,
                compression: DEFLATE,
                ..rgb.clone()
            }
            .build(),
        ),
        ("grey TIFF", "tif", Tiff::gray(37, 21, 8).build()),
        (
            "PNG with metadata",
            "png",
            encoded_with("png", false, &meta),
        ),
        (
            "JPEG with metadata",
            "jpg",
            encoded_with("jpg", false, &meta),
        ),
        (
            "TIFF with metadata",
            "tif",
            encoded_with("tif", false, &meta),
        ),
        (
            "PNG with a thumbnail",
            "png",
            encoded_with("png", false, &with_thumbnail),
        ),
    ];

    // decode turns a panic into an error, so listen for them here instead.
    static PANICS: Mutex<Vec<String>> = Mutex::new(Vec::new());
    std::panic::set_hook(Box::new(|info| {
        PANICS.lock().unwrap().push(info.to_string());
    }));
    let dir = tempfile::tempdir().unwrap();
    let mut rng = Rng(0x5eed);
    let mut wrong = Vec::new();
    for (name, ext, original) in &files {
        let path = dir.path().join(format!("in.{ext}"));
        for case in 0..1_000 {
            std::fs::write(&path, damaged(original, &mut rng)).unwrap();
            // Any answer will do; a panic is caught below.
            let _ = read_metadata(&path);
            if let Ok(img) = decode(&path) {
                if common::samples_of(&img).len() != img.pixel_count() {
                    wrong.push(format!("{name}, case {case}: buffer size"));
                }
            }
        }
    }
    let _ = std::panic::take_hook();
    wrong.extend(PANICS.lock().unwrap().iter().cloned());
    wrong.sort();
    wrong.dedup();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
