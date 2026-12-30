//! Metadata an export carries from its scan: orientation, resolution, text,
//! EXIF, XMP, IPTC. The scan is untrusted, so files with hostile tags must
//! cost nothing and lose only the bad tags.

use fd_io::{
    decode, encode, encode_with, probe_orientation, read_metadata, Density, DensityUnit,
    ExportFormat, ImageBuf, Metadata, PixelData, Rational,
};
use std::path::Path;

fn pattern(w: u32, h: u32, channels: u8, depth: u8) -> ImageBuf {
    let n = (w * h * channels as u32) as usize;
    let data = if depth == 8 {
        PixelData::U8((0..n).map(|i| (i * 7 % 251) as u8).collect())
    } else {
        PixelData::U16((0..n).map(|i| (i * 40503 % 65521) as u16).collect())
    };
    ImageBuf::new(w, h, channels, data, None, None).unwrap()
}

fn full_metadata() -> Metadata {
    Metadata {
        orientation: Some(6),
        density: Some(Density {
            x: Rational { n: 300, d: 1 },
            y: Rational { n: 300, d: 1 },
            unit: DensityUnit::Inch,
        }),
        text: vec![
            (270, "A scan of a field".into()),
            (271, "Scanner Maker".into()),
            (272, "Model 9000".into()),
            (305, "Unduster test".into()),
            (306, "2024:05:06 07:08:09".into()),
            (315, "A. Photographer".into()),
            (33432, "Copyright 2024".into()),
        ],
        exif: None,
        xmp: Some(b"<x:xmpmeta>packet</x:xmpmeta>".to_vec()),
        iptc: None,
    }
}

fn dpi(d: &Density) -> f64 {
    let per_unit = f64::from(d.x.n) / f64::from(d.x.d);
    match d.unit {
        DensityUnit::Inch => per_unit,
        DensityUnit::Cm => per_unit * 2.54,
        DensityUnit::None => panic!("no unit"),
    }
}

#[test]
fn tiff_carries_every_allowlisted_tag_at_every_depth() {
    let dir = tempfile::tempdir().unwrap();
    let mut meta = full_metadata();
    meta.iptc = Some(vec![0x1c, 2, 0, 0, 2, 0, 2]);
    for (channels, depth) in [(1, 8), (1, 16), (3, 8), (3, 16)] {
        let path = dir.path().join(format!("c{channels}d{depth}.tif"));
        let mut img = pattern(9, 7, channels, depth);
        img.icc = Some(vec![5; 200]);
        encode_with(&path, &img, &meta).unwrap();
        assert_eq!(
            read_metadata(&path).unwrap(),
            meta,
            "{channels}ch {depth}-bit"
        );
        let back = decode(&path).unwrap();
        assert_eq!(back.data, img.data);
        assert_eq!(back.icc, img.icc);
    }
}

#[test]
fn png_carries_orientation_text_density_and_xmp_at_every_depth() {
    let dir = tempfile::tempdir().unwrap();
    let meta = full_metadata();
    for (channels, depth) in [(1, 8), (1, 16), (3, 8), (3, 16)] {
        let path = dir.path().join(format!("c{channels}d{depth}.png"));
        let mut img = pattern(9, 7, channels, depth);
        img.icc = Some(vec![5; 200]);
        encode_with(&path, &img, &meta).unwrap();
        let back = read_metadata(&path).unwrap();
        assert_eq!(back.orientation, Some(6));
        assert_eq!(back.text, meta.text);
        assert_eq!(back.xmp, meta.xmp);
        assert!((dpi(&back.density.unwrap()) - 300.0).abs() < 0.5);
        let decoded = decode(&path).unwrap();
        assert_eq!(decoded.data, img.data);
        assert_eq!(decoded.icc, img.icc);
    }
}

#[test]
fn jpeg_carries_the_same_and_puts_it_before_the_frame_header() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.jpg");
    let meta = full_metadata();
    let mut img = pattern(16, 16, 3, 8);
    img.icc = Some(vec![5; 200]);
    encode_with(&path, &img, &meta).unwrap();
    let back = read_metadata(&path).unwrap();
    assert_eq!(back.orientation, Some(6));
    assert_eq!(back.text, meta.text);
    assert_eq!(back.xmp, meta.xmp);
    assert_eq!(back.density, meta.density);
    assert_eq!(decode(&path).unwrap().icc, img.icc);

    let bytes = std::fs::read(&path).unwrap();
    let at = |needle: &[u8]| {
        bytes
            .windows(needle.len())
            .position(|w| w == needle)
            .unwrap()
    };
    let frame = at(&[0xff, 0xc0]);
    assert!(at(b"http://ns.adobe.com/xap/1.0/") < frame);
    assert!(at(b"Exif\0\0") < frame);
    assert!(at(b"ICC_PROFILE") < frame);
}

#[test]
fn a_jpeg_scan_keeps_its_exif_block_whole_in_png_and_tiff() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("scan.jpg");
    encode_with(&source, &pattern(16, 16, 3, 8), &full_metadata()).unwrap();
    let carried = read_metadata(&source).unwrap();
    let block = carried.exif.clone().unwrap();

    let png = dir.path().join("out.png");
    encode_with(&png, &pattern(16, 16, 3, 8), &carried).unwrap();
    assert_eq!(read_metadata(&png).unwrap().exif, Some(block));

    let tif = dir.path().join("out.tif");
    encode_with(&tif, &pattern(16, 16, 3, 8), &carried).unwrap();
    let back = read_metadata(&tif).unwrap();
    assert_eq!(back.orientation, Some(6));
    assert_eq!(back.text, carried.text);
    assert_eq!(back.xmp, carried.xmp);
}

#[test]
fn orientation_is_readable_without_decoding_and_pixels_are_not_rotated() {
    let dir = tempfile::tempdir().unwrap();
    let img = pattern(8, 4, 3, 8);
    for ext in ["tif", "png", "jpg"] {
        let path = dir.path().join(format!("o.{ext}"));
        assert!(probe_orientation(&path).is_err());
        let meta = Metadata {
            orientation: Some(8),
            ..Metadata::default()
        };
        encode_with(&path, &img, &meta).unwrap();
        assert_eq!(probe_orientation(&path).unwrap(), Some(8), "{ext}");
        let back = decode(&path).unwrap();
        assert_eq!((back.width, back.height), (8, 4), "{ext}");
    }
}

/// `decode` goes by what is in a file, so its metadata has to as well.
#[test]
fn a_wrong_extension_does_not_hide_the_metadata() {
    let dir = tempfile::tempdir().unwrap();
    for (is, named) in [("png", "jpg"), ("jpg", "png")] {
        let path = dir.path().join(format!("a.{is}"));
        encode_with(&path, &pattern(8, 8, 3, 8), &full_metadata()).unwrap();
        let renamed = dir.path().join(format!("b.{named}"));
        std::fs::rename(&path, &renamed).unwrap();
        decode(&renamed).unwrap();
        assert_eq!(probe_orientation(&renamed).unwrap(), Some(6), "{is}");
    }
}

#[test]
fn a_file_without_metadata_stays_without() {
    let dir = tempfile::tempdir().unwrap();
    for ext in ["tif", "png", "jpg"] {
        let path = dir.path().join(format!("n.{ext}"));
        encode_with(&path, &pattern(8, 8, 1, 8), &Metadata::default()).unwrap();
        // The TIFF encoder always writes a 1 by 1 resolution without a unit,
        // which says nothing and is not read as a density.
        assert_eq!(read_metadata(&path).unwrap(), Metadata::default(), "{ext}");
    }
}

#[test]
fn metadata_a_jpeg_cannot_hold_is_an_error() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("big.jpg");
    let img = pattern(8, 8, 3, 8);
    let big_xmp = Metadata {
        xmp: Some(vec![b'x'; 70_000]),
        ..Metadata::default()
    };
    let err = encode_with(&path, &img, &big_xmp).unwrap_err().to_string();
    assert!(err.contains("XMP"), "{err}");
    let big_exif = Metadata {
        exif: Some(vec![0; 70_000]),
        ..Metadata::default()
    };
    let err = encode_with(&path, &img, &big_exif).unwrap_err().to_string();
    assert!(err.contains("EXIF"), "{err}");
}

#[test]
fn a_jpeg_scan_can_be_named_for_a_lossless_export() {
    let dest = Path::new("/out/frame.JPG");
    assert_eq!(ExportFormat::KeepSource.destination(dest), dest);
    assert_eq!(
        ExportFormat::Tiff.destination(dest),
        Path::new("/out/frame.tif")
    );
    assert_eq!(
        ExportFormat::Png.destination(Path::new("/out/a.jpeg")),
        Path::new("/out/a.png")
    );
    // Only a JPEG name changes.
    let tif = Path::new("/out/a.tif");
    assert_eq!(ExportFormat::Png.destination(tif), tif);
}

// ---- hostile files ----

enum Field {
    /// Up to four bytes stored in the entry, longer ones after the pixels.
    Data(Vec<u8>),
    /// Whatever the file claims, pointing wherever it likes.
    Offset(u32),
}

struct Extra {
    tag: u16,
    kind: u16,
    count: u32,
    field: Field,
}

fn extra(tag: u16, kind: u16, count: u32, field: Field) -> Extra {
    Extra {
        tag,
        kind,
        count,
        field,
    }
}

fn text(tag: u16, bytes: &[u8]) -> Extra {
    extra(tag, 2, bytes.len() as u32, Field::Data(bytes.to_vec()))
}

/// A valid 2x2 grey TIFF with extra entries in its directory.
fn tiff_with(extras: Vec<Extra>) -> Vec<u8> {
    let n = 9 + extras.len();
    let pixels_at = 8 + 2 + n * 12 + 4;
    let tail_at = pixels_at + 4;
    let mut tail = Vec::new();
    let mut entries: Vec<(u16, u16, u32, [u8; 4])> = vec![
        (256, 4, 1, 2u32.to_le_bytes()),
        (257, 4, 1, 2u32.to_le_bytes()),
        (258, 3, 1, [8, 0, 0, 0]),
        (259, 3, 1, [1, 0, 0, 0]),
        (262, 3, 1, [1, 0, 0, 0]),
        (273, 4, 1, (pixels_at as u32).to_le_bytes()),
        (277, 3, 1, [1, 0, 0, 0]),
        (278, 4, 1, 2u32.to_le_bytes()),
        (279, 4, 1, 4u32.to_le_bytes()),
    ];
    for e in extras {
        let field = match e.field {
            Field::Offset(o) => o.to_le_bytes(),
            Field::Data(d) if d.len() <= 4 => {
                let mut f = [0; 4];
                f[..d.len()].copy_from_slice(&d);
                f
            }
            Field::Data(d) => {
                let at = (tail_at + tail.len()) as u32;
                tail.extend(d);
                at.to_le_bytes()
            }
        };
        entries.push((e.tag, e.kind, e.count, field));
    }
    entries.sort_by_key(|e| e.0);
    let mut out = b"II*\0\x08\0\0\0".to_vec();
    out.extend((n as u16).to_le_bytes());
    for (tag, kind, count, field) in entries {
        out.extend(tag.to_le_bytes());
        out.extend(kind.to_le_bytes());
        out.extend(count.to_le_bytes());
        out.extend(field);
    }
    out.extend([0; 4]);
    out.extend([10, 20, 30, 40]); // the pixels
    assert_eq!(out.len(), tail_at);
    out.extend(tail);
    out
}

fn write(dir: &Path, name: &str, bytes: &[u8]) -> std::path::PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, bytes).unwrap();
    path
}

#[test]
fn bad_tags_are_dropped_and_good_ones_kept() {
    let dir = tempfile::tempdir().unwrap();
    let bytes = tiff_with(vec![
        // A string that claims four billion bytes, and one whose offset is
        // past the end of the file.
        extra(271, 2, u32::MAX, Field::Offset(100)),
        extra(272, 2, 200, Field::Offset(1_000_000)),
        // Wrong values, counts and types.
        extra(274, 3, 1, Field::Data(vec![9, 0])), // orientation 9
        extra(282, 5, 1, Field::Offset(0)),        // a rational read from the file header
        extra(283, 3, 1, Field::Data(vec![1, 0])), // resolution as a SHORT
        extra(296, 3, 1, Field::Data(vec![7, 0])),
        extra(700, 1, 0x7fff_ffff, Field::Offset(50)),
        extra(33723, 99, 4, Field::Data(vec![1, 2, 3, 4])),
        extra(306, 2, 12, Field::Data(b"yesterday\0\0\0".to_vec())),
        // Control characters are cleaned, not copied.
        text(315, b"Ren\xc3\xa9\x07 X\0"),
        text(305, b"Fine\0"),
    ]);
    let path = write(dir.path(), "hostile.tif", &bytes);
    let meta = read_metadata(&path).unwrap();
    assert_eq!(
        meta.text,
        [(305, "Fine".to_string()), (315, "Ren\u{e9} X".to_string())]
    );
    assert_eq!(meta.orientation, None);
    assert_eq!(meta.density, None);
    assert_eq!((meta.xmp.clone(), meta.iptc.clone()), (None, None));

    // The scan still decodes and the export still works, with what survived.
    let img = decode(&path).unwrap();
    let out = dir.path().join("out.tif");
    encode_with(&out, &img, &meta).unwrap();
    assert_eq!(read_metadata(&out).unwrap().text, meta.text);
}

#[test]
fn names_and_copyright_signs_survive_in_every_format() {
    let dir = tempfile::tempdir().unwrap();
    let bytes = tiff_with(vec![
        text(315, "Ren\u{e9}\0".as_bytes()),
        text(33432, b"\xa9 2024 X\0"), // one byte per character
    ]);
    let source = write(dir.path(), "scan.tif", &bytes);
    let meta = read_metadata(&source).unwrap();
    let kept = [
        (315, "Ren\u{e9}".to_string()),
        (33432, "\u{a9} 2024 X".to_string()),
    ];
    assert_eq!(meta.text, kept);
    for ext in ["tif", "png", "jpg"] {
        let out = dir.path().join(format!("out.{ext}"));
        encode_with(&out, &pattern(8, 8, 1, 8), &meta).unwrap();
        assert_eq!(read_metadata(&out).unwrap().text, kept, "{ext}");
    }
}

#[test]
fn values_over_their_cap_are_dropped() {
    let dir = tempfile::tempdir().unwrap();
    let long = vec![b'a'; 5000];
    let bytes = tiff_with(vec![
        text(271, &long),
        extra(700, 1, 2_000_000, Field::Data(vec![b'x'; 2_000_000])),
        text(272, b"Kept\0"),
    ]);
    let meta = read_metadata(&write(dir.path(), "caps.tif", &bytes)).unwrap();
    assert_eq!(meta.text, [(272, "Kept".to_string())]);
    assert_eq!(meta.xmp, None);
}

#[test]
fn the_total_is_capped_too() {
    let dir = tempfile::tempdir().unwrap();
    let bytes = tiff_with(vec![
        extra(700, 1, 1 << 20, Field::Data(vec![b'x'; 1 << 20])),
        extra(33723, 7, 1 << 18, Field::Data(vec![1; 1 << 18])),
        text(271, b"Maker\0"),
    ]);
    let meta = read_metadata(&write(dir.path(), "total.tif", &bytes)).unwrap();
    assert_eq!(meta.xmp.map(|x| x.len()), Some(1 << 20));
    assert_eq!(meta.iptc, None);
    assert_eq!(meta.text.len(), 1);
}

#[test]
fn layout_tags_and_photoshop_resources_are_never_copied() {
    let dir = tempfile::tempdir().unwrap();
    let bytes = tiff_with(vec![
        extra(34377, 1, 8, Field::Data(b"8BIM1234".to_vec())),
        extra(34665, 4, 1, Field::Offset(8)), // EXIF sub-IFD pointer
        extra(34853, 4, 1, Field::Offset(8)), // GPS
        text(271, b"Maker\0"),
    ]);
    let path = write(dir.path(), "src.tif", &bytes);
    let meta = read_metadata(&path).unwrap();
    let out = dir.path().join("out.tif");
    encode_with(&out, &decode(&path).unwrap(), &meta).unwrap();

    let mut d = tiff::decoder::Decoder::new(std::fs::File::open(&out).unwrap()).unwrap();
    for tag in [34377u16, 34665, 34853] {
        let found = d.find_tag(tiff::tags::Tag::Unknown(tag)).unwrap();
        assert!(found.is_none(), "{tag}");
    }
    assert_eq!(
        read_metadata(&out).unwrap().text,
        [(271, "Maker".to_string())]
    );
}

/// The first directory of a big-endian file, as most camera EXIF blocks are.
#[test]
fn big_endian_values_are_read_the_right_way_round() {
    let dir = tempfile::tempdir().unwrap();
    let mut bytes = b"MM\0*\0\0\0\x08\0\x03".to_vec();
    bytes.extend(b"\x01\x12\0\x03\0\0\0\x01\0\x06\0\0"); // orientation 6
    bytes.extend(b"\x01\x1a\0\x05\0\0\0\x01\0\0\0\x32"); // XResolution at 50
    bytes.extend(b"\x01\x28\0\x03\0\0\0\x01\0\x03\0\0"); // per centimetre
    bytes.extend([0; 4]);
    assert_eq!(bytes.len(), 50);
    bytes.extend(b"\0\0\x04\xec\0\0\0\x01"); // 1260 / 1
    let meta = read_metadata(&write(dir.path(), "mm.tif", &bytes)).unwrap();
    assert_eq!(meta.orientation, Some(6));
    let r = Rational { n: 1260, d: 1 };
    let unit = DensityUnit::Cm;
    assert_eq!(meta.density, Some(Density { x: r, y: r, unit }));
}

/// `read_metadata` skips an EXIF block over its limit, so an export that wrote
/// one would fail its own check for a lost orientation.
#[test]
fn an_oversized_exif_block_is_left_out_of_a_plain_encode() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("big.png");
    let mut img = pattern(8, 8, 3, 8);
    let mut block = b"II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x06\0\0\0".to_vec();
    block.resize(2 * 1024 * 1024, 0);
    img.exif = Some(block);
    encode(&path, &img).unwrap();
    assert_eq!(
        Metadata::from_image(&img).orientation,
        probe_orientation(&path).unwrap()
    );
}

#[test]
fn a_directory_that_claims_too_much_gives_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let mut bytes = tiff_with(vec![text(271, b"Maker\0")]);
    bytes[8..10].copy_from_slice(&u16::MAX.to_le_bytes()); // entry count
    assert_eq!(
        read_metadata(&write(dir.path(), "many.tif", &bytes)).unwrap(),
        Metadata::default()
    );
    let mut bytes = tiff_with(vec![]);
    bytes[4..8].copy_from_slice(&u32::MAX.to_le_bytes()); // directory offset
    assert_eq!(
        read_metadata(&write(dir.path(), "far.tif", &bytes)).unwrap(),
        Metadata::default()
    );
    let junk: [&[u8]; 5] = [
        b"",
        b"II",
        b"II*\0",
        b"MM\0*\0\0\0\x08\0\x01",
        b"not a tiff",
    ];
    for bytes in junk {
        assert_eq!(
            read_metadata(&write(dir.path(), "junk.tif", bytes)).unwrap(),
            Metadata::default()
        );
    }
}

fn chunk(kind: &[u8; 4], length: u32, body: &[u8]) -> Vec<u8> {
    let mut out = length.to_be_bytes().to_vec();
    out.extend(kind);
    out.extend(body);
    out.extend([0; 4]); // the checksum is not checked on read
    out
}

#[test]
fn hostile_png_chunks_cost_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let sig: &[u8] = b"\x89PNG\r\n\x1a\n";
    let cases: Vec<Vec<u8>> = vec![
        [sig, &chunk(b"eXIf", u32::MAX, b"II*\0")].concat(),
        [sig, &chunk(b"eXIf", 3_000_000, b"II*\0")].concat(),
        [sig, &chunk(b"iTXt", 0x7fff_fff0, b"XML:com.adobe.xmp\0")].concat(),
        [sig, &chunk(b"pHYs", 5, &[0; 5])].concat(),
        [sig, &chunk(b"pHYs", 9, &[0; 9])].concat(), // zero density
        [sig, &chunk(b"eXIf", 8, b"II*\0\xff\xff\xff\xff")].concat(),
        sig[..5].to_vec(),
        vec![],
    ];
    for (i, bytes) in cases.iter().enumerate() {
        let path = write(dir.path(), "h.png", bytes);
        assert_eq!(
            read_metadata(&path).unwrap(),
            Metadata::default(),
            "case {i}"
        );
    }
}

#[test]
fn hostile_jpeg_segments_cost_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let cases: Vec<Vec<u8>> = vec![
        vec![0xff, 0xd8, 0xff, 0xe1, 0xff, 0xff, b'E', b'x'], // length past the end
        vec![0xff, 0xd8, 0xff, 0xe1, 0x00, 0x01],             // length below its own size
        [&[0xff, 0xd8][..], &[0xff; 5000]].concat(),          // endless fill bytes
        [
            &[0xff, 0xd8, 0xff, 0xe1, 0x00, 0x0e][..],
            b"Exif\0\0MM\0*\xff\xff",
        ]
        .concat(),
        vec![0xff, 0xd8],
        vec![0xff],
        vec![],
    ];
    for (i, bytes) in cases.iter().enumerate() {
        let path = write(dir.path(), "h.jpg", bytes);
        assert_eq!(
            read_metadata(&path).unwrap(),
            Metadata::default(),
            "case {i}"
        );
    }
}
