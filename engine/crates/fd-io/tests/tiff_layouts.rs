//! Exact pixels for every TIFF layout decode accepts, and a named reason for
//! those it does not.

mod common;

use common::{decode_bytes, samples_of, write_temp, Tiff, DEFLATE, LZW, NONE, PACKBITS};
use fd_io::{probe_extra_sample, ExtraSample};

/// What decode should return for `file`: extra samples dropped.
fn expected(file: &Tiff) -> Vec<u16> {
    let kept = if file.photometric == 2 { 3 } else { 1 };
    file.pixels()
        .chunks(file.samples as usize)
        .flat_map(|px| px[..kept].to_vec())
        .collect()
}

#[test]
fn supported_layouts_decode_exactly() {
    // 37x21 leaves a partial strip, and partial tiles on both edges.
    let gray = Tiff::gray(37, 21, 8);
    let rgb = Tiff::rgb(37, 21, 8);
    let rgbx = |extra_samples| Tiff {
        samples: 4,
        extra_samples,
        ..rgb.clone()
    };
    let colours = [
        ("grey", gray),
        ("rgb", rgb.clone()),
        ("rgb + untagged", rgbx(None)),
        ("rgb + unspecified", rgbx(Some(vec![0]))),
        ("rgb + associated alpha", rgbx(Some(vec![1]))),
        ("rgb + unassociated alpha", rgbx(Some(vec![2]))),
    ];
    let mut wrong = Vec::new();
    for (colour, base) in &colours {
        for (shape, planar, tile, rows_per_strip) in [
            ("strips", false, None, 4),
            ("tiles", false, Some((16, 16)), 4),
            ("planar strips", true, None, 4),
            ("planar single strip", true, None, 21),
        ] {
            for bits in [8, 16] {
                for (compression, predictor) in [
                    (NONE, false),
                    (PACKBITS, false),
                    (LZW, false),
                    (LZW, true),
                    (DEFLATE, false),
                    (DEFLATE, true),
                ] {
                    for (big_endian, big_tiff) in
                        [(false, false), (true, false), (false, true), (true, true)]
                    {
                        let file = Tiff {
                            bits,
                            compression,
                            predictor,
                            planar,
                            tile,
                            rows_per_strip,
                            big_endian,
                            big_tiff,
                            ..base.clone()
                        };
                        let got = decode_bytes("tif", &file.build());
                        let ok = matches!(&got, Ok(img) if (img.width, img.height) == (37, 21)
                            && samples_of(img) == expected(&file));
                        if !ok {
                            wrong.push(format!(
                                "{colour}, {shape}, {bits} bit, compression {compression}, \
                                 predictor {predictor}, big endian {big_endian}, \
                                 BigTIFF {big_tiff}: {:?}",
                                got.map(|_| "wrong pixels")
                            ));
                        }
                    }
                }
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} wrong, first: {}",
        wrong.len(),
        wrong[0]
    );
}

#[test]
fn one_endless_strip_decodes() {
    // RowsPerStrip = 2^32 - 1 is how libtiff says "everything in one strip".
    for planar in [false, true] {
        let mut file = Tiff::rgb(9, 7, 16);
        file.planar = planar;
        file.rows_per_strip = 7;
        file.tags = vec![(278, vec![u32::MAX.into()])];
        let img = decode_bytes("tif", &file.build()).unwrap();
        assert_eq!(samples_of(&img), expected(&file), "planar {planar}");
    }
}

#[test]
fn chunks_larger_than_a_read_buffer_decode() {
    // The small files above fit in one read; real strips take thousands.
    let strip = Tiff {
        rows_per_strip: 500,
        ..Tiff::rgb(700, 500, 16)
    };
    let tiles = Tiff {
        tile: Some((512, 512)),
        samples: 4,
        ..strip.clone()
    };
    for (compression, predictor) in [(LZW, true), (LZW, false), (DEFLATE, true)] {
        for base in [&strip, &tiles] {
            let file = Tiff {
                compression,
                predictor,
                ..base.clone()
            };
            let img = decode_bytes("tif", &file.build()).unwrap();
            assert_eq!(samples_of(&img), expected(&file));
        }
    }
}

#[test]
fn a_tile_may_round_the_image_up() {
    let mut file = Tiff::gray(4100, 3, 8);
    file.tile = Some((4112, 16));
    let img = decode_bytes("tif", &file.build()).unwrap();
    assert_eq!(samples_of(&img), expected(&file));
}

#[test]
fn white_is_zero_is_inverted() {
    for bits in [8, 16] {
        let mut file = Tiff::gray(9, 7, bits);
        file.photometric = 0;
        file.predictor = true;
        file.compression = LZW;
        let max = if bits == 8 { 0xff } else { 0xffff };
        let inverted: Vec<u16> = expected(&file).iter().map(|v| max - v).collect();
        let img = decode_bytes("tif", &file.build()).unwrap();
        assert_eq!(samples_of(&img), inverted, "{bits} bit");
    }
}

#[test]
fn unsupported_layouts_are_refused_by_name() {
    let with = |tags: &[(u16, u64)]| {
        let mut file = Tiff::rgb(20, 20, 8);
        file.tags = tags.iter().map(|&(t, v)| (t, vec![v])).collect();
        file
    };
    let photometric = |n| with(&[(262, n)]);
    let samples = |photometric, samples| Tiff {
        photometric,
        samples,
        ..Tiff::rgb(20, 20, 8)
    };
    let tiled = |tile| Tiff {
        tile: Some(tile),
        ..Tiff::rgb(20, 20, 8)
    };
    // One tile that claims to be 4211081232 pixels wide. Refused on the claim
    // alone; decoding it would allocate a row of that width.
    let mut huge_tile = Tiff {
        samples: 4,
        extra_samples: Some(vec![0]),
        ..tiled((32, 32))
    };
    huge_tile.tags = vec![(322, vec![4_211_081_232])];
    let mut lying_extra = Tiff::rgb(20, 20, 8);
    lying_extra.extra_samples = Some(vec![0]);

    for (file, reason) in [
        (
            Tiff {
                planar: true,
                ..tiled((16, 16))
            },
            "tiles with separate colour planes",
        ),
        (huge_tile, "4211081232x32 tiles"),
        (with(&[(258, 12)]), "12-bit samples"),
        (with(&[(258, 32)]), "32-bit samples"),
        (with(&[(339, 3), (258, 32)]), "floating-point samples"),
        (with(&[(339, 2)]), "signed samples"),
        (with(&[(317, 3)]), "predictor 3"),
        (with(&[(317, 2)]), "a predictor without LZW or Deflate"),
        (
            with(&[(317, 2), (259, 32773)]),
            "a predictor without LZW or Deflate",
        ),
        (with(&[(266, 2)]), "reversed bit order"),
        (with(&[(259, 7)]), "JPEG compression"),
        (with(&[(259, 50000)]), "compression method 50000"),
        (samples(3, 1), "palette colours"),
        (samples(5, 4), "CMYK colours"),
        (photometric(6), "YCbCr colours"),
        (photometric(8), "Lab colours"),
        (samples(1, 2), "2 samples per pixel"),
        (samples(2, 5), "5 samples per pixel"),
        (lying_extra, "ExtraSamples"),
    ] {
        match decode_bytes("tif", &file.build()) {
            Ok(_) => panic!("accepted, expected: {reason}"),
            Err(e) => assert!(e.to_string().contains(reason), "{reason}: {e}"),
        }
    }
}

#[test]
fn mixed_bit_depths_are_refused() {
    let mut file = Tiff::rgb(20, 20, 8);
    file.tags = vec![(258, vec![8, 16, 8])];
    let reason = decode_bytes("tif", &file.build()).unwrap_err().to_string();
    assert!(reason.contains("[8, 16, 8]"), "{reason}");
}

#[test]
fn a_dropped_sample_is_reported() {
    let rgbx = |extra_samples| Tiff {
        samples: 4,
        extra_samples,
        ..Tiff::rgb(5, 5, 16)
    };
    let planar = Tiff {
        planar: true,
        ..rgbx(None)
    };
    for (file, label) in [
        (Tiff::gray(5, 5, 8), None),
        (Tiff::rgb(5, 5, 8), None),
        (rgbx(None), Some(ExtraSample::Unspecified)),
        (rgbx(Some(vec![0])), Some(ExtraSample::Unspecified)),
        (rgbx(Some(vec![1])), Some(ExtraSample::Alpha)),
        (rgbx(Some(vec![2])), Some(ExtraSample::Alpha)),
        (planar, Some(ExtraSample::Unspecified)),
    ] {
        let (_dir, path) = write_temp("tif", &file.build());
        assert_eq!(probe_extra_sample(&path).unwrap(), label);
    }
}
