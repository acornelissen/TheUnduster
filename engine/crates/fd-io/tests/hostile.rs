//! Opening a folder decodes every file in it, so a damaged or hostile file
//! must come back as an error with a reason.

mod common;

use common::{decode_bytes, Tiff};
use fd_io::{ImageBuf, PixelData};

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
fn planar_tiff_is_never_half_decoded() {
    let file = Tiff {
        planar: true,
        ..Tiff::rgb(9, 7, 8)
    };
    match decode_bytes("tif", &file.build()) {
        Ok(img) => assert_eq!(common::samples_of(&img).len(), 9 * 7 * 3),
        Err(e) => assert!(e.to_string().contains("in.tif")),
    }
}
