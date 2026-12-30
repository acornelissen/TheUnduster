//! An EXIF block can hold a small copy of the picture, made before healing.
//! An export keeps the block and must not hand that copy on.

use fd_io::{decode, encode, encode_with, read_metadata, ImageBuf, Metadata, PixelData};
use std::path::{Path, PathBuf};

const THUMBNAIL: &[u8] = b"\xff\xd8 the dust is still in here \xff\xd9";
const COPYRIGHT: &[u8] = b"Copyright 2024\0";
/// Set in the EXIF sub-directory, which must survive untouched.
const ISO: u16 = 3200;

struct Block {
    big_endian: bool,
    /// Tags for where the thumbnail is and how long.
    tags: (u16, u16),
    /// What the second directory claims instead of the truth.
    claims: Option<(u32, u32)>,
    /// What the first directory's link says instead of the truth.
    link: Option<u32>,
}

impl Default for Block {
    fn default() -> Block {
        Block {
            big_endian: false,
            tags: (513, 514),
            claims: None,
            link: None,
        }
    }
}

impl Block {
    fn short(&self, v: u16) -> [u8; 2] {
        if self.big_endian {
            v.to_be_bytes()
        } else {
            v.to_le_bytes()
        }
    }

    fn long(&self, v: u32) -> [u8; 4] {
        if self.big_endian {
            v.to_be_bytes()
        } else {
            v.to_le_bytes()
        }
    }

    fn directory(&self, entries: &[(u16, u16, u32, u32)], next: u32) -> Vec<u8> {
        let mut out = self.short(entries.len() as u16).to_vec();
        for &(tag, kind, count, value) in entries {
            out.extend(self.short(tag));
            out.extend(self.short(kind));
            out.extend(self.long(count));
            if kind == 3 {
                out.extend(self.short(value as u16));
                out.extend([0, 0]);
            } else {
                out.extend(self.long(value));
            }
        }
        out.extend(self.long(next));
        out
    }

    /// Header, first directory, its text, EXIF directory, second directory,
    /// thumbnail.
    fn build(&self) -> Vec<u8> {
        let text_at = 8 + 2 + 3 * 12 + 4;
        let exif_at = text_at + COPYRIGHT.len() as u32 + 1;
        let second_at = exif_at + 2 + 12 + 4;
        let thumbnail_at = second_at + 2 + 2 * 12 + 4;
        let (at, len) = self
            .claims
            .unwrap_or((thumbnail_at, THUMBNAIL.len() as u32));

        let mut out = if self.big_endian { b"MM" } else { b"II" }.to_vec();
        out.extend(self.short(42));
        out.extend(self.long(8));
        out.extend(self.directory(
            &[
                (274, 3, 1, 6),
                (33432, 2, COPYRIGHT.len() as u32, text_at),
                (34665, 4, 1, exif_at),
            ],
            self.link.unwrap_or(second_at),
        ));
        out.extend(COPYRIGHT);
        out.push(0);
        out.extend(self.directory(&[(34855, 3, 1, u32::from(ISO))], 0));
        out.extend(self.directory(&[(self.tags.0, 4, 1, at), (self.tags.1, 4, 1, len)], 0));
        assert_eq!(out.len(), thumbnail_at as usize);
        out.extend(THUMBNAIL);
        out
    }

    /// The ISO entry of the EXIF directory, as it is in the block.
    fn iso_entry(&self) -> Vec<u8> {
        self.directory(&[(34855, 3, 1, u32::from(ISO))], 0)
    }
}

fn picture() -> ImageBuf {
    ImageBuf::new(8, 8, 3, PixelData::U8(vec![90; 192]), None, None).unwrap()
}

/// A scan in a file whose EXIF block is exactly `block`.
fn scan(dir: &Path, ext: &str, block: Vec<u8>) -> PathBuf {
    let path = dir.join(format!("scan.{ext}"));
    let meta = Metadata {
        exif: Some(block),
        ..Metadata::default()
    };
    encode_with(&path, &picture(), &meta).unwrap();
    path
}

fn holds(bytes: &[u8], needle: &[u8]) -> bool {
    bytes.windows(needle.len()).any(|w| w == needle)
}

/// What an export of a scan with `block` keeps of it, after checking that
/// the export can be written and read.
fn exported(ext: &str, block: &Block) -> Vec<u8> {
    let dir = tempfile::tempdir().unwrap();
    let source = scan(dir.path(), ext, block.build());
    assert!(holds(&std::fs::read(&source).unwrap(), THUMBNAIL));
    let meta = read_metadata(&source).unwrap();
    assert_eq!(meta.orientation, Some(6));
    assert_eq!(meta.text, [(33432, "Copyright 2024".to_string())]);
    let out = dir.path().join(format!("out.{ext}"));
    encode_with(&out, &decode(&source).unwrap(), &meta).unwrap();
    let back = read_metadata(&out).unwrap();
    assert_eq!((back.orientation, &back.text), (Some(6), &meta.text));
    std::fs::read(&out).unwrap()
}

/// The link from the first directory to the second one.
const LINK: std::ops::Range<usize> = 8 + 2 + 36..8 + 2 + 36 + 4;

#[test]
fn the_thumbnail_goes_and_the_rest_of_the_block_stays() {
    for ext in ["jpg", "png"] {
        for big_endian in [false, true] {
            for tags in [(513, 514), (273, 279)] {
                let block = Block {
                    big_endian,
                    tags,
                    ..Block::default()
                };
                let file = exported(ext, &block);
                let case = format!("{ext}, big endian {big_endian}, tags {tags:?}");
                assert!(!holds(&file, THUMBNAIL), "{case}");
                assert!(holds(&file, &block.iso_entry()), "{case}");
                // Same length, so every offset in the block still holds.
                let mut unlinked = block.build();
                unlinked[LINK].fill(0);
                unlinked.truncate(unlinked.len() - THUMBNAIL.len());
                unlinked.extend([0; THUMBNAIL.len()]);
                assert!(holds(&file, &unlinked), "{case}");
            }
        }
    }
}

#[test]
fn a_thumbnail_that_is_not_where_it_claims_is_still_unlinked() {
    for claims in [
        (u32::MAX, u32::MAX),
        (u32::MAX - 3, 8),
        (0, 0),
        (100, u32::MAX),
        (1_000_000, 10),
    ] {
        let block = Block {
            claims: Some(claims),
            ..Block::default()
        };
        let mut unlinked = block.build();
        unlinked[LINK].fill(0);
        assert!(holds(&exported("jpg", &block), &unlinked), "{claims:?}");
    }
}

/// Clearing what such a block calls its thumbnail would destroy the block, so
/// the block goes, and an export gets a new one with the tags it knows.
#[test]
fn a_thumbnail_laid_over_the_tags_costs_the_block_and_not_the_tags() {
    let length = Block::default().build().len() as u32;
    for claims in [
        (0, length),
        (4, 4),
        (8, 2),
        (20, 12),
        (50, 5),
        (LINK.start as u32, 4),
    ] {
        let block = Block {
            claims: Some(claims),
            ..Block::default()
        };
        let file = exported("jpg", &block);
        assert!(!holds(&file, THUMBNAIL), "{claims:?}");
        assert!(!holds(&file, &block.iso_entry()), "{claims:?}");
    }
}

#[test]
fn a_link_that_goes_nowhere_or_in_circles_is_cut() {
    let length = Block::default().build().len() as u32;
    for link in [1, 8, 20, length - 1, length, u32::MAX] {
        let block = Block {
            link: Some(link),
            ..Block::default()
        };
        let mut unlinked = block.build();
        unlinked[LINK].fill(0);
        let dir = tempfile::tempdir().unwrap();
        let meta = read_metadata(&scan(dir.path(), "png", block.build())).unwrap();
        assert_eq!(meta.orientation, Some(6), "{link}");
        // Unlinked, or gone when the link led into the block's own tags.
        if let Some(kept) = meta.exif {
            assert_eq!(kept[LINK], [0; 4], "{link}");
        }
    }
}

#[test]
fn a_plain_encode_leaves_it_out_too() {
    let dir = tempfile::tempdir().unwrap();
    let mut img = picture();
    img.exif = Some(Block::default().build());
    let path = dir.path().join("plain.jpg");
    encode(&path, &img).unwrap();
    assert!(!holds(&std::fs::read(&path).unwrap(), THUMBNAIL));
    assert_eq!(read_metadata(&path).unwrap().orientation, Some(6));
}

#[test]
fn a_block_that_ends_with_its_first_directory_is_kept() {
    // No room for a link at all; some writers leave it out.
    let mut block = b"II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x06\0\0\0".to_vec();
    let dir = tempfile::tempdir().unwrap();
    for extra in 0..4 {
        let meta = read_metadata(&scan(dir.path(), "png", block.clone())).unwrap();
        assert_eq!(meta.exif.as_ref(), Some(&block), "{extra} bytes over");
        block.push(0);
    }
}
