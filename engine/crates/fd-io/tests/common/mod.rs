//! Builds small TIFF files by hand, so the tests do not depend on the same
//! crate that decodes them and can describe files it would never write.

// Each test binary compiles its own copy and uses a different part of it.
#![allow(dead_code)]

use std::io::Write;
use std::path::PathBuf;

use fd_io::{decode, ImageBuf, IoError, PixelData};

pub const NONE: u16 = 1;
pub const LZW: u16 = 5;
pub const DEFLATE: u16 = 8;
pub const PACKBITS: u16 = 32773;

#[derive(Clone)]
pub struct Tiff {
    pub width: u32,
    pub height: u32,
    pub bits: u16,
    pub samples: u16,
    pub photometric: u16,
    pub compression: u16,
    /// Horizontal differencing (Predictor = 2).
    pub predictor: bool,
    pub planar: bool,
    pub tile: Option<(u32, u32)>,
    pub rows_per_strip: u32,
    pub extra_samples: Option<Vec<u16>>,
    pub big_endian: bool,
    pub big_tiff: bool,
    /// Tags to add, or to put in place of the honest ones.
    pub tags: Vec<(u16, Vec<u64>)>,
}

impl Tiff {
    /// A plain chunky RGB file; tests change the fields they care about.
    pub fn rgb(width: u32, height: u32, bits: u16) -> Tiff {
        Tiff {
            width,
            height,
            bits,
            samples: 3,
            photometric: 2,
            compression: NONE,
            predictor: false,
            planar: false,
            tile: None,
            rows_per_strip: 4,
            extra_samples: None,
            big_endian: false,
            big_tiff: false,
            tags: Vec::new(),
        }
    }

    pub fn gray(width: u32, height: u32, bits: u16) -> Tiff {
        Tiff {
            samples: 1,
            photometric: 1,
            ..Tiff::rgb(width, height, bits)
        }
    }

    /// Interleaved test pixels: different in every sample, and jumpy enough
    /// that a wrong stride, byte order or predictor cannot go unnoticed.
    pub fn pixels(&self) -> Vec<u16> {
        let n = self.width as usize * self.height as usize * self.samples as usize;
        let max = if self.bits == 8 { 0xff } else { 0xffff };
        (0..n).map(|i| (i * 40503 % 65521) as u16 & max).collect()
    }

    pub fn build(&self) -> Vec<u8> {
        self.build_with(&self.pixels())
    }

    pub fn build_with(&self, pixels: &[u16]) -> Vec<u8> {
        let chunks = self.chunks(pixels);
        let counts: Vec<u64> = chunks.iter().map(|c| c.len() as u64).collect();
        // Pixels go last, so truncating a file hits them and not the
        // directory. The offsets do not change the length of what is before.
        let mut at = self.directory(&counts, &counts).len() as u64;
        let mut offsets = Vec::new();
        for count in &counts {
            offsets.push(at);
            at += count;
        }
        let mut out = self.directory(&offsets, &counts);
        out.extend(chunks.concat());
        out
    }

    /// Everything before the pixels: file header, tag values and directory.
    fn directory(&self, offsets: &[u64], counts: &[u64]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend(if self.big_endian { b"MM" } else { b"II" });
        if self.big_tiff {
            self.put(&mut out, 2, 43);
            self.put(&mut out, 2, 8);
            self.put(&mut out, 2, 0);
        } else {
            self.put(&mut out, 2, 42);
        }
        let word = if self.big_tiff { 8 } else { 4 };
        let ifd_pointer = out.len();
        self.put(&mut out, word, 0);

        // (tag, field type, values); type 3 = SHORT, 4 = LONG
        let mut entries: Vec<(u16, u16, Vec<u64>)> = vec![
            (256, 4, vec![self.width.into()]),
            (257, 4, vec![self.height.into()]),
            (258, 3, vec![self.bits.into(); self.samples as usize]),
            (259, 3, vec![self.compression.into()]),
            (262, 3, vec![self.photometric.into()]),
            (277, 3, vec![self.samples.into()]),
            (284, 3, vec![if self.planar { 2 } else { 1 }]),
        ];
        match self.tile {
            Some((w, h)) => {
                entries.push((322, 4, vec![w.into()]));
                entries.push((323, 4, vec![h.into()]));
                entries.push((324, 4, offsets.to_vec()));
                entries.push((325, 4, counts.to_vec()));
            }
            None => {
                entries.push((273, 4, offsets.to_vec()));
                entries.push((278, 4, vec![self.rows_per_strip.into()]));
                entries.push((279, 4, counts.to_vec()));
            }
        }
        if self.predictor {
            entries.push((317, 3, vec![2]));
        }
        if let Some(extra) = &self.extra_samples {
            entries.push((338, 3, extra.iter().map(|&e| e.into()).collect()));
        }
        for (tag, values) in &self.tags {
            entries.retain(|e| e.0 != *tag);
            entries.push((*tag, 4, values.clone()));
        }
        entries.sort_by_key(|e| e.0);

        let mut fields = Vec::new();
        for (tag, kind, values) in &entries {
            let mut value = Vec::new();
            for &v in values {
                self.put(&mut value, if *kind == 3 { 2 } else { 4 }, v);
            }
            if value.len() > word {
                let at = out.len() as u64;
                out.extend(&value);
                value.clear();
                self.put(&mut value, word, at);
            }
            value.resize(word, 0);
            fields.push((*tag, *kind, values.len() as u64, value));
        }

        let ifd = out.len() as u64;
        self.put(
            &mut out,
            if self.big_tiff { 8 } else { 2 },
            fields.len() as u64,
        );
        for (tag, kind, count, value) in fields {
            self.put(&mut out, 2, tag.into());
            self.put(&mut out, 2, kind.into());
            self.put(&mut out, word, count);
            out.extend(value);
        }
        self.put(&mut out, word, 0); // no next directory
        let mut pointer = Vec::new();
        self.put(&mut pointer, word, ifd);
        out[ifd_pointer..ifd_pointer + word].copy_from_slice(&pointer);
        out
    }

    fn put(&self, out: &mut Vec<u8>, bytes: usize, v: u64) {
        if self.big_endian {
            out.extend(&v.to_be_bytes()[8 - bytes..]);
        } else {
            out.extend(&v.to_le_bytes()[..bytes]);
        }
    }

    /// The encoded strips or tiles, plane after plane when planar.
    fn chunks(&self, pixels: &[u16]) -> Vec<Vec<u8>> {
        let (w, h, spp) = (
            self.width as usize,
            self.height as usize,
            self.samples as usize,
        );
        let (cw, ch) = match self.tile {
            Some((tw, th)) => (tw as usize, th as usize),
            None => (w, self.rows_per_strip as usize),
        };
        let planes: Vec<Vec<usize>> = if self.planar {
            (0..spp).map(|s| vec![s]).collect()
        } else {
            vec![(0..spp).collect()]
        };
        let mut chunks = Vec::new();
        for plane in &planes {
            for y0 in (0..h).step_by(ch) {
                for x0 in (0..w).step_by(cw) {
                    // Tiles are always stored full size, strips are not. The
                    // padding is a loud value, so a leak shows up in a test.
                    let rows = if self.tile.is_some() {
                        ch
                    } else {
                        ch.min(h - y0)
                    };
                    let mut raw = Vec::new();
                    for y in y0..y0 + rows {
                        let mut row = Vec::new();
                        for x in x0..x0 + cw {
                            for &s in plane {
                                row.push(if x < w && y < h {
                                    pixels[(y * w + x) * spp + s]
                                } else {
                                    0xabcd
                                });
                            }
                        }
                        if self.predictor {
                            for i in (plane.len()..row.len()).rev() {
                                row[i] = row[i].wrapping_sub(row[i - plane.len()]);
                            }
                        }
                        for v in row {
                            let bytes = self.bits as usize / 8;
                            let v = if bytes == 1 { v & 0xff } else { v };
                            self.put(&mut raw, bytes, v.into());
                        }
                    }
                    chunks.push(self.compress(raw));
                }
            }
        }
        chunks
    }

    fn compress(&self, raw: Vec<u8>) -> Vec<u8> {
        match self.compression {
            LZW => weezl::encode::Encoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8)
                .encode(&raw)
                .unwrap(),
            DEFLATE => {
                let mut z = flate2::write::ZlibEncoder::new(Vec::new(), Default::default());
                z.write_all(&raw).unwrap();
                z.finish().unwrap()
            }
            // Runs of three or more as (1 - length, value), the rest as single
            // bytes: (0, value). Wasteful, but it uses both kinds of packet.
            PACKBITS => raw
                .chunk_by(|a, b| a == b)
                .flat_map(|run| run.chunks(128))
                .flat_map(|run| match run.len() {
                    1 | 2 => run.iter().flat_map(|&v| [0, v]).collect(),
                    n => vec![(1 - n as i32) as u8, run[0]],
                })
                .collect(),
            _ => raw,
        }
    }
}

/// Decodes bytes through the public, path-based entry point.
pub fn decode_bytes(ext: &str, bytes: &[u8]) -> Result<ImageBuf, IoError> {
    let (_dir, path) = write_temp(ext, bytes);
    decode(&path)
}

pub fn write_temp(ext: &str, bytes: &[u8]) -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join(format!("in.{ext}"));
    std::fs::write(&path, bytes).unwrap();
    (dir, path)
}

/// The samples of a decoded image, widened so both depths compare the same.
pub fn samples_of(img: &ImageBuf) -> Vec<u16> {
    match &img.data {
        PixelData::U8(v) => v.iter().map(|&p| p.into()).collect(),
        PixelData::U16(v) => v.clone(),
    }
}

/// A PNG holding `scanlines` (already filtered and at the claimed size, or
/// not) under a header claiming width x height in 8-bit RGB.
pub fn png(width: u32, height: u32, scanlines: &[u8]) -> Vec<u8> {
    png_of(8, 2, width, height, scanlines)
}

/// The same with a bit depth and colour type of choice. The palette is black
/// and white and only written for colour type 3, which needs one.
pub fn png_of(depth: u8, colour_type: u8, width: u32, height: u32, scanlines: &[u8]) -> Vec<u8> {
    let mut header = Vec::new();
    header.extend(width.to_be_bytes());
    header.extend(height.to_be_bytes());
    header.extend([depth, colour_type, 0, 0, 0]); // no interlace
    let mut z = flate2::write::ZlibEncoder::new(Vec::new(), Default::default());
    z.write_all(scanlines).unwrap();

    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut chunks = vec![(b"IHDR", header)];
    if colour_type == 3 {
        chunks.push((b"PLTE", vec![0, 0, 0, 255, 255, 255]));
    }
    chunks.push((b"IDAT", z.finish().unwrap()));
    chunks.push((b"IEND", Vec::new()));
    for (kind, data) in chunks {
        out.extend((data.len() as u32).to_be_bytes());
        out.extend(kind);
        out.extend(&data);
        let mut crc = flate2::Crc::new();
        crc.update(kind);
        crc.update(&data);
        out.extend(crc.sum().to_be_bytes());
    }
    out
}
