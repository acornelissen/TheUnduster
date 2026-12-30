//! A bounded reader for the first directory of a TIFF structure, used on
//! TIFF files and on the EXIF blocks inside JPEG and PNG. Every number in
//! such a file is the file's claim: counts, offsets and types are checked
//! against the real length before anything is allocated or read, and
//! whatever does not add up is skipped, never an error.

use std::io::{Read, Seek, SeekFrom};
use std::ops::Range;

/// No real photo has more than a few dozen tags in its first directory.
const MAX_ENTRIES: u64 = 1024;

#[derive(Clone, Copy)]
pub(crate) struct Entry {
    kind: u16,
    count: u64,
    /// The value, or the offset of the value, as stored. Four bytes in a
    /// classic TIFF, eight in a BigTIFF.
    field: [u8; 8],
}

pub(crate) struct Ifd<'a, R> {
    reader: &'a mut R,
    len: u64,
    little: bool,
    big: bool,
    entries: Vec<(u16, Entry)>,
    /// Where the directory starts.
    start: usize,
    /// Where the link to the next directory is stored; None when the stream
    /// ends before it.
    link: Option<Range<usize>>,
}

impl<'a, R: Read + Seek> Ifd<'a, R> {
    /// Reads the entries of the first directory whose tag is in `want`.
    /// `len` is the real size of the stream. None when it is not a TIFF
    /// structure or its directory does not fit.
    pub fn open(reader: &'a mut R, len: u64, want: &[u16]) -> Option<Self> {
        let mut head = [0u8; 16];
        reader.seek(SeekFrom::Start(0)).ok()?;
        let n = len.min(16) as usize;
        reader.read_exact(&mut head[..n]).ok()?;
        let little = match &head[..2] {
            b"II" => true,
            b"MM" => false,
            _ => return None,
        };
        let mut ifd = Ifd {
            reader,
            len,
            little,
            big: false,
            entries: Vec::new(),
            start: 0,
            link: None,
        };
        let at = match ifd.num(&head[2..4]) {
            42 => ifd.num(head.get(4..8)?),
            43 if ifd.num(&head[4..6]) == 8 => {
                ifd.big = true;
                ifd.num(head.get(8..16)?)
            }
            _ => return None,
        };
        ifd.read_directory(at, want)?;
        Some(ifd)
    }

    /// Replaces the entries by those of the directory at `at`.
    fn read_directory(&mut self, at: u64, want: &[u16]) -> Option<()> {
        self.entries.clear();
        self.link = None;
        if at < 8 || at >= self.len {
            return None;
        }
        self.reader.seek(SeekFrom::Start(at)).ok()?;
        let width = if self.big { 8 } else { 2 };
        let mut count = [0u8; 8];
        self.reader.read_exact(&mut count[..width]).ok()?;
        let count = self.num(&count[..width]);
        let size = if self.big { 20 } else { 12 };
        if count > MAX_ENTRIES || at + width as u64 + count * size > self.len {
            return None;
        }
        let mut raw = vec![0u8; (count * size) as usize];
        self.reader.read_exact(&mut raw).ok()?;
        for e in raw.chunks_exact(size as usize) {
            let tag = self.num(&e[0..2]) as u16;
            if !want.contains(&tag) || self.entries.iter().any(|(t, _)| *t == tag) {
                continue;
            }
            let (count, field) = if self.big {
                (self.num(&e[4..12]), &e[12..20])
            } else {
                (self.num(&e[4..8]), &e[8..12])
            };
            let mut stored = [0u8; 8];
            stored[..field.len()].copy_from_slice(field);
            let entry = Entry {
                kind: self.num(&e[2..4]) as u16,
                count,
                field: stored,
            };
            self.entries.push((tag, entry));
        }
        self.start = at as usize;
        let link_at = at + width as u64 + count * size;
        let link_end = link_at + if self.big { 8 } else { 4 };
        if link_end <= self.len {
            self.link = Some(link_at as usize..link_end as usize);
        }
        Some(())
    }

    /// Where the directory is, and the link to the next one at its end. None
    /// when the stream ends before the link.
    pub fn place(&self) -> Option<(Range<usize>, Range<usize>)> {
        let link = self.link.clone()?;
        Some((self.start..link.end, link))
    }

    /// Goes on to the next directory. None when there is none, or it does not
    /// fit; the entries are gone then.
    pub fn follow_link(&mut self, want: &[u16]) -> Option<()> {
        let link = self.link.clone()?;
        let mut raw = [0u8; 8];
        self.reader.seek(SeekFrom::Start(link.start as u64)).ok()?;
        self.reader.read_exact(&mut raw[..link.len()]).ok()?;
        let at = self.num(&raw[..link.len()]);
        self.read_directory(at, want)
    }

    fn num(&self, bytes: &[u8]) -> u64 {
        let mut v = 0u64;
        if self.little {
            for &b in bytes.iter().rev() {
                v = v << 8 | u64::from(b);
            }
        } else {
            for &b in bytes {
                v = v << 8 | u64::from(b);
            }
        }
        v
    }

    fn entry(&self, tag: u16) -> Option<Entry> {
        self.entries
            .iter()
            .find(|(t, _)| *t == tag)
            .map(|(_, e)| *e)
    }

    /// The bytes of a value in file byte order. None when the claimed size
    /// is zero, over `cap` or past the end of the stream.
    fn raw(&mut self, e: Entry, cap: usize) -> Option<Vec<u8>> {
        let unit = match e.kind {
            1 | 2 | 6 | 7 => 1,
            3 | 8 => 2,
            4 | 9 | 11 | 13 => 4,
            5 | 10 | 12 | 16 | 17 | 18 => 8,
            _ => return None,
        };
        let size = e.count.checked_mul(unit)?;
        if size == 0 || size > cap as u64 {
            return None;
        }
        let inline = if self.big { 8 } else { 4 };
        if size <= inline {
            return Some(e.field[..size as usize].to_vec());
        }
        let at = self.num(&e.field[..inline as usize]);
        if at.checked_add(size)? > self.len {
            return None;
        }
        self.reader.seek(SeekFrom::Start(at)).ok()?;
        let mut out = vec![0u8; size as usize];
        self.reader.read_exact(&mut out).ok()?;
        Some(out)
    }

    /// A single SHORT.
    pub fn short(&mut self, tag: u16) -> Option<u16> {
        let e = self.entry(tag).filter(|e| e.kind == 3 && e.count == 1)?;
        Some(self.num(&e.field[..2]) as u16)
    }

    /// A single SHORT or LONG.
    pub fn number(&mut self, tag: u16) -> Option<u64> {
        let e = self
            .entry(tag)
            .filter(|e| matches!(e.kind, 3 | 4) && e.count == 1)?;
        let raw = self.raw(e, 4)?;
        Some(self.num(&raw))
    }

    /// A single RATIONAL with a nonzero numerator and denominator.
    pub fn rational(&mut self, tag: u16) -> Option<(u32, u32)> {
        let e = self.entry(tag).filter(|e| e.kind == 5 && e.count == 1)?;
        let raw = self.raw(e, 8)?;
        let (n, d) = (self.num(&raw[..4]) as u32, self.num(&raw[4..]) as u32);
        (n > 0 && d > 0).then_some((n, d))
    }

    /// An ASCII value up to its first NUL, at most `cap` bytes.
    pub fn ascii(&mut self, tag: u16, cap: usize) -> Option<Vec<u8>> {
        let e = self.entry(tag).filter(|e| e.kind == 2)?;
        let mut raw = self.raw(e, cap)?;
        if let Some(end) = raw.iter().position(|&b| b == 0) {
            raw.truncate(end);
        }
        Some(raw)
    }

    /// A byte block of type BYTE or UNDEFINED, or LONG as IPTC often is,
    /// at most `cap` bytes.
    pub fn bytes(&mut self, tag: u16, cap: usize, allow_long: bool) -> Option<Vec<u8>> {
        let e = self
            .entry(tag)
            .filter(|e| matches!(e.kind, 1 | 7) || (allow_long && e.kind == 4))?;
        self.raw(e, cap)
    }
}
