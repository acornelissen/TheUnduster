//! Probability-map cache codec: u8-quantized, zstd-compressed storage
//! with detector-hash validation and strict boundary checking.
//!
//! Also: heal delta codec, which persists a heal as its mask (bitset) plus
//! the healed pixel values inside it, provenance-hashed, reconstructed
//! bit-exactly as original + patch.
//!
//! Also: display pyramid codec, which persists each level's RGBA buffer
//! zstd-compressed behind a stamp-only (no content hash) header -- the
//! pyramid is a pure function of the source file, so the source stamp alone
//! is enough provenance.

use std::io::Write;
use std::path::Path;

use fd_tiles::{downsample_dims, Level, Pyramid, TILE_SIZE};
use sha2::{Digest, Sha256};

/// Versions of the code that produces cached results. Bump the matching one
/// in the same commit as any change that can alter a single output byte for
/// the same input: without it the caches keep replaying the old results, and
/// "Export approved" skips frames the old code healed.
///
/// Detection: tiling, blending, input scaling or quantization of
/// probabilities. Heals are made from those, so heal provenance includes it.
pub const DETECT_ALGO_VERSION: u32 = 2;
/// Healing: dilation, stroke rasterising, grouping, fill, grain, inpainting
/// windows.
pub const HEAL_ALGO_VERSION: u32 = 2;
/// Display pyramid: colour conversion, reduction to 8 bits, downsampling.
pub const PYRAMID_ALGO_VERSION: u32 = 3;

pub const PROBS_MAGIC: &[u8; 8] = b"UNDPROB1";
/// 3: algorithm version in the header, checksummed payload.
const PROBS_VERSION: u32 = 3;
/// magic(8) | version(4) | algo version(4) | width(4) | height(4) |
/// detection key(32) | size(8) | mtime_nanos(8) | comp_len(8)
const PROBS_HEADER_LEN: usize = 8 + 4 + 4 + 4 + 4 + 32 + 8 + 8 + 8;

/// Compresses one cache payload with a checksum of its content, which every
/// zstd decoder verifies. Without it a flipped byte inside film grain (which
/// zstd stores uncompressed) decodes without complaint, to wrong pixels.
fn compress(data: &[u8], level: i32) -> Result<Vec<u8>, String> {
    use std::io::Write;
    let run = || {
        let mut encoder = zstd::stream::Encoder::new(Vec::new(), level)?;
        encoder.include_checksum(true)?;
        encoder.write_all(data)?;
        encoder.finish()
    };
    run().map_err(|e: std::io::Error| format!("zstd compression failed: {e}"))
}

/// Binds a cache entry to the identity of the source file it was produced
/// from: size plus modification time (nanoseconds since the Unix epoch,
/// truncated to u64). A rescan or in-place edit of the source changes at
/// least one of these, so a stale cache entry can never be resurrected by
/// simply re-reading the same path -- collision requires the same size AND
/// the same nanosecond mtime, which is good enough against rescans/edits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SourceStamp {
    pub size: u64,
    pub mtime_nanos: u64,
}

/// Stats `path` and returns its `SourceStamp`. A pre-epoch mtime maps to 0
/// via the saturating duration_since -- fine, since that just means "very
/// old" collides with other very-old files, an acceptable, exceedingly rare
/// edge case for real film-scan files.
pub fn source_stamp(path: &Path) -> Result<SourceStamp, String> {
    let metadata = std::fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let modified = metadata
        .modified()
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let mtime_nanos = modified
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    Ok(SourceStamp {
        size: metadata.len(),
        mtime_nanos,
    })
}

/// What tells a `write_via_temp` temp from the file it becomes.
const TEMP_MARK: &str = ".tmp-unduster-";

/// Creates `path` anew by way of a temp file beside it: `write` fills the
/// temp (given both as a path and open), then a rename puts it in place.
/// Readers see the old file or the whole new one, never half of either, and
/// two writers of one path never share a temp. The rename stays
/// last-writer-wins, which is fine for caches: both writers hold equivalent
/// freshly-built content for the same stamp.
///
/// Roll folders come from other people. `create_new` opens no existing file
/// and the rename replaces the name itself, so a symlink planted under
/// either name is never written through.
pub(crate) fn write_via_temp(
    path: &Path,
    write: impl FnOnce(&Path, &mut std::fs::File) -> Result<(), String>,
) -> Result<(), String> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static WRITE_SEQ: AtomicU64 = AtomicU64::new(0);

    let (Some(file_name), Some(parent)) =
        (path.file_name().and_then(|n| n.to_str()), path.parent())
    else {
        return Err(format!("bad path: {}", path.display()));
    };
    std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    // Kept on the temp because `fd_io::encode` picks the format from it.
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("bin");
    let (tmp, mut file) = loop {
        let tmp = path.with_file_name(format!(
            "{file_name}{TEMP_MARK}{}-{}.{ext}",
            std::process::id(),
            WRITE_SEQ.fetch_add(1, Ordering::Relaxed),
        ));
        match std::fs::File::create_new(&tmp) {
            Ok(file) => break (tmp, file),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("{}: {e}", tmp.display())),
        }
    };
    let result = write(&tmp, &mut file).and_then(|()| {
        drop(file);
        std::fs::rename(&tmp, path).map_err(|e| format!("{}: {e}", path.display()))
    });
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    write_via_temp(path, |tmp, file| {
        file.write_all(bytes)
            .map_err(|e| format!("{}: {e}", tmp.display()))
    })
}

/// Removes `write_via_temp` temps (`*.tmp-unduster-*`) in `dir` whose mtime
/// is older than `max_age`, returning how many went. In-process failures
/// clean up after themselves; this catches the temps a
/// crash orphans -- a pyramid temp is hundreds of MB, too big to leave
/// behind forever. The age gate makes the sweep safe to run at roll open
/// while a straggler write finishes: anything actively being written is
/// seconds old, not an hour. A missing dir (roll never cached) is a no-op.
/// The models folder is swept with it too.
pub fn sweep_stale_temps(dir: &Path, max_age: std::time::Duration) -> usize {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    let mut removed = 0;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        if !name.contains(TEMP_MARK) {
            continue;
        }
        let stale = entry
            .metadata()
            .and_then(|m| m.modified())
            .ok()
            .and_then(|mtime| mtime.elapsed().ok())
            .is_some_and(|age| age >= max_age);
        if stale && std::fs::remove_file(entry.path()).is_ok() {
            removed += 1;
        }
    }
    removed
}

/// Writes width*height u8-quantized probabilities (see
/// `fd_tiles::quantize_prob` for the quantization rule -- callers quantize
/// once at their own boundary; this function no longer quantizes), zstd-
/// compressed, with their key (`detect::DetectorId::key`) and the source
/// file's stamp in the header. Atomic.
pub fn write_probs(
    path: &Path,
    probs: &[u8],
    width: u32,
    height: u32,
    detection: &[u8; 32],
    stamp: &SourceStamp,
) -> Result<(), String> {
    // Validate dimensions
    let expected_len = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| "dimensions overflow".to_string())?;
    if probs.len() != expected_len {
        return Err(format!(
            "probs length {} does not match width*height {}",
            probs.len(),
            expected_len
        ));
    }

    // Build header
    let mut header = Vec::new();
    header.extend_from_slice(PROBS_MAGIC);
    header.extend_from_slice(&PROBS_VERSION.to_le_bytes());
    header.extend_from_slice(&DETECT_ALGO_VERSION.to_le_bytes());
    header.extend_from_slice(&width.to_le_bytes());
    header.extend_from_slice(&height.to_le_bytes());
    header.extend_from_slice(detection);
    header.extend_from_slice(&stamp.size.to_le_bytes());
    header.extend_from_slice(&stamp.mtime_nanos.to_le_bytes());

    // Compress the already-quantized data
    let compressed = compress(probs, 3)?;

    let compressed_len = compressed.len() as u64;
    header.extend_from_slice(&compressed_len.to_le_bytes());
    header.extend_from_slice(&compressed);

    atomic_write(path, &header)
}

/// Reads a probs cache written by write_probs. Returns None (never Err) when
/// the file is absent, malformed, dimension-mismatched, produced by a
/// detector or for another kind of dust, or stamped for a different source file -- malformed
/// files (including any file of another format or algorithm version) are
/// deleted on sight; well-formed-but-mismatched files are kept.
pub fn read_probs(
    path: &Path,
    width: u32,
    height: u32,
    detection: &[u8; 32],
    stamp: &SourceStamp,
) -> Option<Vec<u8>> {
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(_) => return None, // absent file is not corruption
    };

    // Helper to mark as corrupt and return None
    let corrupt = || {
        let _ = std::fs::remove_file(path);
        None
    };

    if bytes.len() < PROBS_HEADER_LEN {
        return corrupt();
    }

    let mut offset = 0;

    // Check magic
    if &bytes[offset..offset + 8] != PROBS_MAGIC {
        return corrupt();
    }
    offset += 8;

    // Check versions. A file of any other format, or made by any other
    // version of the detection code, can never match again and
    // self-migrates by deletion.
    let version = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
    offset += 4;
    let algo_version = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
    offset += 4;
    if version != PROBS_VERSION || algo_version != DETECT_ALGO_VERSION {
        return corrupt();
    }

    // Check dimensions
    let stored_width = u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ]);
    offset += 4;
    let stored_height = u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ]);
    offset += 4;

    if stored_width != width || stored_height != height {
        return None; // dimension mismatch is not corruption
    }

    // Check the detection key
    let stored_key: &[u8] = &bytes[offset..offset + 32];
    offset += 32;

    if stored_key != detection {
        return None; // key mismatch is not corruption
    }

    // Check the source stamp (size, mtime_nanos).
    let stored_size = u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap());
    offset += 8;
    let stored_mtime_nanos = u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap());
    offset += 8;

    if stored_size != stamp.size || stored_mtime_nanos != stamp.mtime_nanos {
        return None; // stamp mismatch is not corruption
    }

    // Read compressed length
    let compressed_len = u64::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
        bytes[offset + 4],
        bytes[offset + 5],
        bytes[offset + 6],
        bytes[offset + 7],
    ]);
    offset += 8;

    // Validate compressed length fits in file. Use checked_add: a crafted
    // length near u64::MAX must not panic on overflow in debug builds.
    let total_len = match (offset as u64).checked_add(compressed_len) {
        Some(t) => t,
        None => return corrupt(), // length arithmetic overflow is structural corruption
    };
    if total_len != bytes.len() as u64 {
        return corrupt();
    }

    // Expected decompressed size is known before decompressing; use it to
    // bound the allocation so a crafted small file can't decompress-bomb us.
    let expected_size = match (width as usize).checked_mul(height as usize) {
        Some(s) => s,
        None => return corrupt(), // unreachable on 64-bit, but treat as corruption not a bare bailout
    };

    // Decompress, capped at expected_size. bulk::decompress's capacity is
    // exact: a frame that decompresses to more than expected_size errors,
    // which is exactly the corruption signal we want. Equal-but-wrong
    // content fails the frame's checksum (see `compress`).
    let compressed_data = &bytes[offset..];
    let quantized = match zstd::bulk::decompress(compressed_data, expected_size) {
        Ok(q) => q,
        Err(_) => return corrupt(),
    };

    // Validate decompressed size
    if quantized.len() != expected_size {
        return corrupt();
    }

    // Already u8-quantized on disk; the registry stores u8 directly, no
    // dequantize-to-f32 step.
    Some(quantized)
}

/// The detection key and source stamp a probs cache was made from, read from
/// the header alone: the roll scan asks this of every frame when a roll
/// opens. None when there is no such file or `read_probs` would purge it;
/// like `heal_cache_matches`, a probe never deletes anything.
pub fn probs_cache_key(path: &Path) -> Option<([u8; 32], SourceStamp)> {
    use std::io::Read;
    let mut header = [0u8; PROBS_HEADER_LEN];
    std::fs::File::open(path)
        .ok()?
        .read_exact(&mut header)
        .ok()?;
    let u32_at = |at: usize| u32::from_le_bytes(header[at..at + 4].try_into().unwrap());
    let u64_at = |at: usize| u64::from_le_bytes(header[at..at + 8].try_into().unwrap());
    if &header[..8] != PROBS_MAGIC
        || u32_at(8) != PROBS_VERSION
        || u32_at(12) != DETECT_ALGO_VERSION
    {
        return None;
    }
    let stamp = SourceStamp {
        size: u64_at(56),
        mtime_nanos: u64_at(64),
    };
    Some((header[24..56].try_into().unwrap(), stamp))
}

// Bumped from UNDHEAL1 to UNDHEAL2 because the source stamp joined
// provenance's hashed inputs: a pre-stamp heal file's provenance can never
// match a provenance hash computed with the new formula, so it would
// otherwise linger on disk unmatched forever instead of purging. Bumping the
// magic makes it fail the structural check (corrupt) and delete on sight,
// exactly like an old-version probs file.
pub const HEAL_MAGIC: &[u8; 8] = b"UNDHEAL2";
/// 2: checksummed payloads.
const HEAL_VERSION: u32 = 2;

/// Header layout (all little-endian):
/// magic(8) | version u32 | width u32 | height u32 | channels u8 | depth u8
/// | provenance(32) | mask_comp_len u64 | zstd(bitset) | values_comp_len u64
/// | zstd(values)
const HEAL_HEADER_LEN: usize = 8 + 4 + 4 + 4 + 1 + 1 + 32 + 8;

/// Provenance of a heal: any input that changes the output contributes.
/// Strokes are canonicalized as serde_json bytes (deterministic for
/// identical f32 bit patterns, which is exactly the invariant we want).
/// Hashed in a fixed, documented order: detection and healing algorithm
/// versions, threshold, dilate radius, strokes, detection key, inpainter
/// hash, then the source stamp (size LE, then mtime_nanos LE), and last the
/// smallest mark, only when it leaves something out: heals and exports from
/// before it existed keep their names.
pub fn heal_provenance(
    filter: crate::images::MarkFilter,
    dilate_radius: u32,
    strokes: &[crate::masks::Stroke],
    detection: &[u8; 32],
    inpainter_hash: &[u8; 32],
    source: &SourceStamp,
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(DETECT_ALGO_VERSION.to_le_bytes());
    hasher.update(HEAL_ALGO_VERSION.to_le_bytes());
    hasher.update(filter.threshold.to_le_bytes());
    hasher.update(dilate_radius.to_le_bytes());
    hasher.update(serde_json::to_vec(strokes).unwrap_or_default());
    hasher.update(detection);
    hasher.update(inpainter_hash);
    hasher.update(source.size.to_le_bytes());
    hasher.update(source.mtime_nanos.to_le_bytes());
    if filter.min_area > 1 {
        hasher.update(filter.min_area.to_le_bytes());
    }
    hasher.finalize().into()
}

/// Depth in bytes per channel value: 1 for u8, 2 for u16.
fn pixel_data_depth(data: &fd_io::PixelData) -> u8 {
    match data {
        fd_io::PixelData::U8(_) => 1,
        fd_io::PixelData::U16(_) => 2,
    }
}

/// Persists a heal as a delta: the mask (bitset, zstd) and the healed pixel
/// values inside it (native depth, zstd), plus the provenance. Atomic.
pub fn write_heal(
    path: &Path,
    original: &fd_io::ImageBuf,
    healed: &fd_io::ImageBuf,
    mask: &[bool],
    provenance: &[u8; 32],
) -> Result<(), String> {
    if healed.width != original.width
        || healed.height != original.height
        || healed.channels != original.channels
    {
        return Err("healed dimensions/channels do not match original".to_string());
    }
    let depth = pixel_data_depth(&original.data);
    if depth != pixel_data_depth(&healed.data) {
        return Err("healed depth does not match original".to_string());
    }

    let pixel_count = (original.width as usize)
        .checked_mul(original.height as usize)
        .ok_or_else(|| "dimensions overflow".to_string())?;
    if mask.len() != pixel_count {
        return Err(format!(
            "mask length {} does not match width*height {}",
            mask.len(),
            pixel_count
        ));
    }

    let channels = original.channels as usize;

    // Pack the mask into a row-major, LSB-first bitset.
    let bitset_len = pixel_count.div_ceil(8);
    let mut bitset = vec![0u8; bitset_len];
    for (i, &m) in mask.iter().enumerate() {
        if m {
            bitset[i / 8] |= 1 << (i % 8);
        }
    }

    // Collect the healed values at masked positions, row-major, native depth.
    let mut values: Vec<u8> = Vec::new();
    match &healed.data {
        fd_io::PixelData::U8(v) => {
            for (i, &m) in mask.iter().enumerate() {
                if m {
                    let base = i * channels;
                    values.extend_from_slice(&v[base..base + channels]);
                }
            }
        }
        fd_io::PixelData::U16(v) => {
            for (i, &m) in mask.iter().enumerate() {
                if m {
                    let base = i * channels;
                    for &sample in &v[base..base + channels] {
                        values.extend_from_slice(&sample.to_le_bytes());
                    }
                }
            }
        }
    }

    let mask_compressed = compress(&bitset, 3)?;
    let values_compressed = compress(&values, 3)?;

    let mut header = Vec::new();
    header.extend_from_slice(HEAL_MAGIC);
    header.extend_from_slice(&HEAL_VERSION.to_le_bytes());
    header.extend_from_slice(&original.width.to_le_bytes());
    header.extend_from_slice(&original.height.to_le_bytes());
    header.push(original.channels);
    header.push(depth * 8); // stored as bits (8 or 16), per file layout
    header.extend_from_slice(provenance);
    header.extend_from_slice(&(mask_compressed.len() as u64).to_le_bytes());
    header.extend_from_slice(&mask_compressed);
    header.extend_from_slice(&(values_compressed.len() as u64).to_le_bytes());
    header.extend_from_slice(&values_compressed);

    atomic_write(path, &header)
}

/// The fixed-size fields of a heal cache header, parsed once and shared by
/// every reader (`read_heal`'s full reconstruction and `heal_cache_matches`'s
/// header-only probe) so the byte layout is defined in exactly one place.
struct HealHeader {
    width: u32,
    height: u32,
    channels: u8,
    depth: u8,
    provenance: [u8; 32],
}

/// Parses magic + version + width + height + channels + depth + provenance
/// from the first `HEAL_HEADER_LEN` bytes of a heal cache file. `None` means
/// structurally invalid -- too short, wrong magic, or an unknown version --
/// exactly the class `read_heal` treats as corrupt (delete on sight). A
/// `Some` result says only "these fields parsed"; the stored dims/channels/
/// depth/provenance may still mismatch what the caller expected (a miss, not
/// corruption) -- callers compare them and decide.
fn parse_heal_header(bytes: &[u8]) -> Option<HealHeader> {
    if bytes.len() < HEAL_HEADER_LEN {
        return None;
    }
    if &bytes[0..8] != HEAL_MAGIC {
        return None;
    }
    let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    if version != HEAL_VERSION {
        return None;
    }
    let width = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
    let height = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
    let channels = bytes[20];
    let depth = bytes[21];
    let mut provenance = [0u8; 32];
    provenance.copy_from_slice(&bytes[22..54]);
    Some(HealHeader {
        width,
        height,
        channels,
        depth,
        provenance,
    })
}

/// Checks whether the heal-cache entry at `path` matches `provenance`,
/// reading only the fixed-size header (`HEAL_HEADER_LEN` bytes: magic,
/// version, dims/channels/depth, provenance) and never touching the mask or
/// values payload. Used by the healed-cached probe (`heal_cached` /
/// `healed_cached_all` in roll_commands.rs): the probe answers "would reactivating
/// this frame replay an existing heal" without paying for the zstd decode a
/// full `read_heal` costs, and without decoding the source image at all --
/// the probe has no `original` `ImageBuf` to compare dims against, but the
/// provenance hash already binds the source stamp (see `heal_provenance`),
/// so a provenance match alone is sufficient: it can only be produced by a
/// heal computed against the same source, threshold, strokes, and model
/// hashes as right now.
///
/// Absent file, truncated file, bad magic/version, or a provenance mismatch
/// are all treated the same: not a match, no error. Unlike `read_heal`, a
/// malformed file is NOT deleted here -- this may run once per frame across
/// a whole roll at open time, and a read-only probe must have no filesystem
/// side effect merely from being asked a question; `read_heal`'s real read
/// (triggered by an actual heal) still purges malformed files on sight.
pub fn heal_cache_matches(path: &Path, provenance: &[u8; 32]) -> bool {
    use std::io::Read;
    let mut file = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(_) => return false, // absent file is not a match, not an error
    };
    let mut header = [0u8; HEAL_HEADER_LEN];
    if file.read_exact(&mut header).is_err() {
        return false; // truncated file
    }
    match parse_heal_header(&header) {
        Some(h) => h.provenance == *provenance,
        None => false,
    }
}

/// Reconstructs the healed image (original + patch) IF the cache entry
/// matches the requested provenance and the original's dimensions/depth.
/// Returns the healed copy and the mask. None on any mismatch; malformed
/// files deleted on sight.
pub fn read_heal(
    path: &Path,
    original: &fd_io::ImageBuf,
    provenance: &[u8; 32],
) -> Option<(fd_io::ImageBuf, Vec<bool>)> {
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(_) => return None, // absent file is not corruption
    };

    let corrupt = || {
        let _ = std::fs::remove_file(path);
        None
    };

    let Some(header) = parse_heal_header(&bytes) else {
        return corrupt();
    };
    let mut offset = HEAL_HEADER_LEN - 8; // header ends right after provenance; mask_comp_len follows
    let stored_width = header.width;
    let stored_height = header.height;
    let stored_channels = header.channels;
    let stored_depth = header.depth;
    let stored_provenance = &header.provenance[..];

    // Structural bounds (magic/version/lengths) are corruption when wrong.
    // Well-formed-but-mismatched dims/depth/channels/provenance is a miss:
    // keep the file, return None.
    if stored_depth != 8 && stored_depth != 16 {
        return corrupt();
    }

    let original_depth = pixel_data_depth(&original.data) as u32 * 8;
    if stored_width != original.width
        || stored_height != original.height
        || stored_channels != original.channels
        || stored_depth as u32 != original_depth
    {
        return None;
    }

    if stored_provenance != provenance {
        return None;
    }

    // Read mask_comp_len.
    if bytes.len() < offset + 8 {
        return corrupt();
    }
    let mask_comp_len = u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap());
    offset += 8;

    let mask_comp_end = match (offset as u64).checked_add(mask_comp_len) {
        Some(e) if e <= bytes.len() as u64 => e as usize,
        _ => return corrupt(),
    };
    let mask_compressed = &bytes[offset..mask_comp_end];
    offset = mask_comp_end;

    let pixel_count = match (stored_width as usize).checked_mul(stored_height as usize) {
        Some(p) => p,
        None => return corrupt(),
    };
    let expected_bitset_len = pixel_count.div_ceil(8);

    let bitset = match zstd::bulk::decompress(mask_compressed, expected_bitset_len) {
        Ok(b) => b,
        Err(_) => return corrupt(),
    };
    if bitset.len() != expected_bitset_len {
        return corrupt();
    }

    // Read values_comp_len.
    if bytes.len() < offset + 8 {
        return corrupt();
    }
    let values_comp_len = u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap());
    offset += 8;

    let values_comp_end = match (offset as u64).checked_add(values_comp_len) {
        Some(e) if e <= bytes.len() as u64 => e as usize,
        _ => return corrupt(),
    };
    let values_compressed = &bytes[offset..values_comp_end];
    offset = values_comp_end;

    // No trailing garbage.
    if offset != bytes.len() {
        return corrupt();
    }

    // Popcount from the *decompressed, validated* bitset bounds the values
    // decompression -- this must be computed before decompressing values.
    let mask: Vec<bool> = (0..pixel_count)
        .map(|i| (bitset[i / 8] >> (i % 8)) & 1 == 1)
        .collect();
    let popcount = mask.iter().filter(|&&m| m).count();

    let channels = stored_channels as usize;
    let depth_bytes = (stored_depth as usize) / 8;
    let expected_values_len = match popcount
        .checked_mul(channels)
        .and_then(|v| v.checked_mul(depth_bytes))
    {
        Some(v) => v,
        None => return corrupt(),
    };

    let values = match zstd::bulk::decompress(values_compressed, expected_values_len) {
        Ok(v) => v,
        Err(_) => return corrupt(),
    };
    if values.len() != expected_values_len {
        return corrupt();
    }

    // Reconstruct: clone original, scatter values into masked positions.
    let mut result_data = original.data.clone();
    match &mut result_data {
        fd_io::PixelData::U8(out) => {
            let mut vi = 0usize;
            for (i, &m) in mask.iter().enumerate() {
                if m {
                    let base = i * channels;
                    out[base..base + channels].copy_from_slice(&values[vi..vi + channels]);
                    vi += channels;
                }
            }
        }
        fd_io::PixelData::U16(out) => {
            let mut vi = 0usize;
            for (i, &m) in mask.iter().enumerate() {
                if m {
                    let base = i * channels;
                    for c in 0..channels {
                        let sample = u16::from_le_bytes([values[vi], values[vi + 1]]);
                        out[base + c] = sample;
                        vi += 2;
                    }
                }
            }
        }
    }

    let result = fd_io::ImageBuf {
        width: original.width,
        height: original.height,
        channels: original.channels,
        data: result_data,
        icc: original.icc.clone(),
        exif: original.exif.clone(),
    };

    Some((result, mask))
}

pub const PYRAMID_MAGIC: &[u8; 8] = b"UNDPYRA1";
/// 3: whether the scan's colour profile was ignored.
pub const PYRAMID_VERSION: u32 = 3;

/// Top-level header length: magic(8) | version(4) | algo version(4) |
/// level_count(4) | size(8) | mtime_nanos(8) | profile ignored(1). Per-level
/// header (width(4) | height(4) | comp_len(8)) follows separately, once per
/// level.
const PYRAMID_HEADER_LEN: usize = 8 + 4 + 4 + 4 + 8 + 8 + 1;
const PYRAMID_LEVEL_HEADER_LEN: usize = 4 + 4 + 8;

/// A pyramid always has a base level; anything claiming more than this is
/// almost certainly a corrupted length field rather than a real pyramid --
/// `fd_tiles::Pyramid::build` halves dimensions each level down to
/// `TILE_SIZE`, so even a gigapixel scan tops out well under this cap.
const MAX_PYRAMID_LEVELS: u32 = 32;

/// Upper bound on a single level's decompressed RGBA size (2 GiB).
/// `zstd::bulk::decompress` allocates its capacity argument EAGERLY
/// (`Vec::with_capacity`) before decompressing a single byte, so a
/// ~100-byte crafted file claiming a 65535x65535 level would otherwise
/// drive a ~17GB allocation attempt straight from untrusted header bytes.
/// Any level claiming more than this is the corrupt class (delete + None),
/// checked BEFORE the decompress call. Generously above any real level:
/// level 0 of a 24000x20000 scan is 1.92GB.
const MAX_PYRAMID_LEVEL_BYTES: usize = 2 << 30;

/// Writes the display pyramid: header
/// magic(8) | version(4) | algo version(4) | level_count(4) | size(8) |
/// mtime_nanos(8) | profile ignored(1)
/// then per level: width(4) | height(4) | comp_len(8) | zstd payload.
/// zstd level 1, not the probs codec's 3: RGBA film grain barely
/// compresses at any level, and this write runs once per fresh build --
/// encode speed is worth more than a few percent of disk.
pub fn write_pyramid(path: &Path, pyramid: &Pyramid, stamp: &SourceStamp) -> Result<(), String> {
    let level_count: u32 = pyramid
        .levels
        .len()
        .try_into()
        .map_err(|_| "too many levels".to_string())?;

    let mut header = Vec::new();
    header.extend_from_slice(PYRAMID_MAGIC);
    header.extend_from_slice(&PYRAMID_VERSION.to_le_bytes());
    header.extend_from_slice(&PYRAMID_ALGO_VERSION.to_le_bytes());
    header.extend_from_slice(&level_count.to_le_bytes());
    header.extend_from_slice(&stamp.size.to_le_bytes());
    header.extend_from_slice(&stamp.mtime_nanos.to_le_bytes());
    header.push(pyramid.profile_ignored as u8);

    for level in &pyramid.levels {
        let expected_len = (level.width as usize)
            .checked_mul(level.height as usize)
            .and_then(|p| p.checked_mul(4))
            .ok_or_else(|| "level dimensions overflow".to_string())?;
        if level.rgba.len() != expected_len {
            return Err(format!(
                "level rgba length {} does not match width*height*4 {}",
                level.rgba.len(),
                expected_len
            ));
        }

        let compressed = compress(&level.rgba, 1)?;

        header.extend_from_slice(&level.width.to_le_bytes());
        header.extend_from_slice(&level.height.to_le_bytes());
        header.extend_from_slice(&(compressed.len() as u64).to_le_bytes());
        header.extend_from_slice(&compressed);
    }

    atomic_write(path, &header)
}

/// Reads a cached pyramid. None on: missing file, stamp mismatch
/// (source changed -- file kept, house mismatch-keep rule), or corrupt
/// structure OR incoherent shape (file deleted on sight).
///
/// `expected_level0` is the just-decoded source image's dims; the caller
/// always has them because the native decode is unconditional and precedes
/// the cache read. Shape validation runs as a header-only pre-pass BEFORE
/// any decompression: the per-level layout (width | height | comp_len |
/// payload) makes payloads skippable, so the pre-pass walks every level's
/// dims triple first and checks that level 0 equals `expected_level0`, that
/// every subsequent level is exactly `fd_tiles::downsample_dims` of the
/// previous (the single source of truth `Pyramid::build`'s own downsample
/// derives its dims from), and that the chain terminates exactly where
/// `Pyramid::build` would stop (last level's longest side <= `TILE_SIZE`,
/// no level before or after that point). Only a file whose whole shape
/// checks out gets a single byte decompressed.
///
/// Pre-pass ordering is the aggregate-bomb defense: without it, a planted
/// 32-level non-halving file with ~2GB-claiming headers backed by tiny
/// zstd'd zeros would materialize ~64GB transiently before any shape
/// verdict. With it, a file must present a full coherent halving chain from
/// the real image dims to earn decompression, which bounds the aggregate
/// decompressed size to ~4/3 of level 0 by construction (a geometric series
/// in quarters: 1 + 1/4 + 1/16 + ... < 4/3). Shape violations are the
/// corrupt class, not mismatch-keep: unlike a stamp mismatch, an incoherent
/// file can never become valid by retrying the same read later. An
/// incoherent shape is also unsafe to hand to `Pyramid::tile` (its grid
/// arithmetic assumes levels a real build produced).
///
/// Every level's rgba length is validated as width*height*4 with checked
/// arithmetic, and each decompression is bounded to that expected size.
pub fn read_pyramid(
    path: &Path,
    stamp: &SourceStamp,
    expected_level0: (u32, u32),
) -> Option<Pyramid> {
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(_) => return None, // absent file is not corruption
    };

    let corrupt = || {
        let _ = std::fs::remove_file(path);
        None
    };

    if bytes.len() < PYRAMID_HEADER_LEN {
        return corrupt();
    }

    let mut offset = 0;

    if &bytes[offset..offset + 8] != PYRAMID_MAGIC {
        return corrupt();
    }
    offset += 8;

    let version = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
    offset += 4;
    let algo_version = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
    offset += 4;
    if version != PYRAMID_VERSION || algo_version != PYRAMID_ALGO_VERSION {
        return corrupt();
    }

    let level_count = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
    offset += 4;
    // A pyramid always has a base level; zero is corrupt, not a valid
    // "empty" pyramid. The upper cap guards against a crafted/garbled
    // count driving an unbounded per-level read loop.
    if level_count == 0 || level_count > MAX_PYRAMID_LEVELS {
        return corrupt();
    }

    // Stamp check FIRST, before any structural per-level parsing: a
    // well-formed pyramid for a different source file is a miss (file
    // kept), not corruption, and that verdict must not be preempted by a
    // later structural check on data we don't even need in the mismatch
    // case.
    let stored_size = u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap());
    offset += 8;
    let stored_mtime_nanos = u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap());
    offset += 8;

    if stored_size != stamp.size || stored_mtime_nanos != stamp.mtime_nanos {
        return None; // stamp mismatch is not corruption
    }

    let profile_ignored = match bytes[offset] {
        0 => false,
        1 => true,
        _ => return corrupt(),
    };
    offset += 1;

    // PASS 1: header-only structure + shape walk. Payloads are skipped by
    // offset arithmetic; nothing is decompressed until the entire chain of
    // dims has been proven coherent (see the doc comment for why this
    // ordering is the bomb defense, not a style choice).
    struct LevelHeader {
        width: u32,
        height: u32,
        payload_start: usize,
        payload_end: usize,
        expected_len: usize,
    }
    let mut headers: Vec<LevelHeader> = Vec::with_capacity(level_count as usize);
    for i in 0..level_count {
        if bytes.len() < offset + PYRAMID_LEVEL_HEADER_LEN {
            return corrupt();
        }

        let width = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
        offset += 4;
        let height = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
        offset += 4;
        let comp_len = u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap());
        offset += 8;

        let payload_start = offset;
        let payload_end = match (offset as u64).checked_add(comp_len) {
            Some(e) if e <= bytes.len() as u64 => e as usize,
            _ => return corrupt(), // crafted/oversized length or truncated file
        };
        offset = payload_end;

        // Shape: level 0 must match the just-decoded image; every later
        // level must be exactly the halving of the one before it, and a
        // later level may only exist if the previous one was still above
        // TILE_SIZE (Pyramid::build would have stopped otherwise).
        if i == 0 {
            if (width, height) != expected_level0 {
                return corrupt();
            }
        } else {
            let prev = headers.last().expect("i > 0 implies a previous header");
            if prev.width.max(prev.height) <= TILE_SIZE {
                return corrupt(); // extra level past the terminal one
            }
            if (width, height) != downsample_dims(prev.width, prev.height) {
                return corrupt();
            }
        }

        let expected_len = match (width as usize)
            .checked_mul(height as usize)
            .and_then(|p| p.checked_mul(4))
        {
            Some(l) => l,
            None => return corrupt(),
        };

        // Cap the claimed size BEFORE it can ever reach the decompressor:
        // zstd::bulk::decompress allocates its capacity argument eagerly,
        // so an unchecked header-claimed size is a memory-DoS lever. With
        // shape validation pinning level 0 to the real image dims this is
        // defense in depth, not the primary guard.
        if expected_len > MAX_PYRAMID_LEVEL_BYTES {
            return corrupt();
        }

        headers.push(LevelHeader {
            width,
            height,
            payload_start,
            payload_end,
            expected_len,
        });
    }

    // No trailing garbage after the last level.
    if offset != bytes.len() {
        return corrupt();
    }

    // The last level must actually be terminal: Pyramid::build stops
    // exactly when the longest side drops to TILE_SIZE or below, never
    // earlier (missing levels) and never later (checked per level above).
    let last = headers.last().expect("level_count >= 1");
    if last.width.max(last.height) > TILE_SIZE {
        return corrupt();
    }

    // PASS 2: bounded decompression, only now that the whole shape is
    // proven coherent.
    let mut levels = Vec::with_capacity(headers.len());
    for header in &headers {
        let compressed = &bytes[header.payload_start..header.payload_end];
        // Bounded decompression: a payload that decompresses to more than
        // expected_len errors, catching both decompress-bombs and a
        // dimensions/payload disagreement in one shot. Equal-but-short
        // payloads are caught by the length check right after.
        let rgba = match zstd::bulk::decompress(compressed, header.expected_len) {
            Ok(r) => r,
            Err(_) => return corrupt(),
        };
        if rgba.len() != header.expected_len {
            return corrupt();
        }
        levels.push(Level {
            width: header.width,
            height: header.height,
            rgba,
        });
    }

    Some(Pyramid {
        levels,
        profile_ignored,
    })
}

/// Deletes the oldest-mtime `*.pyr` files under `dir` until the total size
/// of the remaining ones is at or under `budget_bytes`. `keep` (the file
/// just written by this same background task) is never deleted, even if
/// its mtime makes it look oldest -- pruning the entry that motivated the
/// prune in the first place would defeat the point of caching it. Every
/// step (dir listing, stat, delete) is best-effort: an IO error on any one
/// file is skipped rather than aborting the whole prune, mirroring the
/// write-failure discipline (debug-eprintln, never surfaced) one layer up
/// in the caller.
pub fn prune_pyramid_cache(dir: &Path, budget_bytes: u64, keep: &Path) {
    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        Err(_) => return,
    };

    let mut files: Vec<(std::path::PathBuf, u64, std::time::SystemTime)> = Vec::new();
    let mut total: u64 = 0;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("pyr") {
            continue;
        }
        // Another frame's write in progress; its temp keeps the extension.
        if entry.file_name().to_string_lossy().contains(TEMP_MARK) {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        let Ok(mtime) = meta.modified() else {
            continue;
        };
        total += meta.len();
        files.push((path, meta.len(), mtime));
    }

    if total <= budget_bytes {
        return;
    }

    // Oldest mtime first; touch-on-read keeps recently-hit entries fresh so
    // this degrades to true LRU rather than FIFO (see read path caller).
    files.sort_by_key(|(_, _, mtime)| *mtime);

    for (path, size, _) in files {
        if total <= budget_bytes {
            break;
        }
        if path == keep {
            continue;
        }
        if std::fs::remove_file(&path).is_ok() {
            total = total.saturating_sub(size);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(threshold: f32) -> crate::images::MarkFilter {
        crate::images::MarkFilter {
            threshold,
            min_area: 0,
        }
    }

    #[test]
    fn sweep_removes_only_stale_write_temps() {
        let dir = tempfile::tempdir().unwrap();
        let stale_a = dir.path().join("frame.tif.probs.tmp-unduster-999-0");
        let stale_b = dir.path().join("frame.tif.pyr.tmp-unduster-999-3");
        let real_probs = dir.path().join("frame.tif.probs");
        let real_pyr = dir.path().join("frame.tif.pyr");
        for p in [&stale_a, &stale_b, &real_probs, &real_pyr] {
            std::fs::write(p, b"x").unwrap();
        }

        // max_age zero: everything counts as stale, so only the filename
        // filter decides what goes.
        let removed = sweep_stale_temps(dir.path(), std::time::Duration::ZERO);
        assert_eq!(removed, 2);
        assert!(!stale_a.exists());
        assert!(!stale_b.exists());
        assert!(real_probs.exists());
        assert!(real_pyr.exists());

        // A temp younger than max_age survives: it may belong to a write
        // still in flight (a straggler job finishing against this roll).
        let live = dir.path().join("frame.tif.heal.tmp-unduster-1000-0");
        std::fs::write(&live, b"x").unwrap();
        assert_eq!(
            sweep_stale_temps(dir.path(), std::time::Duration::from_secs(3600)),
            0
        );
        assert!(live.exists());
    }

    #[test]
    fn sweep_of_a_missing_dir_is_a_quiet_noop() {
        // A roll that has never cached anything has no cache dir at all.
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(
            sweep_stale_temps(&dir.path().join("nope"), std::time::Duration::ZERO),
            0
        );
    }

    // The same on-disk bytes the pre-u8 write path produced by quantizing
    // ((i % 97) / 96.0): compressible enough that the corruption tests'
    // byte flips reliably break the zstd frame (a raw 0..255 ramp would be
    // stored nearly uncompressed and a flipped payload byte could decode
    // "cleanly" to the right length).
    fn synth_probs(n: usize) -> Vec<u8> {
        (0..n)
            .map(|i| ((i % 97) as f32 / 96.0 * 255.0).round() as u8)
            .collect()
    }

    fn stamp() -> SourceStamp {
        SourceStamp {
            size: 1234,
            mtime_nanos: 5_678_901_234,
        }
    }

    #[test]
    fn probs_round_trip_is_byte_identical() {
        // The codec stores and returns u8 directly now -- no
        // quantize-dequantize-requantize drift is possible, so every byte
        // must survive the round trip exactly, not just within half a
        // quantum.
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.probs");
        let probs = synth_probs(64 * 48);
        let hash = [7u8; 32];
        let s = stamp();
        write_probs(&p, &probs, 64, 48, &hash, &s).unwrap();
        let back = read_probs(&p, 64, 48, &hash, &s).expect("cache readable");
        assert_eq!(back, probs);
    }

    #[test]
    fn probs_reject_wrong_dims_hash_and_corruption() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.probs");
        let probs = synth_probs(16 * 16);
        let s = stamp();
        write_probs(&p, &probs, 16, 16, &[1u8; 32], &s).unwrap();
        assert!(read_probs(&p, 16, 17, &[1u8; 32], &s).is_none()); // dims
        assert!(p.exists(), "dim mismatch is not corruption; file kept");
        assert!(read_probs(&p, 16, 16, &[2u8; 32], &s).is_none()); // detector changed
        assert!(p.exists(), "hash mismatch is not corruption; file kept");
        let mut bytes = std::fs::read(&p).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xff;
        std::fs::write(&p, &bytes).unwrap();
        assert!(read_probs(&p, 16, 16, &[1u8; 32], &s).is_none()); // corrupt payload
        assert!(!p.exists(), "corrupt file deleted on sight");
        assert!(read_probs(&p, 16, 16, &[1u8; 32], &s).is_none()); // absent -> None
    }

    #[test]
    fn probs_reject_stamp_mismatch() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.probs");
        let probs = synth_probs(16 * 16);
        let s = stamp();
        write_probs(&p, &probs, 16, 16, &[1u8; 32], &s).unwrap();
        let mismatched = SourceStamp {
            size: s.size + 1,
            mtime_nanos: s.mtime_nanos,
        };
        assert!(read_probs(&p, 16, 16, &[1u8; 32], &mismatched).is_none());
        assert!(p.exists(), "stamp mismatch is not corruption; file kept");
    }

    #[test]
    fn probs_cache_key_reads_back_what_was_written() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.probs");
        assert_eq!(probs_cache_key(&p), None);
        write_probs(&p, &synth_probs(16 * 16), 16, 16, &[7u8; 32], &stamp()).unwrap();
        assert_eq!(probs_cache_key(&p), Some(([7u8; 32], stamp())));
        // Other format, other algorithm, cut short: no answer, file kept.
        let good = std::fs::read(&p).unwrap();
        for at in [8, 12] {
            let mut bytes = good.clone();
            bytes[at] ^= 0xff;
            std::fs::write(&p, &bytes).unwrap();
            assert_eq!(probs_cache_key(&p), None);
        }
        std::fs::write(&p, &good[..PROBS_HEADER_LEN - 1]).unwrap();
        assert_eq!(probs_cache_key(&p), None);
        assert!(p.exists());
    }

    #[test]
    fn old_version_probs_purge_on_sight() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.probs");
        let probs = synth_probs(16 * 16);
        let s = stamp();
        write_probs(&p, &probs, 16, 16, &[1u8; 32], &s).unwrap();

        // Patch the format version (offset 8..12) down to 1 -- this
        // simulates a pre-stamp cache file surviving an upgrade; it must be
        // treated as corrupt (unknown/unsupported version) and purged, not
        // silently reused without a stamp check.
        let written = std::fs::read(&p).unwrap();
        let mut bytes = written.clone();
        bytes[8..12].copy_from_slice(&1u32.to_le_bytes());
        std::fs::write(&p, &bytes).unwrap();

        assert!(read_probs(&p, 16, 16, &[1u8; 32], &s).is_none());
        assert!(!p.exists(), "old version file is deleted on sight");

        // Same for probabilities made by another version of the detection code.
        let mut bytes = written;
        bytes[12..16].copy_from_slice(&(DETECT_ALGO_VERSION + 1).to_le_bytes());
        std::fs::write(&p, &bytes).unwrap();
        assert!(read_probs(&p, 16, 16, &[1u8; 32], &s).is_none());
        assert!(!p.exists(), "other algorithm version is deleted on sight");
    }

    #[test]
    fn crafted_length_does_not_panic() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.probs");
        let probs = synth_probs(16 * 16);
        let hash = [1u8; 32];
        let s = stamp();
        write_probs(&p, &probs, 16, 16, &hash, &s).unwrap();

        // Overwrite the compressed_len field, the header's last, with u64::MAX.
        let len_off = PROBS_HEADER_LEN - 8;
        let mut bytes = std::fs::read(&p).unwrap();
        bytes[len_off..len_off + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        std::fs::write(&p, &bytes).unwrap();

        assert!(read_probs(&p, 16, 16, &hash, &s).is_none());
        assert!(!p.exists(), "crafted length is treated as corruption");
    }

    #[test]
    fn oversized_decompression_is_rejected_bounded() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.probs");
        let width: u32 = 16;
        let height: u32 = 16; // expected decompressed size = 256 bytes
        let s = stamp();

        // zstd frame that decompresses to 1MB of zeros -- wildly more than
        // the 256 bytes the header claims.
        let bomb_payload = vec![0u8; 1024 * 1024];
        let compressed = zstd::encode_all(&bomb_payload[..], 3).unwrap();

        let mut header = Vec::new();
        header.extend_from_slice(PROBS_MAGIC);
        header.extend_from_slice(&PROBS_VERSION.to_le_bytes());
        header.extend_from_slice(&DETECT_ALGO_VERSION.to_le_bytes());
        header.extend_from_slice(&width.to_le_bytes());
        header.extend_from_slice(&height.to_le_bytes());
        header.extend_from_slice(&[3u8; 32]);
        header.extend_from_slice(&s.size.to_le_bytes());
        header.extend_from_slice(&s.mtime_nanos.to_le_bytes());
        header.extend_from_slice(&(compressed.len() as u64).to_le_bytes());
        header.extend_from_slice(&compressed);

        std::fs::write(&p, &header).unwrap();

        // Bounded decompression must reject (not allocate 1MB and then
        // reject after the fact) -- we can only assert on the outcome:
        // rejection plus deletion, since allocation size isn't observable
        // from a test.
        assert!(read_probs(&p, width, height, &[3u8; 32], &s).is_none());
        assert!(
            !p.exists(),
            "oversized decompression is treated as corruption"
        );
    }

    #[test]
    fn probs_write_is_atomic() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.probs");
        write_probs(&p, &synth_probs(8 * 8), 8, 8, &[0u8; 32], &stamp()).unwrap();
        // no tmp siblings left behind
        let leftovers: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .filter(|e| e.as_ref().unwrap().file_name() != "a.probs")
            .collect();
        assert!(leftovers.is_empty(), "{leftovers:?}");
    }

    fn noisy8(w: u32, h: u32) -> fd_io::ImageBuf {
        let n = (w * h * 3) as usize;
        let mut s = 0x9E3779B97F4A7C15u64;
        let data: Vec<u8> = (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 56) as u8
            })
            .collect();
        fd_io::ImageBuf {
            width: w,
            height: h,
            channels: 3,
            data: fd_io::PixelData::U8(data),
            icc: None,
            exif: None,
        }
    }

    fn noisy16(w: u32, h: u32) -> fd_io::ImageBuf {
        let n = (w * h * 3) as usize;
        let mut s = 0x2545F4914F6CDD1Du64;
        let data: Vec<u16> = (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 48) as u16
            })
            .collect();
        fd_io::ImageBuf {
            width: w,
            height: h,
            channels: 3,
            data: fd_io::PixelData::U16(data),
            icc: Some(vec![1, 2, 3]),
            exif: None,
        }
    }

    #[test]
    fn heal_delta_round_trips_bit_exact_u8() {
        // The reference rolls are 8-bit JPEGs, so U8 is the dominant
        // production depth; the gather/scatter branches are depth-specific
        // and each needs its own bit-exact pin.
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.heal");
        let original = noisy8(40, 30);
        let mut healed = original.clone();
        let mut mask = vec![false; 40 * 30];
        for y in 5..12 {
            for x in 20..35 {
                mask[y * 40 + x] = true;
            }
        }
        if let fd_io::PixelData::U8(v) = &mut healed.data {
            for (i, &m) in mask.iter().enumerate() {
                if m {
                    for c in 0..3 {
                        v[i * 3 + c] = v[i * 3 + c].wrapping_add(10 + c as u8);
                    }
                }
            }
        }
        let prov = heal_provenance(at(0.5), 2, &[], &[3u8; 32], &[4u8; 32], &stamp());
        write_heal(&p, &original, &healed, &mask, &prov).unwrap();
        let (back, back_mask) = read_heal(&p, &original, &prov).expect("cache hit");
        assert_eq!(back_mask, mask);
        let (fd_io::PixelData::U8(a), fd_io::PixelData::U8(b)) = (&healed.data, &back.data) else {
            panic!("depth changed");
        };
        assert_eq!(a, b, "U8 reconstruction must be bit-exact");
    }

    #[test]
    fn heal_delta_round_trips_bit_exact() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.heal");
        let original = noisy16(40, 30);
        let mut healed = original.clone();
        let mut mask = vec![false; 40 * 30];
        for y in 5..12 {
            for x in 20..35 {
                mask[y * 40 + x] = true;
            }
        }
        if let fd_io::PixelData::U16(v) = &mut healed.data {
            for (i, &m) in mask.iter().enumerate() {
                if m {
                    for c in 0..3 {
                        v[i * 3 + c] = v[i * 3 + c].wrapping_add(1000 + c as u16);
                    }
                }
            }
        }
        let prov = heal_provenance(at(0.5), 2, &[], &[3u8; 32], &[4u8; 32], &stamp());
        write_heal(&p, &original, &healed, &mask, &prov).unwrap();
        let (back, back_mask) = read_heal(&p, &original, &prov).expect("cache hit");
        assert_eq!(back_mask, mask);
        let (fd_io::PixelData::U16(a), fd_io::PixelData::U16(b)) = (&healed.data, &back.data)
        else {
            panic!("depth changed");
        };
        assert_eq!(a, b, "reconstruction must be bit-exact");
        assert_eq!(back.icc, original.icc, "metadata rides the original");
    }

    #[test]
    fn heal_delta_rejects_provenance_mismatch() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.heal");
        let original = noisy16(16, 16);
        let healed = original.clone();
        let mask = vec![false; 256];
        let prov = heal_provenance(at(0.5), 2, &[], &[3u8; 32], &[4u8; 32], &stamp());
        write_heal(&p, &original, &healed, &mask, &prov).unwrap();
        let other = heal_provenance(at(0.51), 2, &[], &[3u8; 32], &[4u8; 32], &stamp());
        assert!(read_heal(&p, &original, &other).is_none());
        assert!(p.exists(), "provenance miss keeps the file");
    }

    #[test]
    fn heal_provenance_distinguishes_every_input() {
        let base = heal_provenance(at(0.5), 2, &[], &[0u8; 32], &[0u8; 32], &stamp());
        let stroke = crate::masks::Stroke {
            erase: false,
            radius: 5.0,
            points: vec![[1.0, 2.0]],
            boxes: false,
            radii: vec![],
        };
        assert_ne!(
            base,
            heal_provenance(at(0.6), 2, &[], &[0u8; 32], &[0u8; 32], &stamp())
        );
        assert_ne!(
            base,
            heal_provenance(at(0.5), 3, &[], &[0u8; 32], &[0u8; 32], &stamp())
        );
        assert_ne!(
            base,
            heal_provenance(
                at(0.5),
                2,
                std::slice::from_ref(&stroke),
                &[0u8; 32],
                &[0u8; 32],
                &stamp()
            )
        );
        assert_ne!(
            base,
            heal_provenance(at(0.5), 2, &[], &[1u8; 32], &[0u8; 32], &stamp())
        );
        assert_ne!(
            base,
            heal_provenance(at(0.5), 2, &[], &[0u8; 32], &[1u8; 32], &stamp())
        );
        let other_stamp = SourceStamp {
            size: stamp().size + 1,
            mtime_nanos: stamp().mtime_nanos,
        };
        assert_ne!(
            base,
            heal_provenance(at(0.5), 2, &[], &[0u8; 32], &[0u8; 32], &other_stamp)
        );
        // A smallest mark of 1 px leaves nothing out, so the heals and exports
        // from before there was one keep their provenance.
        let at_least = |min_area| {
            let filter = crate::images::MarkFilter {
                min_area,
                ..at(0.5)
            };
            heal_provenance(filter, 2, &[], &[0u8; 32], &[0u8; 32], &stamp())
        };
        assert_eq!(base, at_least(1));
        assert_ne!(base, at_least(2));
        assert_ne!(at_least(2), at_least(3));
    }

    #[test]
    fn heal_provenance_starts_with_the_algorithm_versions() {
        let digest = |detect: u32, heal: u32| -> [u8; 32] {
            let mut hasher = Sha256::new();
            hasher.update(detect.to_le_bytes());
            hasher.update(heal.to_le_bytes());
            hasher.update(0.5f32.to_le_bytes());
            hasher.update(2u32.to_le_bytes());
            hasher.update(b"[]");
            hasher.update([3u8; 32]);
            hasher.update([4u8; 32]);
            hasher.update(stamp().size.to_le_bytes());
            hasher.update(stamp().mtime_nanos.to_le_bytes());
            hasher.finalize().into()
        };
        let now = heal_provenance(at(0.5), 2, &[], &[3u8; 32], &[4u8; 32], &stamp());
        assert_eq!(now, digest(DETECT_ALGO_VERSION, HEAL_ALGO_VERSION));
        // Bumping either one makes every earlier heal a miss.
        assert_ne!(now, digest(DETECT_ALGO_VERSION + 1, HEAL_ALGO_VERSION));
        assert_ne!(now, digest(DETECT_ALGO_VERSION, HEAL_ALGO_VERSION + 1));
    }

    #[test]
    fn old_magic_heal_purges() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.heal");
        let original = noisy16(16, 16);
        let healed = original.clone();
        let mask = vec![false; 256];
        let prov = heal_provenance(at(0.5), 2, &[], &[3u8; 32], &[4u8; 32], &stamp());
        write_heal(&p, &original, &healed, &mask, &prov).unwrap();

        // Patch the magic to the pre-stamp value -- a heal file written
        // before the stamp was folded into provenance must not be reused;
        // it should purge on first read, not linger unmatched forever.
        let mut bytes = std::fs::read(&p).unwrap();
        bytes[0..8].copy_from_slice(b"UNDHEAL1");
        std::fs::write(&p, &bytes).unwrap();

        assert!(read_heal(&p, &original, &prov).is_none());
        assert!(!p.exists(), "old magic heal file is deleted on sight");
    }

    #[test]
    fn heal_crafted_values_length_does_not_panic() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.heal");
        let original = noisy16(16, 16);
        let healed = original.clone();
        let mask = vec![false; 256];
        let prov = heal_provenance(at(0.5), 2, &[], &[3u8; 32], &[4u8; 32], &stamp());
        write_heal(&p, &original, &healed, &mask, &prov).unwrap();

        // Header layout: magic(8) version(4) width(4) height(4) channels(1)
        // depth(1) provenance(32) mask_comp_len(8) <mask bytes> values_comp_len(8) ...
        let mut bytes = std::fs::read(&p).unwrap();
        let mask_len_off = 8 + 4 + 4 + 4 + 1 + 1 + 32;
        let mask_comp_len =
            u64::from_le_bytes(bytes[mask_len_off..mask_len_off + 8].try_into().unwrap());
        let values_len_off = mask_len_off + 8 + mask_comp_len as usize;
        bytes[values_len_off..values_len_off + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        std::fs::write(&p, &bytes).unwrap();

        assert!(read_heal(&p, &original, &prov).is_none());
        assert!(
            !p.exists(),
            "crafted values length is treated as corruption"
        );
    }

    #[test]
    fn heal_oversized_values_decompression_is_rejected_bounded() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.heal");
        let original = noisy16(16, 16);
        let healed = original.clone();
        let mut mask = vec![false; 256];
        mask[0] = true; // one masked pixel -> expects 1 * 3 * 2 = 6 bytes of values
        let prov = heal_provenance(at(0.5), 2, &[], &[3u8; 32], &[4u8; 32], &stamp());
        write_heal(&p, &original, &healed, &mask, &prov).unwrap();

        // Replace the values section with a zstd frame that decompresses to
        // far more than the 6 bytes the mask popcount implies.
        let mask_len_off = 8 + 4 + 4 + 4 + 1 + 1 + 32;
        let mut bytes = std::fs::read(&p).unwrap();
        let mask_comp_len =
            u64::from_le_bytes(bytes[mask_len_off..mask_len_off + 8].try_into().unwrap());
        let values_len_off = mask_len_off + 8 + mask_comp_len as usize;

        let bomb_payload = vec![0u8; 1024 * 1024];
        let compressed = zstd::encode_all(&bomb_payload[..], 3).unwrap();

        let mut new_bytes = bytes[..values_len_off].to_vec();
        new_bytes.extend_from_slice(&(compressed.len() as u64).to_le_bytes());
        new_bytes.extend_from_slice(&compressed);
        bytes = new_bytes;
        std::fs::write(&p, &bytes).unwrap();

        assert!(read_heal(&p, &original, &prov).is_none());
        assert!(
            !p.exists(),
            "oversized values decompression is treated as corruption"
        );
    }

    #[test]
    fn heal_cache_matches_true_on_a_matching_provenance() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.heal");
        let original = noisy16(16, 16);
        let healed = original.clone();
        let mask = vec![false; 256];
        let prov = heal_provenance(at(0.5), 2, &[], &[3u8; 32], &[4u8; 32], &stamp());
        write_heal(&p, &original, &healed, &mask, &prov).unwrap();

        assert!(heal_cache_matches(&p, &prov));
    }

    #[test]
    fn heal_cache_matches_false_on_provenance_drift_or_absence() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.heal");
        let original = noisy16(16, 16);
        let healed = original.clone();
        let mask = vec![false; 256];
        let prov = heal_provenance(at(0.5), 2, &[], &[3u8; 32], &[4u8; 32], &stamp());
        write_heal(&p, &original, &healed, &mask, &prov).unwrap();

        let drifted = heal_provenance(at(0.51), 2, &[], &[3u8; 32], &[4u8; 32], &stamp());
        assert!(!heal_cache_matches(&p, &drifted));

        // Absent file: no cache entry at all is simply not a match, not an
        // error -- mirrors every other cache probe's absent-is-a-miss rule.
        let absent = dir.path().join("nope.heal");
        assert!(!heal_cache_matches(&absent, &prov));
    }

    #[test]
    fn heal_cache_matches_never_reads_the_payload() {
        // The whole point of a header-only probe is that it must not pay for
        // (or be fooled or crashed by) a corrupt/bomb payload -- only the
        // fixed-size header, which the provenance hash alone lives in, is
        // read. Corrupt the mask+values payload bytes after a valid write and
        // confirm the match still succeeds (proving the payload was never
        // touched) and the file is left alone (a read-only probe must have no
        // filesystem side effects).
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.heal");
        let original = noisy16(16, 16);
        let healed = original.clone();
        let mask = vec![false; 256];
        let prov = heal_provenance(at(0.5), 2, &[], &[3u8; 32], &[4u8; 32], &stamp());
        write_heal(&p, &original, &healed, &mask, &prov).unwrap();

        let mut bytes = std::fs::read(&p).unwrap();
        let payload_start = HEAL_HEADER_LEN;
        for b in &mut bytes[payload_start..] {
            *b ^= 0xff;
        }
        std::fs::write(&p, &bytes).unwrap();

        assert!(
            heal_cache_matches(&p, &prov),
            "a header-only probe must match on provenance alone, \
             regardless of a corrupt payload"
        );
        assert!(p.exists(), "a read-only probe must never delete the file");
    }

    #[test]
    fn heal_cache_matches_rejects_truncated_or_wrong_magic_files() {
        let dir = tempfile::tempdir().unwrap();
        let prov = heal_provenance(at(0.5), 2, &[], &[3u8; 32], &[4u8; 32], &stamp());

        let short = dir.path().join("short.heal");
        std::fs::write(&short, vec![0u8; HEAL_HEADER_LEN - 1]).unwrap();
        assert!(!heal_cache_matches(&short, &prov));
        assert!(
            short.exists(),
            "a read-only probe must never delete the file"
        );

        let wrong_magic = dir.path().join("wrong.heal");
        let mut bytes = vec![0u8; HEAL_HEADER_LEN];
        bytes[0..8].copy_from_slice(b"NOTHEAL!");
        std::fs::write(&wrong_magic, bytes).unwrap();
        assert!(!heal_cache_matches(&wrong_magic, &prov));
        assert!(
            wrong_magic.exists(),
            "a read-only probe must never delete the file"
        );
    }

    fn synth_level(width: u32, height: u32, seed: u8) -> fd_tiles::Level {
        let n = (width * height * 4) as usize;
        let rgba: Vec<u8> = (0..n).map(|i| seed.wrapping_add((i % 251) as u8)).collect();
        fd_tiles::Level {
            width,
            height,
            rgba,
        }
    }

    /// Coherent two-level fixture: 1000x1000 (> TILE_SIZE=512) halving to
    /// 500x500 (terminal) -- a shape `Pyramid::build` would really produce,
    /// which read_pyramid's header pre-pass now insists on.
    fn synth_pyramid() -> fd_tiles::Pyramid {
        fd_tiles::Pyramid {
            levels: vec![synth_level(1000, 1000, 11), synth_level(500, 500, 97)],
            profile_ignored: true,
        }
    }

    const SYNTH_DIMS: (u32, u32) = (1000, 1000);

    /// Hand-crafts an on-disk pyramid file with the given per-level claimed
    /// dims, each backed by a VALID zstd payload whose decompressed length
    /// matches the claim. Valid payloads make the shape tests strict: if
    /// the header pre-pass were removed, these files would decompress
    /// cleanly and read_pyramid would return Some, failing the tests'
    /// `is_none()` -- garbage payloads could not tell that regression apart
    /// from a decompression failure (both are the corrupt class).
    fn craft_pyramid_file(p: &Path, s: &SourceStamp, dims: &[(u32, u32)]) {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(PYRAMID_MAGIC);
        bytes.extend_from_slice(&PYRAMID_VERSION.to_le_bytes());
        bytes.extend_from_slice(&PYRAMID_ALGO_VERSION.to_le_bytes());
        bytes.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&s.size.to_le_bytes());
        bytes.extend_from_slice(&s.mtime_nanos.to_le_bytes());
        bytes.push(0); // profile not ignored
        for &(w, h) in dims {
            let rgba = vec![0u8; (w as usize) * (h as usize) * 4];
            let compressed = zstd::encode_all(&rgba[..], 1).unwrap();
            bytes.extend_from_slice(&w.to_le_bytes());
            bytes.extend_from_slice(&h.to_le_bytes());
            bytes.extend_from_slice(&(compressed.len() as u64).to_le_bytes());
            bytes.extend_from_slice(&compressed);
        }
        std::fs::write(p, &bytes).unwrap();
    }

    #[test]
    fn pyramid_round_trips() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.pyr");
        let pyramid = synth_pyramid();
        let s = stamp();
        write_pyramid(&p, &pyramid, &s).unwrap();
        let back = read_pyramid(&p, &s, SYNTH_DIMS).expect("cache readable");
        assert_eq!(back.profile_ignored, pyramid.profile_ignored);
        assert_eq!(back.levels.len(), pyramid.levels.len());
        for (a, b) in pyramid.levels.iter().zip(&back.levels) {
            assert_eq!(a.width, b.width);
            assert_eq!(a.height, b.height);
            assert_eq!(a.rgba, b.rgba);
        }
    }

    #[test]
    fn single_level_pyramid_round_trips() {
        // A source no larger than TILE_SIZE in either dimension never grows
        // a second level under Pyramid::build; the terminal rule must
        // accept the one-level shape.
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.pyr");
        let pyramid = fd_tiles::Pyramid {
            levels: vec![synth_level(4, 4, 11)],
            profile_ignored: false,
        };
        let s = stamp();
        write_pyramid(&p, &pyramid, &s).unwrap();
        let back = read_pyramid(&p, &s, (4, 4)).expect("cache readable");
        assert_eq!(back.levels.len(), 1);
        assert_eq!(back.levels[0].rgba, pyramid.levels[0].rgba);
    }

    #[test]
    fn pyramid_stamp_mismatch_returns_none_and_keeps_file() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.pyr");
        let pyramid = synth_pyramid();
        let s = stamp();
        write_pyramid(&p, &pyramid, &s).unwrap();
        let mismatched = SourceStamp {
            size: s.size + 1,
            mtime_nanos: s.mtime_nanos,
        };
        assert!(read_pyramid(&p, &mismatched, SYNTH_DIMS).is_none());
        assert!(p.exists(), "stamp mismatch is not corruption; file kept");
    }

    #[test]
    fn corrupt_pyramid_is_deleted_on_sight() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.pyr");
        let pyramid = synth_pyramid();
        let s = stamp();
        write_pyramid(&p, &pyramid, &s).unwrap();

        let mut bytes = std::fs::read(&p).unwrap();
        bytes[0..8].copy_from_slice(b"UNDPYRA0");
        std::fs::write(&p, &bytes).unwrap();

        assert!(read_pyramid(&p, &s, SYNTH_DIMS).is_none());
        assert!(!p.exists(), "corrupt magic file is deleted on sight");
    }

    #[test]
    fn a_pyramid_of_another_version_is_deleted_on_sight() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.pyr");
        let s = stamp();
        // Offsets of the format version and the algorithm version.
        for offset in [8, 12] {
            write_pyramid(&p, &synth_pyramid(), &s).unwrap();
            let mut bytes = std::fs::read(&p).unwrap();
            bytes[offset] ^= 0x40;
            std::fs::write(&p, &bytes).unwrap();
            assert!(read_pyramid(&p, &s, SYNTH_DIMS).is_none());
            assert!(!p.exists(), "version at byte {offset} ignored");
        }
    }

    #[test]
    fn truncated_pyramid_is_deleted() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.pyr");
        let pyramid = synth_pyramid();
        let s = stamp();
        write_pyramid(&p, &pyramid, &s).unwrap();

        let bytes = std::fs::read(&p).unwrap();
        // Truncate mid-level: keep the top-level header plus the first
        // level's own header, but cut off partway through its zstd payload.
        let truncated = &bytes[..bytes.len() - 4];
        std::fs::write(&p, truncated).unwrap();

        assert!(read_pyramid(&p, &s, SYNTH_DIMS).is_none());
        assert!(!p.exists(), "truncated file is deleted on sight");
    }

    #[test]
    fn pyramid_level_length_lie_is_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.pyr");
        let s = stamp();

        // Hand-craft a one-level pyramid whose header claims 4x4 (64 bytes
        // decompressed) but whose zstd payload actually decompresses to
        // 2x2 (16 bytes) worth of data -- width*height*4 disagrees with the
        // real decompressed length. The shape pre-pass passes (a 4x4 single
        // level is terminal), so this exercises pass 2's bounded
        // decompression length check.
        let lying_payload = [0u8; 16];
        let compressed = zstd::encode_all(&lying_payload[..], 1).unwrap();

        let mut bytes = Vec::new();
        bytes.extend_from_slice(PYRAMID_MAGIC);
        bytes.extend_from_slice(&PYRAMID_VERSION.to_le_bytes());
        bytes.extend_from_slice(&PYRAMID_ALGO_VERSION.to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes()); // level_count
        bytes.extend_from_slice(&s.size.to_le_bytes());
        bytes.extend_from_slice(&s.mtime_nanos.to_le_bytes());
        bytes.push(0); // profile not ignored
        bytes.extend_from_slice(&4u32.to_le_bytes()); // width
        bytes.extend_from_slice(&4u32.to_le_bytes()); // height
        bytes.extend_from_slice(&(compressed.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&compressed);

        std::fs::write(&p, &bytes).unwrap();

        assert!(read_pyramid(&p, &s, (4, 4)).is_none());
        assert!(!p.exists(), "level length lie is treated as corruption");
    }

    // Shape validation lives inside read_pyramid's header pre-pass now
    // (BEFORE any decompression); these tests exercise it with crafted
    // files whose payloads are valid zstd matching the claimed dims, so a
    // removed/weakened shape check would decompress cleanly and return
    // Some, failing each `is_none()` -- see `craft_pyramid_file`.

    #[test]
    fn wrong_level0_dims_is_corrupt_class() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.pyr");
        let s = stamp();
        craft_pyramid_file(&p, &s, &[(1000, 1000), (500, 500)]);
        // Well-formed, internally coherent file -- but for an image of
        // different dims than the one just decoded, despite a matching
        // stamp. Corrupt class: delete, fresh build.
        assert!(read_pyramid(&p, &s, (1001, 1000)).is_none());
        assert!(!p.exists(), "wrong level0 dims delete the file");
    }

    #[test]
    fn level1_too_big_is_corrupt_class() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.pyr");
        let s = stamp();
        // level0 1000x1000 must halve to 500x500; claiming 600x600 is
        // incoherent even though every level is individually well-formed.
        craft_pyramid_file(&p, &s, &[(1000, 1000), (600, 600)]);
        assert!(read_pyramid(&p, &s, (1000, 1000)).is_none());
        assert!(!p.exists(), "non-halving level1 deletes the file");
    }

    #[test]
    fn halving_off_by_one_is_corrupt_class() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.pyr");
        let s = stamp();
        // Real rule for an odd dimension is div_ceil(2).max(1): 1001 -> 501,
        // not 500.
        craft_pyramid_file(&p, &s, &[(1001, 1001), (500, 500)]);
        assert!(read_pyramid(&p, &s, (1001, 1001)).is_none());
        assert!(!p.exists(), "off-by-one halving deletes the file");
    }

    #[test]
    fn missing_terminal_level_is_corrupt_class() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.pyr");
        let s = stamp();
        // 2048 -> 1024 is a correct halving, but 1024 > TILE_SIZE so
        // Pyramid::build would have kept going; stopping here is a chain
        // missing its terminal level.
        craft_pyramid_file(&p, &s, &[(2048, 2048), (1024, 1024)]);
        assert!(read_pyramid(&p, &s, (2048, 2048)).is_none());
        assert!(!p.exists(), "missing terminal level deletes the file");
    }

    #[test]
    fn extra_level_past_terminal_is_corrupt_class() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.pyr");
        let s = stamp();
        // level0 4x4 is already <= TILE_SIZE; Pyramid::build would never
        // have appended a second level at all.
        craft_pyramid_file(&p, &s, &[(4, 4), (2, 2)]);
        assert!(read_pyramid(&p, &s, (4, 4)).is_none());
        assert!(!p.exists(), "extra level past terminal deletes the file");
    }

    #[test]
    fn zero_level_pyramid_is_corrupt_class() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.pyr");
        let s = stamp();
        craft_pyramid_file(&p, &s, &[]);
        assert!(read_pyramid(&p, &s, (4, 4)).is_none());
        assert!(!p.exists(), "zero-level file deletes on sight");
    }

    /// Noise that zstd stores as raw blocks: a flipped byte inside one still
    /// decodes, to the right length, so only a checksum can notice it.
    fn noise(n: usize) -> Vec<u8> {
        let mut s = 0x9E3779B97F4A7C15u64;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 56) as u8
            })
            .collect()
    }

    fn flip_byte(path: &Path, offset_from_end: usize) {
        let mut bytes = std::fs::read(path).unwrap();
        let i = bytes.len() - offset_from_end;
        bytes[i] ^= 0x01;
        std::fs::write(path, &bytes).unwrap();
    }

    #[test]
    fn a_damaged_probs_payload_is_a_miss() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.probs");
        let s = stamp();
        write_probs(&p, &noise(64 * 64), 64, 64, &[1u8; 32], &s).unwrap();
        flip_byte(&p, 1000);
        assert!(read_probs(&p, 64, 64, &[1u8; 32], &s).is_none());
        assert!(!p.exists(), "damaged file deleted on sight");
    }

    #[test]
    fn a_damaged_heal_payload_is_a_miss() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.heal");
        let original = noisy8(64, 64);
        let mask = vec![true; 64 * 64];
        let prov = heal_provenance(at(0.5), 2, &[], &[3u8; 32], &[4u8; 32], &stamp());
        write_heal(&p, &original, &original, &mask, &prov).unwrap();
        flip_byte(&p, 1000);
        assert!(read_heal(&p, &original, &prov).is_none());
        assert!(!p.exists(), "damaged file deleted on sight");
    }

    #[test]
    fn a_damaged_pyramid_payload_is_a_miss() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.pyr");
        let s = stamp();
        let pyramid = fd_tiles::Pyramid {
            levels: vec![Level {
                width: 32,
                height: 32,
                rgba: noise(32 * 32 * 4),
            }],
            profile_ignored: false,
        };
        write_pyramid(&p, &pyramid, &s).unwrap();
        flip_byte(&p, 1000);
        assert!(read_pyramid(&p, &s, (32, 32)).is_none());
        assert!(!p.exists(), "damaged file deleted on sight");
    }

    #[test]
    fn prune_pyramid_cache_forces_out_oldest_when_over_budget() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("a.pyr");
        let b = dir.path().join("b.pyr");
        let c = dir.path().join("c.pyr");
        std::fs::write(&a, vec![0u8; 100]).unwrap();
        std::fs::write(&b, vec![0u8; 100]).unwrap();
        std::fs::write(&c, vec![0u8; 100]).unwrap();
        let now = std::time::SystemTime::now();
        std::fs::File::open(&a)
            .unwrap()
            .set_modified(now - std::time::Duration::from_secs(30))
            .unwrap();
        std::fs::File::open(&b)
            .unwrap()
            .set_modified(now - std::time::Duration::from_secs(20))
            .unwrap();
        std::fs::File::open(&c)
            .unwrap()
            .set_modified(now - std::time::Duration::from_secs(10))
            .unwrap();

        // 300 bytes total, budget 250: exactly one file (the oldest, a) must go.
        prune_pyramid_cache(dir.path(), 250, &c);

        assert!(!a.exists(), "oldest file is pruned first");
        assert!(b.exists());
        assert!(c.exists());
    }

    #[test]
    fn prune_pyramid_cache_never_deletes_the_just_written_file_even_if_oldest() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("a.pyr");
        let b = dir.path().join("b.pyr");
        std::fs::write(&a, vec![0u8; 100]).unwrap();
        std::fs::write(&b, vec![0u8; 100]).unwrap();
        let now = std::time::SystemTime::now();
        // `a` is the just-written file but has an (artificially) older mtime
        // than `b` -- it must still survive.
        std::fs::File::open(&a)
            .unwrap()
            .set_modified(now - std::time::Duration::from_secs(30))
            .unwrap();
        std::fs::File::open(&b)
            .unwrap()
            .set_modified(now - std::time::Duration::from_secs(20))
            .unwrap();

        prune_pyramid_cache(dir.path(), 50, &a);

        assert!(a.exists(), "the just-written file is never pruned");
        assert!(!b.exists(), "the only other file is pruned instead");
    }

    #[test]
    fn prune_pyramid_cache_is_a_noop_under_budget() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("a.pyr");
        std::fs::write(&a, vec![0u8; 100]).unwrap();
        prune_pyramid_cache(dir.path(), 1_000_000, &a);
        assert!(a.exists());
    }

    #[test]
    fn prune_pyramid_cache_leaves_a_write_in_progress_alone() {
        let dir = tempfile::tempdir().unwrap();
        let kept = dir.path().join("a.pyr");
        std::fs::write(&kept, vec![0u8; 100]).unwrap();
        write_via_temp(&dir.path().join("b.pyr"), |tmp, _| {
            prune_pyramid_cache(dir.path(), 50, &kept);
            assert!(tmp.exists(), "another frame's half-written file is gone");
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn pyramid_giant_claimed_level_is_rejected_without_allocating() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.pyr");
        let s = stamp();

        // A ~100-byte crafted file claiming a 65535x65535 level 0:
        // expected_len is ~17GB, which zstd::bulk::decompress would
        // Vec::with_capacity EAGERLY before decompressing a single byte.
        // With expected_level0 matching (the attacker controls the claim,
        // and could pair it with a genuinely huge source), the shape check
        // passes at level 0 -- the byte cap in the header pre-pass must
        // reject it as corrupt (delete + None) BEFORE any decompression, so
        // this test never drives a giant allocation. level_count claims 8
        // (a coherent chain's length from 65535) but the cap fires while
        // parsing level 0, before the missing headers even matter.
        let tiny_payload = [0u8; 16];
        let compressed = zstd::encode_all(&tiny_payload[..], 1).unwrap();

        let mut bytes = Vec::new();
        bytes.extend_from_slice(PYRAMID_MAGIC);
        bytes.extend_from_slice(&PYRAMID_VERSION.to_le_bytes());
        bytes.extend_from_slice(&PYRAMID_ALGO_VERSION.to_le_bytes());
        bytes.extend_from_slice(&8u32.to_le_bytes()); // level_count
        bytes.extend_from_slice(&s.size.to_le_bytes());
        bytes.extend_from_slice(&s.mtime_nanos.to_le_bytes());
        bytes.push(0); // profile not ignored
        bytes.extend_from_slice(&65535u32.to_le_bytes()); // width
        bytes.extend_from_slice(&65535u32.to_le_bytes()); // height
        bytes.extend_from_slice(&(compressed.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&compressed);

        std::fs::write(&p, &bytes).unwrap();

        assert!(read_pyramid(&p, &s, (65535, 65535)).is_none());
        assert!(!p.exists(), "giant claimed level is treated as corruption");
    }
}
