use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use fd_tiles::{Pyramid, TILE_SIZE};
use serde::Serialize;

use crate::detect::Film;

use crate::heal_pipeline::HEAL_DILATE_RADIUS;
use crate::masks;

/// Which detected pixels count as marks, on screen and for healing alike.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarkFilter {
    /// A mark is where the probability is above this, 0 to 1.
    pub threshold: f32,
    /// Marks of fewer pixels are left alone; 0 keeps all.
    pub min_area: u32,
}

/// The most `MarkFilter::min_area` can be. The slider stops far below it.
const MAX_MIN_AREA: u32 = 10_000;

impl MarkFilter {
    /// The values come from the frontend, or from a sidecar someone else
    /// wrote.
    pub fn validate(self) -> Result<(), String> {
        if !(0.0..=1.0).contains(&self.threshold) {
            let threshold = self.threshold;
            return Err(format!(
                "threshold must be finite and within [0, 1], got {threshold}"
            ));
        }
        if self.min_area > MAX_MIN_AREA {
            return Err(format!(
                "smallest mark of {} px is too large",
                self.min_area
            ));
        }
        Ok(())
    }

    /// The threshold as `find_marks` compares it, and the smallest area.
    fn key(self) -> (u8, u32) {
        (quantize_prob(self.threshold), self.min_area)
    }
}

/// How many marks the UI gets to show, the most prominent ones. A bad
/// threshold makes hundreds of thousands, which nobody can go through and
/// which would take seconds to send. The rest is still counted, and healed.
pub const MAX_COMPONENTS: usize = 2000;

/// See [`fd_heal::Outline`].
#[derive(Serialize, Clone, Debug, PartialEq)]
pub struct MarkOutline {
    pub from: [f32; 2],
    pub to: [f32; 2],
    pub radius: f32,
}

/// One mark as the UI gets it.
#[derive(Serialize, Clone, Debug, PartialEq)]
pub struct MarkInfo {
    /// x0, y0, x1, y1; the far edges are exclusive.
    pub bbox: [u32; 4],
    /// Only of a long mark.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub outline: Option<MarkOutline>,
    /// In pixels.
    pub area: u32,
    /// The detector's highest probability in it, 0 to 1.
    pub confidence: f32,
}

#[derive(Serialize, Clone, Debug, Default, PartialEq)]
pub struct MarkList {
    /// Of all marks, listed or not.
    pub total: usize,
    /// The most prominent first; at most [`MAX_COMPONENTS`].
    pub marks: Vec<MarkInfo>,
}

impl MarkList {
    pub fn bboxes(&self) -> Vec<[u32; 4]> {
        self.marks.iter().map(|m| m.bbox).collect()
    }
}

pub use fd_tiles::{build_prob_pyramid_u8, quantize_prob, threshold_mask_u8, ProbPyramid};

/// Native-res probabilities and their display pyramid, whose level 0 holds no
/// data of its own: it would be a second copy of the first.
pub type ProbLayers = (Arc<Vec<u8>>, Arc<ProbPyramid>);

/// Single-channel probability tile, edge-sized like RGBA tiles; mirrors
/// `Pyramid::tile`'s grid logic.
pub fn prob_tile(
    (probs, pyramid): &ProbLayers,
    level: u8,
    tx: u32,
    ty: u32,
) -> Option<(u32, u32, Vec<u8>)> {
    let l = pyramid.levels.get(level as usize)?;
    let data = if level == 0 { probs } else { &l.data };
    let (gx, gy) = (l.width.div_ceil(TILE_SIZE), l.height.div_ceil(TILE_SIZE));
    if tx >= gx || ty >= gy {
        return None;
    }
    let x0 = tx * TILE_SIZE;
    let y0 = ty * TILE_SIZE;
    let w = (l.width - x0).min(TILE_SIZE);
    let h = (l.height - y0).min(TILE_SIZE);
    let mut out = Vec::with_capacity((w * h) as usize);
    for y in y0..y0 + h {
        let start = y as usize * l.width as usize + x0 as usize;
        out.extend_from_slice(&data[start..start + w as usize]);
    }
    Some((w, h, out))
}

#[derive(Serialize, Clone, Copy, Debug)]
pub struct LevelInfo {
    pub width: u32,
    pub height: u32,
}

/// How often each replaceable tile layer of an image has been written; 0
/// means never. Part of the layer's tile URLs, so a texture the webview
/// fetched before a re-heal or re-detect can never pass for the new one.
#[derive(Serialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TileRevs {
    pub healed: u64,
    pub probs: u64,
}

#[derive(Serialize, Clone, Debug)]
pub struct ImageInfo {
    pub id: u64,
    pub width: u32,
    pub height: u32,
    pub levels: Vec<LevelInfo>,
    pub revs: TileRevs,
    /// The scan's colour profile could not be used, so its colours on screen
    /// may be wrong; see [`Pyramid::profile_ignored`].
    pub profile_ignored: bool,
    /// How to turn the image to show it upright, 1 to 8 as in EXIF. All else
    /// here, and every coordinate, is of the image as stored.
    pub orientation: u8,
}

/// A frame's healed pixels: a deep copy of the original with defects filled,
/// its own display pyramid, and the mask that was healed (needed again at
/// export time for the outside-mask verification).
pub struct HealedData {
    pub(crate) image: Arc<fd_io::ImageBuf>,
    pub(crate) pyramid: Arc<Pyramid>,
    pub(crate) mask: Arc<Vec<bool>>,
    /// Digest of the inputs these pixels were healed from (see
    /// `cache::heal_provenance`). Threshold, strokes and models can all
    /// change while a heal stays resident, so nothing may treat it as
    /// current without comparing this. None when the source could not be
    /// statted: such a heal can never be proven current.
    provenance: Option<[u8; 32]>,
}

/// (original, healed, mask) returned by [`Images::healed_parts`].
pub type HealedParts = (Arc<fd_io::ImageBuf>, Arc<fd_io::ImageBuf>, Arc<Vec<bool>>);

struct Entry {
    image: Arc<fd_io::ImageBuf>,
    /// `Arc`, like every layer tiles are cut from: a tile request clones it
    /// under the registry lock and copies pixels after letting go.
    pyramid: Arc<Pyramid>,
    /// Native-res u8-quantized probabilities (see [`quantize_prob`] for the
    /// one quantization rule) plus their max-pooled display pyramid. None
    /// until `detect` has run for this image. u8, not f32: a detected 168MP
    /// frame retains ~168MB instead of ~672MB.
    ///
    /// `Arc`, not a bare `Vec`: [`Images::probs_snapshot`] hands a clone of
    /// this Arc to a caller that walks the CCL outside the registry lock
    /// (see the `components` and `set_frame_threshold` commands) -- cloning the
    /// Arc is O(1) and shares the same backing buffer, so the lock is held
    /// only long enough to bump a refcount, not to copy 168MB.
    probs: Option<ProbLayers>,
    /// The key of `probs` (`detect::DetectorId::key`). Another detector can
    /// be loaded while they stay resident; see [`Images::probs_from`].
    probs_key: [u8; 32],
    /// Memoized [`Images::components`] result for the most recently queried
    /// filter, keyed by the threshold's quantized value ([`quantize_prob`] --
    /// the same rule `threshold_mask_from_probs` compares against, so the memo
    /// key matches membership exactly) and the smallest area. One entry, not a map: the activation
    /// probe and the sensitivity slider both repeat "the current threshold",
    /// which a single last-threshold memo already captures; anything more
    /// would be unbounded growth for no observed repeat pattern. Cleared by
    /// every probs writer (`set_probs_built`; `close` drops the whole entry).
    components_memo: Option<((u8, u32), MarkList)>,
    healed: Option<HealedData>,
    revs: TileRevs,
    /// Source stamp captured immediately BEFORE this entry's pixels were
    /// decoded (activation/open time). Cache writes made later from these
    /// registry pixels must use THIS stamp, not a fresh stat at operation
    /// time: a source overwritten in between would otherwise pair a fresh
    /// stamp with stale pixels, persisting stale detections/heals across
    /// relaunch (TheUnduster-02y). None when the stat failed at decode time
    /// -- callers then skip the cache interaction, per stamp_or_skip's rule.
    stamp: Option<crate::cache::SourceStamp>,
    /// Of a scan opened by itself. The roll knows it for its frames.
    film: Option<Film>,
    /// What an export of these pixels carries over from the scan, at most
    /// about a megabyte. Read when they were: an export can come after the
    /// scan's drive was unplugged, or after another scan took its name.
    meta: Arc<fd_io::Metadata>,
    /// The scan these pixels were decoded from, which an export of this
    /// entry must never write over.
    source: PathBuf,
}

/// Heavy half of open: decoded image plus its built pyramid, no registry access yet.
pub struct Prepared {
    pub(crate) image: Arc<fd_io::ImageBuf>,
    pub(crate) pyramid: Arc<Pyramid>,
    /// Stamp taken BEFORE the decode -- see [`Entry`]'s field doc.
    pub(crate) stamp: Option<crate::cache::SourceStamp>,
    /// Read together with the pixels -- see [`Entry`]'s field doc.
    pub(crate) meta: Arc<fd_io::Metadata>,
    pub(crate) source: PathBuf,
}

/// A scan's pixels and its metadata, from [`Images::decode_stage`].
pub type Decoded = (Arc<fd_io::ImageBuf>, Arc<fd_io::Metadata>);

/// How to turn a scan to show it upright, 1 to 8 as in EXIF. One that does
/// not say is taken to be upright.
pub(crate) fn shown_orientation(meta: &fd_io::Metadata) -> u8 {
    meta.orientation
        .filter(|o| (1..=8).contains(o))
        .unwrap_or(1)
}

/// Whether the scan at `path` shows upright without turning it. Blocking.
pub(crate) fn stored_upright(path: &Path) -> bool {
    fd_io::read_metadata(path).map_or(true, |meta| shown_orientation(&meta) == 1)
}

/// Runs `read`, which opens `path` more than once, and refuses the result
/// when the file was replaced meanwhile: its parts would be of two scans.
fn read_unchanged<T>(path: &Path, read: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    let before = crate::cache::source_stamp(path).ok();
    let result = read()?;
    if crate::cache::source_stamp(path).ok() != before {
        return Err(format!(
            "{} changed while it was being read; try again",
            path.display()
        ));
    }
    Ok(result)
}

/// The marks in a frame's probabilities. Free function so the
/// roll scan, which never inserts its frame into the `Images` registry, can
/// count without a registry entry.
pub fn components_from_probs(
    probs: &[u8],
    width: u32,
    height: u32,
    filter: MarkFilter,
) -> MarkList {
    mark_list(probs, width, height, filter, None)
}

/// The marks that would still heal with these strokes; see
/// [`masks::not_erased`].
pub fn components_left(
    probs: &[u8],
    width: u32,
    height: u32,
    filter: MarkFilter,
    strokes: &[masks::Stroke],
) -> Result<MarkList, String> {
    let left = masks::not_erased(width, height, HEAL_DILATE_RADIUS, strokes)?;
    Ok(mark_list(probs, width, height, filter, left.as_deref()))
}

fn mark_list(
    probs: &[u8],
    width: u32,
    height: u32,
    filter: MarkFilter,
    not_erased: Option<&[bool]>,
) -> MarkList {
    let (threshold, min_area) = filter.key();
    let limit = MAX_COMPONENTS;
    let found =
        fd_heal::find_marks_left(probs, width, height, threshold, min_area, limit, not_erased);
    MarkList {
        total: found.total,
        marks: found
            .top
            .iter()
            .zip(found.outlines)
            .map(|(mark, outline)| MarkInfo {
                bbox: mark.bbox,
                outline: outline.map(|o| MarkOutline {
                    from: o.from,
                    to: o.to,
                    radius: o.radius,
                }),
                area: mark.area,
                confidence: mark.peak as f32 / 255.0,
            })
            .collect(),
    }
}

/// A frame starts with at most this many marks, if leaving out small ones can
/// do it.
const MANY_MARKS: usize = 200;

/// The largest speck left out at the start covers at most one in this many
/// pixels of the scan. That is about a thousandth of the picture's width
/// across, or 0.3 mm on a print of 30 cm.
const SPECK_SHARE: u64 = 800_000;

/// The smallest mark a frame starts with: 0, for any size, or a power of two
/// like the stops of the slider. On a busy frame most marks are grain and specks
/// that nobody sees in the whole picture; on a clean one every mark counts.
pub fn starting_min_area(probs: &[u8], width: u32, height: u32, threshold: f32) -> u32 {
    let threshold = quantize_prob(threshold);
    let areas = fd_heal::mark_areas(probs, width, height, threshold);
    let largest = (width as u64 * height as u64)
        .div_ceil(SPECK_SHARE)
        .next_power_of_two();
    let mut min_area = 0;
    while areas.iter().filter(|&&area| area >= min_area).count() > MANY_MARKS {
        let next = (min_area * 2).max(2);
        if next as u64 > largest {
            break;
        }
        min_area = next;
    }
    min_area
}

/// The pixels of the marks `components_from_probs` counts: what heals.
pub fn marked_pixels(probs: &[u8], width: u32, height: u32, filter: MarkFilter) -> Vec<bool> {
    let mut mask = threshold_mask_from_probs(probs, filter.threshold);
    fd_heal::drop_small_marks(&mut mask, width, height, filter.min_area);
    mask
}

/// Membership of u8-quantized probabilities against an f32 threshold: the
/// threshold is quantized once with the same rule as the probabilities
/// ([`quantize_prob`]) and compared strictly (`q > qt`), preserving the f32
/// era's strict `p > threshold`.
///
/// Boundary honesty: a probability within about half a quantum (~0.002) of a
/// threshold can land on the other side of the comparison than it would have
/// in f32 -- both values collapse onto the same 1/255 grid before comparing.
/// Heal-cache entries stay valid regardless: heal provenance is keyed on the
/// threshold VALUE (see `cache::heal_provenance`), not the mask bytes, so
/// pre-change cached heals still match and replay; a FRESH heal may differ
/// from an old cached one by boundary pixels. Accepted -- no codec version
/// bump.
///
/// Thin caller: the actual per-pixel pass lives in `fd_tiles::threshold_mask_u8`
/// (next to `quantize_prob`, its closest neighbor) so it compiles optimized
/// in dev builds -- at this crate's opt-level 0 it cost ~745ms of the
/// activation-probe stall on a 168-megapixel frame (TheUnduster-89m).
pub(crate) fn threshold_mask_from_probs(probs: &[u8], threshold: f32) -> Vec<bool> {
    threshold_mask_u8(probs, quantize_prob(threshold))
}

pub struct Images {
    next_id: u64,
    entries: HashMap<u64, Entry>,
}

impl Default for Images {
    fn default() -> Self {
        Images {
            next_id: 1,
            entries: HashMap::new(),
        }
    }
}

impl Images {
    /// First heavy half of open: the pixels, and the metadata that belongs to
    /// them. Blocking.
    pub fn decode_stage(path: &Path) -> Result<Decoded, String> {
        let (image, meta) = read_unchanged(path, || {
            let image = fd_io::decode(path).map_err(|e| e.to_string())?;
            let meta = fd_io::read_metadata(path).map_err(|e| e.to_string())?;
            Ok((image, meta))
        })?;
        Ok((Arc::new(image), Arc::new(meta)))
    }

    /// Second heavy half of open: pyramid build. Blocking.
    pub fn pyramid_stage(image: &Arc<fd_io::ImageBuf>) -> Arc<Pyramid> {
        Arc::new(Pyramid::build(image))
    }

    /// Heavy half of open: decode + pyramid, no registry access. Blocking.
    pub fn prepare(path: &Path) -> Result<Prepared, String> {
        // Stamp BEFORE decoding (fail-safe direction): a source that changes
        // after this stat mismatches on the next cache read instead of
        // pairing a fresh stamp with stale pixels. A stat failure means no
        // stamp, which downstream treats as "skip the cache interaction".
        let stamp = crate::cache::source_stamp(path).ok();
        let (image, meta) = Self::decode_stage(path)?;
        let pyramid = Self::pyramid_stage(&image);
        Ok(Prepared {
            image,
            pyramid,
            stamp,
            meta,
            source: path.to_path_buf(),
        })
    }

    /// Cheap half: registry insert under the caller's lock.
    pub fn insert(&mut self, prepared: Prepared) -> ImageInfo {
        let id = self.next_id;
        self.next_id += 1;
        self.entries.insert(
            id,
            Entry {
                image: prepared.image,
                pyramid: prepared.pyramid,
                probs: None,
                probs_key: [0; 32],
                components_memo: None,
                healed: None,
                revs: TileRevs::default(),
                stamp: prepared.stamp,
                film: None,
                meta: prepared.meta,
                source: prepared.source,
            },
        );
        self.info(id).expect("inserted above")
    }

    /// What the UI needs to know to show `id`; None when it is not resident.
    pub fn info(&self, id: u64) -> Option<ImageInfo> {
        let entry = self.entries.get(&id)?;
        let levels = entry.pyramid.levels.iter();
        Some(ImageInfo {
            id,
            width: entry.image.width,
            height: entry.image.height,
            levels: levels
                .map(|l| LevelInfo {
                    width: l.width,
                    height: l.height,
                })
                .collect(),
            revs: entry.revs,
            profile_ignored: entry.pyramid.profile_ignored,
            orientation: shown_orientation(&entry.meta),
        })
    }

    /// The source stamp captured when this entry's pixels were decoded, for
    /// cache writes made from registry pixels -- see [`Entry`]'s field doc.
    /// None for an unknown id or a failed stat at decode time.
    pub fn source_stamp(&self, id: u64) -> Option<crate::cache::SourceStamp> {
        self.entries.get(&id).and_then(|e| e.stamp)
    }

    /// The scan's metadata as it was when this entry was decoded.
    pub fn metadata(&self, id: u64) -> Option<Arc<fd_io::Metadata>> {
        self.entries.get(&id).map(|e| e.meta.clone())
    }

    /// The scan file this entry was decoded from.
    pub fn source_path(&self, id: u64) -> Option<PathBuf> {
        self.entries.get(&id).map(|e| e.source.clone())
    }

    // Exercised by the 3a test suite; the command path now goes through
    // `prepare` + `insert` directly.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn open(&mut self, path: &Path) -> Result<ImageInfo, String> {
        let prepared = Self::prepare(path)?;
        Ok(self.insert(prepared))
    }

    /// Ids currently in the registry.
    pub fn known_ids(&self) -> Vec<u64> {
        let mut ids: Vec<u64> = self.entries.keys().copied().collect();
        ids.sort_unstable();
        ids
    }

    pub fn image(&self, id: u64) -> Option<Arc<fd_io::ImageBuf>> {
        self.entries.get(&id).map(|e| e.image.clone())
    }

    /// Snapshot of this entry's display-pyramid level dims, for building a
    /// matching prob pyramid outside the lock (see `set_probs_built`).
    pub fn level_dims(&self, id: u64) -> Option<Vec<(u32, u32)>> {
        let entry = self.entries.get(&id)?;
        Some(
            entry
                .pyramid
                .levels
                .iter()
                .map(|l| (l.width, l.height))
                .collect(),
        )
    }

    /// Approximate resident pixel bytes for an activated image: native
    /// pixels + display pyramid RGBA + (after detect) u8 probs and their u8
    /// pyramid. Drives byte-budget eviction in `activate_frame`.
    pub fn retained_bytes(&self, id: u64) -> Option<usize> {
        let entry = self.entries.get(&id)?;
        let px = (entry.image.width as usize) * (entry.image.height as usize);
        let depth = match entry.image.data {
            fd_io::PixelData::U8(_) => 1,
            fd_io::PixelData::U16(_) => 2,
        };
        let mut total = px * entry.image.channels as usize * depth;
        for l in &entry.pyramid.levels {
            total += (l.width as usize) * (l.height as usize) * 4;
        }
        if let Some((probs, pyr)) = &entry.probs {
            total += probs.len();
            for l in &pyr.levels {
                total += l.data.len();
            }
        }
        if let Some(healed) = &entry.healed {
            let hpx = (healed.image.width as usize) * (healed.image.height as usize);
            total += hpx * healed.image.channels as usize * depth;
            for l in &healed.pyramid.levels {
                total += (l.width as usize) * (l.height as usize) * 4;
            }
            total += healed.mask.len();
        }
        Some(total)
    }

    /// Tiles are cut straight from the resident pyramid on every request. A
    /// tile cache here would only hold second copies of those bytes, and
    /// copies are what went stale after a re-heal.
    pub fn pyramid(&self, id: u64) -> Option<Arc<Pyramid>> {
        self.entries.get(&id).map(|e| e.pyramid.clone())
    }

    /// Stores a healed copy. Returns false when the id is unknown, the
    /// healed dims/channels/bit-depth do not match the original, or the mask
    /// length is wrong -- mirrors set_probs_built's validate-at-the-boundary
    /// posture.
    pub fn set_healed(
        &mut self,
        id: u64,
        image: Arc<fd_io::ImageBuf>,
        pyramid: Pyramid,
        mask: Arc<Vec<bool>>,
        provenance: Option<[u8; 32]>,
    ) -> bool {
        let Some(entry) = self.entries.get_mut(&id) else {
            return false;
        };
        let same_depth =
            std::mem::discriminant(&image.data) == std::mem::discriminant(&entry.image.data);
        if image.width != entry.image.width
            || image.height != entry.image.height
            || image.channels != entry.image.channels
            || !same_depth
            || mask.len() != (image.width as usize) * (image.height as usize)
        {
            return false;
        }
        entry.healed = Some(HealedData {
            image,
            pyramid: Arc::new(pyramid),
            mask,
            provenance,
        });
        entry.revs.healed += 1;
        true
    }

    /// Boolean mask of quantized probs strictly above the quantized
    /// threshold at native resolution (see [`threshold_mask_from_probs`] for
    /// the rule and its boundary semantics); None until a detection has
    /// stored probabilities for this image.
    // Exercised by tests; heals threshold `probs_from` outside the lock.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn threshold_mask(&self, id: u64, threshold: f32) -> Option<Vec<bool>> {
        let entry = self.entries.get(&id)?;
        let (probs, _) = entry.probs.as_ref()?;
        Some(threshold_mask_from_probs(probs, threshold))
    }

    pub fn film(&self, id: u64) -> Option<Film> {
        self.entries.get(&id)?.film
    }

    /// False if `id` is not open.
    pub fn set_film(&mut self, id: u64, film: Film) -> bool {
        let Some(entry) = self.entries.get_mut(&id) else {
            return false;
        };
        entry.film = Some(film);
        true
    }

    pub fn tile_revs(&self, id: u64) -> Option<TileRevs> {
        self.entries.get(&id).map(|e| e.revs)
    }

    /// The resident probabilities, but only when `key` is theirs: a heal
    /// records it as its provenance.
    pub fn probs_from(&self, id: u64, key: &[u8; 32]) -> Option<Arc<Vec<u8>>> {
        let entry = self.entries.get(&id)?;
        let (probs, _) = entry.probs.as_ref()?;
        (entry.probs_key == *key).then(|| probs.clone())
    }

    /// (original, healed, mask) for export verification and encoding, but
    /// only when the resident heal was made from the inputs `provenance`
    /// describes. None means the caller must heal again: exporting whatever
    /// happens to be resident would ship pixels from settings the operator
    /// has since changed.
    pub fn healed_parts(&self, id: u64, provenance: &[u8; 32]) -> Option<HealedParts> {
        let entry = self.entries.get(&id)?;
        let healed = entry.healed.as_ref()?;
        if healed.provenance.as_ref() != Some(provenance) {
            return None;
        }
        Some((
            entry.image.clone(),
            healed.image.clone(),
            healed.mask.clone(),
        ))
    }

    /// The provenance of the heal shown as revision `rev`, if that one is
    /// still resident and has any.
    pub fn healed_provenance(&self, id: u64, rev: u64) -> Option<[u8; 32]> {
        let entry = self.entries.get(&id)?;
        if rev != entry.revs.healed {
            return None;
        }
        entry.healed.as_ref()?.provenance
    }

    /// Served by the tiles:// protocol for the /healed/{id}/{rev}/{level}/{tx}/{ty} layer.
    /// None unless `rev` is the heal that is resident now.
    pub fn healed_pyramid(&self, id: u64, rev: u64) -> Option<Arc<Pyramid>> {
        let entry = self.entries.get(&id)?;
        if rev != entry.revs.healed {
            return None;
        }
        Some(entry.healed.as_ref()?.pyramid.clone())
    }

    /// Store native-res u8-quantized probabilities from detection (fresh
    /// f32 detector output is quantized once at the caller's boundary with
    /// [`quantize_prob`]), building the max-pooled display pyramid to match
    /// this entry's tile levels. Returns false if `id` is unknown (e.g. the
    /// image was closed while inference ran).
    ///
    /// This is the slow path: it builds the (already computed elsewhere,
    /// ideally) pyramid under the lock. Kept only so its existing tests stay
    /// green; the `detect` command uses `level_dims` + `set_probs_built`
    /// instead, which builds the pyramid outside the lock.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn set_probs(&mut self, id: u64, probs: Vec<u8>) -> bool {
        let Some(level_dims) = self.level_dims(id) else {
            return false;
        };
        let Some(entry) = self.entries.get(&id) else {
            return false;
        };
        if probs.len() != (entry.image.width * entry.image.height) as usize {
            return false;
        }
        let pyramid = build_prob_pyramid_u8(&probs, &level_dims);
        self.set_probs_built(id, probs, pyramid, [0; 32])
    }

    /// Store already-built native-res u8 probabilities and their display
    /// pyramid (typically built off-lock alongside inference). Validates
    /// `probs.len()` against the entry's native dims and each pyramid level's
    /// dims against the entry's display-pyramid levels; rejects on any
    /// mismatch or unknown id, storing nothing. `key` is what
    /// `probs_from` will know them by.
    pub fn set_probs_built(
        &mut self,
        id: u64,
        probs: Vec<u8>,
        mut pyramid: ProbPyramid,
        key: [u8; 32],
    ) -> bool {
        let Some(entry) = self.entries.get_mut(&id) else {
            return false;
        };
        if probs.len() != (entry.image.width * entry.image.height) as usize {
            return false;
        }
        if pyramid.levels.len() != entry.pyramid.levels.len() {
            return false;
        }
        for (built, expected) in pyramid.levels.iter().zip(entry.pyramid.levels.iter()) {
            if built.width != expected.width || built.height != expected.height {
                return false;
            }
        }
        pyramid.levels[0].data = Vec::new(); // see `ProbLayers`
        entry.probs = Some((Arc::new(probs), Arc::new(pyramid)));
        entry.probs_key = key;
        // Fresh probabilities invalidate any memoized component walk -- it
        // was computed against the probs this call just replaced.
        entry.components_memo = None;
        entry.revs.probs += 1;
        true
    }

    /// Lets go of probabilities other than those of `key`: the marks on screen
    /// come from here. True if there were any, which is a new revision.
    pub fn forget_other_probs(&mut self, id: u64, key: &[u8; 32]) -> bool {
        match self.entries.get_mut(&id) {
            Some(entry) if entry.probs.is_some() && entry.probs_key != *key => {
                entry.probs = None;
                entry.components_memo = None;
                entry.revs.probs += 1;
                true
            }
            _ => false,
        }
    }

    /// None unless `rev` is the detection that is resident now.
    pub fn prob_layers(&self, id: u64, rev: u64) -> Option<ProbLayers> {
        let entry = self.entries.get(&id)?;
        if rev != entry.revs.probs {
            return None;
        }
        entry.probs.clone()
    }

    /// The marks in the image's probabilities; see [`components_from_probs`].
    ///
    /// Memoized per entry against the quantized threshold (see
    /// [`Entry::components_memo`]): a repeat call at the same threshold --
    /// the activation probe re-deriving what a frame switch just fetched, or
    /// a slider settling back where it started -- returns the cached boxes
    /// instead of re-running the CCL walk.
    ///
    /// Runs the walk under the registry lock (the caller already holds
    /// `&mut self`). No production caller remains -- every path (the
    /// `components`/`set_frame_threshold` commands and, since
    /// TheUnduster-u98, `run_detect`'s post-detect prime) goes through
    /// the off-lock `compute_components` instead, via
    /// [`Self::components_memo_hit`] plus [`Self::probs_snapshot`]. Kept as
    /// the reference implementation the parity tests compare
    /// `components_from_probs` against.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn components(&mut self, id: u64, filter: MarkFilter) -> Option<MarkList> {
        if let Some(hit) = self.components_memo_hit(id, filter) {
            return Some(hit);
        }
        let entry = self.entries.get(&id)?;
        let (probs, _) = entry.probs.as_ref()?;
        let (w, h) = (entry.image.width, entry.image.height);
        let marks = components_from_probs(probs, w, h, filter);
        let entry = self.entries.get_mut(&id)?;
        entry.components_memo = Some((filter.key(), marks.clone()));
        Some(marks)
    }

    /// Read-only memo check, without running or storing anything: `Some` iff
    /// a memoized walk exists for `id` with this filter.
    /// Shared by the in-lock [`Self::components`] and the lock-free async
    /// path (`compute_components`), which checks this before deciding whether a
    /// `spawn_blocking` walk is even needed.
    pub fn components_memo_hit(&self, id: u64, filter: MarkFilter) -> Option<MarkList> {
        let entry = self.entries.get(&id)?;
        let (key, marks) = entry.components_memo.as_ref()?;
        (*key == filter.key()).then(|| marks.clone())
    }

    /// Cheap (`Arc::clone`) snapshot of an entry's probs plus native dims,
    /// for a caller that walks the CCL outside the registry lock. None when
    /// `id` is unknown or has no probabilities yet.
    pub fn probs_snapshot(&self, id: u64) -> Option<(Arc<Vec<u8>>, u32, u32)> {
        let entry = self.entries.get(&id)?;
        let (probs, _) = entry.probs.as_ref()?;
        Some((probs.clone(), entry.image.width, entry.image.height))
    }

    /// Writes back a component walk computed lock-free from a
    /// [`Self::probs_snapshot`]. Guarded against the entry having been
    /// closed or re-detected while the walk ran: `probs` must still be the
    /// SAME allocation as the entry's current probs (`Arc::ptr_eq`, not just
    /// an equal id) -- a fresh detect replaces probs with a new Arc, so a
    /// walk that started against the old one is stale and silently
    /// discarded here rather than overwriting a newer generation's memo (or,
    /// worse, being written after a close+new-detect race with nothing to
    /// distinguish it from a current result).
    pub fn store_components_memo(
        &mut self,
        id: u64,
        probs: &Arc<Vec<u8>>,
        filter: MarkFilter,
        marks: MarkList,
    ) {
        let Some(entry) = self.entries.get_mut(&id) else {
            return;
        };
        let Some((current, _)) = &entry.probs else {
            return;
        };
        if !Arc::ptr_eq(current, probs) {
            return;
        }
        entry.components_memo = Some((filter.key(), marks));
    }

    pub fn close(&mut self, id: u64) {
        self.entries.remove(&id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(threshold: f32) -> MarkFilter {
        MarkFilter {
            threshold,
            min_area: 0,
        }
    }
    use fd_io::{encode, ImageBuf, PixelData};
    use fd_tiles::Tile;

    /// Lookup and cut in one step, as the tile protocol does them.
    impl Images {
        fn tile(&self, id: u64, level: u8, tx: u32, ty: u32) -> Option<Tile> {
            self.pyramid(id)?.tile(level, tx, ty)
        }

        fn healed_tile(&self, id: u64, rev: u64, level: u8, tx: u32, ty: u32) -> Option<Tile> {
            self.healed_pyramid(id, rev)?.tile(level, tx, ty)
        }

        fn prob_tile(
            &self,
            id: u64,
            rev: u64,
            level: u8,
            tx: u32,
            ty: u32,
        ) -> Option<(u32, u32, Vec<u8>)> {
            prob_tile(&self.prob_layers(id, rev)?, level, tx, ty)
        }
    }

    fn temp_png(dir: &tempfile::TempDir, w: u32, h: u32) -> std::path::PathBuf {
        let path = dir.path().join("t.png");
        let n = (w * h) as usize;
        let img = ImageBuf {
            width: w,
            height: h,
            channels: 1,
            data: PixelData::U8((0..n).map(|i| (i % 251) as u8).collect()),
            icc: None,
            exif: None,
        };
        encode(&path, &img).unwrap();
        path
    }

    #[test]
    fn prepare_captures_the_source_stamp_at_decode_time() {
        // The activation-time stamp rides with the registry entry so cache
        // writes made later from registry pixels pair the stamp with the
        // pixels it actually describes (TheUnduster-02y) -- a source
        // overwritten between activation and the write then mismatches on
        // the next read instead of resurrecting stale detections.
        let dir = tempfile::tempdir().unwrap();
        let path = temp_png(&dir, 64, 48);
        let expected = crate::cache::source_stamp(&path).unwrap();

        let prepared = Images::prepare(&path).unwrap();
        assert_eq!(prepared.stamp, Some(expected));

        let mut images = Images::default();
        let info = images.insert(prepared);
        assert_eq!(images.source_stamp(info.id), Some(expected));
        // Unknown id: no stamp.
        assert_eq!(images.source_stamp(999), None);
    }

    #[test]
    fn metadata_stays_with_the_pixels_it_was_read_with() {
        let dir = tempfile::tempdir().unwrap();
        let path = temp_png(&dir, 64, 48);
        let scan = fd_io::decode(&path).unwrap();
        let rewrite = |orientation| {
            let meta = fd_io::Metadata {
                orientation: Some(orientation),
                ..fd_io::Metadata::default()
            };
            fd_io::encode_with(&path, &scan, &meta).unwrap();
        };
        let mut images = Images::default();
        rewrite(6);
        let old = images.open(&path).unwrap().id;
        rewrite(3);
        let new = images.open(&path).unwrap().id;
        std::fs::remove_file(&path).unwrap();
        assert_eq!(images.metadata(old).unwrap().orientation, Some(6));
        assert_eq!(images.metadata(new).unwrap().orientation, Some(3));
        assert!(images.metadata(999).is_none());
    }

    #[test]
    fn a_scan_replaced_while_it_is_read_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let path = temp_png(&dir, 64, 48);
        assert_eq!(read_unchanged(&path, || Ok(1)), Ok(1));
        let replaced = read_unchanged(&path, || {
            std::fs::write(&path, b"another scan").unwrap();
            Ok(1)
        });
        assert!(replaced.unwrap_err().contains("changed while"));
    }

    #[test]
    fn open_reports_dims_and_levels() {
        let dir = tempfile::tempdir().unwrap();
        let path = temp_png(&dir, 1100, 600);
        let mut images = Images::default();
        let info = images.open(&path).unwrap();
        assert_eq!((info.width, info.height), (1100, 600));
        assert_eq!(info.levels.len(), 3); // 1100x600 -> 550x300 -> 275x150
        assert_eq!(info.id, 1);
    }

    #[test]
    fn tile_is_edge_sized() {
        let dir = tempfile::tempdir().unwrap();
        let path = temp_png(&dir, 1100, 600);
        let mut images = Images::default();
        let info = images.open(&path).unwrap();
        let t = images.tile(info.id, 0, 2, 1).unwrap();
        assert_eq!((t.width, t.height), (1100 - 1024, 600 - 512));
        assert!(images.tile(info.id, 0, 9, 0).is_none());
        assert!(images.tile(999, 0, 0, 0).is_none());
    }

    #[test]
    fn open_missing_file_is_an_error_naming_it() {
        let mut images = Images::default();
        let err = images.open(Path::new("/nonexistent/x.png")).unwrap_err();
        assert!(err.contains("x.png"));
    }

    #[test]
    fn image_pixels_are_retained_for_inference() {
        let dir = tempfile::tempdir().unwrap();
        let path = temp_png(&dir, 600, 400);
        let mut images = Images::default();
        let info = images.open(&path).unwrap();
        let img = images.image(info.id).expect("pixels retained");
        assert_eq!((img.width, img.height), (600, 400));
        images.close(info.id);
        assert!(images.image(info.id).is_none());
    }

    #[test]
    fn a_closed_image_serves_no_tiles() {
        let dir = tempfile::tempdir().unwrap();
        let path = temp_png(&dir, 600, 400);
        let mut images = Images::default();
        let info = images.open(&path).unwrap();
        assert!(images.tile(info.id, 0, 0, 0).is_some());
        images.close(info.id);
        assert!(images.tile(info.id, 0, 0, 0).is_none());
    }

    #[test]
    fn prob_pyramid_max_pools_and_matches_level_dims() {
        // 4x4 probs with one hot pixel; two levels (4x4, 2x2)
        let mut probs = vec![0u8; 16];
        probs[5] = quantize_prob(0.9); // (1,1)
        let p = build_prob_pyramid_u8(&probs, &[(4, 4), (2, 2)]);
        assert_eq!(p.levels.len(), 2);
        assert_eq!(p.levels[0].data[5], quantize_prob(0.9));
        // max-pool keeps the speck at (0,0) of the 2x2 level
        assert_eq!(p.levels[1].data[0], p.levels[0].data[5]);
        assert_eq!(p.levels[1].data[3], 0);
    }

    #[test]
    fn prob_tiles_and_components_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let path = temp_png(&dir, 600, 400);
        let mut images = Images::default();
        let info = images.open(&path).unwrap();
        let mut probs = vec![0u8; 600 * 400];
        for y in 100..104 {
            for x in 200..205 {
                probs[y * 600 + x] = quantize_prob(0.8);
            }
        }
        images.set_probs(info.id, probs.clone());
        let (w, h, bytes) = images.prob_tile(info.id, 1, 0, 0, 0).unwrap();
        assert_eq!((w, h), (512, 400));
        assert_eq!(bytes.len(), (512 * 400) as usize);
        assert!(bytes[100 * 512 + 200] > 200);
        let comps = images.components(info.id, at(0.5)).unwrap();
        assert_eq!(comps.total, 1);
        let mark = &comps.marks[0];
        assert_eq!((mark.bbox, mark.area), ([200, 100, 205, 104], 20));
        assert!((mark.confidence - 0.8).abs() < 0.01);
        assert!(images.prob_tile(999, 1, 0, 0, 0).is_none());
        assert!(images
            .components(info.id, at(0.9))
            .unwrap()
            .marks
            .is_empty());
    }

    #[test]
    fn erased_marks_are_not_counted_and_the_next_ones_are_listed() {
        // 60 x 50 specks, more than the list holds, on a 10 px grid.
        let (w, h) = (600u32, 500u32);
        let speck = |i: u32| i % w % 10 == 5 && i / w % 10 == 5;
        let probs: Vec<u8> = (0..w * h).map(|i| speck(i) as u8 * 200).collect();
        let erase = |points: &[[f32; 2]], radii: &[f32]| masks::Stroke {
            erase: true,
            radius: 1.0,
            points: points.to_vec(),
            boxes: true,
            radii: radii.to_vec(),
        };
        let left = |strokes: &[masks::Stroke]| {
            let list = components_left(&probs, w, h, at(0.5), strokes).unwrap();
            (list.total, list.marks.len())
        };
        assert_eq!(left(&[]), (3000, 2000));
        // The upper two fifths, 1,200 specks.
        let upper = erase(&[[0.0, 0.0], [600.0, 200.0]], &[]);
        assert_eq!(left(std::slice::from_ref(&upper)), (1800, 1800));
        // A thin line over the 50 specks on the diagonal, 20 of them gone
        // already. As a box it would have taken 1,500.
        let line = erase(&[[5.5, 5.5], [495.5, 495.5]], &[4.0]);
        assert_eq!(left(&[upper, line]), (1770, 1770));
        // Without the rim that heals around it, a speck stays.
        assert_eq!(left(&[erase(&[[5.0, 5.0], [6.0, 6.0]], &[])]), (3000, 2000));
    }

    #[test]
    fn components_memoizes_same_threshold_and_recomputes_on_change() {
        let dir = tempfile::tempdir().unwrap();
        let path = temp_png(&dir, 600, 400);
        let mut images = Images::default();
        let info = images.open(&path).unwrap();
        let mut probs = vec![0u8; 600 * 400];
        probs[100 * 600 + 200] = quantize_prob(0.8);
        assert!(images.set_probs(info.id, probs));

        let first = images.components(info.id, at(0.5)).unwrap();
        assert_eq!(first.total, 1);
        assert_eq!(
            images.entries.get(&info.id).unwrap().components_memo,
            Some((at(0.5).key(), first.clone()))
        );

        // Mutate the stored probs directly, bypassing `set_probs` -- the
        // memo is NOT invalidated by this. A genuine recompute at the same
        // threshold would see the added component; a memoized result won't.
        // `Arc::get_mut` succeeds because nothing else has cloned this Arc
        // yet (no `probs_snapshot`/lock-free walk has run in this test).
        Arc::get_mut(
            &mut images
                .entries
                .get_mut(&info.id)
                .unwrap()
                .probs
                .as_mut()
                .unwrap()
                .0,
        )
        .unwrap()[300 * 600 + 400] = quantize_prob(0.9);

        let memoized = images.components(info.id, at(0.5)).unwrap();
        assert_eq!(memoized.total, 1, "same-threshold call must not recompute");

        let recomputed = images.components(info.id, at(0.51)).unwrap();
        assert_eq!(recomputed.total, 2, "threshold change must recompute");
        assert_eq!(
            images.entries.get(&info.id).unwrap().components_memo,
            Some((at(0.51).key(), recomputed))
        );
    }

    #[test]
    fn set_probs_clears_the_memo() {
        let dir = tempfile::tempdir().unwrap();
        let path = temp_png(&dir, 600, 400);
        let mut images = Images::default();
        let info = images.open(&path).unwrap();
        let mut probs = vec![0u8; 600 * 400];
        probs[100 * 600 + 200] = quantize_prob(0.8);
        assert!(images.set_probs(info.id, probs));
        assert_eq!(images.components(info.id, at(0.5)).unwrap().total, 1);
        assert!(images
            .entries
            .get(&info.id)
            .unwrap()
            .components_memo
            .is_some());

        let mut fresh = vec![0u8; 600 * 400];
        fresh[300 * 600 + 400] = quantize_prob(0.9);
        assert!(images.set_probs(info.id, fresh));
        assert!(
            images
                .entries
                .get(&info.id)
                .unwrap()
                .components_memo
                .is_none(),
            "set_probs must clear the memo"
        );

        // A same-threshold call after set_probs must reflect the new probs,
        // not a stale memoized count.
        assert_eq!(images.components(info.id, at(0.5)).unwrap().total, 1);
    }

    #[test]
    fn probs_snapshot_and_memo_write_back_round_trip_lock_free() {
        // Mirrors the lock-free path in `compute_components`: snapshot
        // the probs Arc + dims, walk outside any lock, write the memo back
        // guarded by `Arc::ptr_eq`.
        let dir = tempfile::tempdir().unwrap();
        let path = temp_png(&dir, 600, 400);
        let mut images = Images::default();
        let info = images.open(&path).unwrap();
        let mut probs = vec![0u8; 600 * 400];
        probs[100 * 600 + 200] = quantize_prob(0.8);
        assert!(images.set_probs(info.id, probs));

        assert!(images.components_memo_hit(info.id, at(0.5)).is_none());
        let (probs_arc, w, h) = images.probs_snapshot(info.id).unwrap();
        assert_eq!((w, h), (600, 400));

        let boxes = components_from_probs(&probs_arc, w, h, at(0.5));
        assert_eq!(boxes.total, 1);
        images.store_components_memo(info.id, &probs_arc, at(0.5), boxes.clone());
        assert_eq!(images.components_memo_hit(info.id, at(0.5)), Some(boxes));
    }

    #[test]
    fn store_components_memo_discards_a_stale_write() {
        // A walk snapshot taken before a fresh detect must not clobber the
        // new detect's memo when it finally writes back: set_probs replaces
        // the Arc, so Arc::ptr_eq against the OLD snapshot must fail.
        let dir = tempfile::tempdir().unwrap();
        let path = temp_png(&dir, 600, 400);
        let mut images = Images::default();
        let info = images.open(&path).unwrap();
        let mut probs = vec![0u8; 600 * 400];
        probs[100 * 600 + 200] = quantize_prob(0.8);
        assert!(images.set_probs(info.id, probs));

        // Snapshot taken for a walk that's about to run "lock-free".
        let (stale_probs, w, h) = images.probs_snapshot(info.id).unwrap();
        let stale_boxes = components_from_probs(&stale_probs, w, h, at(0.5));

        // A fresh detect lands while that walk was in flight.
        let mut fresh = vec![0u8; 600 * 400];
        fresh[300 * 600 + 400] = quantize_prob(0.9);
        assert!(images.set_probs(info.id, fresh));

        // The stale walk's write-back must be discarded, not overwrite the
        // (currently empty, post-set_probs) memo with old-generation data.
        images.store_components_memo(info.id, &stale_probs, at(0.5), stale_boxes);
        assert!(images.components_memo_hit(info.id, at(0.5)).is_none());

        // And a close mid-flight is discarded the same way (id gone, not a
        // stale Arc).
        let (probs_arc, w, h) = images.probs_snapshot(info.id).unwrap();
        let boxes = components_from_probs(&probs_arc, w, h, at(0.5));
        images.close(info.id);
        images.store_components_memo(info.id, &probs_arc, at(0.5), boxes);
        assert!(images.components_memo_hit(info.id, at(0.5)).is_none());
    }

    #[test]
    fn components_list_is_capped() {
        let dir = tempfile::tempdir().unwrap();
        let path = temp_png(&dir, 600, 400);
        let mut images = Images::default();
        let info = images.open(&path).unwrap();
        // 2500 isolated single-pixel defects on an 8px grid
        let mut probs = vec![0u8; 600 * 400];
        let mut painted = 0;
        'outer: for gy in 0..50 {
            for gx in 0..50 {
                let (x, y) = (gx * 8 + 4, gy * 8 + 4);
                if x < 600 && y < 400 {
                    probs[y * 600 + x] = quantize_prob(0.9);
                    painted += 1;
                    if painted == 2500 {
                        break 'outer;
                    }
                }
            }
        }
        assert!(painted > MAX_COMPONENTS);
        assert!(images.set_probs(info.id, probs));
        // The last one in the scan is the largest.
        let last = (49 * 8 + 4) * 600 + 49 * 8 + 4;
        let entry = images.entries.get_mut(&info.id).unwrap();
        let probs = Arc::get_mut(&mut entry.probs.as_mut().unwrap().0).unwrap();
        probs[last + 1] = quantize_prob(0.9);
        let comps = images.components(info.id, at(0.5)).unwrap();
        assert_eq!((comps.total, comps.marks.len()), (2500, MAX_COMPONENTS));
        assert_eq!(comps.marks[0].area, 2);
    }

    /// Probabilities with `count` marks of `area` pixels in a row each.
    fn marks_of(width: u32, height: u32, marks: &[(usize, usize)]) -> Vec<u8> {
        let mut probs = vec![0u8; width as usize * height as usize];
        let areas = marks
            .iter()
            .flat_map(|&(count, area)| std::iter::repeat_n(area, count));
        // Each in a cell of its own, 50 by 2 pixels.
        for (i, area) in areas.enumerate() {
            let per_row = width as usize / 50;
            let start = (i / per_row * 2) * width as usize + i % per_row * 50;
            probs[start..start + area].fill(200);
        }
        probs
    }

    #[test]
    fn a_clean_frame_starts_with_marks_of_any_size() {
        let probs = marks_of(3000, 2000, &[(150, 1), (50, 30)]);
        assert_eq!(starting_min_area(&probs, 3000, 2000, 0.5), 0);
        assert_eq!(starting_min_area(&[0; 100], 10, 10, 0.5), 0);
    }

    #[test]
    fn a_busy_frame_starts_without_the_smallest_marks() {
        // 199 are left at 4 px, which is as far as it has to go.
        let probs = marks_of(3000, 2000, &[(500, 1), (500, 3), (100, 4), (99, 30)]);
        assert_eq!(starting_min_area(&probs, 3000, 2000, 0.5), 4);
        // Not over the threshold, so not in the way.
        assert_eq!(starting_min_area(&probs, 3000, 2000, 0.9), 0);
    }

    #[test]
    fn dust_one_can_see_in_the_whole_picture_is_never_left_out_at_the_start() {
        // However many there are: 8 px at 6 megapixels, more on a larger scan.
        let probs = marks_of(3000, 2000, &[(1000, 7), (1000, 8)]);
        assert_eq!(starting_min_area(&probs, 3000, 2000, 0.5), 8);
        let probs = marks_of(6000, 4000, &[(1000, 31), (1000, 32)]);
        assert_eq!(starting_min_area(&probs, 6000, 4000, 0.5), 32);
        let probs = marks_of(600, 400, &[(1000, 1)]);
        assert_eq!(starting_min_area(&probs, 600, 400, 0.5), 0);
    }

    #[test]
    fn a_smallest_mark_applies_to_the_list_and_to_healing() {
        let mut probs = vec![0u8; 600 * 400];
        probs[5 * 600 + 5] = 200; // 1 px
        for x in 50..60 {
            probs[90 * 600 + x] = 200; // 10 px
        }
        let filter = MarkFilter {
            min_area: 2,
            ..at(0.5)
        };
        let listed = components_from_probs(&probs, 600, 400, filter);
        assert_eq!(listed.bboxes(), [[50, 90, 60, 91]]);
        let healed = marked_pixels(&probs, 600, 400, filter);
        assert!(!healed[5 * 600 + 5] && healed[90 * 600 + 50]);
        assert_eq!(healed.iter().filter(|&&m| m).count(), 10);
        // And the memo knows the two filters apart.
        assert_ne!(filter.key(), at(0.5).key());
    }

    #[test]
    fn a_filter_from_outside_is_checked() {
        let filter = |threshold, min_area| MarkFilter {
            threshold,
            min_area,
        };
        assert!(filter(0.5, 512).validate().is_ok());
        for bad in [filter(f32::NAN, 0), filter(1.1, 0), filter(0.5, u32::MAX)] {
            assert!(bad.validate().is_err());
        }
    }

    #[test]
    fn set_probs_rejects_wrong_length() {
        let dir = tempfile::tempdir().unwrap();
        let path = temp_png(&dir, 600, 400);
        let mut images = Images::default();
        let info = images.open(&path).unwrap();
        assert!(!images.set_probs(info.id, vec![0u8; 10]));
        assert!(images.components(info.id, at(0.5)).is_none()); // nothing stored
    }

    #[test]
    fn components_from_probs_matches_the_method_it_replaces() {
        let mut probs = vec![0u8; 600 * 400];
        for y in 100..104 {
            for x in 200..205 {
                probs[y * 600 + x] = quantize_prob(0.8);
            }
        }
        let direct = components_from_probs(&probs, 600, 400, at(0.5));
        assert_eq!(direct.bboxes(), [[200, 100, 205, 104]]);
        assert_eq!(components_from_probs(&probs, 600, 400, at(0.9)).total, 0);
    }

    #[test]
    fn healed_storage_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let path = temp_png(&dir, 600, 400);
        let mut images = Images::default();
        let info = images.open(&path).unwrap();
        assert_eq!(info.revs.healed, 0);
        assert!(images.healed_tile(info.id, 0, 0, 0, 0).is_none());

        let original = images.image(info.id).unwrap();
        let mut healed_buf = (*original).clone();
        // change one pixel so healed tiles are distinguishable
        if let fd_io::PixelData::U8(v) = &mut healed_buf.data {
            v[0] = 255;
        }
        let healed = std::sync::Arc::new(healed_buf);
        let pyramid = fd_tiles::Pyramid::build(&healed);
        let mask = std::sync::Arc::new(vec![false; 600 * 400]);
        let base_bytes = images.retained_bytes(info.id).unwrap();
        let digest = [1u8; 32];
        assert!(images.set_healed(info.id, healed.clone(), pyramid, mask.clone(), Some(digest)));

        assert_eq!(images.tile_revs(info.id).unwrap().healed, 1);
        let t = images.healed_tile(info.id, 1, 0, 0, 0).unwrap();
        assert_eq!(t.rgba[0], 255); // healed pixels, not original
        let (orig, heal, m) = images.healed_parts(info.id, &digest).unwrap();
        assert_eq!(orig.width, heal.width);
        assert_eq!(m.len(), 600 * 400);

        // healed image + pyramid must count against the eviction budget
        assert!(images.retained_bytes(info.id).unwrap() > base_bytes + 600 * 400);

        images.close(info.id);
        assert!(images.healed_tile(info.id, 1, 0, 0, 0).is_none());
        assert!(images.tile_revs(info.id).is_none());
    }

    /// Heals `id` to a flat `value`, so tiles from different heals differ.
    fn heal_flat(images: &mut Images, id: u64, value: u8) {
        let mut healed = (*images.image(id).unwrap()).clone();
        let mask = Arc::new(vec![true; (healed.width * healed.height) as usize]);
        if let PixelData::U8(v) = &mut healed.data {
            v.fill(value);
        }
        let healed = Arc::new(healed);
        let pyramid = Pyramid::build(&healed);
        assert!(images.set_healed(id, healed, pyramid, mask, None));
    }

    #[test]
    fn a_second_heal_replaces_the_tiles_of_the_first() {
        let dir = tempfile::tempdir().unwrap();
        let path = temp_png(&dir, 600, 400);
        let mut images = Images::default();
        let id = images.open(&path).unwrap().id;
        heal_flat(&mut images, id, 10);
        assert_eq!(images.healed_tile(id, 1, 0, 0, 0).unwrap().rgba[0], 10);
        heal_flat(&mut images, id, 20);
        assert_eq!(images.healed_tile(id, 2, 0, 0, 0).unwrap().rgba[0], 20);
        assert!(
            images.healed_tile(id, 1, 0, 0, 0).is_none(),
            "a request for the first heal must not get the second's pixels"
        );
    }

    #[test]
    fn a_second_detection_retires_the_probability_tiles_of_the_first() {
        let dir = tempfile::tempdir().unwrap();
        let path = temp_png(&dir, 64, 48);
        let mut images = Images::default();
        let id = images.open(&path).unwrap().id;
        assert!(images.prob_tile(id, 0, 0, 0, 0).is_none());
        assert!(images.set_probs(id, vec![10; 64 * 48]));
        assert_eq!(images.prob_tile(id, 1, 0, 0, 0).unwrap().2[0], 10);
        assert!(images.set_probs(id, vec![20; 64 * 48]));
        assert_eq!(images.tile_revs(id).unwrap().probs, 2);
        assert_eq!(images.prob_tile(id, 2, 0, 0, 0).unwrap().2[0], 20);
        assert!(images.prob_tile(id, 1, 0, 0, 0).is_none());
    }

    #[test]
    fn a_resident_heal_is_only_handed_out_for_the_inputs_it_was_made_from() {
        // Heal, then add a stroke: the export must not get the old pixels.
        let dir = tempfile::tempdir().unwrap();
        let path = temp_png(&dir, 64, 48);
        let mut images = Images::default();
        let info = images.open(&path).unwrap();
        let stamp = images.source_stamp(info.id).unwrap();
        let digest = |strokes: &[crate::masks::Stroke]| {
            crate::cache::heal_provenance(at(0.5), 2, strokes, &[1; 32], &[2; 32], &stamp)
        };
        let healed_from = digest(&[]);
        let with_stroke = digest(&[crate::masks::Stroke {
            erase: false,
            radius: 5.0,
            points: vec![[1.0, 2.0]],
            boxes: false,
            radii: vec![],
        }]);
        let heal = |images: &mut Images, provenance| {
            let image = images.image(info.id).unwrap();
            let pyramid = fd_tiles::Pyramid::build(&image);
            let mask = Arc::new(vec![false; 64 * 48]);
            assert!(images.set_healed(info.id, image, pyramid, mask, provenance));
        };

        heal(&mut images, Some(healed_from));
        assert!(images.healed_parts(info.id, &healed_from).is_some());
        assert!(images.healed_parts(info.id, &with_stroke).is_none());

        // Unknown inputs are never current.
        heal(&mut images, None);
        assert!(images.healed_parts(info.id, &healed_from).is_none());
    }

    #[test]
    fn set_healed_rejects_mismatched_dims_and_unknown_ids() {
        let dir = tempfile::tempdir().unwrap();
        let path = temp_png(&dir, 600, 400);
        let mut images = Images::default();
        let info = images.open(&path).unwrap();
        let wrong = std::sync::Arc::new(fd_io::ImageBuf {
            width: 100,
            height: 100,
            channels: 1,
            data: fd_io::PixelData::U8(vec![0; 100 * 100]),
            icc: None,
            exif: None,
        });
        let pyr = fd_tiles::Pyramid::build(&wrong);
        let mask = std::sync::Arc::new(vec![false; 100 * 100]);
        assert!(!images.set_healed(info.id, wrong.clone(), pyr, mask.clone(), None));
        let pyr2 = fd_tiles::Pyramid::build(&wrong);
        assert!(!images.set_healed(999, wrong, pyr2, mask, None));
    }

    #[test]
    fn set_healed_rejects_bit_depth_mismatch() {
        let dir = tempfile::tempdir().unwrap();
        let path = temp_png(&dir, 600, 400);
        let mut images = Images::default();
        let info = images.open(&path).unwrap();
        // Same dims/channels as the original (U8), but U16 pixel data.
        let wrong_depth = std::sync::Arc::new(fd_io::ImageBuf {
            width: 600,
            height: 400,
            channels: 1,
            data: fd_io::PixelData::U16(vec![0; 600 * 400]),
            icc: None,
            exif: None,
        });
        let pyr = fd_tiles::Pyramid::build(&wrong_depth);
        let mask = std::sync::Arc::new(vec![false; 600 * 400]);
        assert!(!images.set_healed(info.id, wrong_depth, pyr, mask, None));
    }

    #[test]
    fn threshold_mask_matches_probs_above_threshold() {
        let dir = tempfile::tempdir().unwrap();
        let path = temp_png(&dir, 600, 400);
        let mut images = Images::default();
        let info = images.open(&path).unwrap();
        assert!(images.threshold_mask(info.id, 0.5).is_none());

        let mut probs = vec![0u8; 600 * 400];
        for y in 100..104 {
            for x in 200..205 {
                probs[y * 600 + x] = quantize_prob(0.8);
            }
        }
        images.set_probs(info.id, probs);

        let mask = images.threshold_mask(info.id, 0.5).unwrap();
        assert_eq!(mask.iter().filter(|&&b| b).count(), 4 * 5);
        let none = images.threshold_mask(info.id, 0.9).unwrap();
        assert!(none.iter().all(|&b| !b));
    }

    #[test]
    fn set_probs_built_rejects_mismatched_pyramid_level_dims() {
        let dir = tempfile::tempdir().unwrap();
        let path = temp_png(&dir, 600, 400);
        let mut images = Images::default();
        let info = images.open(&path).unwrap();
        let level_dims = images.level_dims(info.id).unwrap();
        assert_eq!(level_dims, vec![(600, 400), (300, 200)]);
        let probs = vec![0u8; 600 * 400];

        // Pyramid built against the right level count but a corrupted
        // second-level width: disagrees with the entry's real pyramid.
        let mut mismatched = build_prob_pyramid_u8(&probs, &level_dims);
        mismatched.levels[1].width = 299;
        assert!(!images.set_probs_built(info.id, probs.clone(), mismatched, [0; 32]));
        assert!(images.components(info.id, at(0.5)).is_none()); // nothing stored

        // Sanity: a correctly-shaped pyramid is accepted.
        let good = build_prob_pyramid_u8(&probs, &level_dims);
        assert!(images.set_probs_built(info.id, probs.clone(), good, [0; 32]));
        assert!(images.components(info.id, at(0.5)).is_some());

        // Unknown id is rejected too.
        let another = build_prob_pyramid_u8(&probs, &level_dims);
        assert!(!images.set_probs_built(999, probs, another, [0; 32]));
    }

    #[test]
    fn components_membership_parity_at_boundary_quanta() {
        // Threshold 0.5 quantizes to qt = 128 (see quantize_prob); membership
        // is strict q > qt. Three isolated pixels one quantum apart around
        // the threshold: 127 (below), 128 (exactly at -- excluded, strict
        // comparison), 129 (just above -- the only member).
        let dir = tempfile::tempdir().unwrap();
        let path = temp_png(&dir, 600, 400);
        let mut images = Images::default();
        let info = images.open(&path).unwrap();
        assert_eq!(quantize_prob(0.5), 128);

        let mut probs = vec![0u8; 600 * 400];
        probs[50 * 600 + 50] = 127;
        probs[100 * 600 + 100] = 128;
        probs[200 * 600 + 200] = 129;
        assert!(images.set_probs(info.id, probs));

        // bbox x1/y1 are exclusive (see prob_tiles_and_components_roundtrip).
        let comps = images.components(info.id, at(0.5)).unwrap();
        assert_eq!(comps.bboxes(), [[200, 200, 201, 201]]);

        // The same set through the free function and the mask.
        let mask = images.threshold_mask(info.id, 0.5).unwrap();
        assert_eq!(mask.iter().filter(|&&b| b).count(), 1);
        assert!(mask[200 * 600 + 200]);
    }

    #[test]
    fn retained_bytes_counts_probs_at_one_byte_each() {
        let dir = tempfile::tempdir().unwrap();
        let path = temp_png(&dir, 600, 400);
        let mut images = Images::default();
        let info = images.open(&path).unwrap();
        let base = images.retained_bytes(info.id).unwrap();

        let probs = vec![0u8; 600 * 400];
        assert!(images.set_probs(info.id, probs));

        // The probs themselves, which double as the 600x400 base level, plus
        // the 300x200 second level.
        let expected_delta = 600 * 400 + 300 * 200;
        assert_eq!(
            images.retained_bytes(info.id).unwrap(),
            base + expected_delta
        );
    }

    #[test]
    fn codec_round_trip_into_registry_is_byte_identical() {
        // u8 probs written to the disk codec, read back, and stored in the
        // registry must be the same bytes end-to-end: no
        // quantize-dequantize-requantize drift anywhere on the restore path.
        // prob_tile serves the base level straight from the stored probs.
        let dir = tempfile::tempdir().unwrap();
        let path = temp_png(&dir, 64, 48);
        let mut images = Images::default();
        let info = images.open(&path).unwrap();

        let probs: Vec<u8> = (0..64 * 48).map(|i| (i % 256) as u8).collect();
        let cache_file = dir.path().join("t.probs");
        let hash = [9u8; 32];
        let stamp = crate::cache::SourceStamp {
            size: 1,
            mtime_nanos: 2,
        };
        crate::cache::write_probs(&cache_file, &probs, 64, 48, &hash, &stamp).unwrap();
        let restored = crate::cache::read_probs(&cache_file, 64, 48, &hash, &stamp).unwrap();
        assert_eq!(restored, probs);

        assert!(images.set_probs(info.id, restored));
        let (w, h, bytes) = images.prob_tile(info.id, 1, 0, 0, 0).unwrap();
        assert_eq!((w, h), (64, 48));
        assert_eq!(bytes, probs);
    }
}
