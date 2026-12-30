"""Harvest real defect overlays from scans of blank/leader film.

A blank scan is (nearly) uniform, so anything that deviates from a smoothed
background estimate is a physical defect. Each connected component becomes a
Defect: a signed brightness delta plus a boolean mask, classified as dust,
scratch, or hair by shape.
"""

import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import scipy.ndimage as ndi

from .io import load_image, to_gray


@dataclass
class Defect:
    delta: np.ndarray  # float32 HxW, signed (defect minus background)
    mask: np.ndarray  # bool HxW
    kind: str  # "dust" | "scratch" | "hair"


# Shape-classification thresholds. Components smaller than PCA_MIN_AREA are
# always dust (PCA on a handful of pixels is meaningless). Above that,
# elongation below DUST_MAX_ELONGATION means compact (dust); elongated
# components are scratches when nearly straight (principal-axis residual RMS
# under SCRATCH_MAX_RMS pixels) and hairs when curved.
PCA_MIN_AREA = 10
DUST_MAX_ELONGATION = 4.0
SCRATCH_MAX_RMS = 1.5


def _classify(mask: np.ndarray) -> str:
    coords = np.argwhere(mask).astype(np.float64)
    if len(coords) < PCA_MIN_AREA:
        return "dust"
    centered = coords - coords.mean(axis=0)
    cov = centered.T @ centered / len(coords)
    evals, evecs = np.linalg.eigh(cov)  # ascending
    minor, major = max(evals[0], 1e-6), max(evals[1], 1e-6)
    elongation = np.sqrt(major / minor)
    if elongation < DUST_MAX_ELONGATION:
        return "dust"
    # residual from the principal axis separates straight scratches from curly hairs
    axis = evecs[:, 1]
    residual = centered - np.outer(centered @ axis, axis)
    rms = np.sqrt((residual**2).sum(axis=1).mean())
    return "scratch" if rms < SCRATCH_MAX_RMS else "hair"


# The background is a median on a downsampled copy, so its window (31 px at
# 1/8 scale, about 250 px full-size) stays well above the widest defect that
# max_area admits (about 80 px). A window near the defect's size follows the
# defect and leaves only a ring of it in the residual.
BG_DOWNSCALE = 8
BG_MEDIAN = 31


def _background(scan_gray: np.ndarray) -> np.ndarray:
    h, w = scan_gray.shape
    small = cv2.resize(
        scan_gray, (max(w // BG_DOWNSCALE, 1), max(h // BG_DOWNSCALE, 1)), interpolation=cv2.INTER_AREA
    )
    small = ndi.median_filter(small, size=BG_MEDIAN, mode="nearest")
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def harvest(
    scan_gray: np.ndarray,
    min_area: int = 3,
    max_area: int = 5000,
    k_sigma: float = 6.0,
) -> list[Defect]:
    bg = _background(scan_gray.astype(np.float32))
    diff = scan_gray - bg
    mad = np.median(np.abs(diff - np.median(diff)))
    sigma = max(1.4826 * mad, 1e-4)
    hot = np.abs(diff) > k_sigma * sigma
    labels, n = ndi.label(hot)
    defects: list[Defect] = []
    for i, sl in enumerate(ndi.find_objects(labels)):
        if sl is None:
            continue
        # only this component: neighbours inside the bounding box are harvested on their own
        comp = labels[sl] == i + 1
        # fill the clear centre of a blob, but not the film inside a looped hair
        # (a hole bigger than the defect around it) and never a neighbour
        filled = ndi.binary_fill_holes(comp) & (comp | (labels[sl] == 0))
        if filled.sum() <= 2 * comp.sum():
            comp = filled
        area = int(comp.sum())
        if not (min_area <= area <= max_area):
            continue
        pad = 2
        y0 = max(sl[0].start - pad, 0)
        y1 = min(sl[0].stop + pad, scan_gray.shape[0])
        x0 = max(sl[1].start - pad, 0)
        x1 = min(sl[1].stop + pad, scan_gray.shape[1])
        mask = np.zeros((y1 - y0, x1 - x0), bool)
        mask[sl[0].start - y0 : sl[0].stop - y0, sl[1].start - x0 : sl[1].stop - x0] = comp
        delta = (diff[y0:y1, x0:x1] * mask).astype(np.float32)
        defects.append(Defect(delta=delta, mask=mask, kind=_classify(mask)))
    return defects


def save_library(defects: list[Defect], dir_path: str | Path) -> None:
    dir_path = Path(dir_path)
    dir_path.mkdir(parents=True, exist_ok=True)
    for i, d in enumerate(defects):
        np.savez_compressed(dir_path / f"{i:06d}_{d.kind}.npz", delta=d.delta, mask=d.mask)


def load_library(dir_path: str | Path) -> list[Defect]:
    out = []
    for f in sorted(Path(dir_path).glob("*.npz")):
        kind = f.stem.split("_", 1)[1]
        z = np.load(f)
        out.append(Defect(delta=z["delta"], mask=z["mask"].astype(bool), kind=kind))
    return out


def main() -> None:
    scan_dir, lib_dir = Path(sys.argv[1]), Path(sys.argv[2])
    all_defects: list[Defect] = []
    for f in sorted(scan_dir.iterdir()):
        if f.suffix.lower() not in (".tif", ".tiff", ".png", ".jpg", ".jpeg"):
            continue
        scan = to_gray(load_image(f))
        found = harvest(scan)
        print(f"{f.name}: {len(found)} defects")
        all_defects.extend(found)
    save_library(all_defects, lib_dir)
    print(f"library: {len(all_defects)} defects -> {lib_dir}")


if __name__ == "__main__":
    main()
