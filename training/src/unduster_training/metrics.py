"""Component-wise precision/recall per defect type.

Pixel IoU punishes thin scratches unfairly; what matters is whether each
physical defect was found and how many phantoms were invented. A predicted
blob only counts as correct when most of it lies on labelled defects, so a
mask that swallows the whole frame (or merges scattered specks into one blob)
scores near zero precision instead of a free 1.0. Pixel precision catches what
blob counting cannot: merged specks that were only a few pixels apart.

Everything is computed in one pass over label images (bincount), so a 13 MP
frame scores in about a second.
"""

import cv2
import numpy as np
import scipy.ndimage as ndi

KINDS = {1: "dust", 2: "scratch", 3: "hair"}

# Hand labels and restorer-derived labels are rough: a prediction may sit this
# many pixels off a label and still count as on target.
LABEL_TOLERANCE_PX = 3
# A predicted component is correct when at least this share of it is on target.
MIN_ON_TARGET = 0.5
# A labelled defect is found when at least this share of it is predicted.
MIN_COVERED = 0.5


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    size = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    return cv2.dilate(mask.astype(np.uint8), kernel) > 0


def score_masks(pred: np.ndarray, gt_typed: np.ndarray) -> dict:
    pred = pred.astype(bool)
    gt_labels, n = ndi.label(gt_typed > 0)
    flat_labels = gt_labels.ravel()
    on_gt = flat_labels > 0
    lab = flat_labels[on_gt]

    tp_by_kind = {k: 0 for k in KINDS.values()}
    total_by_kind = {k: 0 for k in KINDS.values()}
    # per labelled component: pixel count per kind and predicted pixel count
    per_kind = np.bincount(
        lab.astype(np.int64) * 4 + gt_typed.ravel()[on_gt], minlength=(n + 1) * 4
    ).reshape(n + 1, 4)
    covered = np.bincount(lab, weights=pred.ravel()[on_gt], minlength=n + 1)
    sizes = per_kind.sum(axis=1)
    tp = 0
    for i in range(1, n + 1):
        kind = KINDS[int(np.argmax(per_kind[i, 1:])) + 1]
        total_by_kind[kind] += 1
        if covered[i] / sizes[i] >= MIN_COVERED:
            tp_by_kind[kind] += 1
            tp += 1

    near_gt = _dilate(gt_typed > 0, LABEL_TOLERANCE_PX)
    pred_labels, m = ndi.label(pred)
    pred_flat = pred_labels.ravel()
    on_pred = pred_flat > 0
    pred_ids = pred_flat[on_pred]
    pred_sizes = np.bincount(pred_ids, minlength=m + 1)
    pred_hits = np.bincount(pred_ids, weights=near_gt.ravel()[on_pred], minlength=m + 1)
    correct = int((pred_hits[1:] / np.maximum(pred_sizes[1:], 1) >= MIN_ON_TARGET).sum())

    pred_px = int(pred.sum())
    frame_px = int(pred.size)
    out: dict = {
        "tp": tp,
        "fn": n - tp,
        "fp": m - correct,
        "pred_components": m,
        "pred_px": pred_px,
        "pred_px_on_target": int((pred & near_gt).sum()),
        "frame_px": frame_px,
    }
    for kind in KINDS.values():
        total = total_by_kind[kind]
        out[f"recall_{kind}"] = (tp_by_kind[kind] / total) if total else None
        out[f"tp_{kind}"] = tp_by_kind[kind]
        out[f"total_{kind}"] = total
    out.update(derived(out))
    return out


def derived(c: dict) -> dict:
    """Ratios from raw counts. Used per frame and again on counts pooled over frames."""
    return {
        "precision": (c["pred_components"] - c["fp"]) / c["pred_components"]
        if c["pred_components"]
        else None,
        "pixel_precision": c["pred_px_on_target"] / c["pred_px"] if c["pred_px"] else None,
        "mask_share": c["pred_px"] / c["frame_px"],
        "unmatched_per_mp": c["fp"] / (c["frame_px"] / 1e6),
    }
