import numpy as np

from unduster_training.metrics import score_masks


def _gt():
    gt = np.zeros((100, 100), np.uint8)
    gt[10:14, 10:14] = 1  # dust A
    gt[50:54, 50:54] = 1  # dust B
    gt[80, 10:60] = 2  # scratch
    return gt


def test_perfect_prediction():
    gt = _gt()
    s = score_masks(gt > 0, gt)
    assert s["recall_dust"] == 1.0 and s["recall_scratch"] == 1.0
    assert s["recall_hair"] is None
    assert s["precision"] == 1.0 and s["fp"] == 0


def test_miss_and_false_positive():
    gt = _gt()
    pred = np.zeros_like(gt, bool)
    pred[10:14, 10:14] = True  # hit dust A
    pred[30:33, 70:73] = True  # false positive
    s = score_masks(pred, gt)
    assert s["recall_dust"] == 0.5
    assert s["recall_scratch"] == 0.0
    assert s["fp"] == 1
    assert s["precision"] == 0.5  # 1 of 2 predicted components is real


def test_half_coverage_rule():
    gt = _gt()
    pred = np.zeros_like(gt, bool)
    pred[10:14, 10:12] = True  # exactly 50% of dust A
    s = score_masks(pred, gt)
    assert s["recall_dust"] == 0.5  # >= 50% counts


def test_all_true_mask_scores_near_zero_precision():
    gt = _gt()
    s = score_masks(np.ones_like(gt, bool), gt)
    assert s["recall_dust"] == 1.0  # it does cover every defect
    assert s["precision"] == 0.0  # but the one blob is almost all background
    assert s["pixel_precision"] < 0.1
    assert s["mask_share"] == 1.0


def test_empty_prediction_has_recall_zero_and_no_precision():
    gt = _gt()
    s = score_masks(np.zeros_like(gt, bool), gt)
    assert s["recall_dust"] == 0.0 and s["recall_scratch"] == 0.0
    assert s["precision"] is None
    assert s["pixel_precision"] is None
    assert s["mask_share"] == 0.0


def test_merging_specks_into_one_blob_is_penalised():
    gt = np.zeros((200, 200), np.uint8)
    for x in (20, 60, 100, 140):
        gt[50:54, x : x + 4] = 1
    separate = np.zeros_like(gt, bool)
    separate[gt > 0] = True
    merged = separate.copy()
    merged[40:64, 20:144] = True  # one rectangle swallowing all four specks
    good, bad = score_masks(separate, gt), score_masks(merged, gt)
    assert good["precision"] == 1.0
    assert bad["recall_dust"] == 1.0
    assert bad["precision"] == 0.0
    assert bad["pixel_precision"] < 0.1


def test_prediction_within_label_tolerance_counts():
    gt = np.zeros((100, 100), np.uint8)
    gt[40:44, 40:44] = 1
    pred = np.zeros_like(gt, bool)
    pred[38:46, 38:46] = True  # 2 px wider all round, as a soft mask would be
    s = score_masks(pred, gt)
    assert s["precision"] == 1.0
    assert s["pixel_precision"] == 1.0


def test_unmatched_components_per_megapixel():
    gt = np.zeros((1000, 1000), np.uint8)
    pred = np.zeros_like(gt, bool)
    pred[10:14, 10:14] = True
    pred[500:504, 500:504] = True
    s = score_masks(pred, gt)
    assert s["fp"] == 2
    assert s["frame_px"] == 1_000_000
    assert s["unmatched_per_mp"] == 2.0


def test_scores_a_13_megapixel_frame_quickly():
    import time

    rng = np.random.default_rng(0)
    h = w = 3600
    gt = np.zeros((h, w), np.uint8)
    ys = rng.integers(10, h - 10, 3000)
    xs = rng.integers(10, w - 10, 3000)
    for y, x in zip(ys, xs):
        gt[y : y + 4, x : x + 4] = 1
    pred = gt > 0
    t0 = time.perf_counter()
    s = score_masks(pred, gt)
    assert time.perf_counter() - t0 < 10.0
    assert s["recall_dust"] == 1.0
