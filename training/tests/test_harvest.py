import numpy as np

from unduster_training.harvest import Defect, harvest, load_library, save_library


def test_harvest_finds_all_defects(blank_scan):
    scan, truth = blank_scan
    defects = harvest(scan)
    assert len(defects) == len(truth)
    kinds = sorted(d.kind for d in defects)
    assert kinds == sorted(k for k, _, _ in truth)


def test_defect_deltas_are_signed_and_local(blank_scan):
    scan, _ = blank_scan
    for d in harvest(scan):
        assert d.delta.shape == d.mask.shape
        assert d.mask.any()
        assert d.delta[d.mask].mean() < -0.1  # painted defects are dark
        assert abs(d.delta[~d.mask]).mean() < 0.02  # background carries ~no signal


def test_library_round_trip(tmp_path, blank_scan):
    scan, _ = blank_scan
    defects = harvest(scan)
    save_library(defects, tmp_path / "lib")
    back = load_library(tmp_path / "lib")
    assert len(back) == len(defects)
    orig = {(d.kind, d.mask.sum()) for d in defects}
    assert {(d.kind, d.mask.sum()) for d in back} == orig


def test_defect_touching_scan_corner_is_harvested():
    rng = np.random.default_rng(5)
    scan = np.full((200, 200), 0.82, np.float32) + rng.normal(0, 0.004, (200, 200)).astype(
        np.float32
    )
    scan[0:4, 0:4] -= 0.35  # dust blob flush against (0,0)
    defects = harvest(np.clip(scan, 0, 1))
    assert len(defects) == 1
    d = defects[0]
    assert d.kind == "dust"
    assert d.mask.any()
    assert d.delta.shape == d.mask.shape  # crop clamped at the border, no crash


def test_sub_min_area_speck_is_excluded():
    rng = np.random.default_rng(6)
    scan = np.full((200, 200), 0.82, np.float32) + rng.normal(0, 0.004, (200, 200)).astype(
        np.float32
    )
    scan[100, 100] -= 0.4  # single pixel < min_area=3
    scan[50:54, 50:54] -= 0.35  # real blob, kept
    defects = harvest(np.clip(scan, 0, 1))
    assert len(defects) == 1
    assert defects[0].mask.sum() >= 3


def _flat_scan(h=300, w=300, seed=8):
    rng = np.random.default_rng(seed)
    scan = np.full((h, w), 0.82, np.float32)
    return scan + rng.normal(0, 0.004, (h, w)).astype(np.float32)


def test_wide_blob_is_harvested_whole_not_hollowed():
    scan = _flat_scan()
    yy, xx = np.ogrid[:300, :300]
    disc = (yy - 150) ** 2 + (xx - 150) ** 2 <= 30**2
    scan[disc] -= 0.35
    defects = harvest(np.clip(scan, 0, 1))
    assert len(defects) == 1
    # a 21 px median follows a blob this wide and leaves only a thin ring
    assert defects[0].mask.sum() >= 0.95 * disc.sum()
    assert defects[0].kind == "dust"


def test_neighbouring_speck_does_not_leak_into_scratch():
    scan = _flat_scan()
    for k in range(20, 180):  # diagonal scratch whose bounding box is mostly empty
        scan[k : k + 2, k : k + 3] -= 0.3
    scan[40:44, 150:154] -= 0.35  # speck inside that box, not touching the line
    defects = harvest(np.clip(scan, 0, 1))
    by_kind = {d.kind: d for d in defects}
    assert len(defects) == 2
    assert by_kind["dust"].mask.sum() == 16
    scratch = by_kind["scratch"]
    assert scratch.mask.sum() < 700  # the line alone, not the speck's pixels
    assert scratch.mask.shape[1] <= 170  # crop covers the line, and the delta there is its own
    # the speck's pixels carry no delta in the scratch's crop
    assert scratch.delta[scratch.mask].mean() < -0.2
    assert (scratch.delta[~scratch.mask] == 0).all()


def _ring(radius):
    yy, xx = np.ogrid[:300, :300]
    return np.abs(np.hypot(yy - 150, xx - 150) - radius) < 1.5


def test_looped_hair_is_not_filled():
    scan = _flat_scan()
    scan[_ring(30)] -= 0.3
    scan[148:152, 148:152] -= 0.35  # speck on the clear film inside the loop
    defects = harvest(np.clip(scan, 0, 1))
    assert sorted(int(d.mask.sum()) for d in defects) == [16, int(_ring(30).sum())]


def test_blob_with_a_clear_centre_is_filled():
    scan = _flat_scan()
    yy, xx = np.ogrid[:300, :300]
    dist = np.hypot(yy - 150, xx - 150)
    scan[(dist <= 12) & (dist > 3)] -= 0.3
    defects = harvest(np.clip(scan, 0, 1))
    assert len(defects) == 1
    assert defects[0].mask.sum() == (dist <= 12).sum()
