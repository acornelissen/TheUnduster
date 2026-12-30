import json
import sys
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import pytest

from unduster_training.benchmark import main, run_benchmark, write_report
from unduster_training.io import save_image


def _make_roll(root):
    (root / "frames").mkdir()
    (root / "labels").mkdir()
    rng = np.random.default_rng(0)
    for i in range(2):
        img = np.full((200, 200), 0.7, np.float32) + rng.normal(0, 0.003, (200, 200)).astype(np.float32)
        label = np.zeros((200, 200), np.uint8)
        img[50:54, 50:54] -= 0.4
        label[50:54, 50:54] = 1  # dust
        img[120, 20:120] -= 0.35
        label[120, 20:120] = 2  # scratch
        save_image(root / "frames" / f"{i:04d}.tif", np.clip(img, 0, 1))
        # labels saved raw as uint8 palette values
        import imageio.v3 as iio

        iio.imwrite(root / "labels" / f"{i:04d}.png", label)
    return root


def test_benchmark_scores_perfect_oracle(tmp_path):
    root = _make_roll(tmp_path)
    import imageio.v3 as iio

    def oracle(img, _cache={}):
        # cheat by reading the matching label; benchmark passes frames in sorted order
        i = len(_cache)
        _cache[i] = True
        return iio.imread(root / "labels" / f"{i:04d}.png") > 0

    results = run_benchmark(root / "frames", root / "labels", {"oracle": oracle})
    s = results["oracle"]
    assert s["recall_dust"] == 1.0 and s["recall_scratch"] == 1.0 and s["precision"] == 1.0


def test_report_files(tmp_path):
    root = _make_roll(tmp_path)
    from unduster_training.detectors import classical_detect

    results = run_benchmark(root / "frames", root / "labels", {"classical": classical_detect})
    write_report(results, tmp_path / "report.md", tmp_path / "report.json")
    assert "classical" in (tmp_path / "report.md").read_text()
    data = json.loads((tmp_path / "report.json").read_text())
    assert "classical" in data and "precision" in data["classical"]


def test_report_renders_none_cells(tmp_path):
    root = _make_roll(tmp_path)
    from unduster_training.detectors import classical_detect

    results = run_benchmark(root / "frames", root / "labels", {"classical": classical_detect})
    write_report(results, tmp_path / "report.md", tmp_path / "report.json")
    md = (tmp_path / "report.md").read_text()
    row = next(line for line in md.splitlines() if line.startswith("| classical"))
    assert "None" in row  # recall_hair: fixture has no hair labels
    header = next(line for line in md.splitlines() if line.startswith("| detector"))
    assert row.count("|") == header.count("|")  # table stays well-formed
    data = json.loads((tmp_path / "report.json").read_text())
    assert data["classical"]["recall_hair"] is None


def test_benchmark_rejects_rgb_label(tmp_path):
    root = _make_roll(tmp_path)
    from unduster_training.detectors import classical_detect

    rgb_label = np.zeros((200, 200, 3), np.uint8)
    iio.imwrite(root / "labels" / "0000.png", rgb_label)

    with pytest.raises(ValueError, match="0000"):
        run_benchmark(root / "frames", root / "labels", {"classical": classical_detect})


def test_benchmark_rejects_out_of_palette_label(tmp_path):
    root = _make_roll(tmp_path)
    from unduster_training.detectors import classical_detect

    bad_label = np.zeros((200, 200), np.uint8)
    bad_label[10, 10] = 200
    iio.imwrite(root / "labels" / "0000.png", bad_label)

    with pytest.raises(ValueError, match="0000"):
        run_benchmark(root / "frames", root / "labels", {"classical": classical_detect})


def test_competitor_detector_scores_partial_heal(tmp_path):
    root = _make_roll(tmp_path)
    after = root / "competitor"
    after.mkdir()
    import imageio.v3 as iio
    from unduster_training.benchmark import competitor_detector
    from unduster_training.io import load_image, save_image

    for f in sorted((root / "frames").iterdir()):
        img = load_image(f)
        label = iio.imread(root / "labels" / f"{f.stem}.png")
        healed = img.copy()
        healed[label == 1] = 0.7  # competitor heals dust only, misses scratches
        save_image(after / f.name, healed)

    det = competitor_detector(root / "frames", after)
    results = run_benchmark(root / "frames", root / "labels", {"comp": det})
    assert results["comp"]["recall_dust"] == 1.0
    assert results["comp"]["recall_scratch"] == 0.0


class _ProbDetector:
    """Detector with probabilities(): lets the benchmark sweep thresholds."""

    threshold = 0.5

    def __init__(self, root):
        self.root = root
        self.i = 0

    def probabilities(self, img):
        label = iio.imread(self.root / "labels" / f"{self.i:04d}.png") > 0
        self.i += 1
        probs = np.full(label.shape, 0.2, np.float32)  # background at 0.2
        probs[label] = 0.8
        return probs

    def __call__(self, img):
        return self.probabilities(img) > self.threshold


def test_precision_is_pooled_across_frames(tmp_path):
    root = _make_roll(tmp_path)
    calls = {"i": 0}

    def det(img):
        # frame 0: empty prediction; frame 1: one real and one phantom component
        i = calls["i"]
        calls["i"] += 1
        pred = np.zeros((200, 200), bool)
        if i == 1:
            pred[50:54, 50:54] = True
            pred[150:154, 150:154] = True
        return pred

    s = run_benchmark(root / "frames", root / "labels", {"d": det})["d"]
    # per-frame averaging would give 0.5 (frame 0 skipped) or 0.75 (frame 0 as 1.0)
    assert s["precision"] == 0.5
    assert s["pred_components"] == 2 and s["fp"] == 1
    assert s["unmatched_per_mp"] == pytest.approx(1 / (2 * 200 * 200 / 1e6))


def test_threshold_sweep_for_probability_detectors(tmp_path):
    root = _make_roll(tmp_path)
    s = run_benchmark(root / "frames", root / "labels", {"p": _ProbDetector(root)})["p"]
    assert list(s["sweep"]) == ["0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9"]
    assert s["sweep"]["0.1"]["mask_share"] == 1.0  # everything is above 0.1
    assert s["sweep"]["0.1"]["precision"] == 0.0
    assert s["sweep"]["0.5"]["precision"] == 1.0
    assert s["sweep"]["0.9"]["recall_dust"] == 0.0  # nothing reaches 0.9
    assert s["precision"] == s["sweep"]["0.5"]["precision"]  # headline is the detector's own threshold


def test_masks_are_cut_as_the_app_cuts_them(tmp_path):
    """The app compares quantized values, so 128 of 255 is not above 0.5. The rim
    of a detection that FilmDustDetector lowered has pixels like that."""
    root = _make_roll(tmp_path)

    class AtTheThreshold:
        threshold = 0.5

        def probabilities(self, img):
            return np.full(img.shape[:2], np.float32(128) / 255)

    s = run_benchmark(root / "frames", root / "labels", {"p": AtTheThreshold()})["p"]
    assert s["mask_share"] == s["sweep"]["0.5"]["mask_share"] == 0.0
    assert s["sweep"]["0.4"]["mask_share"] == 1.0


def test_plain_detectors_have_no_sweep(tmp_path):
    root = _make_roll(tmp_path)
    s = run_benchmark(root / "frames", root / "labels", {"x": lambda img: np.zeros((200, 200), bool)})["x"]
    assert "sweep" not in s


def test_results_grouped_by_stock(tmp_path):
    root = _make_roll(tmp_path)
    groups = {"0000": "portra", "0001": "hp5"}
    s = run_benchmark(root / "frames", root / "labels", {"p": _ProbDetector(root)}, groups=groups)["p"]
    assert set(s["by_group"]) == {"portra", "hp5"}
    assert s["by_group"]["hp5"]["frames"] == 1
    assert s["by_group"]["hp5"]["recall_dust"] == 1.0


def test_report_includes_sweep_and_groups(tmp_path):
    root = _make_roll(tmp_path)
    groups = {"0000": "portra", "0001": "hp5"}
    results = run_benchmark(root / "frames", root / "labels", {"p": _ProbDetector(root)}, groups=groups)
    write_report(results, tmp_path / "r.md", tmp_path / "r.json")
    md = (tmp_path / "r.md").read_text()
    assert "pixel_precision" in md and "unmatched_per_mp" in md
    assert "threshold sweep" in md and "| 0.9 |" in md
    assert "hp5" in md and "portra" in md


def test_folder_without_frames_raises(tmp_path):
    with pytest.raises(ValueError, match="no frames"):
        run_benchmark(tmp_path, tmp_path, {"x": lambda img: img > 0})


def test_film_dust_is_scored_with_the_stated_dust(tmp_path, monkeypatch):
    root = _make_roll(tmp_path)  # its dust is dark
    model = Path(__file__).resolve().parents[2] / "engine" / "fixtures" / "film-detector.onnx"
    recall = {}
    for dust in ("dark", "light"):
        args = ["--frames", root / "frames", "--labels", root / "labels", "--out-dir", tmp_path / dust]
        args += ["--film-dust", f"fd={model}", "--dust", dust]
        monkeypatch.setattr(sys, "argv", ["benchmark", *map(str, args)])
        main()
        recall[dust] = json.loads((tmp_path / dust / "benchmark.json").read_text())["fd"]["recall_dust"]
    assert recall == {"dark": 1.0, "light": 0.0}
