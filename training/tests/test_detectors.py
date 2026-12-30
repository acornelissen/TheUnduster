from pathlib import Path

import numpy as np
import pytest
import torch

from unduster_training.detectors import (
    OVERLAP,
    TILE,
    FilmDustDetector,
    OnnxDetector,
    blend_weights,
    classical_detect,
    demote_faint,
    implied_mask,
    quantize,
    tile_starts,
)
from unduster_training.export import export_onnx
from unduster_training.model import UNet
from unduster_training.train import save_checkpoint

from conftest import make_blank_scan

FIXTURES = Path(__file__).resolve().parents[2] / "engine" / "fixtures"


def test_classical_finds_painted_defects():
    scan, truth = make_blank_scan()
    mask = classical_detect(scan)
    for _, cy, cx in truth:
        # +-6 window: a 5px-radius blob's detectable edge sits ~5px from centre
        assert mask[cy - 6 : cy + 7, cx - 6 : cx + 7].any(), f"missed defect at {cy},{cx}"
    assert mask.mean() < 0.05  # not screaming everywhere


def test_onnx_detector_runs_tiled(tmp_path):
    torch.manual_seed(0)
    model = UNet(in_ch=1, base=8, depth=2)
    ckpt, onnx_path = tmp_path / "m.pt", tmp_path / "m.onnx"
    save_checkpoint(model, "bw", 1, ckpt)
    export_onnx(ckpt, onnx_path)
    det = OnnxDetector(onnx_path, threshold=0.5)
    img = np.random.default_rng(0).random((700, 900)).astype(np.float32)  # forces tiling
    mask = det(img)
    assert mask.shape == (700, 900) and mask.dtype == bool


def test_onnx_detector_channel_adapt(tmp_path):
    torch.manual_seed(0)
    model = UNet(in_ch=1, base=8, depth=2)
    ckpt, onnx_path = tmp_path / "m.pt", tmp_path / "m.onnx"
    save_checkpoint(model, "bw", 1, ckpt)
    export_onnx(ckpt, onnx_path)
    det = OnnxDetector(onnx_path)
    rgb = np.random.default_rng(0).random((256, 256, 3)).astype(np.float32)
    assert det(rgb).shape == (256, 256)  # RGB in, grey model: converted, not crashed


def test_implied_mask():
    before = np.full((64, 64), 0.5, np.float32)
    after = before.copy()
    after[10:14, 10:14] = 0.6  # the competitor healed here
    m = implied_mask(before, after)
    assert m[11, 11] and not m[40, 40]


def test_dynamic_channel_model_gets_clear_error(tmp_path):
    class AnyChannels(torch.nn.Module):
        def forward(self, x):
            return torch.relu(x)

    path = tmp_path / "dyn.onnx"
    torch.onnx.export(
        AnyChannels().eval(),
        (torch.zeros(1, 3, 16, 16),),
        str(path),
        input_names=["image"],
        output_names=["logits"],
        dynamic_shapes={"x": {1: "c", 2: "h", 3: "w"}},
        opset_version=17,
        dynamo=True,
    )
    with pytest.raises(ValueError, match="channel"):
        OnnxDetector(path)


@pytest.mark.parametrize("n", [80, 512, 600, 960, 961, 5000])
def test_tiles_cover_the_axis_and_fade_into_each_other(n):
    starts = tile_starts(n)
    assert starts[0] == 0 and starts[-1] == max(n - TILE, 0)
    assert all(b - a <= TILE - OVERLAP for a, b in zip(starts, starts[1:]))
    share = np.zeros(max(n, TILE), np.float32)
    for start, w in zip(starts, blend_weights(starts)):
        share[start : start + TILE] += w
        assert np.abs(np.diff(w)).max() < 0.04  # no step where a tile begins or ends
    np.testing.assert_allclose(share, 1, atol=1e-6)


def test_output_that_is_not_a_number_is_an_error():
    det = OnnxDetector(FIXTURES / "bad-detectors" / "nan-in-shadows.onnx")
    img = np.full((600, 540), 0.8, np.float32)
    det(img)
    img[-1, -1] = 0
    with pytest.raises(ValueError, match="not a number"):
        det(img)


def test_film_dust_detector_matches_the_committed_fixture():
    """Rust is tested against this file, so it must be what this code gives."""
    samples = np.fromfile(FIXTURES / "film-parity-input.bin", np.uint8).reshape(300, 530, 3)
    expected = np.fromfile(FIXTURES / "film-parity-expected.bin", np.uint8).reshape(300, 530)
    det = FilmDustDetector(FIXTURES / "film-detector.onnx", dust="light", min_contrast=4.0)
    got = quantize(det.probabilities(samples.astype(np.float32) / 255))
    assert np.abs(got.astype(int) - expected).max() <= 1


def test_faint_detections_drop_just_below_the_threshold():
    rng = np.random.default_rng(3)
    light = 0.5 + rng.normal(0, 0.01, (90, 120))
    light[20:24, 20:24] = 0.3  # dust
    light[60:64, 60:64] = 0.49  # a clump of grain
    probs = np.zeros(light.shape, np.uint8)
    probs[20:24, 20:24] = probs[60:64, 60:64] = 240
    probs[24, 24] = 200  # touches the dust at a corner: same detection
    out = demote_faint(probs, light, threshold=0.5, min_contrast=4.0)
    assert (out[20:24, 20:24] == 240).all() and out[24, 24] == 200
    assert (out[60:64, 60:64] == quantize(0.49)).all()
    assert (demote_faint(probs * 0, light, 0.5, 4.0) == 0).all()


def test_film_dust_detector_refuses_what_it_cannot_run():
    with pytest.raises(ValueError, match="'light' or 'dark'"):
        FilmDustDetector(FIXTURES / "film-detector.onnx", dust="bright")
    with pytest.raises(ValueError, match="not 3"):
        FilmDustDetector(FIXTURES / "tiny-detector.onnx", dust="light")
