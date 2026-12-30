"""Detectors the benchmark can score.

- classical_detect: median-residual thresholding, the Photoshop-era floor.
- OnnxDetector: tiled inference for our exported models or any external ONNX
  segmentation model (the published-weights baseline path).
- FilmDustDetector: the same for film-dust, which wants linear film
  transmission with dark dust and already returns probabilities.
- implied_mask: recover a competitor's effective mask from before/after pairs.

The tiling here (512px tiles that overlap by 64px or more and fade into each
other there) is the reference behaviour for the Rust fd-infer crate, which does
the same in bands of rows.
"""

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import scipy.ndimage as ndi

from .io import to_gray

TILE = 512
OVERLAP = 64


def classical_detect(img: np.ndarray, ksize: int = 5, k_sigma: float = 4.0) -> np.ndarray:
    g = to_gray(img)
    bg = cv2.medianBlur(g, ksize)
    diff = g - bg
    mad = np.median(np.abs(diff - np.median(diff)))
    sigma = max(1.4826 * mad, 1e-4)
    return np.abs(diff) > k_sigma * sigma


def implied_mask(before: np.ndarray, after: np.ndarray, thresh: float = 0.004) -> np.ndarray:
    return np.abs(to_gray(after) - to_gray(before)) > thresh


def tile_starts(n: int) -> list[int]:
    """Tile positions along an axis of n pixels. The last tile is moved back to
    end on the edge, so only an axis shorter than a tile needs padding."""
    if n <= TILE:
        return [0]
    return [*range(0, n - TILE, TILE - OVERLAP), n - TILE]


def blend_weights(starts: list[int]) -> np.ndarray:
    """The share every tile has in the pixels it covers, one row per tile.

    Shares add up to 1 at any pixel. A tile fades out over OVERLAP pixels
    toward a side it shares: the model knows least about a tile's edge.
    """
    ramp = np.minimum(np.arange(1, TILE + 1, dtype=np.float32) / (OVERLAP + 1), 1)
    weights = np.ones((len(starts), TILE), np.float32)
    weights[1:] = ramp
    weights[:-1] = np.minimum(weights[:-1], ramp[::-1])
    sums = np.zeros(starts[-1] + TILE, np.float32)
    for start, w in zip(starts, weights):
        sums[start : start + TILE] += w
    return np.stack([w / sums[start : start + TILE] for start, w in zip(starts, weights)])


def quantize(probs: np.ndarray) -> np.ndarray:
    """Probabilities as the app stores them. Mirrors fd_tiles::quantize_prob."""
    return np.floor(np.clip(probs, 0, 1) * 255 + 0.5).astype(np.uint8)


def detected(probs: np.ndarray, threshold: float) -> np.ndarray:
    """The mask the app heals at this threshold: it compares quantized values, so
    a probability that rounds to the threshold is not above it."""
    return quantize(probs) > quantize(threshold)


def demote_faint(
    probs: np.ndarray, light: np.ndarray, threshold: float, min_contrast: float
) -> np.ndarray:
    """Lower detections that hardly stand out of the film grain.

    probs is quantized; light is the light that passed the film, dust dark. A
    detection (pixels above threshold that touch, diagonally too) whose strongest
    pixel has less contrast than min_contrast ends up just below threshold, where
    the app's slider can still bring it back. The reference for fd-infer's
    contrast.rs; the contrast is film-dust's (MIT, Copyright 2026 Wojciech
    Gradkowski and contributors).
    """
    background = ndi.median_filter(light, size=15)
    residual = light - ndi.gaussian_filter(light, 3)
    grain = np.sqrt(ndi.gaussian_filter(residual**2, 8)) + 1e-9
    contrast = (background - light) / grain
    labels, n = ndi.label(probs > quantize(threshold), np.ones((3, 3)))
    if n == 0:
        return probs
    faint = ndi.maximum(contrast, labels, np.arange(1, n + 1)) < min_contrast
    return np.where(np.r_[False, faint][labels], quantize(threshold - 0.01), probs)


class OnnxDetector:
    def __init__(self, path: str | Path, threshold: float = 0.5):
        self.sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        ch = inp.shape[1]
        if not isinstance(ch, int) or ch not in (1, 3):
            raise ValueError(
                f"model {path} has channel dimension {ch!r}; detectors need a "
                f"fixed 1- or 3-channel input"
            )
        self.in_ch = ch
        self.threshold = threshold

    def _prep(self, img: np.ndarray) -> np.ndarray:
        if self.in_ch == 1:
            g = to_gray(img)
            return g[None]  # 1xHxW
        if img.ndim == 2:
            img = np.repeat(img[..., None], 3, axis=2)
        return img.transpose(2, 0, 1)  # 3xHxW

    def _to_probability(self, out: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-out))

    def probabilities(self, img: np.ndarray) -> np.ndarray:
        x = self._prep(img).astype(np.float32)
        _, h, w = x.shape
        x = np.pad(x, ((0, 0), (0, max(TILE - h, 0)), (0, max(TILE - w, 0))), mode="edge")
        acc = np.zeros(x.shape[1:], np.float32)
        ys, xs = tile_starts(h), tile_starts(w)
        y_weights, x_weights = blend_weights(ys), blend_weights(xs)
        for y0, wy in zip(ys, y_weights):
            for x0, wx in zip(xs, x_weights):
                at = np.s_[y0 : y0 + TILE, x0 : x0 + TILE]
                out = self.sess.run(None, {self.input_name: x[(slice(None), *at)][None]})[0][0, 0]
                if not np.isfinite(out).all():
                    raise ValueError("the model gave a result that is not a number")
                acc[at] += wy[:, None] * wx * self._to_probability(out)
        return acc[:h, :w]

    def __call__(self, img: np.ndarray) -> np.ndarray:
        return detected(self.probabilities(img), self.threshold)


class FilmDustDetector(OnnxDetector):
    """film-dust and models with its contract. The defaults are fd-infer's
    FILM_DUST; change both together."""

    def __init__(
        self,
        path: str | Path,
        dust: str,
        threshold: float = 0.5,
        floor: float = 0.03,
        min_contrast: float | None = 2.5,
    ):
        """dust: "light" on an inverted negative, "dark" on a slide or raw negative."""
        if dust not in ("light", "dark"):
            raise ValueError(f"dust is 'light' or 'dark', not {dust!r}")
        super().__init__(path, threshold)
        if self.in_ch != 3:
            raise ValueError(f"model {path} has {self.in_ch} input channel, not 3")
        self.dust = dust
        self.floor = floor
        self.min_contrast = min_contrast

    def _prep(self, img: np.ndarray) -> np.ndarray:
        v = super()._prep(img).astype(np.float64)
        if self.dust == "light":
            v = 1.0 - v
        linear = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
        return self.floor + (1.0 - self.floor) * linear

    def _to_probability(self, out: np.ndarray) -> np.ndarray:
        return out

    def probabilities(self, img: np.ndarray) -> np.ndarray:
        """What the app shows: quantized, with faint detections lowered."""
        probs = quantize(super().probabilities(img))
        if self.min_contrast is not None:
            light = self._prep(img).mean(axis=0)
            probs = demote_faint(probs, light, self.threshold, self.min_contrast)
        return probs.astype(np.float32) / 255
