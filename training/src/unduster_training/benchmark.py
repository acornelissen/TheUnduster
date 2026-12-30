"""Score detectors on the hand-labelled benchmark roll. The release gate."""

import argparse
import json
from pathlib import Path

import imageio.v3 as iio
import numpy as np

from .detectors import FilmDustDetector, OnnxDetector, classical_detect, detected, implied_mask
from .io import load_image
from .metrics import KINDS, derived, score_masks

_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff")


def _frames(frames_dir: Path) -> list[Path]:
    return sorted(p for p in frames_dir.iterdir() if p.suffix.lower() in _EXTS)


def competitor_detector(frames_dir, after_dir):
    """Detector that recovers a competitor's mask from their healed output.

    Pairs frames by stem: for frame 0001.tif it loads after_dir/0001.* and
    diffs. Stateless per call except an internal position counter matched to
    _frames() ordering, so it must be used with run_benchmark over the same
    frames_dir.
    """
    frames = _frames(Path(frames_dir))
    state = {"i": 0}

    def detect(img):
        frame_path = frames[state["i"]]
        state["i"] += 1
        matches = sorted(Path(after_dir).glob(f"{frame_path.stem}.*"))
        if not matches:
            raise FileNotFoundError(
                f"no healed frame for {frame_path.stem} in {after_dir}"
            )
        healed = load_image(matches[0])
        return implied_mask(img, healed)

    return detect


def _load_label(labels_dir: Path, stem: str) -> np.ndarray:
    label_path = labels_dir / f"{stem}.png"
    gt = iio.imread(label_path).astype(np.uint8)
    if gt.ndim != 2:
        raise ValueError(
            f"invalid label file {label_path}: labels must be single-channel "
            f"(got array with ndim={gt.ndim}, shape={gt.shape})"
        )
    valid = {0, 1, 2, 3}
    present = set(np.unique(gt).tolist())
    bad = sorted(present - valid)
    if bad:
        raise ValueError(
            f"invalid label file {label_path}: found values {bad} not in the "
            f"label palette (0 background, 1 dust, 2 scratch, 3 hair)"
        )
    return gt


SWEEP = [round(0.1 * i, 1) for i in range(1, 10)]
_COUNTS = ("tp", "fn", "fp", "pred_components", "pred_px", "pred_px_on_target", "frame_px")
_RATIOS = ("precision", "pixel_precision", "mask_share", "unmatched_per_mp")


def _aggregate(scores: list[dict]) -> dict:
    """Pool raw counts over frames, then derive ratios.

    Averaging per-frame ratios would let a frame with no predictions count as
    perfect and weigh a 1 MP frame like a 100 MP one.
    """
    agg: dict = {"frames": len(scores)}
    counts = {k: int(sum(s[k] for s in scores)) for k in _COUNTS}
    for kind in KINDS.values():
        counts[f"tp_{kind}"] = int(sum(s[f"tp_{kind}"] for s in scores))
        counts[f"total_{kind}"] = int(sum(s[f"total_{kind}"] for s in scores))
    agg.update(derived(counts))
    for kind in KINDS.values():
        total = counts[f"total_{kind}"]
        agg[f"recall_{kind}"] = counts[f"tp_{kind}"] / total if total else None
    for key in ("tp", "fn", "fp", "pred_components"):
        agg[key] = counts[key]
    return agg


def run_benchmark(frames_dir, labels_dir, detectors: dict, groups: dict | None = None) -> dict:
    """Score every detector on every frame.

    Detectors with a probabilities() method are also swept over SWEEP
    thresholds; the headline numbers use the detector's own threshold.
    groups maps a frame stem to a stock name for per-stock tables.
    """
    frames_dir, labels_dir = Path(frames_dir), Path(labels_dir)
    frames = _frames(frames_dir)
    if not frames:
        raise ValueError(f"no frames in {frames_dir}")
    stems: list[str] = []
    scores: dict[str, list[dict]] = {name: [] for name in detectors}
    sweeps: dict[str, dict[float, list[dict]]] = {
        name: {t: [] for t in SWEEP} for name, d in detectors.items() if hasattr(d, "probabilities")
    }
    for frame_path in frames:
        img = load_image(frame_path)
        gt = _load_label(labels_dir, frame_path.stem)
        stems.append(frame_path.stem)
        for name, det in detectors.items():
            if name in sweeps:
                probs = det.probabilities(img)
                for t in SWEEP:
                    sweeps[name][t].append(score_masks(detected(probs, t), gt))
                scores[name].append(score_masks(detected(probs, det.threshold), gt))
            else:
                scores[name].append(score_masks(det(img), gt))
    results = {}
    for name, frame_scores in scores.items():
        agg = _aggregate(frame_scores)
        if name in sweeps:
            agg["sweep"] = {f"{t:.1f}": _aggregate(sc) for t, sc in sweeps[name].items()}
        if groups is not None:
            by_group: dict[str, list[dict]] = {}
            for stem, sc in zip(stems, frame_scores):
                by_group.setdefault(groups.get(stem, "other"), []).append(sc)
            agg["by_group"] = {g: _aggregate(sc) for g, sc in sorted(by_group.items())}
        results[name] = agg
    return results


_COLS = [
    "precision", "pixel_precision", "mask_share", "unmatched_per_mp",
    "recall_dust", "recall_scratch", "recall_hair", "tp", "fn", "fp",
]


def _cell(v) -> str:
    return f"{v:.3f}" if isinstance(v, float) else str(v)


def _table(first: str, rows: dict[str, dict]) -> list[str]:
    lines = [f"| {first} | " + " | ".join(_COLS) + " |", "|" + "---|" * (len(_COLS) + 1)]
    for label, s in rows.items():
        lines.append(f"| {label} | " + " | ".join(_cell(s[c]) for c in _COLS) + " |")
    return lines


def write_report(results: dict, md_path, json_path) -> None:
    Path(json_path).write_text(json.dumps(results, indent=2))
    lines = _table("detector", results)
    for name, s in results.items():
        if "sweep" in s:
            lines += ["", f"### {name}: threshold sweep", ""]
            lines += _table("threshold", s["sweep"])
        if "by_group" in s:
            lines += ["", f"### {name}: by stock", ""]
            lines += _table("stock", s["by_group"])
    Path(md_path).write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--onnx", action="append", default=[], metavar="NAME=PATH")
    ap.add_argument("--film-dust", action="append", default=[], metavar="NAME=PATH")
    ap.add_argument(
        "--dust", choices=["light", "dark"], default="light",
        help="for --film-dust: light on inverted negatives, dark on slides and raw negatives",
    )
    ap.add_argument("--competitor", action="append", default=[], metavar="NAME=AFTER_DIR")
    ap.add_argument(
        "--groups", metavar="JSON",
        help="JSON object mapping frame stem to stock name, for per-stock tables",
    )
    ap.add_argument("--out-dir", default="reports")
    args = ap.parse_args()

    detectors: dict = {"classical": classical_detect}
    for spec in args.onnx:
        name, path = spec.split("=", 1)
        detectors[name] = OnnxDetector(path)
    for spec in args.film_dust:
        name, path = spec.split("=", 1)
        detectors[name] = FilmDustDetector(path, dust=args.dust)
    for spec in args.competitor:
        name, after_dir = spec.split("=", 1)
        detectors[name] = competitor_detector(args.frames, after_dir)

    groups = json.loads(Path(args.groups).read_text()) if args.groups else None
    results = run_benchmark(args.frames, args.labels, detectors, groups=groups)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_report(results, out / "benchmark.md", out / "benchmark.json")
    print((out / "benchmark.md").read_text())


if __name__ == "__main__":
    main()
