"""Fetch the public damaged/restored film pairs and build benchmark labels.

LOCAL EVALUATION ONLY. The dataset (figshare article 21803304, "Authentically
damaged & manually restored film scans", 44 pairs) states no licence. So:
never commit these files, never train on them, never use them in CI, never
redistribute them or models fitted to them. They go in the gitignored data/
folder and nowhere else.

Run from training/:

    uv run python scripts/fetch_public_pairs.py --out data/public_pairs
    uv run python scripts/fetch_public_pairs.py --out data/public_pairs --limit 2

Each file is downloaded by id and checked against the MD5 figshare lists for
it. Labels come from the difference between the damaged scan and the restorer's
output, so they are rough: the restorer left some real dust in place (reads as
false positives) and labels are all "dust" (value 1) because the pairs carry no
defect type. Use the numbers to compare detectors and tune, not as an absolute
score. All frames are small JPEGs; the app's real input is 24 to 168 MP, so this
is tuning evidence, not a release gate. The owner's labelled roll is the gate.

Output layout under --out:

    raw/                       downloaded JPEGs
    tuning/{frames,labels}/    stocks to tune thresholds on
    heldout/{frames,labels}/   stocks never tuned on: check results here
    groups.json                frame stem -> stock, for benchmark --groups
    groups_type.json           frame stem -> negative | slide
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import imageio.v3 as iio
import numpy as np
import scipy.ndimage as ndi

from unduster_training.io import load_image

ARTICLE_URL = "https://api.figshare.com/v2/articles/21803304/versions/2"
ALLOWED_HOSTS = ("figshare.com",)  # also matches subdomains such as ndownloader.figshare.com
MAX_LISTING_BYTES = 5_000_000
# names from the listing become paths under --out: no separators, no leading dot
SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
TIMEOUT_S = 60

# Label recipe: mean absolute RGB difference, 3x3 mean, threshold, one opening,
# drop components under MIN_AREA. A pair where more than MAX_CHANGED_SHARE of the
# frame differs was re-toned or shifted, not just dusted off, so it is skipped.
DIFF_THRESHOLD = 0.03
MIN_AREA = 12
MAX_CHANGED_SHARE = 0.05

SLIDE_STOCKS = ("ektachrome", "provia", "velvia")
# Whole stocks are held out so tuning never sees the film it is judged on:
# two negative and two slide stocks, 18 of the 44 pairs.
HELDOUT_STOCKS = ("gold200", "portra400", "provia100", "velvia50")


@dataclass
class Pair:
    stem: str
    damaged: dict
    restored: dict


def stock_of(stem: str) -> str:
    return stem.split("_", 1)[0]


def film_type(stock: str) -> str:
    return "slide" if stock.startswith(SLIDE_STOCKS) else "negative"


def split_for(stock: str) -> str:
    return "heldout" if stock in HELDOUT_STOCKS else "tuning"


def pairs_from_listing(files: list[dict]) -> list[Pair]:
    by_name = {f["name"]: f for f in files}
    for name in by_name:
        if not SAFE_NAME.fullmatch(name):
            raise ValueError(f"unsafe file name in listing: {name!r}")
    pairs = []
    for name in sorted(by_name):
        stem, ext = os.path.splitext(name)
        restored = by_name.get(f"{stem}_restored{ext}")
        if restored is not None and not stem.endswith("_restored"):
            pairs.append(Pair(stem, by_name[name], restored))
    return pairs


def _open(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "unduster-training-fetch"})
    return urllib.request.urlopen(req, timeout=TIMEOUT_S)


def _check_host(url: str) -> None:
    parts = urllib.parse.urlsplit(url)
    host = parts.hostname or ""
    if parts.scheme != "https" or not any(host == h or host.endswith("." + h) for h in ALLOWED_HOSTS):
        raise ValueError(f"refusing to download from host {host!r} ({url})")


def fetch_listing() -> list[dict]:
    _check_host(ARTICLE_URL)
    with _open(ARTICLE_URL) as r:
        body = r.read(MAX_LISTING_BYTES + 1)
    if len(body) > MAX_LISTING_BYTES:
        raise ValueError("figshare listing is unexpectedly large")
    return json.loads(body)["files"]


def _md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(entry: dict, dest: Path) -> None:
    """Download one file, verify size and MD5, and only then move it into place."""
    _check_host(entry["download_url"])
    if dest.exists() and _md5_of(dest) == entry["computed_md5"]:
        return
    part = dest.with_name(dest.name + ".part")
    md5, total = hashlib.md5(), 0
    try:
        with _open(entry["download_url"]) as r, open(part, "wb") as f:
            while chunk := r.read(1 << 20):
                total += len(chunk)
                if total > entry["size"]:
                    raise ValueError(f"{entry['name']}: larger than the {entry['size']} bytes listed")
                md5.update(chunk)
                f.write(chunk)
        if total != entry["size"]:
            raise ValueError(f"{entry['name']}: got {total} bytes, expected {entry['size']}")
        if md5.hexdigest() != entry["computed_md5"]:
            raise ValueError(f"{entry['name']}: MD5 mismatch")
        os.replace(part, dest)
    finally:
        part.unlink(missing_ok=True)


def build_label(damaged: np.ndarray, restored: np.ndarray) -> np.ndarray:
    """uint8 label (0 background, 1 dust) from where the restorer changed the scan."""
    if damaged.shape != restored.shape:
        raise ValueError(f"size mismatch: {damaged.shape} vs {restored.shape}")
    diff = np.abs(damaged - restored).mean(axis=2)
    diff = cv2.blur(diff, (3, 3))
    mask = (diff > DIFF_THRESHOLD).astype(np.uint8)
    share = float(mask.mean())
    if share > MAX_CHANGED_SHARE:
        raise ValueError(f"{share:.1%} of the frame changed; not a dust-only restoration")
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    labels, n = ndi.label(mask)
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    keep = sizes >= MIN_AREA
    keep[0] = False
    return keep[labels].astype(np.uint8)


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.unlink(missing_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def build_dataset(pairs: list[Pair], raw: Path, out: Path) -> list[str]:
    """Write split folders, labels and group files. Returns messages for skipped pairs."""
    skipped, groups, types = [], {}, {}
    for p in pairs:
        damaged_path = raw / p.damaged["name"]
        try:
            label = build_label(load_image(damaged_path), load_image(raw / p.restored["name"]))
        except ValueError as e:
            skipped.append(f"{p.stem}: {e}")
            continue
        stock = stock_of(p.stem)
        side = out / split_for(stock)
        (side / "frames").mkdir(parents=True, exist_ok=True)
        (side / "labels").mkdir(parents=True, exist_ok=True)
        _link_or_copy(damaged_path, side / "frames" / damaged_path.name)
        iio.imwrite(side / "labels" / f"{p.stem}.png", label)
        groups[p.stem] = stock
        types[p.stem] = film_type(stock)
    (out / "groups.json").write_text(json.dumps(groups, indent=2, sort_keys=True))
    (out / "groups_type.json").write_text(json.dumps(types, indent=2, sort_keys=True))
    return skipped


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="a gitignored folder, e.g. data/public_pairs")
    ap.add_argument("--limit", type=int, help="only the first N pairs (for a quick check)")
    args = ap.parse_args()

    out = Path(args.out)
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    pairs = pairs_from_listing(fetch_listing())
    if args.limit:
        pairs = pairs[: args.limit]
    for p in pairs:
        for entry in (p.damaged, p.restored):
            print(f"fetching {entry['name']}")
            download(entry, raw / entry["name"])
    for msg in build_dataset(pairs, raw, out):
        print(f"skipped {msg}")
    print(f"done: {out} (local evaluation only, no licence stated: never commit or train on it)")


if __name__ == "__main__":
    main()
