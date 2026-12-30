"""Offline tests for training/scripts/fetch_public_pairs.py. Nothing here touches the network."""

import hashlib
import importlib.util
import json
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "fetch_public_pairs.py"


def _load():
    spec = importlib.util.spec_from_file_location("fetch_public_pairs", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fpp = _load()


def _pair(h=200, w=200):
    rng = np.random.default_rng(0)
    damaged = np.full((h, w, 3), 0.5, np.float32) + rng.normal(0, 0.003, (h, w, 3)).astype(np.float32)
    restored = damaged.copy()
    damaged[50:58, 50:58] -= 0.3  # a speck the restorer removed
    return damaged, restored


def test_label_marks_removed_speck():
    damaged, restored = _pair()
    label = fpp.build_label(damaged, restored)
    assert label.dtype == np.uint8
    assert label[54, 54] == 1
    assert label[:40].sum() == 0 and label[70:].sum() == 0


def test_label_ignores_tiny_differences_and_small_components():
    damaged, restored = _pair()
    damaged[150, 150] -= 0.3  # one pixel blurs to a 3x3 patch: below the 12 px minimum
    damaged[100:140, 20:30] -= 0.01  # JPEG-level noise, far under the 0.03 floor
    label = fpp.build_label(damaged, restored)
    assert label[100:160].sum() == 0


def test_label_rejects_pair_when_too_much_changed():
    damaged, restored = _pair()
    with pytest.raises(ValueError, match="changed"):
        fpp.build_label(damaged, restored + 0.1)  # a global tone shift, not dust removal


def test_label_rejects_size_mismatch():
    damaged, restored = _pair()
    with pytest.raises(ValueError, match="size"):
        fpp.build_label(damaged, restored[:100])


def test_pairs_from_listing():
    files = [
        {"id": 1, "name": "gold200_135_1.jpg"},
        {"id": 2, "name": "gold200_135_1_restored.jpg"},
        {"id": 3, "name": "velvia50_half_2.jpg"},
        {"id": 4, "name": "velvia50_half_2_restored.jpg"},
        {"id": 5, "name": "orphan_1.jpg"},
    ]
    pairs = fpp.pairs_from_listing(files)
    assert [(p.stem, p.damaged["id"], p.restored["id"]) for p in pairs] == [
        ("gold200_135_1", 1, 2),
        ("velvia50_half_2", 3, 4),
    ]


@pytest.mark.parametrize("stem", ["../../evil", "/tmp/evil", "a/b", ".hidden", "a\\b"])
def test_listing_with_unsafe_name_is_refused(stem):
    # names become file paths, so a hostile listing must not reach outside --out
    files = [{"name": f"{stem}.jpg"}, {"name": f"{stem}_restored.jpg"}]
    with pytest.raises(ValueError, match="unsafe file name"):
        fpp.pairs_from_listing(files)


def test_stock_and_type():
    assert fpp.stock_of("cinestill800t_half_3") == "cinestill800t"
    assert fpp.film_type("velvia50") == "slide"
    assert fpp.film_type("portra400") == "negative"


def test_split_is_by_whole_stock():
    stocks = ["cinestill800t", "velvia50", "portra400", "gold200", "provia100", "ektachrome100"]
    sides = {s: fpp.split_for(s) for s in stocks}
    assert set(sides.values()) == {"tuning", "heldout"}
    assert fpp.split_for("velvia50") == fpp.split_for("velvia50")


def test_download_checks_md5(tmp_path, monkeypatch):
    payload = b"jpeg bytes"

    class FakeResponse:
        def __init__(self, data):
            self.data = data

        def read(self, n):
            chunk, self.data = self.data[:n], self.data[n:]
            return chunk

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

    monkeypatch.setattr(fpp, "_open", lambda url: FakeResponse(payload))
    entry = {
        "name": "a.jpg",
        "download_url": "https://ndownloader.figshare.com/files/1",
        "computed_md5": hashlib.md5(payload).hexdigest(),
        "size": len(payload),
    }
    dest = tmp_path / "a.jpg"
    fpp.download(entry, dest)
    assert dest.read_bytes() == payload

    bad = dict(entry, computed_md5="0" * 32, name="b.jpg")
    with pytest.raises(ValueError, match="MD5"):
        fpp.download(bad, tmp_path / "b.jpg")
    assert not (tmp_path / "b.jpg").exists()
    assert not list(tmp_path.glob("*.part"))  # failed download leaves nothing behind


def test_download_refuses_foreign_host(tmp_path):
    entry = {"name": "a.jpg", "download_url": "https://evil.example/a.jpg", "computed_md5": "0" * 32, "size": 1}
    with pytest.raises(ValueError, match="host"):
        fpp.download(entry, tmp_path / "a.jpg")


def test_build_dataset_writes_split_folders_and_groups(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    pairs = []
    for stem in ("gold200_135_1", "velvia50_half_2"):
        damaged, restored = _pair()
        iio.imwrite(raw / f"{stem}.jpg", (np.clip(damaged, 0, 1) * 255).astype(np.uint8))
        iio.imwrite(raw / f"{stem}_restored.jpg", (np.clip(restored, 0, 1) * 255).astype(np.uint8))
        pairs.append(fpp.Pair(stem, {"name": f"{stem}.jpg"}, {"name": f"{stem}_restored.jpg"}))
    out = tmp_path / "out"
    skipped = fpp.build_dataset(pairs, raw, out)
    assert skipped == []
    groups = json.loads((out / "groups.json").read_text())
    assert groups == {"gold200_135_1": "gold200", "velvia50_half_2": "velvia50"}
    types = json.loads((out / "groups_type.json").read_text())
    assert types == {"gold200_135_1": "negative", "velvia50_half_2": "slide"}
    for stem in groups:
        side = fpp.split_for(groups[stem])
        assert (out / side / "frames" / f"{stem}.jpg").exists()
        label = iio.imread(out / side / "labels" / f"{stem}.png")
        assert label.max() == 1
