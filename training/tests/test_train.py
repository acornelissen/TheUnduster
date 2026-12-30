import pytest
import torch

from unduster_training.model import UNet
from unduster_training.train import dice_loss, load_checkpoint, save_checkpoint, train_steps


def test_dice_loss_bounds():
    logits = torch.full((2, 1, 16, 16), -10.0)
    target = torch.zeros(2, 1, 16, 16)
    assert dice_loss(logits, target) < 0.1
    target_all = torch.ones(2, 1, 16, 16)
    assert dice_loss(logits, target_all) > 0.9


def test_model_memorizes_tiny_batch():
    torch.manual_seed(0)
    x = torch.rand(2, 1, 32, 32)
    y = (torch.rand(2, 1, 32, 32) > 0.9).float()
    batch = [(x, y)] * 60
    model = UNet(in_ch=1, base=8, depth=2)
    losses = train_steps(model, batch, steps=60, lr=3e-3, device="cpu")
    assert losses[-1] < losses[0] * 0.5


def test_checkpoint_round_trip(tmp_path):
    model = UNet(in_ch=1, base=8, depth=2)
    p = tmp_path / "ck.pt"
    save_checkpoint(model, "bw", 123, p)
    back, meta = load_checkpoint(p)
    assert meta["variant"] == "bw" and meta["step"] == 123
    x = torch.rand(1, 1, 32, 32)
    model.eval(), back.eval()
    assert torch.allclose(model(x), back(x), atol=1e-6)


def test_empty_batches_raises_clear_error():
    model = UNet(in_ch=1, base=8, depth=2)
    with pytest.raises(ValueError, match="empty"):
        train_steps(model, [], steps=1, lr=1e-3, device="cpu")


# --- run_training: output folder, checkpoints, resume, seeding ---

import random

import numpy as np
from conftest import make_blank_scan

from unduster_training import train as train_mod
from unduster_training.harvest import harvest, save_library
from unduster_training.io import save_image


@pytest.fixture
def data(tmp_path):
    scan, _ = make_blank_scan()
    save_library(harvest(scan), tmp_path / "lib")
    clean = tmp_path / "clean"
    clean.mkdir()
    rng = np.random.default_rng(3)
    save_image(clean / "a.png", rng.random((200, 200, 3)).astype(np.float32), bit_depth=8)
    return tmp_path


def _run(data, out, **kw):
    args = dict(
        variant="bw", clean_dir=data / "clean", library_dir=data / "lib", out=out,
        steps=4, batch=2, lr=1e-3, patch=32, seed=0, device="cpu", workers=0,
        checkpoint_every=2, resume=False,
    )
    args.update(kw)
    return train_mod.run_training(**args)


def test_training_creates_missing_output_folder(data):
    out = data / "deep" / "er" / "bw.pt"
    _run(data, out)
    model, meta = load_checkpoint(out)
    assert meta["step"] == 4 and meta["variant"] == "bw"
    assert [p.name for p in out.parent.iterdir()] == ["bw.pt"]  # no temp files left behind


def test_output_folder_is_created_before_training(data, monkeypatch):
    out = data / "ckpt" / "bw.pt"
    seen = []
    monkeypatch.setattr(train_mod, "train_steps", lambda *a, **kw: seen.append(out.parent.is_dir()) or [])
    _run(data, out)
    assert seen == [True]  # an unusable path must fail now, not at the first checkpoint


def test_resume_continues_from_last_checkpoint(data, monkeypatch):
    out = data / "ck" / "bw.pt"
    real_save = train_mod.save_checkpoint
    saves = []

    def dying_save(*a, **kw):
        real_save(*a, **kw)
        saves.append(a[2])
        if len(saves) == 2:
            raise KeyboardInterrupt  # killed right after the step-4 checkpoint

    monkeypatch.setattr(train_mod, "save_checkpoint", dying_save)
    with pytest.raises(KeyboardInterrupt):
        _run(data, out, steps=6)
    monkeypatch.setattr(train_mod, "save_checkpoint", real_save)
    assert load_checkpoint(out)[1]["step"] == 4

    losses = _run(data, out, steps=6, resume=True)
    assert len(losses) == 2  # only steps 5 and 6 ran
    model, meta = load_checkpoint(out)
    assert meta["step"] == 6

    # optimiser, schedule and data stream all carried over: same as never being killed
    _run(data, data / "straight.pt", steps=6)
    straight, _ = load_checkpoint(data / "straight.pt")
    for name, value in straight.state_dict().items():
        assert torch.equal(value, model.state_dict()[name]), name


def test_resume_rejects_other_step_count(data):
    out = data / "bw.pt"
    _run(data, out, steps=4)
    with pytest.raises(ValueError, match="--steps 4"):
        _run(data, out, steps=8, resume=True)


def test_resume_without_checkpoint_starts_fresh(data):
    out = data / "fresh.pt"
    losses = _run(data, out, resume=True)
    assert len(losses) == 4


def test_resume_rejects_other_variant(data):
    out = data / "bw.pt"
    _run(data, out)
    with pytest.raises(ValueError, match="variant"):
        _run(data, out, variant="colour", resume=True)


def test_same_seed_gives_identical_training(data):
    _run(data, data / "a.pt", seed=5)
    _run(data, data / "b.pt", seed=5)
    a, _ = load_checkpoint(data / "a.pt")
    b, _ = load_checkpoint(data / "b.pt")
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.equal(pa, pb)


def test_seed_everything_seeds_all_rngs():
    train_mod.seed_everything(9)
    first = (random.random(), np.random.rand(), torch.rand(1).item())
    train_mod.seed_everything(9)
    assert first == (random.random(), np.random.rand(), torch.rand(1).item())
