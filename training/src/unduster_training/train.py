"""Train the defect detector on synthetic pairs."""

import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from .dataset import SyntheticDefects
from .model import UNet


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    p = torch.sigmoid(logits)
    num = 2.0 * (p * target).sum(dim=(1, 2, 3)) + 1.0
    den = p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + 1.0
    return (1.0 - num / den).mean()


def loss_fn(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pos_weight = torch.tensor(8.0, device=logits.device)  # defects are rare pixels
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight)
    return bce + dice_loss(logits, target)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_steps(
    model,
    batches,
    steps: int,
    lr: float,
    device: str,
    start_step: int = 0,
    resume_state: dict | None = None,
    on_checkpoint=None,
    checkpoint_every: int = 0,
) -> list[float]:
    """Run optimiser steps start_step+1 .. steps; return the losses of those steps.

    resume_state holds "optimizer" and "scheduler" state dicts from an earlier
    run. on_checkpoint(step, opt, sched) is called every checkpoint_every
    steps and after the last one.
    """
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    if resume_state is not None:
        opt.load_state_dict(resume_state["optimizer"])
        sched.load_state_dict(resume_state["scheduler"])
    losses = []
    it = iter(batches)
    for step in range(start_step + 1, steps + 1):
        try:
            x, y = next(it)
        except StopIteration:
            it = iter(batches)
            try:
                x, y = next(it)
            except StopIteration:
                raise ValueError("batches is empty") from None
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
        sched.step()
        losses.append(float(loss.detach()))
        if on_checkpoint and (step == steps or (checkpoint_every and step % checkpoint_every == 0)):
            on_checkpoint(step, opt, sched)
    return losses


def save_checkpoint(
    model: UNet, variant: str, step: int, path: str | Path, optimizer=None, scheduler=None
) -> None:
    """Write atomically (temp file, then rename) so a crash never leaves a torn file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    first = model.downs[0].block[0]
    state = {
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "variant": variant,
        "in_ch": first.in_channels,
        "base": first.out_channels,
        "depth": model.depth,
        "step": step,
    }
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
        state["scheduler"] = scheduler.state_dict()
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: str | Path) -> tuple[UNet, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = UNet(in_ch=ck["in_ch"], base=ck["base"], depth=ck["depth"])
    model.load_state_dict(ck["state_dict"])
    meta = {k: ck[k] for k in ("variant", "in_ch", "base", "depth", "step")}
    return model, meta


def run_training(
    variant: str,
    clean_dir,
    library_dir,
    out,
    steps: int = 20000,
    batch: int = 8,
    lr: float = 1e-3,
    patch: int = 512,
    seed: int = 0,
    device: str | None = None,
    workers: int = 4,
    checkpoint_every: int = 1000,
    resume: bool = False,
) -> list[float]:
    """Train and save to out. With resume, continue from out if it exists."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)  # fail on a bad path now, not at the first save
    seed_everything(seed)
    device = device or pick_device()
    start_step, resume_state = 0, None
    if resume and out.exists():
        ck = torch.load(out, map_location="cpu", weights_only=True)
        if ck["variant"] != variant:
            raise ValueError(f"{out} has variant {ck['variant']}, not {variant}")
        planned = ck["scheduler"]["T_max"]
        if planned != steps:
            # the cosine schedule is built for a fixed length; past its end the rate climbs again
            raise ValueError(f"{out} was started with --steps {planned}; resume with the same value")
        model, _ = load_checkpoint(out)
        start_step, resume_state = ck["step"], ck
        print(f"resuming {out} at step {start_step}")
    else:
        model = UNet(in_ch=1 if variant == "bw" else 3)
    ds = SyntheticDefects(
        clean_dir, library_dir, variant=variant, patch=patch, length=steps * batch, seed=seed
    )
    # the stream is a pure function of the index, so skipping the batches already
    # trained on continues the same sequence
    data = Subset(ds, range(start_step * batch, len(ds)))
    loader = DataLoader(
        data, batch_size=batch, num_workers=workers, persistent_workers=workers > 0,
        generator=torch.Generator().manual_seed(seed),
    )

    def checkpoint(step, opt, sched):
        save_checkpoint(model, variant, step, out, optimizer=opt, scheduler=sched)

    print(f"training {variant} on {device}, steps {start_step + 1}..{steps}")
    losses = train_steps(
        model, loader, steps=steps, lr=lr, device=device, start_step=start_step,
        resume_state=resume_state, on_checkpoint=checkpoint, checkpoint_every=checkpoint_every,
    )
    if losses:
        print(f"final loss {losses[-1]:.4f}")
    print(f"saved {out}")
    return losses


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["colour", "bw"], required=True)
    ap.add_argument("--clean-dir", required=True)
    ap.add_argument("--library-dir", required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patch", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--checkpoint-every", type=int, default=1000)
    ap.add_argument("--resume", action="store_true", help="continue from --out if it exists")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    run_training(
        args.variant, args.clean_dir, args.library_dir, args.out, steps=args.steps,
        batch=args.batch, lr=args.lr, patch=args.patch, seed=args.seed,
        checkpoint_every=args.checkpoint_every, resume=args.resume,
    )


if __name__ == "__main__":
    main()
