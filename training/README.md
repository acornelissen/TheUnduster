# TheUnduster training pipeline

Offline pipeline: harvest real defects, synthesize training data, train the
detector, export ONNX, benchmark. Nothing here ships in the app except the
exported .onnx files.

## Setup

    mise install
    uv sync

## Pipeline (run from training/)

1. Harvest defects from blank film scans (see DATA.md for capture):

       uv run python -m unduster_training.harvest data/blank_scans data/library

   Use an empty library folder each time: defects from an earlier harvest are
   not removed and would be trained on too.

2. Train both variants (clean images: any large, defect-free photo set;
   1000+ images recommended, mixed subjects):

       uv run python -m unduster_training.train --variant colour \
           --clean-dir data/clean --library-dir data/library \
           --steps 20000 --batch 8 --out data/ckpt/colour.pt
       uv run python -m unduster_training.train --variant bw \
           --clean-dir data/clean --library-dir data/library \
           --steps 20000 --batch 8 --out data/ckpt/bw.pt

   The output folder is created if missing. A checkpoint (weights, optimiser,
   scheduler, step) is written atomically every 1000 steps
   (`--checkpoint-every`) and at the end. After a crash or sleep, rerun the
   same command with `--resume` to continue from the last checkpoint. `--steps`
   must stay the same, because the learning-rate schedule depends on it. `--seed`
   seeds Python, NumPy and torch, so weight initialisation is repeatable.
   Training stops with an error if the defect library is empty.

3. Export to ONNX (fails loudly if torch/ORT disagree). Each model is one
   self-contained `.onnx` file, with no `.onnx.data` sidecar, because the app
   hashes and loads that single file. The output folder is created if missing.

       uv run python -m unduster_training.export data/ckpt/colour.pt data/onnx/colour.onnx
       uv run python -m unduster_training.export data/ckpt/bw.pt data/onnx/bw.onnx

4. Benchmark against the labelled roll (see DATA.md for labelling):

       uv run python -m unduster_training.benchmark \
           --frames data/benchmark/frames --labels data/benchmark/labels \
           --onnx ours-colour=data/onnx/colour.onnx --onnx ours-bw=data/onnx/bw.onnx \
           --competitor retouch4me=data/benchmark/retouch4me \
           --out-dir reports

The report scores each detector as follows:

- `precision`: share of predicted blobs that lie at least 50% on labelled
  defects (labels dilated by 3 px). Pooled over all frames, not averaged per
  frame. `None` when nothing was predicted. One blob that is mostly background
  counts as wrong however many defects it covers.
- `pixel_precision`, `mask_share` (share of the frame marked),
  `unmatched_per_mp` (phantom blobs per megapixel). Read these next to
  `precision`: a blob merging specks only a few pixels apart can still pass
  the 50% rule, and one frame-sized blob is a single wrong blob among many.
- `recall_<kind>`: share of labelled defects at least 50% covered.
- A threshold sweep (0.1 to 0.9) for detectors that expose probabilities.
- Per-stock tables when `--groups groups.json` maps frame stems to stock names.

## Public damaged/restored pairs (local evaluation only)

`scripts/fetch_public_pairs.py` downloads 44 damaged/restored scan pairs
(figshare article 21803304) with MD5 checks into the gitignored `data/`
folder and derives labels from the difference between the two scans:

    uv run python scripts/fetch_public_pairs.py --out data/public_pairs
    uv run python -m unduster_training.benchmark \
        --frames data/public_pairs/tuning/frames --labels data/public_pairs/tuning/labels \
        --groups data/public_pairs/groups.json --onnx ours=data/onnx/colour.onnx

**No licence is stated for this dataset.** Use it for local evaluation only:
never commit it, never train on it, never use it in CI.

- Whole stocks are held out (`heldout/`: Gold 200, Portra 400, Provia 100,
  Velvia 50). Tune thresholds on `tuning/` only, then check `heldout/`.
- `groups.json` groups results by stock, `groups_type.json` by negative or slide.
- Labels are rough (the restorer left some real dust, so precision reads low)
  and every label is "dust". The frames are about 6 MP JPEGs, so this is tuning
  evidence for comparing detectors, not a release gate. The labelled roll
  below is the gate.

## Release gate

A model ships only if, on the labelled roll, it beats the classical baseline
and the competitor columns on precision AND per-type recall is no worse than
the previous shipped model. The benchmark report is the record.

## Tests

    uv run pytest
