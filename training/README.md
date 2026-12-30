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

   To score film-dust, add `--film-dust film-dust=model.onnx` and say how the
   dust stands out: `--dust light` for inverted negatives (the default), `--dust
   dark` for slides and raw negatives. Keep the two in separate folders.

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

### How film-dust v8 was set up

`fd_infer::FILM_DUST` (floor 0.03, threshold 0.5, contrast 2.5) was tuned on
2026-12-30 on seven pairs: Gold 200, Superia, two CineStill 800T, Provia, Velvia
and Ektachrome, one each unless stated. Then it was run on eight others that
played no part in tuning: CineStill 50D, Ektar, Portra 160 and 400, Ultramax,
Provia, Velvia and Ektachrome. All 15 are 6 MP JPEGs. Averages per frame:

| | recall | recall as healed | precision | unmatched per MP |
|---|---|---|---|---|
| tuning, v8 | 0.35 | 0.56 | 0.45 | 40 |
| held out, v8 | 0.41 | 0.69 | 0.51 | 100 |
| held out, v8 without the contrast filter | 0.41 | 0.69 | 0.50 | 108 |
| held out, v7 | 0.41 | 0.69 | 0.50 | 97 |

"As healed" grows the mask by 2 px first, as the app does. This is not the split
the script above makes: three frames from its `heldout/` stocks were tuned on
(`gold200_135_1`, `provia100_135_1`, `velvia50_half_1`), so leave those out of a
held-out check of this setting.

- The setting sits on a flat stretch, so do not read much into it. A floor of 0
  tripled the unmatched marks. More contrast than 2.5 lost dust quickly.
- The filter matters less than hoped: it hid 24% of the unmatched marks on the
  tuning frames and 7% on the others.
- v7 and v8 tie. v8 stays, because its marks spill less onto clean film.
- **Scale is an open question.** Halving the 6 MP frames cost 25 points of recall
  as healed. Enlarging them twofold gave almost four times the unmatched marks,
  and halving those again undid the damage. But an enlarged frame is not a finer
  scan, so the app detects at full size whatever the scan. Check this first on a
  real scan above 5,400 dpi (35 mm above 40 MP).

## Release gate

A model ships only if, on the labelled roll, it beats the classical baseline
and the competitor columns on precision AND per-type recall is no worse than
the previous shipped model. The benchmark report is the record.

## Tests

    uv run pytest
