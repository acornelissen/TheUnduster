# TheUnduster

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
![Platform: Apple Silicon macOS](https://img.shields.io/badge/platform-Apple%20Silicon%20macOS-black.svg)

TheUnduster is a macOS desktop app that finds and removes dust and scratches from scanned film. Open a scan or a whole roll, and for each frame:

1. The app marks the dust it finds.
2. You look the marks over, change what's wrong, and click "Clean this frame".
3. You compare the result with the scan and check the frame off.

Then you export the frames you checked. Nothing is cleaned until you ask for it, and your scans are never changed. Outside the repairs an export keeps every pixel as it was, unless you choose to save as JPEG, which compresses the picture again. The [user manual](docs/user-manual.md) explains it all.

Under the hood it's a Tauri 2 + Svelte 5 frontend over a Rust engine. The dust detector is a neural network that runs through ONNX Runtime, using CoreML on Apple silicon with a CPU fallback. Small marks are filled from the film around them, larger ones by LaMa, an inpainting model. Both models are downloaded from inside the app, on a click. The app targets Apple silicon Macs first.

> **Project status: the dust detector suggests marks that need a look.**
> The app uses film-dust, a third-party model. On eight public test frames it
> covered about two thirds of the dust. It misses long, thin scratches most of
> all, and takes some bright edges, lettering and grain for dust. A model of our
> own is still open work — see [Models](#models) and
> [`training/`](training/README.md) below. Contributions of labelled scans and
> training help are especially welcome.

## Made with AI

This is about how the app was built, separate from the models it runs. AI coding agents (Claude Code and OpenAI Codex) wrote most of the code, tests and docs. I decided how it should work. Even though AI helped me create this, I tend to get quite attached to all my projects. This means I keep coming back, improving it, and if it's not good enough, I retire it.

The dust detector and LaMa are other people's work, credited below.

## Credits

TheUnduster stands on the work of others. Thank you to:

- **[film-dust](https://github.com/gradusnikov/film-dust)** by Wojciech Gradkowski and contributors (MIT): the model that finds the dust. The app also contains its contrast filter, rewritten, and fills small marks the way their **[film-dedust](https://github.com/gradusnikov/film-dedust)** (MIT) does.
- **[LaMa](https://github.com/advimman/lama)** by Roman Suvorov, Elizaveta Logacheva, Anton Mashikhin, Anastasia Remizova, Arsenii Ashukha, Aleksei Silvestrov, Naejin Kong, Harshith Goka, Kiwoong Park and Victor Lempitsky (Apache-2.0): the model that fills larger marks, from [Resolution-robust Large Mask Inpainting with Fourier Convolutions](https://arxiv.org/abs/2109.07161). **[Carve](https://huggingface.co/Carve/LaMa-ONNX)** converted it to ONNX.
- **Daniela Ivanova, John Williamson and Paul Henderson**: film-dust learned mostly from the dust in their FILM-AA dataset, published with [Simulating analogue film damage to analyse and improve artefact restoration on high-resolution scans](https://doi.org/10.1111/cgf.14749). We compared detectors on their [damaged and restored film scans](https://doi.org/10.6084/m9.figshare.21803304).
- **[ONNX Runtime](https://github.com/microsoft/onnxruntime)** by Microsoft (MIT), which runs both models, and **[ort](https://github.com/pykeio/ort)** by pyke (MIT or Apache-2.0), which connects it to Rust.
- **[Tauri](https://tauri.app)** (MIT or Apache-2.0) and **[Svelte](https://svelte.dev)** (MIT), which the app is built with.

The app has the full list, with every licence, under Help > Third-Party Notices
([source](app/public/third-party-notices.html)).

## Download

Get the latest version from the
[releases page](https://github.com/acornelissen/TheUnduster/releases/latest),
unpack the zip and move `TheUnduster.app` to your Applications folder. It needs
a Mac with Apple silicon and macOS 13.4 or later.

The app isn't notarised by Apple, so macOS blocks it the first time. Try to open
it once, then click "Open Anyway" under System Settings > Privacy & Security.
[CHANGELOG.md](CHANGELOG.md) lists what is in each version.

## Screenshots

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/images/marks.jpg" width="100%" alt="TheUnduster with a colour scan of a green valley with a stream open. Red circles mark the dust in the blue sky and a few wrong spots on the trees and stones, the panel on the right has a large Clean this frame button, and the frames of the roll run along the bottom.">
      <br><sub>Look over the marks, keep what isn't dust, then clean the frame.</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/images/cleaned.jpg" width="100%" alt="The same scan with the dust gone from the sky. The panel asks whether it looks right, and the large button now says Looks good, next frame.">
      <br><sub>See the result, then go on to the next frame.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="docs/images/close-before.jpg" width="100%" alt="Close-up of a black and white scan of a lighthouse: the grey sky is full of small white specks.">
      <br><sub>Before: a sky full of specks, at full size.</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/images/close-after.jpg" width="100%" alt="The same close-up after cleaning: the bright specks in the sky are gone, and only very fine ones are left.">
      <br><sub>After, cleaned down to specks of any size: the bright ones are gone and the grain is still there.</sub>
    </td>
  </tr>
</table>

The [user manual](docs/user-manual.md) has more.

## Repository layout

- `app/` — the desktop app. `app/src/` is the Svelte 5 frontend (Viewer, FramePanel, Filmstrip, queue, models and activity panels). `app/src-tauri/` is the Rust backend: roll and sidecar state, the job queue, model download/verification, and the Tauri commands the frontend calls.
- `engine/` — a Rust workspace of the crates the app is built on:
  - `fd-io` — decode/encode TIFF, PNG, JPEG at 8/16 bit into native-depth pixel buffers.
  - `fd-tiles` — display pyramids and the tiles cut from them.
  - `fd-infer` — tiled ONNX defect detection (512px tiles that overlap by 64px or more and fade into each other).
  - `fd-heal` — tiered healing: narrow defects are filled from the film around them (smooth tone plus real grain copied from a nearby patch), larger ones by ONNX inpainting topped up with the same kind of grain, with a bit-exactness guarantee outside the healed mask.
- `training/` — a separate Python/uv pipeline that harvests real defects, trains the detector, exports it to ONNX, and benchmarks it against a labelled roll. Nothing here ships in the app except the exported `.onnx` files.
- `docs/superpowers/` — design docs and implementation plans.

## Toolchain

Mise manages runtimes. Each part of the repo pins its own tools to exact versions:

- `app/mise.toml` — Node (LTS), Rust
- `engine/mise.toml` — Rust, the same version as `app/`
- `training/mise.toml` — Python 3.12, uv (`.python-version` repeats the Python version for uv)

Rust builds run through `cargo`, the frontend through `npm`, training through `uv`.

## Build and run

```bash
cd app && npm install && mise exec -- npm run tauri dev
```

Release build:

```bash
cd app && npm install && mise exec -- npm run tauri build
```

This makes `TheUnduster.app` and a `.dmg` in `target/release/bundle/`, for Apple
silicon and macOS 13.4 or later, which is what the linked ONNX Runtime needs. CI
tests on macOS 26 only. The app is signed ad hoc, which is why macOS blocks a
downloaded copy at first.

The Finder lays out the disk image's window. When it does not answer ("Finder got
an error"), put `CI=true` in front of the command: that skips the layout.

The icon is a placeholder drawn in `app/src-tauri/icons/icon.svg`; `npm run icon`
makes the other sizes from it.

## Tests and gates

Rust workspace (from the repo root):

```bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all --check
```

Frontend (from `app/`):

```bash
npm run test
npm run check
```

Training (from `training/`):

```bash
uv run pytest
```

## Models

Neither model is bundled, and nothing is downloaded without a click. The app fetches each from a pinned address and verifies it against a pinned SHA-256, then and at every start, before it's used (`app/src-tauri/src/models.rs`).

**Cleaning model: LaMa** (ONNX, 198 MB, Apache-2.0). Until it's downloaded, every mark is filled from the film around it, with no neural inpainting. That works for dust and scratches; large holes over detail come out approximate.

**Dust detector: film-dust** (ONNX, 12 MB, MIT). It has to be told whether dust shows light (an inverted negative) or dark (a slide, a raw negative), so the app asks for the film type before it looks. Without it you can paint over dust yourself and clean that. Debug builds fall back to small fixture detectors that fire on noise. `training/` holds the pipeline for a model of our own; `training/DATA.md` is the data collection plan.

## Working state per roll

When you open a roll (a folder of scans), the app keeps its working state next to your files, in a `.unduster/` directory inside that folder (`app/src-tauri/src/roll.rs`). This holds:

- `roll.json` — the film type, and per frame: slider settings, brush strokes, the marks found, and whether it was checked and exported.
- `thumbs/` — filmstrip thumbnails.
- `cache/` — what the detector found (`.probs`), the repaired pixels (`.heal`) and the picture at screen sizes (`.pyr`). Each is tied to the source file, and the first two to the model that made them, so a changed file or model never gets old results (`app/src-tauri/src/cache.rs`).

Nothing here touches your original scan files. The app processes everything on
your machine — it never uploads your scans and sends no telemetry.

## Roadmap

Where the project is headed, roughly in priority order. None of this is fixed —
issues and discussion shape it, and help on any of it is welcome.

### Highest priority — needed before the app is genuinely useful

- **Check the detector on a labelled roll, and train a better one.** film-dust was
  only measured on small public scans. A model trained on real film scans has to
  beat it at the benchmark gate; see [`training/`](training/README.md) and
  `training/DATA.md`.

### Near-term

- **More formats and defect types.** Broaden file-format and bit-depth support,
  and extend detection beyond dust, hairs and scratches to defects like mold
  and water spots.
- **Batch and workflow polish.** Faster batch processing and better export
  presets.
- **Infrared (IR) channel handling.** Read the infrared channel that many film
  scanners capture alongside RGB (Digital ICE and similar), where dust and
  scratches show up directly because they block infrared. Use it as a defect
  mask to guide detection and healing, and support scans that ship an IR layer.

### Later — larger efforts

- **Broader platform support.** Beyond Apple Silicon macOS, bring builds to Intel
  Macs, Windows, and Linux.

## Contributing

Contributions are welcome, whether that's a bug report, a documentation fix, a
test scan, or code. Start with [CONTRIBUTING.md](CONTRIBUTING.md) for setup and
the checks to run, and please follow the [Code of Conduct](CODE_OF_CONDUCT.md).
Use [GitHub Issues](https://github.com/acornelissen/TheUnduster/issues) for bugs
and features, and [Discussions](https://github.com/acornelissen/TheUnduster/discussions)
for questions and ideas. To report a security problem, see
[SECURITY.md](SECURITY.md).

## License

Copyright © 2026 TheUnduster contributors.

TheUnduster is free software licensed under the
[GNU General Public License, version 3 only](LICENSE) (`GPL-3.0-only`). You may
use, study, share, and modify it; if you distribute a modified version, it must
stay under the same license. It comes without any warranty.

The two models are not part of the app and keep their own licences: MIT for
film-dust and Apache-2.0 for LaMa. What they learned from is less clear-cut. LaMa
was trained on the Places2 photographs, whose terms allow non-commercial research
and education only, and FILM-AA was published without a licence. If you use
TheUnduster commercially, decide for yourself whether that matters to you.
