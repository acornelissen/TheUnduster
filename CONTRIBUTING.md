# Contributing to TheUnduster

Thanks for your interest in improving TheUnduster. This project removes dust and
scratches from scanned film, and it gets better when photographers, film
scanners, and developers pitch in. Contributions of all sizes are welcome:
bug reports, documentation fixes, test film scans, and code.

By taking part in this project you agree to abide by the
[Code of Conduct](CODE_OF_CONDUCT.md).

## Ways to help

- **Report a bug.** Open an issue with what you did, what you expected, and what
  happened. Include your macOS version and, if you can, a small sample scan that
  reproduces the problem.
- **Suggest a feature.** Open an issue describing the workflow you want. Explain
  the problem before the solution.
- **Improve the docs.** The [user manual](docs/user-manual.md) and this file can
  always be clearer.
- **Help make the detector better.** The app uses film-dust, a third-party model
  that found about two thirds of the dust on small public test frames. It misses
  long, thin scratches most of all, and marks some detail that isn't dust. Labelled scans, to measure it and to train a model of our
  own, are the biggest open need. See [`training/`](training/README.md) and
  [`training/DATA.md`](training/DATA.md).
- **Write code.** See the setup below.

## Development setup

TheUnduster is a Tauri 2 + Svelte 5 app over a Rust engine, with a separate
Python training pipeline. [Mise](https://mise.jdx.dev/) manages the toolchains;
each part of the repo pins its own versions.

```bash
# App (Node and Rust, versions in app/mise.toml)
cd app && npm install && mise exec -- npm run tauri dev
```

See the [README](README.md) for the full repository layout and build commands.

## Before you open a pull request

CI (`.github/workflows/ci.yml`) runs these checks on every pull request. Run
them yourself first, per area you touched:

```bash
# Rust workspace (from the repo root)
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all --check

# Frontend (from app/)
npm run test
npm run check

# Training (from training/)
uv run pytest
```

CI also runs `npm run build`, and `npm audit` and `cargo deny check` (licences,
advisories, sources; see `deny.toml`), those two once a week as well. To get a
built app, run the Bundle workflow by hand. CI does not measure
performance or detector quality: there is no benchmark or frame-time job yet.

After adding, removing or updating a Rust crate or npm package, run
`mise exec -- npm run notices` in `app/` and commit the page it writes. The app
shows it under Help > Third-Party Notices, and CI fails when it is out of date.

Cargo, npm and uv are set to skip releases younger than seven days
(`.cargo/config.toml`, `app/.npmrc`, `training/pyproject.toml`), so a bad
release has time to be caught upstream. When a newer release fixes a security
advisory, take that one package early by exact version:

```bash
CARGO_RESOLVER_INCOMPATIBLE_PUBLISH_AGE=allow cargo update -p <crate> --precise <version>
npm install <package>@<version> --min-release-age=0
uv lock --upgrade-package <package>==<version>
```

uv needs the exception in `training/pyproject.toml` first, under `[tool.uv]`:
`exclude-newer-package = { <package> = false }`. Given only on the command line,
the next `uv run` would put the old version back. Remove it once the release is a
week old.

Guidelines:

- **One logical change per pull request.** Small, focused changes are easier to
  review and revert.
- **Add a test that fails without your change.** New behavior needs coverage.
- **Write clear commit messages** that explain *why*, not just *what*.
- **Keep it local and private.** TheUnduster processes images on the user's
  machine and never uploads their scans. Please keep it that way: no telemetry,
  no analytics, no remote image processing.

## Reporting security issues

Please do not open a public issue for security problems. See
[SECURITY.md](SECURITY.md) for how to report privately.

## License

By contributing, you agree that your contributions are licensed under the
[GNU General Public License, version 3 only](LICENSE), the same license as the
project.
