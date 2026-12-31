# Security Policy

## Reporting a vulnerability

Please report security vulnerabilities privately. **Do not open a public issue.**

Use GitHub's private vulnerability reporting for this repository:
**Security → Report a vulnerability** (the "Report a vulnerability" button on the
Security tab). This opens a private channel with the maintainers.

Please include:

- A description of the vulnerability and its impact.
- Steps to reproduce, or a proof of concept.
- The version or commit you tested.

We will acknowledge your report, work with you to understand and resolve the
issue, and credit you when a fix ships, unless you prefer to stay anonymous.

## Scope

TheUnduster is a local desktop application. It processes images entirely on the
user's machine and does not upload scans or send telemetry. The main areas of
security interest are:

- **Model download and verification.** Models are downloaded on request, over
  https only and from pinned revisions (`app/src-tauri/src/model_download.rs`),
  and verified against a pinned SHA-256 every time before they are loaded
  (`app/src-tauri/src/models.rs`). Reports about bypassing that
  verification, or about the download endpoint, are in scope.
- **File handling.** Decoding untrusted image files (`fd-io`) and reading/writing
  per-roll working state (`app/src-tauri/src/roll.rs`, `cache.rs`).
- **Tauri command surface.** The commands the frontend can invoke on the Rust
  backend. Only the main window may call any, and only the ones listed in
  `app/src-tauri/capabilities/default.json`. The content security policy in
  `app/src-tauri/tauri.conf.json` allows no script or style from elsewhere or
  inline, and a window can not leave the app's own pages (`windows.rs`).
- **The log file.** It stays on the user's machine and should never contain a
  folder path or picture data (`app/src-tauri/src/logfile.rs`).

## Supported versions

Only the [latest release](https://github.com/acornelissen/TheUnduster/releases/latest)
gets security fixes. They land on the `main` branch first and go out in a new
release.
