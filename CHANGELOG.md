# Changelog

What changed for people who use TheUnduster. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.1] - 2026-12-31

### Fixed

- An area with more than 2,000 marks that you keep as it is now has a thin outline in the Marks view. Before, a pale shape covered the picture, and the dust in it could stay red.

## [0.1.0] - 2026-12-31

The first release, for Macs with Apple silicon and macOS 13.4 or later.

### Added

- Open a single scan or a whole roll: TIFF, PNG or JPEG, 8 or 16 bits per channel.
- A dust detector (film-dust, 12 MB) that marks dust, hairs and scratches once you say what kind of film it is. A roll is searched in the background.
- A starting size for the smallest mark on each frame, so a grainy scan doesn't open with thousands of marks. You can change it, down to any size.
- Marks you can look over: click one to keep that spot as it is, keep all marks in an area, or paint over what should be cleaned or kept.
- Cleaning that starts only when you ask for it. Small marks are filled from the film around them, grain included, and larger ones by the LaMa model (198 MB).
- One main button per frame that says what comes next, and a filmstrip that says how far each frame is.
- Before and after: switch between them, or split the picture with a divider.
- Export of the frames you checked, to new files. Pixels outside the repairs stay as they were, and the scan's colour profile and most of its metadata come along. JPEG scans become TIFF files unless you choose otherwise.
- Keyboard shortcuts for everything you do often.
- Your scans stay on your Mac and are never changed. Both models are downloaded only when you click, and checked before they are used.

### Credits

- film-dust and film-dedust by Wojciech Gradkowski and contributors, LaMa by Roman Suvorov and others, converted by Carve, and the film damage research of Daniela Ivanova, John Williamson and Paul Henderson. The [README](https://github.com/acornelissen/TheUnduster#credits) has all of them, and Help > Third-Party Notices every licence.

### Known issues

- The app isn't notarised by Apple, so macOS blocks it the first time. The [user manual](https://github.com/acornelissen/TheUnduster/blob/main/docs/user-manual.md#if-macos-refuses-to-open-the-app) says how to open it.
- The detector misses some dust, most of all long, thin scratches, and marks some twigs, lettering, bright edges and grain. Look the marks over before you clean a frame.
- When you keep an area with more than 2,000 marks as it is, a pale shape can cover that part of the picture in the Marks view.
- The infrared channel of a scan isn't used.

[Unreleased]: https://github.com/acornelissen/TheUnduster/compare/v0.1.1...HEAD
[0.1.1]: https://github.com/acornelissen/TheUnduster/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/acornelissen/TheUnduster/releases/tag/v0.1.0
