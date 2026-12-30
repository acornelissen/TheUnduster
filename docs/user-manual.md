# TheUnduster user manual

TheUnduster finds dust, scratches, and hairs on scanned film and removes them. Open a single scan or a whole roll, review what it finds, adjust by hand where needed, then heal and export.

## Getting started

TheUnduster uses two models, which aren't on your computer the first time you open it:

- The **dust detector** (12 MB) looks for dust, hairs and scratches. It suggests marks; it doesn't decide. Look them over before you heal.
- The **healing model** (198 MB) fills in the picture under larger marks. Without it, healing uses a simpler fill that's fine for small specks only.

Click "Get models" in the toolbar, or "Models" in the status bar at any time. The panel says what each model does, its size and licence, and whether it's ready. Nothing is downloaded until you click "Download". You can keep working meanwhile, cancel, and try again if a download fails.

If you open a scan before you have the dust detector, TheUnduster offers the download below the picture. You can go on without it: paint over the marks yourself and heal them.

The status bar always says what is doing the work: "healing: LaMa" is the healing model, "healing: without the model" the simpler fill. "detection: CoreML (fast)" means the dust detector runs on the graphics processor; "detection: processor only (slower)" works the same way and takes longer. The Models panel gives the reason.

### If macOS refuses to open the app

TheUnduster isn't signed with a paid Apple developer certificate, so macOS blocks a downloaded copy the first time. Try to open it once, then go to System Settings > Privacy & Security, scroll down to the message about TheUnduster and click "Open Anyway". You only have to do this once for each version. TheUnduster needs macOS 13.4 or later on a Mac with Apple silicon.

## Opening your scans

You can open a single scan or a whole roll (a folder of scans).

- **Single scan**: click "Open scan" in the toolbar, or use the File menu ("Open Scan...", Cmd+O).
- **Roll**: click "Open roll" in the toolbar, or use the File menu ("Open Roll...", Cmd+Shift+O). Pick the folder that contains your scanned frames.
- **Drag and drop**: drag a single image file or a single folder anywhere onto the window. Dropping more than one item at once isn't supported — drop one scan or one folder.

When nothing is open, the window shows an empty state with a hint to drop a scan or folder in.

If a scan can't be opened, whatever you had open stays on screen. If one frame of a roll can't be opened, the window shows the reason and a "Try again" button; you can move on to other frames as usual, and you can only approve a frame while you are looking at it.

A scan that was saved on its side, with a note on how to turn it, is shown upright. The file itself isn't turned, and neither is the export: it carries the same note.

If the status bar says "Colours are approximate", TheUnduster couldn't use the colour profile in the scan, so what you see may be off. This is about the screen only. The export keeps the scan's own colours and profile.

## Choosing the film type

Dust on a negative turns light once the picture is inverted. On a slide, or on a negative that wasn't inverted, it stays dark. TheUnduster can't tell which you have, so it asks once when you open a roll or a single scan:

- **Negative, inverted to a positive**: dust shows as light specks. This is what most scanning software gives you for negatives.
- **Slide, or a negative as it was scanned**: dust shows as dark specks.

Zoom in on a speck if you're not sure. The question waits below the picture; you can look around, go through the frames and paint before you answer. Your last answer is filled in, but nothing is looked for until you click "Look for dust". "Not now" puts the question away until you press Detect.

The roll remembers its film type. To change it, click the "Film" button in the toolbar (or press `f`), then use the new type for the whole roll or for the frame you're on. Setting it for the roll also resets the frames you had set apart. The dust is looked for again; your brush strokes and approvals stay.

If almost nothing turns up on a whole roll, TheUnduster says that the film type may be wrong and offers to change it. It never changes it by itself.

## Finding the dust

A roll is checked for dust in the background, frame by frame, once its film type is known. For a single scan, or to put a frame first, click "Detect" (or press `d`). Once detection has run, red circles appear around anything it found, a long scratch gets an outline along its length, and a light red tint washes over the whole image.

The sensitivity slider controls how much gets flagged. Drag it and the circles and the defect count update live, without needing to press Detect again. While the app is recalculating after you move the slider, the circles dim briefly — that's normal, it means new results are on the way, not that anything is wrong.

When you zoom out, defects that lie close together share one double circle, so the picture stays visible. Zoom in and each gets its own again.

A count of "2,000+" means there are more defects than the app can show. The 2,000 largest and surest get a circle; all of them are healed. It usually means the number next to the slider is too low: drag to the right to flag less.

The "Smallest mark" slider leaves out marks below a size, counted in pixels of the scan. Grain is often flagged as hundreds of tiny specks; raise the slider until only real dust has a circle. What has no circle isn't healed either. The red tint still shows everything the detector found, so a tinted speck without a circle is one you've chosen to leave. Like the sensitivity, the setting belongs to the frame you're on.

After a frame is detected, the Detect button greys out to "Detected" — there's nothing to re-run; the slider works on the saved results.

Press `m` to toggle the red tint and circles on or off without losing your detection results. Press `z` or `shift-z` to jump the view from one flagged defect to the next. The largest and surest ones come first, so you can stop once only specks are left. The circle you're on turns amber, and the status bar says how big it is and how sure the detector is. Press `delete` or `backspace` to remove it: it loses its circle and won't be healed.

A mark is removed together with a narrow rim around it. If another mark lies in that rim it goes too: its circle turns amber as well, and the status bar says so. Erasing over a mark with the brush (press `e`) also removes it, once all of it is covered. Until then it keeps its circle, but the part you erased won't be healed.

To remove many at once, hold shift and drag over an area, then press `delete`. The circles in the area turn amber first, so you can see what will go. The "Area" button (or `r`) does the same without shift, and pressing `enter` selects everything in view. Cmd+Z brings all of them back in one go. The count on the thumbnail stays what the detector found.

## Fixing by hand

If the automatic detection misses something or catches something it shouldn't, you can paint or erase the area yourself.

- Press `b` to start painting a mask over a defect, or `e` to erase part of an existing mask.
- Use the `[` and `]` keys to shrink or grow your brush size.
- A white ring around your cursor shows exactly where the brush will paint.
- Press `Escape` to stop painting or erasing.
- Cmd+Z undoes your last stroke; Shift+Cmd+Z redoes it.

The Paint, Erase, and Overlay buttons in the bottom-left corner of the image do the same as the `b`, `e`, and `m` keys, and show which mode is active. While a brush is on, your current brush size appears next to them.

Your brush strokes are saved automatically as part of the frame's working state.

When you change the film type, or a new version of the dust detector takes over, the roll is checked again. Your brush strokes, your approvals and every slider you moved stay as they are; the old counts and circles go, and a sensitivity you never touched becomes the new detector's own.

## Healing

Click "Heal" (or press `h`) to repair the current frame — both the automatically detected defects and anything you painted by hand. Healing can take a little while, especially on a large scan, and shows its progress in the status bar.

A frame with many large marks can take a few minutes. The status bar counts the quick marks first, then starts again for the parts of the picture that need the healing model, about one a second. You can keep looking around and painting meanwhile, or stop it in the Queue panel.

Once a frame is healed, press `space` to flip between the original and the healed version, so you can check the repair before moving on.

To see both at once, click "Compare" (or press `c`). A divider splits the image: before on its left, after on its right. Drag it, or press `tab` until it's highlighted and use the arrow keys. Shift makes bigger steps.

## Working through a roll

When you open a roll, a filmstrip of thumbnails appears along the bottom. Use `,` and `.` to move to the previous or next frame, or click a thumbnail directly.

Press `a` to approve the current frame — marking it done and ready to export. Move on with `,` and `.` when you're ready.

Changed your mind? Press `shift-a`, or click the "Unapprove" button that replaces "Approve" on an approved frame, to un-approve it. This doesn't advance to another frame — you stay put.

Each thumbnail can show small badges in its corners:

- A checkmark means the frame is approved.
- A "?" in place of the checkmark means you approved the frame, but its marks have been found again since, for example by a newer dust detector. Look at it once more and click "Approve again".
- "out" means the frame has already been exported.
- A red "!" means the frame couldn't be checked for dust, for example because the file is damaged. Point at it to see why. When several frames fail, you get one message at the end of the scan, and the log lists the reason for each.
- A colored dot in the bottom-left corner means work is queued or running on that frame: grey for detection (and for the automatic background prefetching that warms up nearby frames as you browse), amber for healing, blue for exporting. A hollow dot means the work is waiting in the queue; a solid, pulsing dot means it's running right now.

The status bar also shows how many frames are approved out of the total, and how many jobs are currently queued.

## The queue and the log

TheUnduster processes detection, healing, and export jobs in the background so you can keep working. Two buttons in the status bar, "Queue" and "Log", open side panels, like "Models" does:

- **Queue** shows every job waiting to run or currently running, with a progress bar for whichever job is active.
- **Log** shows a running history of what's happened — completions, errors, and other notable events, newest first.

The app also keeps a log file, for finding out later what went wrong. Choose Help > Show Log in Finder to get it, for example to attach it to a bug report. It lists errors with the names of your files, but not the folders they are in, and it never leaves your computer unless you send it.

Only one of these panels (or the keyboard shortcuts panel) is open at a time; opening one closes the others.

## Exporting

For a single scan, click "Export" once it's healed. You'll be asked where to save it; the file is saved in the same format you opened, except for a JPEG (see below). TheUnduster never writes over the scan you opened, so pick another name or folder. If you've changed the sensitivity or the brush strokes since the last heal, it heals again with your current settings before saving.

A heal you haven't looked at isn't saved straight away. It's put on screen first, and a line below the image asks about it: compare it with `space` if you like, then click "Export anyway" to save it to the file you picked. "Not now" saves nothing.

For a roll, click "Export approved" to export every frame you've approved so far, to a folder you choose. If a frame you approved hasn't been healed yet, or you've changed its settings or strokes since, TheUnduster heals it first.

A heal you haven't looked at isn't exported straight away. Looking means having had the healed frame on screen, with `space` or with the compare divider. Frames you haven't seen healed are listed above the filmstrip when the export gets to them:

- "Show next" opens the next one and shows it healed. Click a name to go to that frame.
- "Export anyway" exports all of them without looking.
- Once you've seen them all, "Export" sends them to the folder you chose before.
- "Not now" closes the list. The next export brings it back.

A frame where nothing needed healing is exported without asking, unless it still has a "?" on its thumbnail.

Exported files keep the names of your scans, so they can't go in the roll's own folder. If you choose the roll's own folder, TheUnduster offers to create an "Unduster export" folder inside it instead. If the folder already has files with the same names that this roll didn't export, or that you've edited since, you're asked once before any of them is replaced. You're also asked before a file is replaced that was exported while a dust detector was installed, when there is none now: the new one would only have your painted marks repaired.

If you approve more frames later, click "Export approved" again — it exports the frames that are new or changed since their last export and skips the rest. Hold Shift while clicking to export everything again.

### JPEG scans

Saving a JPEG compresses the whole picture again, so it loses a little everywhere, not only where dust was removed. That's why JPEG scans are exported as TIFF files unless you choose otherwise. When there are JPEG scans, "JPEG scans as" next to the export button gives you the choice:

- **TIFF (no further loss)** keeps every pixel outside the repairs exactly as it was. The file is much larger.
- **PNG (no further loss)** does the same in a compressed file.
- **JPEG (compressed again)** keeps the format and the small size.

Your choice is remembered. After a change, "Export approved" exports your JPEG scans again, because the files from before are in the other format. TIFF and PNG scans always keep their format.

If the roll holds both `scan.jpg` and `scan.tif`, exporting the first as TIFF would give two files with one name. TheUnduster then exports nothing and says which frames are meant; choose another format, or export one of them on its own.

### What an export carries over

Along with the picture, an export keeps the scan's colour profile, orientation, resolution, description, scanner or camera make and model, software, date, author, copyright, and XMP data. TheUnduster never turns the pixels themselves.

Not everything fits every format. These are left out:

- From a TIFF scan: the detailed camera data (EXIF), the GPS position, Photoshop's own data, further pages, and an infrared or alpha channel.
- From a JPEG or PNG scan saved as TIFF: the EXIF details beyond the list above, such as exposure, lens, and GPS position. Saved as PNG or JPEG, they're kept.
- From a JPEG scan: captions and keywords stored as IPTC only. Most programs store them as XMP too, which is kept.
- From a PNG scan: transparency.
- From a PNG or JPEG scan: comments and text stored outside the EXIF and XMP data.
- Always: the small preview picture inside the EXIF data, because it shows the scan before healing.

## Keyboard shortcuts

Press `?`, or click "Shortcuts" in the status bar, for this list inside the app. The keys work wherever you last clicked. Only a control that uses a key itself keeps it: the arrow keys move a slider you're on, and `space` presses a button.

**Viewer**

| Key | Action |
| --- | --- |
| `d` | Detect |
| `f` | Film type |
| `h` | Heal |
| `space` | Before and after healing |
| `c` | Compare with a divider |
| `m` | Show or hide the marks |
| `z` `shift-z` | Next or previous mark |
| `r` | Select an area by dragging (or shift-drag) |
| `enter` | Select all in view, while selecting an area |
| `delete` `backspace` | Remove the selected marks |
| `+` `-` | Zoom in or out |
| `0` | Fit the window |
| `1` | Actual size |
| `arrows` | Move the image |

**Brush**

| Key | Action |
| --- | --- |
| `b` | Paint |
| `e` | Erase |
| `[` `]` | Smaller or larger brush |
| `enter` | Stamp one dot |

**Roll**

| Key | Action |
| --- | --- |
| `,` `.` | Previous or next frame |
| `a` | Approve |
| `shift-a` | Unapprove |

**Everywhere**

| Key | Action |
| --- | --- |
| `cmd-z` | Undo |
| `shift-cmd-z` | Redo |
| `?` | Show or hide this list |
| `esc` | Put the tool away, or close a panel |

With shift held, the arrow keys move the brush faster.

If you use speech input, single letters can set off shortcuts by accident. Turn on the setting at the bottom of the shortcuts list, and letters, digits and signs only work while the image has the focus.

## Tips

- When no scan is open, the empty state reminds you that you can drop a scan or a roll folder anywhere in the window.
- Use the `+`/`-` keys, the zoom buttons on the image, or your trackpad's pinch gesture to zoom. `0` fits the whole image to the window; `1` jumps to 100%.
- If you have Reduce Motion turned on in macOS, TheUnduster respects it — the filmstrip skips its smooth-scrolling animation and jumps straight to the selected frame instead.

## Current limits

- The dust detector misses some dust, most of all long, thin scratches that run across detail: paint over those. It also takes some grain, stars, twigs, lettering or bright edges for dust, and healing would remove them. Go through the marks with `z` before you approve a frame.
- Healing needs the downloaded model to do its best work. Without it, TheUnduster falls back to a simpler fill that works fine for tiny specks but won't hold up on larger scratches or hairs.
