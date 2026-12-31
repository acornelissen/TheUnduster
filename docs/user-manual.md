# TheUnduster user manual

TheUnduster finds dust, scratches, and hairs on scanned film and removes them. Your scans stay as they are; the cleaned versions go to new files.

For each frame it goes like this:

1. TheUnduster marks the dust it finds.
2. You look the marks over and click "Clean this frame".
3. You see the cleaned frame. If it looks good, click "Looks good, next frame".

When you have been through the roll, click "Export" at the top right.

The large orange button at the bottom right always says what comes next, and the `enter` key presses it. Nothing is cleaned until you press it.

## Getting started

Download the latest version from the [releases page](https://github.com/acornelissen/TheUnduster/releases/latest), unpack the zip and move TheUnduster to your Applications folder. The first time, macOS [asks you to allow it](#if-macos-refuses-to-open-the-app).

TheUnduster uses two models, which aren't on your computer the first time you open it:

- The **dust detector** (12 MB) looks for dust, hairs and scratches. It suggests marks; it doesn't decide. Look them over before you clean.
- The **cleaning model** (198 MB) fills in the picture under larger marks. Without it, cleaning uses a simpler fill that's fine for small specks only.

If you open a scan before you have the dust detector, TheUnduster offers the download beside the picture. You can go on without it: paint over the marks yourself and clean them. While the cleaning model is missing, a note in the same place says so.

Choose View > Models for both at any time. The panel says what each model does, its size and licence, whether it's ready, and whether the dust detector runs on the graphics processor or, slower, on the main one. Nothing is downloaded until you click "Download". You can keep working meanwhile, cancel, and try again if a download fails.

### If macOS refuses to open the app

TheUnduster isn't signed with a paid Apple developer certificate, so macOS blocks a downloaded copy the first time. Try to open it once, then go to System Settings > Privacy & Security, scroll down to the message about TheUnduster and click "Open Anyway". You only have to do this once for each version. TheUnduster needs macOS 13.4 or later on a Mac with Apple silicon.

## Opening your scans

You can open a single scan or a whole roll (a folder of scans).

- **Single scan**: click "Open scan", or use the File menu ("Open Scan...", Cmd+O).
- **Roll**: click "Open roll", or use the File menu ("Open Roll...", Cmd+Shift+O). Pick the folder that contains your scanned frames.
- **Drag and drop**: drag a single image file or a single folder anywhere onto the window. Dropping more than one item at once isn't supported: drop one scan or one folder.

Once something is open, both are behind the "Open..." button at the top left.

If a scan can't be opened, whatever you had open stays on screen. If one frame of a roll can't be opened, the window shows the reason and a "Try again" button. You can move on to other frames as usual, but a frame that isn't on screen can't be checked off.

A scan that was saved on its side, with a note on how to turn it, is shown upright. The file itself isn't turned, and neither is the export: it carries the same note.

If the panel says "Colours are approximate", TheUnduster couldn't use the colour profile in the scan, so what you see may be off. This is about the screen only. The export keeps the scan's own colours and profile.

## Choosing the film type

Dust on a negative turns light once the picture is inverted. On a slide, or on a negative that wasn't inverted, it stays dark. TheUnduster can't tell which you have, so it asks once when you open a roll or a single scan:

- **Negative, inverted to a positive**: dust shows as light specks. This is what most scanning software gives you for negatives.
- **Slide, or a negative as it was scanned**: dust shows as dark specks.

![A roll that was just opened. The panel beside the picture asks what kind of film it is, with a Look for dust button below the two answers.](images/film-type.jpg)

Zoom in on a speck if you're not sure. The question waits beside the picture; you can look around, go through the frames and paint before you answer. Your last answer is filled in, but nothing is looked for until you click "Look for dust". "Not now" puts the question away; "Look for dust" brings it back.

The roll remembers its film type. To change it, click the film type at the top of the window (or press `f`), then use the new type for the whole roll or for the frame you're on. Setting it for the roll also resets the frames you had set apart. The dust is looked for again; what you painted stays, and frames you had checked ask for another look.

If almost nothing turns up on a whole roll, TheUnduster says that the film type may be wrong and offers to change it. It never changes it by itself.

## Finding the dust

A roll is searched for dust in the background, frame by frame, once its film type is known. You can start on the first frame while the rest is still being searched. For a single scan, click "Look for dust" (or press `d`).

Red circles appear around anything it found, a long scratch gets an outline along its length, and the dust itself is tinted red. The panel on the right says how many marks there are.

If there are more than 200 marks, the smallest are left out: mostly grain, and specks you would not see in the whole picture. The panel then says up to which size. A clean frame keeps every mark, and "Ignore specks smaller than" under "More options" changes the size either way.

**How much to clean** decides how much gets marked. Drag it towards "Less" if too much of the picture is marked, towards "More" if dust is left out. The circles and the count follow at once. While the app is working them out again, the circles dim briefly.

**Click a mark to keep it as it is.** It loses its circle and its red tint, and won't be cleaned. Undo brings it back.

![A colour scan with red circles around the dust in the sky, and around some spots on the trees and in the stream. The panel says there are 161 marks to clean and that specks smaller than 16 pixels are left out.](images/marks.jpg)

When you zoom out, marks that lie close together share one double circle, so the picture stays visible. Click it, or zoom in, and each gets its own again.

A count of "2,000+" means there are more marks than the app can show. The 2,000 largest and surest get a circle; all of them are cleaned. Then everything the app found is tinted red, also specks below the smallest size, which are not cleaned. It usually means too much is marked: drag towards "Less".

### Looking at the frame

"Show" in the panel switches between three views:

- **Original**: the scan, with nothing over it.
- **Marks**: the scan with what will be cleaned.
- **Cleaned**: the result, once there is one.

`space` goes back and forth between before and after, and `m` shows or hides the marks.

### More options

These are under "More options" in the panel:

- **Ignore specks smaller than** leaves out marks below a size, counted in pixels of the scan. The app picks a starting size for each frame that has a lot of marks. Raise it if grain still gets circles, or go down to "any size" to clean the finest specks too. A size you set yourself stays. What has no circle isn't cleaned either.
- **Previous mark** and **Next mark** (`shift-z` and `z`) go from one mark to the next, the largest and surest first, so you can stop once only specks are left. The mark you're on turns amber, and the panel says how big it is and how sure the detector is. "Keep this mark", `delete` or `backspace` leaves it as it is.
- **Keep marks in an area** (`r`): drag over an area, then click "Keep these marks" or press `delete`. The circles turn amber first, so you can see which ones. Holding shift while you drag does the same without the button, and `enter` selects everything in view. If the scan has more than 2,000 marks, a thin outline shows the area you kept.

  ![A box drawn over a stream. The 77 marks inside it are amber, those in the sky are still red, and the panel has a button that says Keep these 77 marks.](images/keep-area.jpg)
- **Compare before and after** (`c`) splits the cleaned picture: before on the left of the divider, after on its right. Drag it, or press `tab` until it's highlighted and use the arrow keys. Shift makes bigger steps.

  ![A lighthouse against a grey sky, split by a vertical divider. The sky on the left has white specks, the sky on the right is clean. The panel says that specks of any size are marked.](images/compare.jpg)

A mark is kept together with a narrow rim around it. If another mark lies in that rim it's kept too: its circle turns amber as well, and the panel says so.

All of these settings belong to the frame you're on.

## Fixing by hand

If TheUnduster misses something or marks something it shouldn't, paint over it:

- **Clean a spot** (`b`): what you paint over will be cleaned.
- **Keep a spot** (`e`): what you paint over stays as it is. A mark loses its circle once all of it is covered. Until then it keeps its circle, but the part you painted won't be cleaned.

While you paint, the panel shows the brush size with buttons to change it (or use `[` and `]`), and a white ring around the cursor shows what the brush will cover. Click the button again, or press `escape`, to stop.

"Undo" and "Redo" (Cmd+Z and Shift+Cmd+Z) take back one stroke at a time. What you paint is saved with the roll.

When you change the film type, or a new version of the dust detector takes over, the roll is searched again. What you painted and every slider you moved stay as they are. The old marks go, and frames you had checked say "Check again".

## Cleaning

Click "Clean this frame" (or press `h`). It cleans everything that is marked and everything you painted, on this frame only. Nothing is cleaned before you ask for it.

A frame with a few marks takes a moment; one with many large marks can take a few minutes. The progress counts the quick marks first, then starts again for the parts of the picture that need the cleaning model, about one a second. You can keep looking around, painting, or go to another frame meanwhile. On a roll, "Stop" ends it.

The result appears as soon as it's ready. Press `space` to compare it with the scan. If something isn't right, change the marks and click "Clean again".

## Working through a roll

A filmstrip along the bottom shows every frame. Click one, or use `,` and `.` for the previous and next frame.

When a cleaned frame looks good, click "Looks good, next frame". That checks it off and takes you to the next frame that needs you. `a` checks a frame off and stays on it. A frame has to be cleaned first, unless it has no marks.

"Skip this frame" goes on without checking it off; it won't be exported. "Leave out of export" (`shift-a`) takes back a check. Changing the marks of a checked frame does that too, because you have not seen the new result yet.

The words under each picture say how far it is:

- **Looking for dust**, **Not searched**: there are no marks yet.
- **12 marks**, **No marks**: what was found. It's your turn.
- **Waiting to be cleaned**, **Cleaning**: it's being worked on.
- **Ready to check**: it's cleaned, and you haven't said yet that it looks good.
- **Checked**: it will be exported.
- **Check again**: you checked it, but its marks have been searched for again since.
- **Exported**: it's in the folder you chose.
- **Not readable**: the file couldn't be searched, for example because it's damaged. Go to the frame to see why. When several frames fail, you get one message at the end, and the activity list has the reason for each.

The top of the window shows how many frames are checked, and what is being worked on.

## The queue and the activity list

Searching, cleaning and exporting happen in the background so you can keep working. The View menu has a panel for each of these, which takes the place of the frame's own panel until you close it:

- **Queue** shows every job that is waiting or running, and can stop them. A click on the text about the current work, at the top of the window, opens it too.
- **Activity** shows what has happened, newest first.

The app also keeps a log file, for finding out later what went wrong. Choose Help > Show Log in Finder to get it, for example to attach it to a bug report. It lists errors with the names of your files, but not the folders they are in, and it never leaves your computer unless you send it.

## Exporting

For a single scan, click "Save cleaned scan..." once it's cleaned. You'll be asked where to save it; the file is saved in the same format you opened, except for a JPEG (see below). TheUnduster never writes over the scan you opened, so pick another name or folder.

If the version it would save isn't the one you had on screen, it's shown first, and a line below the picture asks about it. "Save anyway" saves it to the file you picked, "Not now" saves nothing.

For a roll, click "Export" at the top right to export every frame you've checked, to a folder you choose. You can do that at any time, also before you have been through the whole roll.

A cleaned frame you haven't looked at isn't exported straight away. That can happen when its settings changed, or with a roll from an earlier version. Such frames are listed below the picture when the export gets to them:

- "Show next" opens the next one and shows it cleaned. Click a name to go to that frame.
- "Export anyway" exports all of them without looking.
- Once you've seen them all, "Export" sends them to the folder you chose before.
- "Not now" closes the list. The next export brings it back.

Exported files keep the names of your scans, so they can't go in the roll's own folder. If you choose the roll's own folder, TheUnduster offers to create an "Unduster export" folder inside it instead. If the folder already has files with the same names that this roll didn't export, or that you've edited since, you're asked once before any of them is replaced. You're also asked before a file is replaced that was exported while a dust detector was installed, when there is none now: the new one would only have your painted marks repaired.

If you check more frames later, click "Export" again. It exports the frames that are new or changed since their last export and skips the rest. Hold Shift while clicking to export everything again.

### JPEG scans

Saving a JPEG compresses the whole picture again, so it loses a little everywhere, not only where dust was removed. That's why JPEG scans are exported as TIFF files unless you choose otherwise. When there are JPEG scans, "JPEG scans as" next to the export button gives you the choice:

- **TIFF (no further loss)** keeps every pixel outside the repairs exactly as it was. The file is much larger.
- **PNG (no further loss)** does the same in a compressed file.
- **JPEG (compressed again)** keeps the format and the small size.

Your choice is remembered. After a change, "Export" exports your JPEG scans again, because the files from before are in the other format. TIFF and PNG scans always keep their format.

If the roll holds both `scan.jpg` and `scan.tif`, exporting the first as TIFF would give two files with one name. TheUnduster then exports nothing and says which frames are meant; choose another format, or export one of them on its own.

### What an export carries over

Along with the picture, an export keeps the scan's colour profile, orientation, resolution, description, scanner or camera make and model, software, date, author, copyright, and XMP data. TheUnduster never turns the pixels themselves.

Not everything fits every format. These are left out:

- From a TIFF scan: the detailed camera data (EXIF), the GPS position, Photoshop's own data, further pages, and an infrared or alpha channel.
- From a JPEG or PNG scan saved as TIFF: the EXIF details beyond the list above, such as exposure, lens, and GPS position. Saved as PNG or JPEG, they're kept.
- From a JPEG scan: captions and keywords stored as IPTC only. Most programs store them as XMP too, which is kept.
- From a PNG scan: transparency.
- From a PNG or JPEG scan: comments and text stored outside the EXIF and XMP data.
- Always: the small preview picture inside the EXIF data, because it shows the scan before cleaning.

## Keyboard shortcuts

Press `?`, or choose Help > Keyboard Shortcuts, for this list inside the app. The keys work wherever you last clicked. Only a control that uses a key itself keeps it: the arrow keys move a slider you're on, and `space` presses a button.

**Viewer**

| Key | Action |
| --- | --- |
| `enter` | Press the orange button |
| `d` | Look for dust |
| `f` | Film type |
| `h` | Clean this frame |
| `space` | Before and after cleaning |
| `c` | Compare with a divider |
| `m` | Show or hide the marks |
| `z` `shift-z` | Next or previous mark |
| `r` | Select an area by dragging (or shift-drag) |
| `enter` | Select all in view, while selecting an area |
| `delete` `backspace` | Keep the selected marks as they are |
| `+` `-` | Zoom in or out |
| `0` | Fit the window |
| `1` | Actual size |
| `arrows` | Move the image |

**Brush**

| Key | Action |
| --- | --- |
| `b` | Clean a spot |
| `e` | Keep a spot |
| `[` `]` | Smaller or larger brush |
| `enter` | Stamp one dot |

**Roll**

| Key | Action |
| --- | --- |
| `,` `.` | Previous or next frame |
| `a` | Check off this frame |
| `shift-a` | Leave this frame out |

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

- Use the `+`/`-` keys, the zoom buttons on the image, or your trackpad's pinch gesture to zoom. `0` fits the whole image to the window; `1` jumps to 100%.
- If you have Reduce Motion turned on in macOS, TheUnduster follows it: the filmstrip jumps straight to the selected frame instead of scrolling smoothly.

## Current limits

- The dust detector misses some dust, most of all long, thin scratches that run across detail: paint over those. It also takes some grain, stars, twigs, lettering or bright edges for dust, and cleaning would remove them. Look the marks over before you clean a frame.
- Cleaning needs the downloaded model to do its best work. Without it, TheUnduster falls back to a simpler fill that works fine for tiny specks but won't hold up on larger scratches or hairs.
