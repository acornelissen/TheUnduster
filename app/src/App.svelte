<script lang="ts">
  import { tick, untrack } from "svelte";
  import { getCurrentWebview } from "@tauri-apps/api/webview";
  import { confirm, open, save } from "@tauri-apps/plugin-dialog";
  import Viewer, { type Showing } from "./lib/Viewer.svelte";
  import Icon from "./lib/Icon.svelte";
  import Filmstrip from "./lib/Filmstrip.svelte";
  import FramePanel from "./lib/FramePanel.svelte";
  import Announcer from "./lib/Announcer.svelte";
  import Toasts from "./lib/Toasts.svelte";
  import LogPanel from "./lib/LogPanel.svelte";
  import QueuePanel from "./lib/QueuePanel.svelte";
  import HeldScan from "./lib/HeldScan.svelte";
  import JpegFormat from "./lib/JpegFormat.svelte";
  import ReviewPanel from "./lib/ReviewPanel.svelte";
  import FilmPanel from "./lib/FilmPanel.svelte";
  import FilmHint from "./lib/FilmHint.svelte";
  import ModelsPanel from "./lib/ModelsPanel.svelte";
  import DetectorOffer from "./lib/DetectorOffer.svelte";
  import ShortcutsPanel from "./lib/ShortcutsPanel.svelte";
  import { composeQueueEntries, type QueueEntry, type QueueProgress } from "./lib/queue";
  import {
    isExportRunning,
    jobKey,
    runningKindAt,
    type JobStates,
  } from "./lib/jobstate";
  import { countMarks, formatCount } from "./lib/marks";
  import { canCheck, isChecked, nextUnchecked, stageOf } from "./lib/stage";
  import { isHealStale, type HealCapture } from "./lib/heal";
  import {
    enqueueExport,
    healedFileName,
    isJpeg,
    storedFormat,
    type ExportFormat,
  } from "./lib/export";
  import { describeHeld, HELD_SCAN, type HeldFrames } from "./lib/review";
  import { FILMS, foundAlmostNothing, rememberFilm, type Film } from "./lib/film";
  import { routeDrop, type PathKind } from "./lib/drop";
  import {
    ipc,
    onEvent,
    type FileCommand,
    type FrameInfo,
    type ImageInfo,
    type JobId,
    type MarkFilter,
    type JobKind,
    type MenuCommand,
    type PanelCommand,
    type RollInfo,
  } from "./lib/ipc";
  import {
    downloadProgressed,
    downloadText,
    DUST_DETECTOR,
    megabytes,
    type ModelAsset,
    type ModelReport,
  } from "./lib/model";
  import { keepFocus, watchKeyboard } from "./lib/focus";
  import { ThresholdSaver } from "./lib/threshold";
  import { latestRevs, type TileRevs } from "./lib/tilerevs";
  import {
    findShortcut,
    isSingleCharacter,
    keepsKey,
    type AppAction,
    type ViewerAction,
  } from "./lib/shortcuts";
  import { undoStroke, redoStroke, type StrokeData } from "./lib/brush";
  import { composeActivity, describeScanFailures } from "./lib/status";
  import { pushToast, dismissToast, pushLog, type Toast } from "./lib/toasts";

  // Monotonic id source for toasts; module-scoped so ids stay unique across
  // the whole component instance regardless of dismiss/collapse churn.
  let nextToastId = 0;

  // Monotonic id source for activity log entries, mirroring nextToastId --
  // lets LogPanel key its {#each} on a stable id instead of the computed
  // reversed-array index, so entries keep their identity across pushes.
  let nextLogId = 0;

  let info: ImageInfo | null = $state(null);
  // Newest known tile revisions by image id. Separate from `info` because a
  // heal can land, and be reported, before the activation that shows the
  // image resolves here.
  let tileRevs: Record<number, TileRevs> = $state({});
  const revs = $derived.by(() =>
    info ? latestRevs(tileRevs[info.id], info.revs) : { healed: 0, probs: 0 },
  );

  $effect(() => {
    return onEvent("tiles-revised", (e) => {
      tileRevs[e.id] = latestRevs(tileRevs[e.id], e.revs);
      // The detection of the frame on screen can arrive long after it was
      // opened, from the roll scan or out of the cache.
      if (e.id === info?.id && e.revs.probs > 0 && !detected) probeDetected(e.id);
    });
  });

  let toastList: Toast[] = $state([]);
  let activityLog: { id: number; time: string; level: string; message: string }[] = $state([]);
  // One at a time, so that the panels on the right and the shortcuts list can
  // never stack.
  let panel: "models" | "queue" | "log" | "shortcuts" | null = $state(null);
  const queueOpen = $derived(panel === "queue");
  const shortcutsOpen = $derived(panel === "shortcuts");
  // For speech input, which can set off single letters by accident. A setting
  // of this machine, not of a roll.
  const KEYS_ON_IMAGE_ONLY = "keys-on-image-only";
  let keysOnImageOnly = $state(localStorage.getItem(KEYS_ON_IMAGE_ONLY) === "true");
  $effect(() => localStorage.setItem(KEYS_ON_IMAGE_ONLY, String(keysOnImageOnly)));
  const JPEG_EXPORT_FORMAT = "jpeg-export-format";
  let jpegFormat = $state(storedFormat(localStorage.getItem(JPEG_EXPORT_FORMAT)));
  $effect(() => localStorage.setItem(JPEG_EXPORT_FORMAT, jpegFormat));

  // The last queue_snapshot response, raw (unfiltered). Refreshed when the
  // queue panel opens and on every job event while it stays open; filtered
  // to the open roll's generation and index bounds in `queueEntries` below
  // so a stale fetch can never show another roll's jobs.
  let queueSnapshot: JobId[] = $state([]);

  async function refreshQueueSnapshot() {
    try {
      queueSnapshot = await ipc.queueSnapshot();
    } catch (e) {
      pushError(String(e));
    }
  }

  function logOnly(level: "info" | "error", message: string) {
    activityLog = pushLog(
      activityLog,
      { id: nextLogId++, time: new Date().toLocaleTimeString(), level, message },
      100,
    );
    if (level === "error") void ipc.logJsError(message).catch(() => {});
  }

  // Every error site funnels through here: pushes an error toast and logs
  // it to the activity log (capped at 100, oldest dropped first). Message
  // copy is passed through verbatim from the call site.
  function pushError(message: string) {
    toastError(message);
    logOnly("error", message);
  }

  function toastError(message: string) {
    toastList = pushToast(toastList, "error", message, nextToastId++);
  }

  // Info notes (e.g. the single-export summary) funnel through here.
  function pushInfo(message: string) {
    toastList = pushToast(toastList, "info", message, nextToastId++);
    logOnly("info", message);
    announce(message);
  }

  // For screen readers. Errors are not here: their toasts are alerts.
  let announcements: { id: number; text: string }[] = $state.raw([]);
  let nextAnnouncementId = 0;

  function announce(text: string) {
    announcements = pushLog(announcements, { id: nextAnnouncementId++, text }, 5);
  }

  /** Says a text whenever it changes; with `perFrame`, also when it is the
   * same on the next frame. */
  function announceChanges(text: () => string | null | undefined, perFrame = false) {
    let last = "";
    $effect(() => {
      const now = text();
      const key = perFrame ? `${displayedIndex} ${now}` : `${now}`;
      if (key === last) return;
      last = key;
      if (now) untrack(() => announce(now));
    });
  }

  function dismissToastById(id: number) {
    toastList = dismissToast(toastList, id);
  }

  let loading: string | null = $state(null);
  let viewer: Viewer | undefined = $state();
  let overlay = $state({ enabled: true, threshold: 0.5, minArea: 0 });

  /** What the last detection of the single scan set `overlay.minArea` to. */
  let scanMinArea = 0;

  /** The marks that count on the frame on screen, as the sliders are now. */
  function markFilter(): MarkFilter {
    return { threshold: overlay.threshold, minArea: overlay.minArea };
  }
  let detected = $state(false);
  // Live defect count at the current slider threshold, fed by the Viewer's
  // `onDetectionsChange` callback once probabilities exist (either via probe
  // or a real detect run). Distinct from the roll's persisted
  // `defect_count`, which stays fixed at whatever threshold last produced a
  // stored scan/detect result -- this one tracks the slider live.
  let liveDefectCount: number | null = $state(null);
  // Single-image mode only: set/cleared directly around the awaited
  // detect/heal invokes below. Roll mode never touches these -- its activity
  // is derived from `jobStates` (see `rollDetecting`/`rollHealing`) so that
  // navigating away mid-job can never leave a stale flag stuck true.
  let detecting = $state(false);
  let healing = $state(false);
  let healProgress: { done: number; total: number } | null = $state(null);
  let detectProgress: { done: number; total: number } | null = $state(null);
  // Roll-mode queue state, driven entirely by
  // job-queued/job-started/job-done/job-error/queue-idle. Single-image mode
  // never touches this (it invokes detect/heal directly and awaits them).
  // Deliberately NOT the source of a tracked "is the current frame busy"
  // flag -- that is derived below (`rollDetecting`/`rollHealing` via
  // `runningKindAt`) so it self-corrects when the operator navigates to a
  // different frame mid-job instead of latching on the index that happened
  // to be current when the job started.
  let jobStates: JobStates = $state({});
  // Progress for the currently running queue job, attributed by "currently
  // running" since the worker is single-flight (see lib/queue.ts's
  // QueueProgress doc comment). One slot, not keyed by index: only one job
  // is ever running at a time, so there is never more than one progress to
  // show. Reset to null on job-started (a new job's progress starts fresh)
  // and cleared on job-done/job-error/queue-idle.
  let queueProgress: QueueProgress | null = $state(null);
  // The queue-panel key (`${kind}:${index}`) of the RUNNING job whose cancel
  // has been requested but not yet confirmed by a job-cancelled event -- the
  // abort is cooperative, so the row shows "cancelling" in the meantime.
  // Only ever set for a running entry: cancelling a queued entry removes it
  // synchronously. Cleared when any terminal event (cancelled/done/error)
  // arrives for that job, on queue-idle, and on roll swap/close.
  let cancellingKey: string | null = $state(null);
  // One placeholder-engine export warning per batch (reset when the queue
  // idles or the roll changes), not one per frame -- see the
  // export-progress listener.
  let placeholderExportWarned = $state(false);
  // The generation the currently-open roll was opened under (from
  // `open_roll`'s response). Primary guard for the job-* listeners below:
  // every job event now carries the generation it was enqueued/run against,
  // so a listener can drop an event belonging to a roll that has since been
  // swapped out, even if a fresh roll's frame happens to reuse the same
  // index (the race the index-only guard could not close). `null` when no
  // roll is open.
  let rollGeneration: number | null = $state(null);

  $effect(() => {
    return onEvent("heal-progress", (e) => {
      if (info && e.id === info.id) {
        healProgress = { done: e.done, total: e.total };
      }
      // Queue attribution: the worker is single-flight, so this event always
      // belongs to whichever job is currently running -- no id/index guard
      // needed here (unlike the displayed-frame branch above).
      queueProgress = { done: e.done, total: e.total };
    });
  });

  $effect(() => {
    return onEvent("detect-progress", (e) => {
      if (info && e.id === info.id) {
        detectProgress = { done: e.done, total: e.total };
      }
      // Queue attribution: the worker is single-flight, so this event always
      // belongs to whichever job is currently running -- no id/index guard
      // needed here (unlike the displayed-frame branch above).
      queueProgress = { done: e.done, total: e.total };
    });
  });

  // Null until the models found at launch have been checked.
  let models: ModelReport | null = $state(null);
  // Which downloads were told to stop, by asset id. Only the backend knows
  // whether that beat the end, so they stay on screen until it says.
  let cancellingModels: Record<string, boolean> = $state({});
  let modelsAsked = 0;

  async function refreshModels() {
    const asked = ++modelsAsked;
    try {
      const report = await ipc.modelStatus();
      if (asked === modelsAsked) models = report;
    } catch (e) {
      pushError(String(e));
    }
  }

  // Without a detector there is nothing to look for.
  const canDetect = $derived.by(() => models?.detector != null);
  const detectorAsset = $derived.by(() =>
    models?.assets.find((asset) => asset.id === DUST_DETECTOR),
  );
  const missingModels = $derived.by(() =>
    (models?.assets ?? []).filter((asset) => asset.state !== "ready"),
  );
  const downloading = $derived.by(() => {
    const asset = missingModels.find((asset) => asset.state === "downloading");
    return asset?.state === "downloading"
      ? { name: asset.name, progress: downloadText(asset.received, asset.total) }
      : null;
  });

  let roll: RollInfo | null = $state(null);
  let currentIndex = $state(0);
  // Derived, not tracked: the current frame's job (if any) always reflects
  // `jobStates[currentIndex]` live, so navigating to a different frame while
  // a job is in flight immediately (and correctly) reports "not busy" here
  // without any listener needing to know the operator moved on.
  // Pure derivations live in lib/jobstate.ts (tested there).
  const rollDetecting = $derived(runningKindAt(jobStates, currentIndex) === "detect");
  const rollHealing = $derived(runningKindAt(jobStates, currentIndex) === "heal");
  // Combined single-image + roll activity, for template/guard use so callers
  // don't need to know which mode is active.
  const isDetecting = $derived(detecting || rollDetecting);
  const isHealing = $derived(healing || rollHealing);
  // True only while an export job is actually running (not merely queued),
  // for the status-activity slot. Deliberately NOT used to disable the
  // Export button: re-clicking while exports are queued is allowed -- the
  // backend coalesces per-frame, so already-queued frames are skipped and
  // only newly approved work is added.
  const exportRunning = $derived(isExportRunning(jobStates));
  // The index of the frame actually on screen. `currentIndex` is set
  // synchronously on navigation (stepFrame/selectFrame)
  // before `activate_frame` resolves, so during that window the OLD frame is
  // still displayed while `currentIndex` already points at the NEW one.
  // `displayedIndex` only advances once an activation actually lands (both
  // the reuse and decode paths in activateCurrentFrame), so strokes and
  // persistence -- which must bind to what the operator is looking at --
  // key off this instead of `currentIndex`.
  let displayedIndex = $state(0);
  let scanDone = $state(false);
  let exportingSingle = $state(false);
  let scanFileName: string | null = $state(null);

  // Per-frame brush stroke undo/redo stacks, keyed by roll index
  // (`roll:{index}`) or by the single-image's id (`single:{id}`). Roll
  // frames persist to the sidecar via set_frame_strokes; single-image
  // strokes are session-local and never written anywhere.
  // Raw: strokes are replaced, never changed, and can hold thousands of points.
  let strokeStore: Record<string, { strokes: StrokeData[]; redo: StrokeData[] }> = $state.raw({});
  // Inputs a heal was produced from, keyed the same way as strokeStore
  // (`strokeKey()`). Captured at every point a heal lands for a frame --
  // single-image `requestHeal` success, a roll-mode heal job-done for the
  // current frame, and activation of a frame that arrives already healed --
  // and compared against the frame's current inputs to flag a stale heal
  // (see `healStale` below). Stroke count is a deliberate approximation of
  // "strokes changed": a moved stroke with the same count escapes this
  // check. The cache's provenance hash remains the correctness layer; this
  // is only a display hint. Entries are never removed -- the map is
  // session-scoped and tiny (one entry per frame ever healed), so there is
  // nothing worth the complexity of cleaning up.
  let healInputs: Record<string, HealCapture> = $state({});
  // Roll-mode only: frame index -> whether the on-disk heal cache matches
  // that frame's CURRENT inputs, i.e. whether reactivating it would replay
  // an existing heal instantly. Distinct from `revs.healed` (live registry
  // state, cleared the moment a frame is evicted) -- this is what lets the
  // filmstrip badge and the current-frame status fragment keep showing
  // "healed" for a frame the operator merely navigated away from. Filled by
  // fire-and-forget probes (`probeHealedCached`/`probeHealedCachedAll`);
  // absent entries read as false (never probed, or probed and missed) --
  // see those functions for exactly when each probe fires.
  let healedCached: Record<number, boolean> = $state({});
  // Monotonically increasing activation sequence number. Rapid ,/. presses
  // can fire overlapping `activate_frame` invokes whose resolutions race;
  // each call captures its own `seq` and drops its result if a newer
  // activation has started by the time it resolves, so the UI always ends
  // up showing whichever activation was requested last, not whichever
  // happened to resolve last.
  let activationSeq = 0;
  let activating = $state(false);
  // Why the frame the operator went to is not on the stage. The stage shows
  // this instead of the frame before it, which would pass for the new one.
  let activationError: string | null = $state(null);
  // What the empty stage says about the last folder, when it had no scans.
  let emptyNote: string | null = $state(null);
  // Decisions about "this frame" are only taken while the operator is looking
  // at it: not while it opens, and not when it could not be opened.
  const frameOnScreen = $derived(info !== null && !activating && displayedIndex === currentIndex);

  // The film type of a scan opened by itself; a roll carries its own.
  let scanFilm: Film | null = $state(null);
  const film = $derived.by(() => {
    const r = roll;
    return r ? (r.frames[currentIndex].film ?? r.film) : scanFilm;
  });
  // Asked for with the button or the key, to change it.
  let filmOpen = $state(false);
  // "Not now", for this roll or scan.
  let filmDismissed = $state(false);
  const filmShown = $derived(
    (roll !== null || info !== null) &&
      canDetect &&
      (filmOpen || (film === null && !filmDismissed)),
  );
  // A detection or heal of a single scan runs on the type it started with.
  const filmLocked = $derived(!roll && (isDetecting || isHealing));
  let filmPanel: FilmPanel | undefined = $state();
  // The download, offered where the detector is missed.
  let offerDismissed = $state(false);
  const offerShown = $derived.by(
    () =>
      (roll !== null || info !== null) &&
      models !== null &&
      !canDetect &&
      detectorAsset !== undefined &&
      !offerDismissed,
  );
  // Frames the scan has been at since it began, also those it could not read,
  // and whether the roll's type has been questioned already: one that was
  // changed, or confirmed, is left alone.
  const scannedFrames = new Set<number>();
  let filmSettled = false;
  let filmHint = $state(false);

  async function openFilmPanel() {
    if ((!roll && !info) || !canDetect) return;
    filmOpen = true;
    await tick();
    filmPanel?.focus();
  }

  function closeFilmPanel() {
    filmOpen = false;
    filmDismissed = true;
  }

  async function chooseFilm(chosen: Film, onlyFrame: boolean) {
    rememberFilm(chosen);
    const changed = film !== null;
    filmOpen = false;
    filmHint = false;
    if (roll) {
      const { frames, generation } = roll;
      const index = onlyFrame ? currentIndex : null;
      // A sensitivity on its way must not arrive after the frames start over.
      await decisionsSent();
      if (generation !== rollGeneration) return;
      if (index === null) {
        filmSettled ||= changed;
        roll.film = chosen;
        for (const frame of frames) frame.film = null;
      } else {
        frames[index].film = chosen === roll.film ? null : chosen;
      }
      await saveDecision(ipc.setFilm(index, chosen, generation));
      if (generation === rollGeneration) await scanRoll();
      return;
    }
    if (!info || filmLocked || chosen === film) return;
    const { id } = info;
    try {
      await ipc.setImageFilm(id, chosen);
    } catch (e) {
      pushError(String(e));
      return;
    }
    if (info?.id !== id) return;
    scanFilm = chosen;
    detected = false;
    liveDefectCount = null;
    const heal = healInputs[`single:${id}`];
    if (heal) heal.outdated = true;
    await requestDetect();
  }

  async function scanRoll() {
    scanDone = false;
    scannedFrames.clear();
    try {
      await ipc.scanRoll();
    } catch (e) {
      pushError(String(e));
    }
  }

  $effect(() => {
    return onEvent("app-progress", (e) => {
      // "detecting" must NOT gate the loader: the Viewer stays mounted and
      // usable (zoom/pan survive) while a detect runs, surfaced instead via
      // the `detecting` status flag below. Only the open-scan stages gate
      // `loading`, and "ready" always clears it, regardless of the path
      // (success or error) that produced it.
      if (e.stage === "decoding") loading = "Decoding scan";
      else if (e.stage === "building-pyramid") loading = "Building preview";
      else if (e.stage === "ready") loading = null;
    });
  });

  /** The frame an event is about; undefined when its roll is gone. */
  function frameOf(e: { index: number; generation: number }): FrameInfo | undefined {
    return e.generation === rollGeneration ? roll?.frames[e.index] : undefined;
  }

  $effect(() => {
    return onEvent("roll-progress", (e) => {
      const frame = frameOf(e);
      if (!frame) return;
      // The first detection of a frame decides where this starts. One that is
      // set already stays: a slider move may not be saved yet.
      if (frame.min_area === 0) {
        frame.min_area = e.min_area;
        if (e.index === currentIndex) overlay.minArea = e.min_area;
      }
      frame.defect_count = e.count;
      frame.error = undefined;
      // Rings for a freshly scanned frame appear immediately; without this
      // the viewer only learns bboxes when the roll is reopened.
      if (e.bboxes) {
        frame.bboxes = e.bboxes;
      }
      scannedFrames.add(e.index);
      // The frame on screen gets marks that follow the sliders without a
      // press on Detect; the scan has cached them.
      if (e.index === displayedIndex && frameOnScreen) void requestDetect();
    });
  });

  $effect(() => {
    return onEvent("roll-revised", (e) => {
      if (!roll || e.generation !== rollGeneration) return;
      for (const { index, threshold, min_area, look_again } of e.frames) {
        Object.assign(roll.frames[index], {
          threshold,
          min_area,
          look_again,
          defect_count: null,
          bboxes: null,
          error: undefined,
        });
        const heal = healInputs[`roll:${index}`];
        if (heal) heal.outdated = true;
        if (index === currentIndex) {
          overlay.threshold = threshold;
          overlay.minArea = min_area;
        }
        if (index === displayedIndex) {
          detected = false;
          liveDefectCount = null;
        }
      }
      const again = e.frames.filter((f) => f.look_again).length;
      if (again > 0) {
        pushInfo(
          again === 1
            ? "The marks are being found again. 1 checked frame needs a second look."
            : `The marks are being found again. ${again} checked frames need a second look.`,
        );
      }
      void probeHealedCachedAll();
    });
  });

  // Of the scan that is running: reported together when it ends, because a
  // folder of files in a wrong format would bury the window in messages.
  let scanFailures: string[] = [];

  function scanFailure(fileName: string, reason: string): string {
    return `Frame ${fileName}: ${reason}`;
  }

  $effect(() => {
    return onEvent("roll-frame-error", (e) => {
      const frame = frameOf(e);
      if (!frame) return;
      frame.defect_count = null;
      frame.error = e.message;
      scannedFrames.add(e.index);
      scanFailures.push(frame.file_name);
      logOnly("error", scanFailure(frame.file_name, e.message));
    });
  });

  function reportScanFailures() {
    const failed = scanFailures;
    scanFailures = [];
    if (failed.length === 0) return;
    const reason = roll?.frames.find((f) => f.file_name === failed[0])?.error;
    // Each reason is in the log already.
    toastError(
      failed.length === 1 && reason
        ? scanFailure(failed[0], reason)
        : describeScanFailures(failed),
    );
  }

  $effect(() => {
    return onEvent("roll-done", (e) => {
      if (e.generation !== rollGeneration) return; // the replaced roll's scan
      scanDone = true;
      reportScanFailures();
      if (roll && roll.film !== null && !filmSettled && scannedFrames.size === roll.frames.length) {
        const counts = roll.frames.flatMap((f) => f.defect_count ?? []);
        filmHint = foundAlmostNothing(counts);
      }
      if (e.detector_problem) pushError(e.detector_problem);
      // Queue-idle re-probe: catches any heal caches that came to exist
      // (e.g. from a previous session, or an operator-triggered heal that
      // raced the open-time batch probe) without waiting for the operator
      // to revisit every frame individually. `probeHealedCachedAll` no-ops
      // if the roll has since closed.
      void probeHealedCachedAll();
    });
  });

  $effect(() => {
    return onEvent("job-queued", (e) => {
      // Every job event carries the generation of the roll it was queued for
      // (the one `open_roll` handed back): one queued just before a roll swap
      // can arrive after it, and must not pass for a job on the NEW roll's
      // same-index frame.
      if (e.generation !== rollGeneration) return;
      if (queueOpen) void refreshQueueSnapshot();
      // The same job can be queued again while it runs (heal approved, then
      // more strokes); it stays on show as running until it is done.
      if (jobStates[jobKey(e)]?.state === "running") return;
      jobStates[jobKey(e)] = { ...e, state: "queued" };
    });
  });

  $effect(() => {
    return onEvent("job-started", (e) => {
      if (e.generation !== rollGeneration) return;
      if (queueOpen) void refreshQueueSnapshot();
      jobStates[jobKey(e)] = { ...e, state: "running" };
      queueProgress = null; // a newly started job's progress starts fresh
      // Heal-inputs capture happens at job START, not completion: the worker
      // reads the frame's persisted threshold/strokes moments before this
      // event fires, so these are the values the heal will actually use --
      // input drift during a minutes-long heal must not be recorded as the
      // heal's provenance. Keyed by the JOB's index (not currentIndex) so
      // Heal-approved batch frames get proper captures too.
      const frame = frameOf(e);
      if (!frame) return;
      const inputs = {
        threshold: frame.threshold,
        minArea: frame.min_area,
        strokeCount: frame.strokes.length,
      };
      if (e.kind === "heal") healInputs[`roll:${e.index}`] = inputs;
      if (e.kind === "export") {
        exportInputs = inputs;
        delete held[e.index]; // this run finds out anew
      }
    });
  });

  // Frames the last export left out because nobody has seen their heal.
  let held: HeldFrames = $state({});
  // What the running export heals its frame from; that heal only takes the
  // place of the one on screen when the export holds it back.
  let exportInputs: HealCapture | null = null;
  interface ExportTarget {
    destDir: string;
    /** Files there the operator agreed to replace. */
    replace: string[];
    /** What JPEG scans are written as. */
    format: ExportFormat;
  }
  // Where the last export went, for exporting the held frames there too.
  let exportTarget: ExportTarget | null = null;
  // The same two for a single scan: the heal that was last on screen, and the
  // export that waits for the operator to have seen the one it would write.
  let seenHeal: { id: number; rev: number } | null = null;
  let heldScan: { dest: string; rev: number } | null = $state(null);
  // The frame to show cleaned as soon as it is.
  let reviewing: number | null = $state(null);

  $effect(() => {
    return onEvent("export-held", (e) => {
      if (!frameOf(e)) return;
      held[e.index] = false;
      healedCached[e.index] = true;
      if (exportInputs) healInputs[`roll:${e.index}`] = exportInputs;
    });
  });

  /** What done, failed and cancelled have in common. */
  function jobEnded(e: JobId) {
    if (queueOpen) void refreshQueueSnapshot();
    // Also when the job finished before its cancel took hold: that race is
    // benign, the "cancelling" tag just must not outlive the row.
    if (cancellingKey === `${e.kind}:${e.index}`) cancellingKey = null;
    // A waiting job that was cancelled says nothing about the running one,
    // whose progress this is.
    if (jobStates[jobKey(e)]?.state === "running") queueProgress = null;
    delete jobStates[jobKey(e)];
    if (e.kind === "heal" && e.index === reviewing) reviewing = null;
    // export-progress only fires for a frame that was written.
    if (e.kind === "export") exportDetail = null;
  }

  $effect(() => {
    return onEvent("job-done", (e) => {
      if (e.generation !== rollGeneration) return;
      const wanted = e.kind === "heal" && e.index === reviewing;
      jobEnded(e);
      if (e.kind === "heal") {
        // Unconditional on index, unlike the current-frame block below:
        // `healApproved` queues a heal for every approved frame in the
        // roll, and each one's own filmstrip badge must reflect its own
        // completion -- the registry says this frame's cache now matches,
        // full stop, whether or not it's the frame on screen.
        healedCached[e.index] = true;
        if (wanted && frameOnScreen && e.index === currentIndex) showCleaned();
      }
      // Index-guarded on purpose: only refresh detections when the
      // completed job belongs to the frame still on screen (healed tiles
      // announce themselves through tiles-revised). Activity
      // flags themselves are derived (see `rollDetecting`/`rollHealing`), so
      // there is nothing to clear here for a stale/navigated-away index.
      if (e.index === currentIndex) {
        if (e.kind === "detect") {
          detected = true;
          void viewer?.refreshDetections(markFilter());
        }
      }
    });
  });

  $effect(() => {
    return onEvent("job-error", (e) => {
      if (e.generation !== rollGeneration) return;
      jobEnded(e);
      const fileName = roll?.frames[e.index]?.file_name ?? `frame ${e.index}`;
      const message = `Frame ${fileName}: ${e.message}`;
      // Nobody asked for a prefetch, and the scan or the frame's own opening
      // reports a file that cannot be read.
      if (e.kind === "prefetch") logOnly("error", message);
      else pushError(message);
    });
  });

  const JOB_NAMES: Record<JobKind, string> = {
    detect: "looking for dust on",
    heal: "cleaning",
    export: "exporting",
    prefetch: "opening",
  };

  $effect(() => {
    // Mirrors job-error, minus the toast: a cancellation is the operator's
    // own action, so it gets a quiet activity-log line instead. Fires both
    // for queued jobs removed synchronously by cancel_job/cancel_all_jobs and
    // for the running job once its cooperative abort actually lands.
    return onEvent("job-cancelled", (e) => {
      if (e.generation !== rollGeneration) return;
      jobEnded(e);
      const fileName = roll?.frames[e.index]?.file_name ?? `frame ${e.index}`;
      logOnly("info", `Stopped ${JOB_NAMES[e.kind]} ${fileName}`);
    });
  });

  $effect(() => {
    // queue-idle means the worker stopped (drained, roll swapped, or errored
    // out) -- NOT that every job succeeded. Treat it purely as a cleanup
    // signal for straggler jobState entries the done/error events missed
    // (e.g. jobs dropped mid-drain by a generation bump on roll close).
    // Generation is the primary guard: ignore idles from stale workers that
    // may have raced a roll swap (see job-queued listener's comment).
    return onEvent("queue-idle", (e) => {
      if (e.generation !== rollGeneration) return;
      if (queueOpen) void refreshQueueSnapshot();
      queueProgress = null; // the worker stopped, so nothing is running now
      reviewing = null;
      cancellingKey = null; // ...so there is nothing left to be cancelling
      placeholderExportWarned = false; // next export batch warns afresh
      // Grace-period cleanup instead of a blanket wipe: a same-generation
      // idle can race an enqueue whose job a fresh worker is about to run
      // (the worker's emit happens after its empty-check releases the lock).
      // Snapshot what the idle saw and delete only entries still identical
      // after a grace window: the raced entry transitions to "running" within
      // milliseconds and survives; a genuine straggler (backend events lost,
      // e.g. to a panic) still clears.
      const seen = Object.entries(jobStates).map(([key, job]) => [key, job.state] as const);
      const generationAtIdle = rollGeneration;
      setTimeout(() => {
        if (rollGeneration !== generationAtIdle) return; // roll changed; reset already ran
        for (const [key, state] of seen) {
          if (jobStates[key]?.state === state) delete jobStates[key];
        }
      }, 2000);
    });
  });

  $effect(() => {
    return onEvent("export-progress", (e) => {
      if (!roll) return;
      // Same guard shape as the job-* listeners: generation is the primary
      // check (a swap mid-export must not badge the new roll's same-index
      // frame), and the bounds check is belt-and-braces against a shorter
      // new roll -- without it this indexing would throw a TypeError.
      if (e.generation !== rollGeneration) return;
      if (e.index < 0 || e.index >= roll.frames.length) return;
      roll.frames[e.index].exported = true;
      roll.frames[e.index].look_again = false;
      exportDetail = null; // this frame is done; the next one narrates itself
      // Per-frame receipt of what healed the shipped file (TheUnduster-80i):
      // a quiet log line each, plus ONE toast per export batch when the
      // engine is the placeholder -- shipping stub-quality fills is worth a
      // toast, but not thirty of them.
      const engineName = {
        lama: "LaMa",
        placeholder: "placeholder model",
        "no-model": "no model",
      }[e.engine];
      logOnly("info", `Exported ${roll.frames[e.index].file_name} (cleaned with: ${engineName})`);
      if (e.engine === "placeholder" && !placeholderExportWarned) {
        placeholderExportWarned = true;
        pushError(
          "Exporting with the placeholder cleaning model: download the real one and re-export",
        );
      }
    });
  });

  const EXPORT_STAGES: Record<string, string> = {
    detecting: "looking for dust",
    healing: "cleaning",
  };

  // Un-healed approved frames re-run detect + heal during export -- minutes
  // per frame with a real inpainting model. These events keep the export
  // counter visibly alive between per-frame completions.
  let exportDetail: string | null = $state(null);

  $effect(() => {
    return onEvent("export-frame-stage", (e) => {
      const frame = frameOf(e);
      if (!frame) return;
      exportDetail = `${frame.file_name}: ${EXPORT_STAGES[e.stage] ?? e.stage}`;
      queueProgress = { stage: EXPORT_STAGES[e.stage] ?? e.stage };
    });
  });

  $effect(() => {
    return onEvent("export-heal-progress", (e) => {
      const frame = frameOf(e);
      if (!frame) return;
      exportDetail = `${frame.file_name}: cleaning ${e.done} of ${e.total}`;
      queueProgress = { done: e.done, total: e.total };
    });
  });

  // Bumped when the queue reports a freshly written thumbnail; the filmstrip
  // uses it to cache-bust its img src (same URL otherwise, so the webview
  // would keep showing the earlier 404).
  let thumbVersions: Record<number, number> = $state({});

  // The loader overlay appears only when loading persists past 150ms:
  // reuse-path frame switches resolve in milliseconds and must not flash it.
  let showLoader = $state(false);
  let loaderTimer: ReturnType<typeof setTimeout> | undefined;

  $effect(() => {
    clearTimeout(loaderTimer);
    if (loading !== null) {
      loaderTimer = setTimeout(() => (showLoader = true), 150);
    } else {
      showLoader = false;
    }
    return () => clearTimeout(loaderTimer);
  });

  // True while a drag carrying files/folders hovers the window; drives the
  // drop-highlight overlay only, never blocks the drop itself.
  let dropActive = $state(false);

  $effect(() => {
    const un = getCurrentWebview().onDragDropEvent(async (event) => {
      const { payload } = event;
      if (payload.type === "enter" || payload.type === "over") {
        dropActive = true;
        return;
      }
      if (payload.type === "leave") {
        dropActive = false;
        return;
      }
      // "drop"
      dropActive = false;
      // Same gate as the picker buttons' disabled state: a drop while an
      // open is already in flight would race info/loading reassignment.
      if (loading !== null) return;
      const paths = payload.paths;
      let kinds: PathKind[];
      try {
        kinds = await Promise.all(paths.map((path) => ipc.pathKind(path)));
      } catch (e) {
        pushError(String(e));
        return;
      }
      const route = routeDrop(paths, kinds);
      if ("error" in route) {
        pushError(route.error);
        return;
      }
      if (route.action === "scan") {
        await openScanPath(route.path);
      } else {
        await openRollPath(route.path);
      }
    });
    return () => {
      un.then((f) => f());
    };
  });

  $effect(() => {
    return onEvent("roll-thumb", (e) => {
      if (e.generation !== rollGeneration) return;
      thumbVersions[e.index] = (thumbVersions[e.index] ?? 0) + 1;
    });
  });

  $effect(() => {
    void (async () => {
      await refreshModels();
      for (const asset of models?.assets ?? []) {
        if ("reason" in asset) pushError(`The ${asset.name} does not work: ${asset.reason}`);
      }
    })();
  });

  $effect(() => {
    return onEvent("model-progress", (e) => {
      if (models) models = downloadProgressed(models, e.asset, e.received, e.total);
    });
  });

  async function downloadEnded(id: string) {
    delete cancellingModels[id];
    await refreshModels();
  }

  $effect(() => {
    return onEvent("model-done", async (e) => {
      await downloadEnded(e.asset);
      const name = models?.assets.find((asset) => asset.id === e.asset)?.name;
      if (name) pushInfo(`The ${name} is ready`);
      if (e.asset === DUST_DETECTOR && roll) await scanRoll();
    });
  });

  $effect(() => {
    return onEvent("model-cancelled", (e) => {
      logOnly("info", `Download cancelled: ${e.asset}`);
      void downloadEnded(e.asset);
    });
  });

  $effect(() => {
    return onEvent("model-error", (e) => {
      pushError(e.message);
      void downloadEnded(e.asset);
    });
  });

  // The menu bar only names a command; what it does is decided here, exactly
  // as for the toolbar and the keys.
  $effect(() => onEvent("menu", runMenuCommand));

  const canExport = $derived.by(() => {
    const r = roll;
    return r ? r.frames.some((f) => f.approved) : revs.healed > 0 && !exportingSingle;
  });
  const imageOpen = $derived(info !== null);
  const rollOpen = $derived(roll !== null);
  $effect(() => {
    void ipc.setMenuState(imageOpen, rollOpen, canExport).catch(() => {});
  });

  // The destructive File-menu pair (TheUnduster-vem). Both confirm before
  // touching anything and reopen the roll afterwards, so all in-memory
  // state (jobStates, strokes, healed badges) reloads coherently under a
  // fresh generation instead of being patched piecemeal.
  async function resetRollDecisions() {
    if (!roll) {
      pushInfo("Open a roll first");
      return;
    }
    const dir = roll.dir;
    const ok = await confirm(
      "Clear what you set, painted and checked off for every frame in this roll? The dust that was found is kept, so this takes no new search.",
      { title: "Reset roll decisions", kind: "warning" },
    );
    if (!ok) return;
    try {
      await ipc.resetRollDecisions();
      await openRollPath(dir);
      pushInfo("Roll decisions reset");
    } catch (e) {
      pushError(String(e));
    }
  }

  async function deleteRollData() {
    if (!roll) {
      pushInfo("Open a roll first");
      return;
    }
    const ok = await confirm(
      "Delete ALL of this roll's app data: decisions, detection caches, and thumbnails? Your scan files are not touched. The roll will rescan from scratch.",
      { title: "Delete roll data", kind: "warning" },
    );
    if (!ok) return;
    try {
      const dir = await ipc.deleteRollData();
      await openRollPath(dir);
      pushInfo("Roll data deleted; rescanning");
    } catch (e) {
      pushError(String(e));
    }
  }

  async function openScan() {
    const path = await open({
      multiple: false,
      filters: [{ name: "Scans", extensions: ["tif", "tiff", "png", "jpg", "jpeg"] }],
    });
    if (typeof path !== "string") return;
    await openScanPath(path);
  }

  /** Every post-pick step for opening a single scan, shared by the file
   * picker (`openScan`) and a dropped file (`onDragDropEvent`'s "drop"
   * handling): the picker only adds the dialog in front of this. */
  async function openScanPath(path: string) {
    // Whatever is open stays on screen until the scan has opened: a file that
    // cannot be read must not cost the operator their roll.
    loading = "Opening scan";
    let opened: ImageInfo;
    try {
      opened = await ipc.openImage(path);
    } catch (e) {
      pushError(String(e));
      loading = null;
      return;
    }
    const hadRoll = roll !== null;
    const previousId = hadRoll ? undefined : info?.id;
    forgetRoll();
    // Taking the Viewer down first makes every open a real mount, which is
    // what focuses the canvas so keys work immediately.
    info = null;
    await tick();
    info = opened;
    loading = null;
    if (hadRoll) {
      // Best effort: activated frames that stay behind only take up memory.
      await ipc.closeRoll().catch(() => {});
    }
    // Only after a SUCCESSFUL open: a failed open falls back to the empty
    // stage (info was nulled above, matching openRollPath's failure path),
    // and a later single-frame export must keep defaulting to the last
    // successfully opened file's name and format, not the failed pick's.
    scanFileName = path.split(/[\\/]/).pop() ?? null;
    detected = false;
    liveDefectCount = null;
    scanFilm = null;
    overlay.threshold = 0.5;
    overlay.minArea = scanMinArea = 0;
    // A freshly opened single image is a brand-new registry entry, so this
    // will normally miss (no cached probs to find) -- kept for symmetry with
    // `activateCurrentFrame` and to stay correct if the registry ever learns
    // to reuse ids for reopened files.
    probeDetected(opened.id);
    if (previousId !== undefined) {
      try {
        await ipc.closeImage(previousId);
      } catch {
        // best effort cleanup; the replaced image just lingers in the cache
      }
    }
  }

  /** Everything that described the roll until now, which the next one would
   * otherwise take for its own: indices start at 0 in every roll. */
  function forgetRoll() {
    activationSeq++; // a frame of it that is still opening must not land
    activating = false;
    activationError = null;
    emptyNote = null;
    roll = null;
    rollGeneration = null;
    jobStates = {};
    cancellingKey = null;
    placeholderExportWarned = false;
    exportDetail = null;
    queueProgress = null;
    healedCached = {};
    healInputs = {};
    strokeStore = {};
    held = {};
    heldScan = null;
    scanFailures = [];
    exportInputs = null;
    exportTarget = null;
    reviewing = null;
    filmOpen = false;
    filmDismissed = false;
    filmSettled = false;
    filmHint = false;
    offerDismissed = false;
    currentIndex = 0;
    displayedIndex = 0;
  }

  async function openRoll() {
    const dir = await open({ multiple: false, directory: true });
    if (typeof dir !== "string") return;
    await openRollPath(dir);
  }

  /** Every post-pick step for opening a roll, shared by the folder picker
   * (`openRoll`) and a dropped directory (`onDragDropEvent`'s "drop"
   * handling): the picker only adds the dialog in front of this. */
  async function openRollPath(dir: string) {
    let opened: RollInfo;
    try {
      opened = await ipc.openRoll(dir);
    } catch (e) {
      pushError(String(e));
      return;
    }
    // Opening a roll closes the one before it, frames included, but does not
    // know about a scan opened on its own.
    const scanId = roll === null ? info?.id : undefined;
    forgetRoll();
    info = null;
    if (scanId !== undefined) void ipc.closeImage(scanId).catch(() => {});
    // An error toast because it stays until dismissed: decisions were lost.
    if (opened.notice) pushError(opened.notice);
    if (opened.frames.length === 0) {
      emptyNote = `No TIFF, PNG or JPEG scans in ${opened.dir.split(/[\\/]/).pop()}`;
      void ipc.closeRoll().catch(() => {});
      return;
    }
    // Seed the stroke store from the sidecar-backed strokes each frame
    // already carries, so undo history and painted state survive a reopen.
    strokeStore = Object.fromEntries(
      opened.frames.map((f, i) => [`roll:${i}`, { strokes: f.strokes, redo: f.redo_strokes }]),
    );
    roll = opened;
    // Captured from the SAME response as `roll` itself, so the two are
    // always consistent: the job listeners gate on this to drop events from
    // whatever roll was open before this call.
    rollGeneration = opened.generation;
    await activateCurrentFrame();
    // Frames healed in a PREVIOUS session must show their badge without the
    // operator having to revisit each one (activation is the only other
    // place healedCached gets filled in) -- one batch probe covers the
    // whole roll right away.
    void probeHealedCachedAll();
    await scanRoll();
  }

  // Shift-click forces the old full re-export; a plain click skips frames
  // whose recorded export provenance still matches their current inputs.
  // The summary toast narrates the skips so an unchanged frame never reads
  // as silently dropped.
  async function exportApproved(event?: MouseEvent) {
    if (!roll) return;
    const force = event?.shiftKey ?? false;
    const generation = rollGeneration;
    const dir = await open({ directory: true });
    if (typeof dir !== "string") return;
    await exportTo({ destDir: dir, replace: [], format: jpegFormat }, force, generation);
  }

  async function exportTo(target: ExportTarget, force: boolean, generation: number | null) {
    const { format } = target;
    await decisionsSent();
    try {
      const summary = await enqueueExport(
        target.destDir,
        (destDir, replace) => {
          // The dialogs leave time for a roll swap (a dropped folder, the
          // menu); the answers given were about the roll that is gone.
          if (generation !== rollGeneration) return Promise.reject("roll changed; nothing exported");
          return ipc.enqueueExports(destDir, force, replace, format);
        },
        ({ title, message, okLabel }) => confirm(message, { title, okLabel, kind: "warning" }),
        target.replace,
      );
      if (summary === null || generation !== rollGeneration) return;
      exportTarget = { destDir: summary.destDir, replace: summary.replace, format };
      if (summary.skipped > 0) {
        const noun = summary.skipped === 1 ? "frame" : "frames";
        const tail = summary.queued === 0 ? "; nothing to export" : "";
        pushInfo(
          `${summary.skipped} ${noun} already up to date, skipped (shift-click exports everything)${tail}`,
        );
      }
    } catch (e) {
      pushError(String(e));
    }
  }

  /** The viewer shows a heal: an export may write it from now on. */
  function healShown(id: number, rev: number) {
    if (!roll) {
      seenHeal = { id, rev };
      return;
    }
    void saveDecision(ipc.healShown(id, rev));
    // An outdated heal is not the one that was held.
    if (displayedIndex in held && !healStale) held[displayedIndex] = true;
  }

  async function showHeld(index: number) {
    currentIndex = index;
    // Also when it is on screen: the scan may have been replaced since.
    await activateCurrentFrame();
    if (!frameOnScreen || currentIndex !== index) return;
    if (revs.healed > 0 && !healStale) {
      viewer?.showHeal();
      return;
    }
    // From the heal cache, so this takes a moment, not minutes.
    reviewing = index;
    await queueHeal(index);
  }

  async function exportHeld() {
    if (!exportTarget) return;
    const target = exportTarget;
    const generation = rollGeneration;
    const unseen = Object.keys(held).map(Number).filter((index) => !held[index]);
    await decisionsSent();
    if (generation === null || generation !== rollGeneration) return;
    try {
      if (unseen.length > 0) await ipc.acceptHeldHeals(unseen, generation);
    } catch (e) {
      pushError(String(e));
      return;
    }
    held = {};
    await exportTo(target, false, generation);
  }

  // Thrown for a scan that another one, or a roll, took the place of. The
  // operator has picked a file by then, and must not take it for saved.
  const SCAN_CLOSED = "the scan was closed; nothing exported";

  /** Exports the single scan to a file the operator has picked. */
  async function writeScan(dest: string) {
    if (!info) return;
    const { id } = info;
    const filter = markFilter();
    const strokes = currentStrokes();
    const key = strokeKey();
    const seen = seenHeal?.id === id ? seenHeal.rev : null;
    const result = await ipc.exportFrame(id, dest, filter, strokes, seen);
    // What is in the registry now, and on disk if written, was healed from
    // these.
    if (key) healInputs[key] = { ...filter, strokeCount: strokes.length };
    if (result.outcome === "held") {
      if (info?.id !== id) throw SCAN_CLOSED;
      heldScan = { dest, rev: result.rev };
      // Not left to the tiles-revised event, which may be behind this answer.
      tileRevs[id] = latestRevs(tileRevs[id], { ...revs, healed: result.rev });
      await tick();
      viewer?.showHeal();
      return;
    }
    heldScan = null;
    const { changed_pixels, rehealed } = result;
    const reason = rehealed ? " It was cleaned again first, because the marks had changed." : "";
    const pixels = changed_pixels === 1 ? "1 pixel" : `${formatCount(changed_pixels)} pixels`;
    pushInfo(`Saved ${dest.split(/[\\/]/).pop()}, with ${pixels} changed.${reason}`);
  }

  /** "Save anyway" for the single scan. A heal made since is held again. */
  async function exportHeldScan() {
    if (!info || !heldScan || exportingSingle) return;
    const { dest, rev } = heldScan;
    if (seenHeal?.id !== info.id || seenHeal.rev < rev) seenHeal = { id: info.id, rev };
    exportingSingle = true;
    try {
      await writeScan(dest);
    } catch (e) {
      pushError(String(e));
    } finally {
      exportingSingle = false;
    }
  }

  async function exportSingle() {
    if (!info || exportingSingle) return;
    // The guard brackets the WHOLE operation including the save dialog:
    // a second activation while the picker is open must not start a
    // parallel dialog/export pair.
    exportingSingle = true;
    const { id } = info;
    try {
      const defaultPath = scanFileName ? healedFileName(scanFileName, jpegFormat) : undefined;
      // The kind of file is settled by now: no other extension in the dialog.
      const extension = defaultPath?.match(/\.([^.]+)$/)?.[1].toLowerCase();
      const dest = await save({
        defaultPath,
        filters: extension
          ? [{ name: extension.toUpperCase(), extensions: [extension] }]
          : undefined,
      });
      // The answer was about this scan, not about one dropped meanwhile.
      if (!dest) return;
      if (info?.id !== id) throw SCAN_CLOSED;
      await writeScan(dest);
    } catch (e) {
      pushError(String(e));
    } finally {
      exportingSingle = false;
    }
  }

  /** Probes whether probabilities already exist for `id` (a roll frame's
   * scan/detect probs restored into the registry at activation, or a
   * single-image reopen) without running a fresh detect. `components`
   * succeeds iff probabilities are cached; failure just means none exist yet
   * -- benign, the stored-bbox fallback stays in charge. On success this
   * hands the boxes straight to the Viewer (`setDetections`, no second
   * invoke) and flips `detected` (re-arming the Viewer's slider-effect and
   * switching markerSource to live detections) so rings and the live count
   * populate immediately.
   *
   * This is the only CCL walk an activation triggers: `setDetections` records
   * the slider values as the Viewer's `lastFetched`, so the
   * `detected` flip below -- which reruns the Viewer's slider $effect --
   * finds them unchanged and skips its debounced refetch instead of
   * re-invoking `components` with the identical arguments.
   *
   * The registry's own probs restore is a fire-and-forget background task on
   * the Rust side, so a probe taken right at activation can race it and miss.
   * One retry after ~1s covers that; if it still misses, the frame simply has
   * no cache and stays exactly as before this change. Both attempts are
   * stale-guarded against `id` (captured before each await) so a fast
   * frame-to-frame flip can never apply a late probe's result to the wrong
   * frame. */
  function probeDetected(id: number) {
    async function attempt(): Promise<boolean> {
      // Captured ONCE, before the await: these marks are the answer for THIS
      // filter. Reading the sliders again after the await would,
      // if the operator moved the slider mid-probe, record T1's boxes as
      // current for T2 -- and the slider effect's lastFetched
      // equality check would then suppress the corrective refetch forever.
      // Recording the fetched filter keeps that check honest: a
      // mid-await slider move leaves it different from the live one,
      // so the effect refetches as it should.
      const filter = markFilter();
      const strokes = currentStrokes();
      try {
        const marks = await ipc.components(id, filter, strokes);
        if (info?.id !== id) return true; // stale: a newer frame is active, but not a miss
        // Fill the Viewer's live detections BEFORE flipping `detected`:
        // markerBoxes switches sources on the flip, and the frame-switch
        // reset left `detections` empty, so flipping first would paint a
        // rings-less frame if anything redraws mid-refetch. Synchronous --
        // no invoke, so no stale-frame check needed between this and the
        // flip below.
        viewer?.setDetections(marks, filter, strokes);
        detected = true;
        return true;
      } catch {
        return false;
      }
    }

    void (async () => {
      const ok = await attempt();
      if (ok || info?.id !== id) return;
      setTimeout(() => {
        if (info?.id !== id) return; // stale: frame changed during the wait
        void attempt();
      }, 1000);
    })();
  }

  /** Probes whether roll frame `index`'s on-disk heal cache matches its
   * CURRENT persisted inputs (threshold, strokes, detector/inpainter
   * hashes, source stamp), populating `healedCached[index]`. Fire-and-
   * forget, generation-guarded like every other roll-scoped async result in
   * this file (mirrors the job-event listeners' `generation !==
   * rollGeneration` check): a roll swap while the invoke is in flight must
   * never paint an old roll's answer into the new roll's map. A failed
   * probe (e.g. a transient stat error) is silent and simply leaves
   * whatever `healedCached[index]` already held -- benign, mirroring
   * `probeDetected`'s own silent-miss contract. */
  function probeHealedCached(index: number) {
    if (!roll || rollGeneration === null) return;
    const gen = rollGeneration;
    ipc
      .healCached(index)
      .then((cached) => {
        if (rollGeneration !== gen) return; // stale: roll swapped mid-probe
        healedCached[index] = cached;
      })
      .catch(() => {
        // benign: see doc comment above
      });
  }

  /** Batch counterpart to `probeHealedCached`, run once when a roll opens
   * (see `openRollPath`) and again once the initial scan queue goes idle
   * (see the `roll-done` listener): covers every frame in one round trip so
   * frames healed in a PREVIOUS session show their badge without the
   * operator having to revisit each one first. Same generation-guard
   * discipline as `probeHealedCached`; a failed batch just leaves whatever
   * per-frame probes have already populated.
   *
   * Wholesale-replaces the map rather than merging: a heal job-done event
   * (or a per-frame probe) that lands for some OTHER frame in the narrow
   * window between this snapshot being taken on the backend and this
   * `.then` running would get overwritten back to this snapshot's answer.
   * Accepted, same shape as the backend's own documented inpainter-hash
   * race: the badge self-corrects at the next probe (that frame's own
   * job-done, activation, stroke commit, or threshold save all re-probe or
   * set it directly), and merging to avoid it would need per-index
   * timestamps for a flicker that in practice never lasts past the next
   * operator action. */
  async function probeHealedCachedAll() {
    if (!roll || rollGeneration === null) return;
    const gen = rollGeneration;
    try {
      const results = await ipc.healedCachedAll();
      if (rollGeneration !== gen) return; // stale: roll swapped mid-probe
      const next: Record<number, boolean> = {};
      results.forEach((cached, i) => {
        if (cached) next[i] = true;
      });
      healedCached = next;
    } catch {
      // benign: see doc comment above
    }
  }

  async function activateCurrentFrame() {
    if (!roll || rollGeneration === null) return;
    // Repeat presses of the same index are already filtered out by the
    // `index === currentIndex` guards in `selectFrame`/`stepFrame` below, so
    // `activating` need not gate re-entry itself -- it just tracks in-flight
    // state. Overlapping activations of *different* indices are allowed to
    // fire; the sequence number below makes the latest one win.
    const seq = ++activationSeq;
    const index = currentIndex;
    loading = "Opening frame";
    overlay.enabled = true;
    overlay.threshold = roll.frames[index].threshold;
    overlay.minArea = roll.frames[index].min_area;
    // Snapshot for the restore-case heal-inputs capture below: the slider
    // stays live during the activation await and mutates the same frame
    // object in place, so reading it post-await could record a live edit
    // instead of the persisted values the cached heal actually matched.
    const persistedFilter = markFilter();
    const persistedStrokeCount = roll.frames[index].strokes.length;
    // Captured now, schedule-time, same shape as the threshold-save debounce:
    // the backend re-checks this against the live roll under the same lock
    // that registers the decoded image, so a decode that finishes after a
    // roll swap loses instead of registering old-roll pixels into the new
    // roll's same-index frame.
    const generation = rollGeneration;
    activating = true;
    activationError = null;
    let result: ImageInfo | null;
    try {
      result = await ipc.activateFrame(index, generation);
    } catch (e) {
      if (seq !== activationSeq) return; // stale: a newer activation is in flight
      activating = false;
      activationError = String(e);
      info = null;
      logOnly("error", activationError);
      loading = null;
      return;
    }
    if (seq !== activationSeq) return; // stale: a newer activation superseded this one
    activating = false;
    if (result === null) {
      // Benign swap race, not a real failure (returned as data, not an
      // error, so nothing here string-matches messages): the backend closed
      // its own freshly-decoded image and declined to register it. Nothing
      // to show the operator -- the frame they're actually looking at
      // (post-swap) is unaffected, and a subsequent activation of the new
      // roll's frame proceeds normally.
      loading = null;
      return;
    }
    info = result;
    // Only advance once the activation actually landed -- see the
    // `displayedIndex` declaration for why this must not track `currentIndex`
    // directly. This covers both the reuse and fresh-decode paths: the
    // backend doesn't distinguish them here, both resolve `result` above.
    displayedIndex = index;
    // Restore case: this frame arrived already healed (cache reuse), and no
    // capture point has recorded its inputs yet. Its current persisted
    // values ARE the provenance inputs that matched the cache -- capture
    // them so the staleness check has something to compare against. A real
    // capture point (heal job-done) always overwrites this if one exists.
    if (result.revs.healed > 0 && !(`roll:${index}` in healInputs)) {
      healInputs[`roll:${index}`] = {
        ...persistedFilter,
        strokeCount: persistedStrokeCount,
      };
    }
    // Belt and braces: the backend now guarantees a terminal "ready" emit on
    // both the reuse and fresh-decode paths, which already clears `loading`
    // via the app-progress listener. Clear it here too so a successful
    // activation can never be left stuck behind the loader if that
    // guarantee is ever violated.
    loading = null;
    detected = false;
    liveDefectCount = null;
    // The registry may already hold probabilities for this frame -- from the
    // roll scan, or restored from the probs cache by the backend's
    // fire-and-forget restore. Probe for them so rings/z-cycling/the status
    // count switch to live detections without the operator ever pressing
    // Detect; `probeDetected` no-ops (leaves the stored-bbox fallback) when
    // none exist.
    probeDetected(result.id);
    // Same reasoning as the probs probe above, for the heal cache: an
    // evicted-then-reactivated frame's registry `healed` flag was reset by
    // the eviction, but its on-disk heal cache (if any) still matches --
    // this is what lets the badge/status fragment keep showing "healed"
    // across a re-activation, not just within one continuous view.
    probeHealedCached(index);
    void returnToCleaned(index);
    prefetchNeighbors(index);
  }

  /** A frame that was cleaned before opens the way it was left: cleaned. */
  async function returnToCleaned(index: number) {
    reviewing = null;
    if (revs.healed > 0) {
      // After the viewer has gone over to the frame, which shows the scan.
      await tick();
      if (frameOnScreen && index === currentIndex) showCleaned();
      return;
    }
    if (!healedCached[index]) return;
    reviewing = index;
    // It comes from the cache, so nothing is cleaned anew. Not for a frame the
    // operator only passes on the way to another.
    setTimeout(() => {
      if (reviewing === index && currentIndex === index && frameOnScreen) void queueHeal(index);
    }, 250);
  }

  // Warms the immediate next/previous frames into the registry so stepping
  // through a roll hits a resident entry instead of paying the full decode.
  // Back of queue (front: false) -- neighbors must never jump ahead of a
  // heal/export/detect the operator actually asked for. Fire-and-forget:
  // rapid stepping is handled by the backend's coalescing (a duplicate
  // enqueue for the same index just returns false) and the job worker's
  // resident fast-path, so no debounce is needed here.
  function prefetchNeighbors(index: number) {
    if (!roll) return; // roll mode only
    for (const neighbor of [index + 1, index - 1]) {
      if (neighbor < 0 || neighbor >= roll.frames.length) continue;
      ipc.enqueueJob("prefetch", neighbor, false).catch((e) => pushError(String(e)));
    }
  }

  async function selectFrame(index: number) {
    if (!roll || index === currentIndex) return;
    currentIndex = index;
    await activateCurrentFrame();
  }

  function stepFrame(delta: number) {
    if (!roll) return;
    const next = Math.min(Math.max(currentIndex + delta, 0), roll.frames.length - 1);
    if (next === currentIndex) return;
    currentIndex = next;
    void activateCurrentFrame();
  }

  // Decisions on their way to the sidecar. Jobs read the sidecar's copy, so
  // whoever queues one waits for these.
  const unsaved = new Set<Promise<void>>();

  function saveDecision(save: Promise<void>): Promise<void> {
    const reported = save.catch((e) => pushError(String(e)));
    unsaved.add(reported);
    return reported.finally(() => unsaved.delete(reported));
  }

  // Checks off in place, for the key and the menu. Going on to the next frame
  // is what the main button says it does, see `checkAndGoOn`.
  function approveCurrent() {
    if (!roll || !frameOnScreen) return;
    if (!canCheck(stage)) {
      const first = stage === "clean" || stage === "again" || stage === "cleaning";
      pushInfo(first ? "Clean this frame first, then check it off" : "Look for dust on this frame first");
      return;
    }
    roll.frames[currentIndex].approved = true;
    roll.frames[currentIndex].look_again = false;
    void saveDecision(ipc.approveFrame(currentIndex, true, roll.generation));
  }

  async function checkAndGoOn() {
    if (!roll) return;
    approveCurrent();
    const next = nextUnchecked(roll.frames, currentIndex);
    if (next !== null) await selectFrame(next);
  }

  /** What was checked was the result of other marks. */
  function uncheck(index: number) {
    if (!roll?.frames[index].approved) return;
    roll.frames[index].approved = false;
    roll.frames[index].look_again = false;
    delete held[index];
    void saveDecision(ipc.unapproveFrame(index, roll.generation));
  }

  // Inverse of approveCurrent: un-marks the current frame.
  function unapproveCurrent() {
    if (frameOnScreen) uncheck(currentIndex);
  }

  const thresholds = new ThresholdSaver(async ({ index, generation, ...filter }) => {
    // Set for a roll that is gone: nothing to write, and failing would make
    // the saver retry it against the roll that replaced it.
    if (generation !== rollGeneration) return;
    let count: number | null;
    try {
      count = await ipc.setFrameThreshold(index, filter, generation);
    } catch (e) {
      if (generation !== rollGeneration) return;
      pushError(String(e));
      throw e;
    }
    // Mirror-back guard, same shape as the job-event generation checks
    // above: a stale generation means the roll was swapped while this
    // sat debounced, so `roll.frames[index]` -- if it even exists --
    // belongs to a different roll and must not be touched. Checked
    // before `count === null`, which is ambiguous on its own: it means
    // either "the write was discarded" (stale generation) or "the write
    // landed but the frame has no resident probabilities to recompute a
    // count from". `generation === rollGeneration` here proves the backend
    // did not see a mismatch either (only this client's own roll swaps
    // ever bump either side), so a null count under a matching
    // generation is provably the second case: the threshold WAS
    // persisted, just with nothing to recompute.
    if (!roll || generation !== rollGeneration) return;
    const frame = roll.frames[index];
    if (frame === undefined) return;
    if (count !== null) frame.defect_count = count;
    // The persisted threshold is exactly what `heal_cached` reads for
    // provenance -- same reasoning as the stroke-commit re-probe in
    // `onStrokesChange`: this is the drift `healStale` already tracks
    // for the live heal on screen, applied to the on-disk cache badge.
    probeHealedCached(index);
  });

  /** Heal and export jobs run on the threshold, strokes and approvals the
   * backend holds, so whoever queues one waits here for what is on screen to
   * get there. Never fails: the backend applies a decision before it saves the
   * sidecar, so an error (already reported) means "gone after a restart", not
   * "job runs on the old value". Stopping on it would make a roll on a
   * read-only drive unhealable. */
  async function decisionsSent(): Promise<void> {
    await Promise.all([thresholds.flush().catch(() => {}), ...unsaved]);
  }

  function onThresholdInput() {
    viewer?.show("marks");
    if (!roll || rollGeneration === null) return;
    uncheck(currentIndex);
    const filter = markFilter();
    roll.frames[currentIndex].threshold = filter.threshold;
    roll.frames[currentIndex].min_area = filter.minArea;
    thresholds.schedule({ index: currentIndex, ...filter, generation: rollGeneration });
  }

  async function requestDetect() {
    // `detected` matches the button's disabled state so the d key agrees
    // with the toolbar: probabilities exist, the slider re-thresholds live.
    if (!info || isDetecting || detected) return;
    if (!canDetect) {
      offerDismissed = false;
      return;
    }
    if (film === null) {
      await openFilmPanel();
      return;
    }
    // Roll mode: the background queue owns the run. Enqueue and return --
    // `detecting`/`detected` follow the job-started/job-done events instead
    // of this call's resolution. The queue is roll-only (jobs run against a
    // roll frame's persisted sidecar), so single-image mode always takes the
    // direct-invoke path below.
    if (roll) {
      try {
        await ipc.enqueueJob("detect", currentIndex, true);
      } catch (e) {
        pushError(String(e));
      }
      return;
    }
    detecting = true;
    detectProgress = null;
    try {
      const { id } = info;
      const { min_area } = await ipc.detect(id);
      if (info?.id !== id) return; // another scan was opened meanwhile
      // A smallest mark the operator set stays.
      if (overlay.minArea === scanMinArea) overlay.minArea = min_area;
      scanMinArea = min_area;
      detected = true;
      // The Viewer's `{#key info.id}` only remounts on an image swap, never
      // on a detect (loading no longer gates on "detecting"), so this handle
      // stays stable across the call.
      await viewer?.refreshDetections(markFilter());
    } catch (e) {
      pushError(String(e));
      // Belt and braces: the backend now guarantees a terminal "ready" emit
      // on every detect exit path, which already clears `loading`. This
      // catch clears it too in case that guarantee is ever violated, so a
      // failed detect can never leave the app stuck behind the loader.
      loading = null;
    } finally {
      detecting = false;
    }
  }

  /** `index` is read before the wait: the operator can step on during it. */
  async function queueHeal(index: number) {
    const generation = rollGeneration;
    await decisionsSent();
    if (generation !== rollGeneration) return;
    try {
      await ipc.enqueueJob("heal", index, true);
    } catch (e) {
      reviewing = null;
      pushError(String(e));
    }
  }

  async function requestHeal() {
    if (!info || isHealing || isDetecting) return;
    // While an activation is in flight, `overlay.threshold` already belongs
    // to the new frame (activateCurrentFrame sets it before awaiting) but
    // `info`/`displayedIndex` still lag behind the old one; healing now
    // would mix the new frame's threshold with the old frame's strokes and
    // image. Blocking until the switch lands is the coherent choice.
    if (activating) return;
    if (currentStrokes().every((s) => s.erase)) {
      if (!canDetect) {
        offerDismissed = false;
        return;
      }
      if (film === null) {
        await openFilmPanel();
        return;
      }
    }
    if (roll) {
      // Roll mode: a heal job resolves its own probabilities at run time --
      // it falls back to a cached or fresh detect internally when none
      // exist yet, so there is no need to enqueue a separate detect job
      // first (the worker's internal fallback landed in Task 2). Enqueueing
      // only the heal job keeps this simple and avoids a redundant detect
      // dispatch; see task-3-report.md for the deviation from the brief's
      // enqueue-detect-then-heal dance.
      uncheck(currentIndex);
      reviewing = currentIndex;
      await queueHeal(currentIndex);
      return;
    }
    // Single-image mode only from here on (the roll branch above always
    // returns). Like a heal job, `heal_frame` detects first when it has to.
    healing = true;
    healProgress = null;
    // Snapshot BEFORE the await: the slider and brush stay live during a
    // long heal, and the capture must record what was actually sent, not
    // whatever the inputs drifted to by the time the invoke resolved.
    const healFilter = markFilter();
    const healStrokes = currentStrokes();
    const { id } = info;
    try {
      await ipc.healFrame(id, healFilter, healStrokes);
      cleanedScan = id;
      const key = strokeKey();
      if (key) {
        healInputs[key] = { ...healFilter, strokeCount: healStrokes.length };
      }
    } catch (e) {
      pushError(String(e));
    } finally {
      healing = false;
    }
  }

  // The single scan that was cleaned, until its cleaned version is on screen:
  // the event that brings it can come after the answer.
  let cleanedScan: number | null = $state(null);
  $effect(() => {
    if (cleanedScan === null || revs.healed === 0) return;
    if (cleanedScan === info?.id) untrack(showCleaned);
    cleanedScan = null;
  });

  /** Shows the result, unless the operator has gone on to change the marks. */
  function showCleaned() {
    if (!healStale && viewer?.tool() === null) viewer.showHeal();
  }

  async function downloadModel(asset: ModelAsset) {
    if (models) models = downloadProgressed(models, asset.id, 0, asset.size);
    try {
      await ipc.downloadModel(asset.id);
    } catch (e) {
      // A rejected invoke never started a download, so no terminal event
      // will come to end it.
      pushError(String(e));
      await downloadEnded(asset.id);
    }
  }

  async function cancelModelDownload(asset: ModelAsset) {
    cancellingModels[asset.id] = true;
    try {
      await ipc.cancelModelDownload(asset.id);
    } catch (e) {
      delete cancellingModels[asset.id];
      pushError(String(e));
    }
  }

  function strokeKey(): string | null {
    // Keyed off `displayedIndex`, not `currentIndex`: during the activation
    // window `currentIndex` already points at the frame being switched to
    // while the old frame is still on screen. A stroke committed, undone, or
    // healed in that window must bind to what the operator is actually
    // looking at.
    if (roll) return `roll:${displayedIndex}`;
    if (info) return `single:${info.id}`;
    return null;
  }

  function currentStrokes(): StrokeData[] {
    const key = strokeKey();
    return key ? (strokeStore[key]?.strokes ?? []) : [];
  }

  function currentRedoStrokes(): StrokeData[] {
    const key = strokeKey();
    return key ? (strokeStore[key]?.redo ?? []) : [];
  }

  // True when the displayed frame's heal no longer matches its inputs:
  // the threshold has moved or the stroke count has changed since the heal
  // that produced what's on screen was captured. Display-only -- SPACE still
  // toggles the existing before/after, and a re-heal (any capture point)
  // overwrites the `healInputs` entry, clearing this naturally.
  const healStale = $derived.by(() => {
    const key = strokeKey();
    if (!key) return false;
    // Comparison lives in lib/heal.ts (tested there); this resolves the
    // frame key and reads the live stroke store, then defers the decision.
    return isHealStale(healInputs[key], {
      ...markFilter(),
      strokeCount: strokeStore[key]?.strokes.length ?? 0,
    });
  });

  // What the panel and the top bar go by. Pure composition lives in
  // lib/stage.ts and lib/status.ts (tested there); these derived calls just
  // wire in the live state. Each
  // snapshots `roll` into a local const first: TS's narrowing of the
  // `$state`-declared `roll` does not survive into the `.filter` closures
  // below without it.
  // Live count at the current slider threshold once probabilities exist
  // (`detected` flips via a real detect or the activation probe); otherwise
  // fall back to the roll's persisted count, or null (not yet detected)
  // outside a roll.
  const defectCount = $derived.by(() => {
    if (detected && liveDefectCount !== null) return liveDefectCount;
    const r = roll;
    return r ? r.frames[currentIndex].defect_count : null;
  });
  // The roll is gone through for dust, which waits for the film type.
  const searching = $derived.by(() => roll !== null && !scanDone && canDetect && film !== null);
  const stage = $derived.by(() => {
    const r = roll;
    const frame = r?.frames[currentIndex];
    const healJob = Object.values(jobStates).some(
      (job) => job.kind === "heal" && job.index === currentIndex,
    );
    return stageOf({
      onScreen: frameOnScreen,
      // A frame that has had its turn does not wait for the rest of the roll.
      looking: isDetecting || (searching && defectCount === null),
      cleaning: isHealing || healJob || (r !== null && reviewing === currentIndex),
      cleaned: revs.healed > 0 && !healStale,
      outdated: revs.healed > 0,
      marks: defectCount,
      painted: currentStrokes().some((s) => !s.erase),
      checked: frame !== undefined && isChecked(frame),
      error: frame?.error,
    });
  });
  const statusActivity = $derived.by(() => {
    const r = roll;
    return composeActivity({
      download: downloading,
      exporting: exportRunning,
      exportDetail,
      isHealing,
      healProgress,
      isDetecting,
      detectProgress,
      roll: r !== null,
      scanDone: !searching,
      scannedCount: r ? r.frames.filter((f) => f.defect_count !== null || f.error).length : 0,
      totalCount: r ? r.frames.length : 0,
    });
  });
  const hasJpegs = $derived.by(() => {
    const r = roll;
    return r ? r.frames.some((f) => isJpeg(f.file_name)) : isJpeg(scanFileName ?? "");
  });
  const colourNote = $derived.by(() => {
    if (!frameOnScreen || !info?.profile_ignored) return null;
    return "Colours are approximate: the scan's colour profile could not be used";
  });
  announceChanges(() => {
    if (!frameOnScreen) return null;
    if (!roll) return scanFileName;
    const { file_name, approved, look_again } = roll.frames[displayedIndex];
    const place = `${file_name}, ${displayedIndex + 1} of ${roll.frames.length}`;
    if (look_again) return `${place}, check again`;
    return approved ? `${place}, checked` : place;
  });
  announceChanges(() => {
    if (!frameOnScreen || defectCount === null) return null;
    return countMarks(defectCount);
  }, true);
  // The kind of work without its progress, which would never stop talking.
  announceChanges(() => statusActivity?.match(/^\D*\b/)?.[0].trim());
  announceChanges(() => {
    if (!frameOnScreen || revs.healed === 0) return null;
    return healStale ? "The marks have changed since this was cleaned" : "Cleaned";
  }, true);
  announceChanges(() => colourNote);
  announceChanges(() => viewer?.selectionStatus());
  announceChanges(() => viewer?.viewStatus());
  announceChanges(() => (filmShown && !filmOpen ? "Choose the film type to look for dust" : null));
  announceChanges(() => (filmHint ? "Almost nothing was found; the film type may be wrong" : null));
  announceChanges(() => (Object.keys(held).length > 0 ? describeHeld(held) : null));
  announceChanges(() => (heldScan ? HELD_SCAN : null));

  $effect(watchKeyboard);

  $effect(() =>
    keepFocus(() => [
      document.querySelector<HTMLElement>("[role=application]"),
      document.querySelector<HTMLElement>(".topbar button:enabled"),
    ]),
  );

  // Queue panel rows: running jobs from jobStates (live event-driven truth
  // for "started"), queued jobs from the last queue_snapshot (the backend
  // queue is the only order source for pending work). Pure composition and
  // dedupe live in lib/queue.ts (tested there); this derived only filters
  // the raw snapshot to the open roll's generation and index bounds first.
  const queueEntries = $derived.by(() => {
    const r = roll;
    if (!r) return [];
    const running = Object.values(jobStates).filter((job) => job.state === "running");
    const pending = queueSnapshot.filter(
      (j) => j.generation === rollGeneration && j.index >= 0 && j.index < r.frames.length,
    );
    return composeQueueEntries(running, pending, r.frames, queueProgress, cancellingKey);
  });

  // Queue-panel row action: a queued entry is removed synchronously by
  // cancel_job (its job-cancelled event follows at once); a running entry
  // only gets a cooperative abort request, so it is marked "cancelling"
  // until the worker's own job-cancelled (or a racing done/error) arrives.
  async function cancelQueueEntry(entry: QueueEntry) {
    if (entry.state === "running") cancellingKey = entry.key;
    try {
      await ipc.cancelJob(entry.kind, entry.index);
    } catch (e) {
      if (cancellingKey === entry.key) cancellingKey = null;
      pushError(String(e));
    }
  }

  async function cancelAllQueueJobs() {
    const running = queueEntries.find((e) => e.state === "running");
    if (running) cancellingKey = running.key;
    try {
      await ipc.cancelAllJobs();
    } catch (e) {
      cancellingKey = null;
      pushError(String(e));
    }
  }

  // Numbers the stroke lists in the order they were drawn; see
  // `ipc.setFrameStrokes`.
  let strokesSeq = 0;

  function onStrokesChange(strokes: StrokeData[], redo: StrokeData[]) {
    const key = strokeKey();
    if (!key) return;
    strokeStore = { ...strokeStore, [key]: { strokes, redo } };
    if (roll) {
      uncheck(displayedIndex);
      // Mirror into the frame like onThresholdInput does for threshold:
      // the heal-inputs captures read roll.frames[i].strokes as persisted
      // truth, and without this mirror they would read the open-time seed
      // forever (false "heal is stale" that no re-heal can clear).
      roll.frames[displayedIndex].strokes = strokes;
      // `displayedIndex`, matching `strokeKey()` above: persist to the
      // sidecar entry for the frame actually on screen, not whichever frame
      // navigation may already be mid-switch towards.
      const index = displayedIndex;
      const saved = saveDecision(
        ipc.setFrameStrokes(index, strokes, redo, ++strokesSeq, roll.generation),
      );
      // Re-probe AFTER the persist lands: `heal_cached` reads the
      // frame's SIDECAR-persisted strokes, not the live edit, so probing
      // any earlier would answer against the stroke list this commit is
      // replacing. A stroke edit is exactly the provenance drift
      // `healStale` already tracks for the live heal on screen; this is
      // the same drift, applied to the on-disk cache's badge instead of
      // recomputing a second comparison in JS.
      void saved.then(() => probeHealedCached(index));
    }
  }

  const closePanel = () => (panel = null);
  const sidePanelOpen = $derived(panel !== null && !shortcutsOpen);

  function togglePanel(name: NonNullable<typeof panel>) {
    panel = panel === name ? null : name;
    // The refreshes on events only run while the queue is open.
    if (panel === "queue") void refreshQueueSnapshot();
  }

  function undoOrRedo(change: typeof undoStroke) {
    // Undo during a frame switch is ambiguous -- `strokeKey()` already
    // points at the new (not-yet-displayed) frame while the operator is
    // still looking at the old one. Dropping the keypress is predictable;
    // the operator can repeat it once the switch lands.
    if (activating) return;
    const key = strokeKey();
    if (!key) return;
    const before = strokeStore[key] ?? { strokes: [], redo: [] };
    const result = change(before.strokes, before.redo);
    // The same arrays come back when there is nothing to undo or redo; skip
    // the no-op persist then.
    if (result.strokes === before.strokes && result.redo === before.redo) return;
    onStrokesChange(result.strokes, result.redo);
  }

  /** Escape: one press ends one thing, the topmost first. */
  function leave() {
    if (shortcutsOpen) panel = null;
    else if (openShown) openShown = false;
    else if (viewer?.leave()) return;
    else if (panel) panel = null;
    else if (filmShown) closeFilmPanel();
    else offerDismissed = true;
  }

  /** The one next step of the frame, as the panel's main button. */
  const main = $derived.by((): { label: string; run?: () => void } | null => {
    // The question has a button of its own then.
    if (offerShown || filmShown) {
      if (filmOpen || !(stage === "clean" || stage === "again" || stage === "cleaning" || canCheck(stage)))
        return null;
    }
    const next = roll ? nextUnchecked(roll.frames, currentIndex) : null;
    switch (stage) {
      case "opening":
        return { label: "Opening" };
      case "look":
        return { label: "Look for dust", run: requestDetect };
      case "unread":
        return { label: "Try again", run: requestDetect };
      case "looking":
        return { label: "Looking for dust" };
      case "clean":
        return { label: "Clean this frame", run: requestHeal };
      case "again":
        return { label: "Clean again", run: requestHeal };
      case "cleaning":
        return { label: "Cleaning" };
      case "check":
      case "empty":
        if (!roll) {
          if (stage === "empty") return null;
          return exportingSingle ? { label: "Saving" } : { label: "Save cleaned scan...", run: exportSingle };
        }
        return { label: next === null ? "Looks good" : "Looks good, next frame", run: checkAndGoOn };
      case "checked":
        return next === null ? null : { label: "Next frame", run: () => void selectFrame(next) };
    }
  });

  const other = $derived.by(() => {
    if (!roll || !frameOnScreen) return null;
    const index = currentIndex;
    if (stage === "cleaning") return { label: "Stop", run: () => void stopCleaning(index) };
    if (roll.frames[index].approved) return { label: "Leave out of export", run: unapproveCurrent };
    if (index + 1 >= roll.frames.length) return null;
    return { label: "Skip this frame", run: () => stepFrame(1) };
  });

  async function stopCleaning(index: number) {
    cancellingKey = `heal:${index}`;
    try {
      await ipc.cancelJob("heal", index);
    } catch (e) {
      cancellingKey = null;
      pushError(String(e));
    }
  }

  const checkedCount = $derived.by(() => roll?.frames.filter(isChecked).length ?? 0);
  const exportCount = $derived.by(() => roll?.frames.filter((f) => f.approved).length ?? 0);
  // With everything checked, exporting is the next thing to do.
  const allChecked = $derived.by(() => roll !== null && checkedCount === roll.frames.length);
  const FILM_NAMES: Record<Film, string> = { negative: "Negative film", slide: "Slide or raw film" };

  // The two ways to open something, behind one button.
  let openShown = $state(false);
  let openMenu: HTMLElement | undefined = $state();

  function choose(how: () => Promise<void>) {
    openShown = false;
    void how();
  }

  const panelCommands: Record<PanelCommand, "models" | "queue" | "log"> = {
    showModels: "models",
    showQueue: "queue",
    showActivity: "log",
  };

  const appActions: Record<AppAction, () => void> = {
    main: () => {
      if (!sidePanelOpen) main?.run?.();
    },
    detect: () => void requestDetect(),
    heal: () => void requestHeal(),
    filmType: () => void openFilmPanel(),
    previousFrame: () => stepFrame(-1),
    nextFrame: () => stepFrame(1),
    approve: approveCurrent,
    unapprove: unapproveCurrent,
    undo: () => undoOrRedo(undoStroke),
    redo: () => undoOrRedo(redoStroke),
    help: () => togglePanel("shortcuts"),
    leave,
  };

  function perform(action: AppAction | ViewerAction, fast: boolean) {
    if (action in appActions) appActions[action as AppAction]();
    else viewer?.perform(action as ViewerAction, fast);
  }

  const fileCommands: Record<FileCommand, () => Promise<void>> = {
    openScan,
    openRoll,
    export: () => (roll ? exportApproved() : exportSingle()),
    resetRollDecisions,
    deleteRollData,
  };

  function runMenuCommand(command: MenuCommand) {
    if (command in fileCommands) {
      void fileCommands[command as FileCommand]();
    } else if (command in panelCommands) {
      togglePanel(panelCommands[command as PanelCommand]);
    } else if ((command === "undo" || command === "redo") && keepsKey(document.activeElement, "z")) {
      // The key came by here and was left to the text field, whose own undo
      // is not in the menu any more.
      document.execCommand(command);
    } else if (!shortcutsOpen || command === "help") {
      perform(command as AppAction | ViewerAction, false);
    }
  }

  /** On the window, so that shortcuts work wherever the focus is. A control
   * that uses a key itself has either handled it by now or keeps it. */
  function onWindowKey(e: KeyboardEvent) {
    if (e.defaultPrevented || e.isComposing || keepsKey(e.target, e.key)) return;
    const shortcut = findShortcut(e, {
      drag: viewer?.dragMode() ?? null,
      roll: roll !== null,
    });
    if (!shortcut) return;
    const { action } = shortcut;
    // Holding return must not go from one step to the next.
    if (action === "main" && e.repeat) return;
    if (shortcutsOpen && action !== "help" && action !== "leave") return;
    const onImage = e.target instanceof HTMLCanvasElement;
    if (keysOnImageOnly && !onImage && isSingleCharacter(shortcut)) return;
    e.preventDefault();
    perform(action, e.shiftKey);
  }
</script>

<!-- blur failsafe: some webview drag cancels (Escape, leaving the window
     abruptly) never send a "leave" event, which would wedge the drop
     highlight on until the next drag. -->
<svelte:window
  onkeydown={onWindowKey}
  onblur={() => (dropActive = false)}
  onpointerdown={(e) => {
    if (!openMenu?.contains(e.target as Node)) openShown = false;
  }}
/>

<div class="shell">
  <header class="topbar">
    {#if roll || info}
      <div class="open" bind:this={openMenu} onfocusout={(e) => {
        // Not when the focus only drops: a click in WebKit gives a button none.
        if (e.relatedTarget && !openMenu?.contains(e.relatedTarget as Node)) openShown = false;
      }}>
        <button
          class="btn"
          aria-expanded={openShown}
          aria-controls="open-choices"
          disabled={loading !== null}
          onclick={() => (openShown = !openShown)}>Open...</button
        >
        <div id="open-choices" class="choices" hidden={!openShown}>
          <button class="btn" onclick={() => choose(openRoll)}><Icon name="roll" /> Open roll</button>
          <button class="btn" onclick={() => choose(openScan)}><Icon name="scan" /> Open scan</button>
        </div>
      </div>
      <span class="title" title={roll?.dir}>{roll ? roll.dir.split(/[\\/]/).pop() : scanFileName}</span>
      {#if canDetect && film !== null}
        <button
          class="btn film-button"
          title="Change the film type (f)"
          aria-expanded={filmShown}
          aria-controls={filmShown ? "film-panel" : undefined}
          onclick={openFilmPanel}
          disabled={loading !== null || filmLocked}>{FILM_NAMES[film]}</button
        >
      {/if}
    {:else}
      <span class="title">TheUnduster</span>
    {/if}
    <span class="spacer"></span>
    {#if statusActivity}
      <!-- Not live: it changes several times a second. App announces what
           matters, see Announcer. -->
      {const target = $derived(downloading ? ("models" as const) : ("queue" as const))}
      {#if downloading || roll}
        <button
          class="activity"
          aria-expanded={panel === target}
          aria-controls={target === "models" ? "models-panel" : "job-queue-panel"}
          onclick={() => togglePanel(target)}
        >
          <span class="dot" aria-hidden="true"></span>{statusActivity}
        </button>
      {:else}
        <span class="activity"><span class="dot" aria-hidden="true"></span>{statusActivity}</span>
      {/if}
    {/if}
    {#if roll}
      <span class="count">{checkedCount} of {roll.frames.length} checked</span>
      {#if hasJpegs}<JpegFormat bind:format={jpegFormat} />{/if}
      <button
        class={["btn", { "btn-primary": allChecked }]}
        title="Saves the frames you checked to a folder, without those that are there already; shift-click saves all of them again"
        onclick={exportApproved}
        disabled={exportCount === 0}
      >
        {exportCount === 0
          ? "Export..."
          : `Export ${exportCount} ${exportCount === 1 ? "frame" : "frames"}...`}
      </button>
    {/if}
  </header>
  <section class="stage">
    {#if info}
      <!-- One persistent Viewer: it reacts to `info` changing instead of
           being remounted, keeping the GL context and tile cache warm so
           switching to an already-decoded frame is instant. -->
      <Viewer
        bind:this={viewer}
        {info}
        {overlay}
        {detected}
        {revs}
        bboxes={roll ? roll.frames[displayedIndex].bboxes : null}
        strokes={currentStrokes()}
        redoStrokes={currentRedoStrokes()}
        {onStrokesChange}
        onBrushLimit={(message) => pushError(message)}
        onDetectionsChange={(count) => {
          liveDefectCount = count;
          if (roll) roll.frames[displayedIndex].defect_count = count;
        }}
        onHealShown={healShown}
      />
    {:else if roll}
      {#if activationError}
        <div class="empty-state">
          <p class="empty-title">{roll.frames[currentIndex].file_name} did not open</p>
          <p class="hint" role="alert">{activationError}</p>
          <div class="empty-actions">
            <button class="btn" onclick={activateCurrentFrame}>Try again</button>
          </div>
        </div>
      {/if}
    {:else if !showLoader}
      <div class="empty-state">
        <svg class="empty-art" viewBox="0 0 96 64" aria-hidden="true">
          <rect x="2" y="2" width="92" height="60" rx="4" fill="none" stroke="var(--border)" stroke-width="2" />
          <rect x="14" y="12" width="68" height="40" rx="2" fill="var(--surround)" />
          <circle cx="30" cy="26" r="3" fill="var(--detect)" />
          <circle cx="58" cy="38" r="2" fill="var(--detect)" />
          <rect x="4" y="6" width="4" height="4" fill="var(--bg-3)" /><rect x="4" y="14" width="4" height="4" fill="var(--bg-3)" /><rect x="4" y="22" width="4" height="4" fill="var(--bg-3)" /><rect x="4" y="30" width="4" height="4" fill="var(--bg-3)" /><rect x="4" y="38" width="4" height="4" fill="var(--bg-3)" /><rect x="4" y="46" width="4" height="4" fill="var(--bg-3)" /><rect x="4" y="54" width="4" height="4" fill="var(--bg-3)" />
          <rect x="88" y="6" width="4" height="4" fill="var(--bg-3)" /><rect x="88" y="14" width="4" height="4" fill="var(--bg-3)" /><rect x="88" y="22" width="4" height="4" fill="var(--bg-3)" /><rect x="88" y="30" width="4" height="4" fill="var(--bg-3)" /><rect x="88" y="38" width="4" height="4" fill="var(--bg-3)" /><rect x="88" y="46" width="4" height="4" fill="var(--bg-3)" /><rect x="88" y="54" width="4" height="4" fill="var(--bg-3)" />
        </svg>
        <p class="empty-title" role="status">{emptyNote ?? "No scan open"}</p>
        <div class="empty-actions">
          <button class="btn btn-primary" onclick={openRoll}><Icon name="roll" /> Open roll</button>
          <button class="btn" onclick={openScan}><Icon name="scan" /> Open scan</button>
        </div>
        <p class="hint">A roll is a folder of scans. You can also drop a folder or a scan here.</p>
        <ol class="steps">
          <li>TheUnduster marks the dust it finds.</li>
          <li>You clean each frame and check the result.</li>
          <li>You export the frames you checked. Your scans stay as they are.</li>
        </ol>
        {#if missingModels.length > 0}
          <p class="hint">
            Still needed for the best results: the {missingModels.map((m) => m.name).join(" and the ")}
          </p>
          <button
            class="btn"
            aria-expanded={panel === "models"}
            aria-controls="models-panel"
            onclick={() => togglePanel("models")}
          >
            <Icon name="download" /> Get models ({megabytes(
              missingModels.reduce((sum, m) => sum + m.size, 0),
            )} MB)
          </button>
        {/if}
      </div>
    {/if}
    {#if showLoader}
      <!-- Delayed overlay (not a stage swap): quick switches never flash it,
           and during a long decode the previous frame stays visible under a
           dimmed preview of what is coming. -->
      <div class="stage-overlay" role="status" aria-busy="true">
        {#if roll && activating}
          <img
            src={`tiles://localhost/thumb/${currentIndex}?v=${thumbVersions[currentIndex] ?? 0}`}
            alt=""
            onerror={(e) => ((e.currentTarget as HTMLImageElement).style.display = "none")}
          />
        {/if}
        <p class="hint">{loading}...</p>
      </div>
    {/if}
    {#if dropActive}
      <div class="drop-overlay" aria-hidden="true"></div>
    {/if}
  </section>
  {#snippet question()}
  {#if offerShown && detectorAsset}
    <DetectorOffer
      asset={detectorAsset}
      cancelling={cancellingModels[detectorAsset.id] ?? false}
      onDownload={downloadModel}
      onCancel={cancelModelDownload}
      onDismiss={() => (offerDismissed = true)}
    />
  {:else if filmShown}
    <!-- Anew for another type, or another roll. -->
    {#key `${film} ${rollGeneration}`}
      <FilmPanel
        bind:this={filmPanel}
        current={film}
        ofRoll={roll !== null}
        locked={filmLocked}
        primary={main === null}
        onChoose={chooseFilm}
        onDismiss={closeFilmPanel}
      />
    {/key}
  {/if}
  {/snippet}
  {#snippet notes()}
    {#if colourNote}<p class="note">{colourNote}.</p>{/if}
    {#if models && models.healing !== "lama"}
      <div class="note">
        <p>
          {models.healing === "placeholder"
            ? "A stand-in cleans the marks for now, with grey patches."
            : "Without the cleaning model, large marks are cleaned roughly."}
        </p>
        <button
          class="btn"
          aria-expanded={panel === "models"}
          aria-controls="models-panel"
          onclick={() => togglePanel("models")}>Get the cleaning model</button
        >
      </div>
    {/if}
  {/snippet}
  {#snippet jpegChoice()}
    {#if hasJpegs && revs.healed > 0}<JpegFormat bind:format={jpegFormat} />{/if}
  {/snippet}
  {#if info}
    <FramePanel
      covered={sidePanelOpen}
      title={roll ? `Frame ${currentIndex + 1} of ${roll.frames.length}` : "This scan"}
      fileName={(roll ? roll.frames[currentIndex].file_name : scanFileName) ?? ""}
      {stage}
      marks={defectCount}
      reason={roll?.frames[currentIndex].error}
      progress={stage === "cleaning" ? healProgress : isDetecting ? detectProgress : null}
      {main}
      {other}
      question={(offerShown && detectorAsset) || filmShown ? question : undefined}
      {notes}
      beforeMain={roll ? undefined : jpegChoice}
      showing={viewer?.showingNow() ?? "marks"}
      canShowCleaned={revs.healed > 0}
      onShow={(what: Showing) => viewer?.show(what)}
      bind:threshold={overlay.threshold}
      bind:minArea={overlay.minArea}
      onFilter={onThresholdInput}
      tool={viewer?.tool() ?? null}
      brushSize={viewer?.brushSize() ?? 0}
      selected={viewer?.selectedCount() ?? 0}
      selection={viewer?.selectionStatus() ?? null}
      canUndo={currentStrokes().length > 0}
      canRedo={currentRedoStrokes().length > 0}
      onTool={(action) => perform(action, false)}
    />
  {:else if roll}
    <!-- So that the picture does not jump when it is there. -->
    <div class="panel-room"></div>
  {/if}
  <div class="bands">
  {#if filmHint && roll?.film && !filmShown}
    <FilmHint
      film={roll.film}
      onChange={(film) => chooseFilm(film, false)}
      onDismiss={() => {
        filmHint = false;
        filmSettled = true;
      }}
    />
  {/if}
  {#if roll && Object.keys(held).length > 0}
    <ReviewPanel
      {held}
      names={roll.frames.map((f) => f.file_name)}
      {currentIndex}
      onShow={showHeld}
      onExport={exportHeld}
      onDismiss={() => (held = {})}
    />
  {/if}
  {#if heldScan}
    <HeldScan
      exporting={exportingSingle}
      onExport={exportHeldScan}
      onDismiss={() => (heldScan = null)}
    />
  {/if}
  </div>
  {#if roll}
    <Filmstrip
      frames={roll.frames}
      {currentIndex}
      {thumbVersions}
      {jobStates}
      {healedCached}
      scanning={searching}
      onSelect={selectFrame}
    />
  {/if}
  <LogPanel entries={activityLog} id="activity-log-panel" open={panel === "log"} onClose={closePanel} />
  <ModelsPanel
    report={models}
    cancelling={cancellingModels}
    id="models-panel"
    open={panel === "models"}
    onClose={closePanel}
    onDownload={downloadModel}
    onCancel={cancelModelDownload}
  />
  <QueuePanel
    entries={queueEntries}
    id="job-queue-panel"
    open={queueOpen}
    onClose={closePanel}
    onCancel={cancelQueueEntry}
    onCancelAll={cancelAllQueueJobs}
  />
</div>

<Announcer lines={announcements} />

<Toasts toasts={toastList} onDismiss={dismissToastById} />
{#if shortcutsOpen}
  <ShortcutsPanel bind:keysOnImageOnly onClose={() => (panel = null)} />
{/if}

<style>
  .shell {
    display: grid;
    grid-template:
      "top top" auto
      "stage panel" minmax(0, 1fr)
      "bands panel" auto
      "strip strip" auto / minmax(0, 1fr) auto;
    height: 100vh;
    background: var(--bg-0);
    color: var(--text-1);
  }
  .shell > :global(.filmstrip) {
    grid-area: strip;
  }
  .bands {
    grid-area: bands;
  }
  .panel-room {
    grid-area: panel;
    width: var(--panel-width);
    background: var(--bg-1);
    border-left: 1px solid var(--border);
  }
  .topbar {
    grid-area: top;
    display: flex;
    align-items: center;
    gap: var(--space-3);
    min-height: 44px;
    padding: var(--space-2) var(--space-3);
    background: var(--bg-1);
    border-bottom: 1px solid var(--border);
    white-space: nowrap;
  }
  .open {
    position: relative;
  }
  .choices {
    position: absolute;
    top: calc(100% + var(--space-1));
    left: 0;
    z-index: 10;
    display: flex;
    flex-direction: column;
    gap: var(--space-1);
    padding: var(--space-2);
    background: var(--bg-1);
    border: 1px solid var(--control);
    border-radius: var(--radius-2);
  }
  .choices[hidden] {
    display: none;
  }
  .choices .btn {
    justify-content: start;
  }
  .title {
    font-weight: 600;
    min-width: 0;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .film-button {
    background: none;
    box-shadow: none;
    color: var(--text-2);
    padding-inline: var(--space-1);
    text-decoration: underline;
    text-underline-offset: 3px;
  }
  .spacer {
    flex: 1;
  }
  .count,
  .activity {
    color: var(--text-2);
    font-size: var(--text-sm);
    font-variant-numeric: tabular-nums;
  }
  .activity {
    flex: 0 1 auto;
    min-width: 0;
    overflow: hidden;
    text-overflow: ellipsis;
    font-family: inherit;
    padding: var(--space-1);
    min-height: 24px;
    background: none;
    border: none;
  }
  button.activity {
    cursor: pointer;
  }
  button.activity:hover {
    color: var(--text-1);
  }
  button.activity:focus-visible {
    outline: 3px solid var(--focus);
    outline-offset: 1px;
  }
  .dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    margin-right: var(--space-2);
    border-radius: 50%;
    background: var(--accent);
  }
  .note {
    display: flex;
    flex-direction: column;
    align-items: start;
    gap: var(--space-2);
    margin: 0;
    font-size: var(--text-sm);
    color: var(--text-2);
  }
  .note p {
    margin: 0;
  }
  .steps {
    margin: var(--space-3) 0;
    padding-left: var(--space-5);
    color: var(--text-2);
    line-height: 1.8;
  }
  .stage {
    grid-area: stage;
    min-height: 0;
    position: relative;
  }
  .stage-overlay {
    position: absolute;
    inset: 0;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: var(--space-2);
    background: var(--scrim);
    pointer-events: none;
  }
  .stage-overlay img {
    max-height: 70%;
    max-width: 80%;
    filter: blur(2px) brightness(0.8);
    border-radius: var(--radius-1);
  }
  .stage-overlay .hint {
    margin: 0;
  }

  .hint {
    text-align: center;
    color: var(--text-2);
    margin-top: var(--space-6);
  }

  .empty-state {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: var(--space-3);
    height: 100%;
  }
  .empty-art {
    width: 160px;
    height: auto;
    opacity: 0.8;
  }
  .empty-title {
    color: var(--text-2);
    font-size: var(--text-lg);
    margin: 0;
  }
  .empty-actions {
    display: flex;
    gap: var(--space-2);
  }
  .empty-state .hint {
    margin-top: 0;
  }

  .drop-overlay {
    position: absolute;
    inset: 0;
    border: 2px solid var(--accent);
    background: var(--accent-soft);
    pointer-events: none;
  }

</style>
