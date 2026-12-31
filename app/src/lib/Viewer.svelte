<script module lang="ts">
  /** The ways to look at a frame. */
  export type Showing = "original" | "marks" | "cleaned" | "divider";
</script>

<script lang="ts">
  import { onMount, untrack } from "svelte";
  import { ipc, type Bbox, type ImageInfo, type Mark, type MarkFilter, type MarkList, type MarkPlace } from "./ipc";
  import { describeMark, describeRegion, MAX_LISTED, sameFilter } from "./marks";
  import { groupMarks, GROUP_RADIUS, isOnRing, RING_COLORS, RING_RADIUS } from "./rings";
  import {
    boxOf,
    fitZoom,
    imageInView,
    imageToScreen,
    ringForMark,
    ringsFor,
    screenToImage,
    toImage,
    visibleTiles,
    wheelZoomFactor,
    type Point,
    type View,
  } from "./viewport";
  import { TileRenderer, type ScreenBox, type StrokeSegment } from "./renderer";
  import { healedTilePath, originalTilePath, probTilePath, type TileRevs } from "./tilerevs";
  import {
    stepRadius,
    pushStroke,
    chunkPoints,
    MAX_POINTS_PER_STROKE,
    MAX_STROKES,
    type StrokeData,
  } from "./brush";
  import { watchPixelRatio } from "./pixelratio";
  import type { DragMode, ViewerAction } from "./shortcuts";
  import {
    eraseMarks,
    isInside,
    nextCurrentAfterRemoval,
    startsWith,
    withoutErased,
  } from "./detections";

  interface Overlay extends MarkFilter {
    enabled: boolean;
  }

  let {
    info,
    overlay,
    detected,
    revs,
    bboxes = null,
    strokes = [],
    redoStrokes = [],
    onStrokesChange,
    onBrushLimit,
    onDetectionsChange,
    onHealShown,
  }: {
    info: ImageInfo;
    overlay: Overlay;
    detected: boolean;
    revs: TileRevs;
    bboxes?: Bbox[] | null;
    strokes?: StrokeData[];
    redoStrokes?: StrokeData[];
    onStrokesChange?: (strokes: StrokeData[], redo: StrokeData[]) => void;
    onBrushLimit?: (message: string) => void;
    onDetectionsChange?: (count: number) => void;
    /** Heal `rev` of image `id` is on screen, whole or in the wipe. */
    onHealShown?: (id: number, rev: number) => void;
  } = $props();

  const healedAvailable = $derived(revs.healed > 0);

  let canvas: HTMLCanvasElement;
  let renderer: TileRenderer | undefined;
  // Device px per CSS px. canvas.width is in device px, and so is zoom.
  let dpr = window.devicePixelRatio || 1;
  let zoom = $state(1);
  // The view's centre in image pixels; set with every frame, see below.
  let centerX = 0;
  let centerY = 0;
  const view = (): View => ({
    orientation: info.orientation,
    zoom,
    centerX,
    centerY,
    canvasW: canvas.width,
    canvasH: canvas.height,
  });
  let dragging = false;
  // Where a press began that may still be a click, in CSS px on the canvas.
  let pressedAt: Point | null = null;
  const CLICK_SLACK = 4;
  // The pointer is over a mark that a click would keep.
  let overMark = $state(false);
  let needsFrame = true;
  let running = true;
  let rafId = 0;

  /** What the backend said is left with the erase strokes it was asked with. */
  interface Answer {
    erases: StrokeData[];
    list: MarkList;
  }
  // All for the filter in `lastFetched`, the newest last. Several, so that an
  // undo brings marks back at once: they are in the answer from before.
  let answers: Answer[] = $state.raw([]);
  const KEPT_ANSWERS = 20;
  const erases = $derived(strokes.filter((s) => s.erase));
  /** The answer that knows most of the present strokes and no other ones.
   * Failing that the newest has to do until the right one is here. */
  const answer = $derived(
    answers
      .filter((a) => startsWith(erases, a.erases))
      .sort((a, b) => a.erases.length - b.erases.length)
      .at(-1) ?? answers.at(-1),
  );
  const detections: Mark[] = $derived(answer?.list.marks ?? []);
  // Of all marks, of which `detections` lists the most prominent.
  const detectedTotal = $derived(answer?.list.total ?? 0);
  /** The marks with a ring: live detections once a detect has run (even when
   * empty -- raising the threshold to zero components must not resurrect
   * stale boxes), otherwise the bboxes the roll scan stored; either way
   * without the ones the operator removed. The largest and surest come first,
   * which is the order z goes through them. */
  const listed: (Partial<Mark> & MarkPlace)[] = $derived(
    detected ? detections : (bboxes ?? []).map((bbox) => ({ bbox })),
  );
  const shown = $derived(withoutErased(listed, strokes));
  /** There are more marks than `listed` has. */
  const unlisted = $derived(
    detected ? detectedTotal > listed.length : listed.length >= MAX_LISTED,
  );
  // Index into `shown` of the mark z and shift-z selected; -1 for none.
  let current = $state(-1);
  const selected = $derived(shown[current]);

  // The area selected for removing the marks in it, in image px.
  let region: Bbox | null = $state.raw(null);
  // On: a plain drag selects an area. Shift-drag does so at any time.
  let regionMode = $state(false);
  // Where the drag that is selecting an area began.
  let regionStart: Point | null = null;
  const inRegion = $derived(region ? shown.filter((m) => isInside(m.bbox, region!)) : []);
  const chosen = $derived(region ? inRegion : selected ? [selected] : []);
  /** What delete would remove now: the chosen marks, and any other that lies
   * within what is erased for one of them. */
  const removable = $derived.by(() => {
    if (chosen.length === 0) return [];
    const erase = eraseMarks(chosen);
    const isChosen = new Set(chosen);
    const others = shown.filter((m) => !isChosen.has(m));
    const kept = new Set(withoutErased(others, [erase]));
    return shown.filter((m) => !kept.has(m));
  });

  const plainRings = $derived.by(() => {
    const amber = new Set(removable);
    return groupMarks(shown.filter((m) => !amber.has(m)), zoom);
  });
  let showHealed = $state(false);
  // Wipe compare (c): a draggable vertical divider, original left, healed
  // right. Exclusive with the brush (entering either exits the other) and
  // with the SPACE wholesale toggle (space exits wipe). `wipeT` is the
  // divider position as a fraction of canvas width.
  let wipeActive = $state(false);
  let wipeT = $state(0.5);
  const wipePercent = $derived(Math.round(wipeT * 100));
  let wipeDragging = false;
  // The slider values `detections` was last populated for -- via a fresh
  // `components` fetch (refreshDetections) or a caller-supplied result
  // (setDetections). Lets the slider $effect below tell "a slider
  // actually moved" apart from "detected flipped true/false at the same
  // values", so a probe-driven detected flip doesn't schedule a redundant
  // refetch of data it was just handed.
  //
  // $state, deliberately: the slider $effect's equality gate reads this, so
  // a refetch that RESOLVES at a value the slider has since left (drag
  // A -> B, B's fetch lands after a return to A) reruns the effect, which
  // sees the mismatch and schedules the corrective refetch. As a plain
  // variable the resolve-time write would be invisible and B's boxes would
  // sit undimmed under an A slider with nothing left to fix them.
  let lastFetched: MarkFilter | null = $state.raw(null);
  // True from the moment a slider-driven refetch is (re)scheduled until
  // refreshDetections resolves; drives the dimmed defect-ring paint below so
  // the operator can see the rings are stale rather than trusting circles
  // that no longer match the current sliders.
  let refreshPending = $state(false);

  let brushMode: "off" | "paint" | "erase" = $state("off");
  let brushRadius = $state(24);
  let cursorX = $state(0);
  let cursorY = $state(0);
  let painting = false;
  let livePoints: [number, number][] = [];

  const showing: Showing = $derived.by(() => {
    if (wipeActive) return "divider";
    if (showHealed) return "cleaned";
    return overlay.enabled ? "marks" : "original";
  });

  // Exposed to App (via bind:this) for the panel beside the picture. Svelte 5
  // disallows exporting a $derived value directly from a component; a getter
  // function is the supported instance-API shape.
  export function showingNow(): Showing {
    return showing;
  }

  /** Shows the frame in one way; the cleaned ones only where there is one. */
  export function show(what: Showing) {
    if (what === "cleaned") return showHeal();
    if (what === "divider") {
      if (!wipeActive) toggleWipe();
      return;
    }
    showHealed = false;
    wipeActive = false;
    overlay.enabled = what === "marks";
    if (what === "original") {
      brushMode = "off";
      regionMode = false;
      region = null;
    }
    requestFrame();
  }

  /** What is in the operator's hand. */
  export function tool(): "paint" | "erase" | "area" | null {
    if (brushMode !== "off") return brushMode;
    return regionMode || region ? "area" : null;
  }

  export function brushSize(): number {
    return Math.round(brushRadius);
  }

  /** How many marks "keep" would take now. */
  export function selectedCount(): number {
    return removable.length;
  }

  /** The selected mark in words, for the panel like the above. */
  export function selectionStatus(): string | null {
    const others = removable.length - chosen.length;
    if (region) return describeRegion(inRegion.length, others);
    return selected ? describeMark(current, shown.length, selected, others) : null;
  }

  /** Which version of a healed frame is on screen, in words. */
  export function viewStatus(): string | null {
    if (!healedAvailable) return null;
    if (wipeActive) return "Comparing before and after";
    return showHealed ? "After cleaning" : "Before cleaning";
  }

  /** Shows the cleaned frame, as space does. */
  export function showHeal() {
    if (!healedAvailable) return;
    wipeActive = false;
    showHealed = true;
    brushMode = "off";
    requestFrame();
  }

  function requestFrame() {
    needsFrame = true;
  }

  // The Viewer is a single long-lived instance: remounting per frame switch
  // (the old {#key info.id} approach) tears down the GL context and texture
  // cache on every switch, refetching every visible tile from scratch. React
  // to the image changing instead; the LRU texture store keeps neighboring
  // frames' tiles warm, so switching back is instant.
  let lastInfoId = -1;
  $effect(() => {
    if (info.id === lastInfoId) return;
    lastInfoId = info.id;
    answers = [];
    current = -1;
    lastFetched = null;
    showHealed = false;
    wipeActive = false;
    wipeDragging = false;
    // Strokes themselves arrive per-frame via props and belong to App; only
    // the transient in-canvas brush mode resets here.
    brushMode = "off";
    regionMode = false;
    region = null;
    regionStart = null;
    // An in-progress stroke's coordinates are meaningless on another frame;
    // drop it rather than let a pointerup after the switch commit frame N's
    // geometry onto frame N+1.
    painting = false;
    livePoints = [];
    // A pending refresh belonged to the frame we just left; the new frame
    // hasn't scheduled one yet, so don't leave the rings dimmed for it.
    refreshPending = false;
    centerX = info.width / 2;
    centerY = info.height / 2;
    if (canvas && canvas.width > 0) {
      zoom = fitZoom(info.levels[0], info.orientation, canvas.width, canvas.height);
    }
    requestFrame();
  });

  $effect(() => {
    // If healed data vanishes (frame evicted and re-decoded), drop the
    // toggle and the wipe with it -- both need healed tiles to show.
    if (!healedAvailable) {
      showHealed = false;
      wipeActive = false;
    }
  });

  // After the two above, which take a heal off the screen.
  $effect(() => {
    const [id, rev] = [info.id, revs.healed];
    if (rev > 0 && (showHealed || wipeActive)) untrack(() => onHealShown?.(id, rev));
  });

  // A re-heal or re-detect landed: the next draw asks for the new tiles by
  // their new paths, and the replaced ones would only take up budget.
  $effect(() => {
    // Read outside the optional call: `renderer` does not exist yet on the
    // first run, and a skipped call would leave the effect without triggers.
    const { id } = info;
    const current = revs;
    renderer?.dropOutdated(id, current);
    requestFrame();
  });

  export async function refreshDetections(filter: MarkFilter) {
    await fetchMarks(filter, true);
  }

  let lastRequest = 0;

  /** `anew` after a detection: what is known is of the one before. */
  async function fetchMarks(filter: MarkFilter, anew = false) {
    const { id } = info;
    const asked = strokes;
    const request = ++lastRequest;
    let list: MarkList | null = null;
    try {
      list = await ipc.components(id, filter, asked);
    } catch {
      // no detection run yet; leave detections empty until `detect` succeeds
    }
    // Another frame's marks, or already asked again.
    if (info.id !== id || request !== lastRequest) return;
    refreshPending = false;
    if (anew) lastFetched = null;
    if (list) setDetections(list, filter, asked);
    else if (!(lastFetched && sameFilter(filter, lastFetched))) {
      // Not when only the strokes are new, which the backend refuses beyond
      // some amount of work: "0 defects" would be further from the truth than
      // the marks known already, less those a stroke covers.
      answers = [];
      current = -1;
      requestFrame();
    }
  }

  /** Feeds detections the caller already fetched (the activation probe's own
   * `components` call) straight into the viewer, instead of App awaiting a
   * second `refreshDetections` call that would re-invoke `components` with
   * the identical arguments. Same net effect as `refreshDetections` on
   * success -- detections replace, cycling resets,
   * a redraw is requested -- minus the invoke. `asked` are the strokes the
   * question was asked with. `filter` records as
   * `lastFetched` so the slider $effect below recognizes these
   * detections are already current for that filter and, when the caller
   * flips `detected` right after this call, does not schedule a redundant
   * debounced refetch. */
  export function setDetections(list: MarkList, filter: MarkFilter, asked: StrokeData[]) {
    const wasSelected = selected?.bbox.join();
    const sameMarks = lastFetched !== null && sameFilter(filter, lastFetched);
    const next = { erases: asked.filter((s) => s.erase), list };
    answers = sameMarks ? [...answers.slice(1 - KEPT_ANSWERS), next] : [next];
    lastFetched = filter;
    // The same marks after a stroke, so the one selected stays selected.
    current = sameMarks ? shown.findIndex((m) => m.bbox.join() === wasSelected) : -1;
    requestFrame();
  }

  // The live count goes along with the marks and with what is removed.
  $effect(() => {
    if (detected && lastFetched) {
      onDetectionsChange?.(detectedTotal - (listed.length - shown.length));
    }
  });

  function cycleDetection(dir: 1 | -1) {
    if (!shown.length) return;
    region = null;
    // From no selection, z starts at the first mark and shift-z at the last.
    const from = selected ? current : dir === 1 ? -1 : shown.length;
    current = (from + dir + shown.length) % shown.length;
    const [x0, y0, x1, y1] = shown[current].bbox;
    // Full size, or further out for a scratch that would not fit.
    const withMargin = { width: (x1 - x0) * 1.2, height: (y1 - y0) * 1.2 };
    zoom = Math.min(1, fitZoom(withMargin, info.orientation, canvas.width, canvas.height));
    centerX = (x0 + x1) / 2;
    centerY = (y0 + y1) / 2;
    clampCenter();
    requestFrame();
  }

  // The roll queue delivers bboxes asynchronously mid-scan; redraw when
  // they land so ring markers appear without waiting for a pan or zoom.
  $effect(() => {
    void bboxes;
    requestFrame();
  });

  // Strokes change from outside (undo/redo, a frame switch delivering a
  // seeded list) as well as from local painting; redraw either way.
  $effect(() => {
    void strokes;
    requestFrame();
  });

  let refreshTimer: ReturnType<typeof setTimeout> | undefined;

  $effect(() => {
    // Read both fields so the effect reruns on either change; a slider drag
    // redraws immediately (uniform-only, no refetch) and, debounced, syncs
    // the component list used by z/Z so cycling targets stay current. The
    // redraw is unconditional (it must reflect the slider even before any
    // detection exists), but the debounced refetch is non-load-bearing on
    // mount: only invoke it when a detection actually exists, so a fresh
    // Viewer mount doesn't fire a doomed `components` call before `detect`
    // has ever run.
    //
    // This effect also reruns when `detected` flips true with the sliders
    // unchanged (the activation probe's detected-flip): `setDetections`
    // recorded those values as `lastFetched`, so the refetch below
    // is skipped -- the detections it would fetch are already in hand. A
    // genuine change never matches `lastFetched` and still
    // refetches, keeping the slider live.
    const filter = { threshold: overlay.threshold, minArea: overlay.minArea };
    void overlay.enabled;
    requestFrame();
    clearTimeout(refreshTimer);
    const filterMoved = !(lastFetched && sameFilter(filter, lastFetched));
    // Strokes only ever take marks away, and `shown` does without those that
    // plainly went. So the rings stay as they are until the exact answer.
    const strokesMoved =
      answer !== undefined &&
      !(answer.erases.length === erases.length && startsWith(erases, answer.erases));
    if (detected && (filterMoved || strokesMoved)) {
      refreshPending = filterMoved;
      refreshTimer = setTimeout(() => {
        void fetchMarks(filter);
      }, 250);
    } else {
      // A slider wiggle back to the fetched value within the debounce
      // (A -> B -> A) lands here having cleared B's timer above; the rings
      // aren't stale -- detections match this value -- so undim them.
      // Without this the dimmed paint would persist until the next real
      // refetch resolved.
      refreshPending = false;
    }
    return () => clearTimeout(refreshTimer);
  });

  // The rAF loop only repaints when needsFrame is set, so every site that
  // flips refreshPending would otherwise need its own requestFrame() call.
  // A dedicated effect keeps that "pending changed -> repaint" wiring in one
  // place instead of duplicated across the schedule site, refreshDetections,
  // and the frame-switch reset.
  $effect(() => {
    void refreshPending;
    requestFrame();
  });

  const STROKE_LIMIT = "There is no room for more brush strokes on this frame. Undo some to go on.";

  /** Finalizes a stroke: chunks it to the backend's per-stroke point cap
   * (a fit-zoom drag on a large scan can easily exceed it), pushes each
   * chunk onto the undo stack in order (so undo pops chunks one at a time --
   * acceptable and predictable), and hands the new strokes/redo pair up to
   * App, which owns persistence. If the chunks would push the total stroke
   * count past the backend's cap, only as many as fit are committed and the
   * excess is surfaced via `onBrushLimit`. */
  function commitStroke(points: [number, number][]) {
    if (points.length === 0) return;
    const chunks = chunkPoints(points, MAX_POINTS_PER_STROKE);
    let curStrokes = strokes;
    let curRedo = redoStrokes;
    let committed = 0;
    for (const chunk of chunks) {
      if (curStrokes.length >= MAX_STROKES) break;
      const s: StrokeData = { erase: brushMode === "erase", radius: brushRadius, points: chunk };
      const result = pushStroke(curStrokes, curRedo, s);
      curStrokes = result.strokes;
      curRedo = result.redo;
      committed++;
    }
    if (committed > 0) {
      onStrokesChange?.(curStrokes, curRedo);
    }
    if (committed < chunks.length) {
      onBrushLimit?.(STROKE_LIMIT);
    }
  }

  /** Keeps one mark as it is, the one that was clicked. */
  function keepMark(mark: MarkPlace) {
    if (strokes.length >= MAX_STROKES) {
      onBrushLimit?.(STROKE_LIMIT);
      return;
    }
    const next = pushStroke(strokes, redoStrokes, eraseMarks([mark]));
    current = -1;
    onStrokesChange?.(next.strokes, next.redo);
    requestFrame();
  }

  /** A click on the picture: on a ring it keeps that mark. A double ring is
   * several marks, so it goes closer until each has its own. */
  function clickAt(at: Point) {
    if (showing !== "marks") return;
    const now = view();
    const mark = markAt(at);
    if (mark) keepMark(mark);
    else if (plainRings.groups.some((m) => isOnRing(ringForMark(m, now, GROUP_RADIUS), at))) {
      zoomAt(Math.min(4, 1 / zoom), ...at);
    }
  }

  /** The mark with its own ring at a point on the canvas; the smallest, where
   * several rings lie over each other. */
  function markAt(at: Point): MarkPlace | undefined {
    const now = view();
    return [...plainRings.single, ...removable]
      .map((mark) => ({ mark, ring: ringForMark(mark, now, RING_RADIUS) }))
      .filter(({ ring }) => isOnRing(ring, at))
      .sort((a, b) => a.ring.r - b.ring.r)[0]?.mark;
  }

  /** Keeps `removable` as it is: one erase stroke over the chosen marks, which
   * `shown` then leaves out. */
  function removeSelected() {
    if (chosen.length === 0) return;
    if (strokes.length >= MAX_STROKES) {
      onBrushLimit?.(STROKE_LIMIT);
      return;
    }
    const places: MarkPlace[] = [...chosen];
    // With more marks than the list holds, the area has some without a ring.
    if (region && unlisted) places.push({ bbox: region });
    const next = pushStroke(strokes, redoStrokes, eraseMarks(places));
    // Where the mark after the removed one ends up in the shorter list.
    const gone = new Set(removable);
    const removed = region ? -1 : shown.slice(0, current).filter((m) => !gone.has(m)).length;
    onStrokesChange?.(next.strokes, next.redo);
    region = null;
    current = removed === -1 ? -1 : nextCurrentAfterRemoval(removed, shown.length);
    requestFrame();
  }

  function toggleRegionMode() {
    regionMode = !regionMode;
    if (regionMode) {
      show("marks");
      brushMode = "off";
    } else region = null;
    requestFrame();
  }

  /** The keyboard's way to select an area: the part of the image in view. */
  function selectView() {
    region = imageInView(view());
    current = -1;
    requestFrame();
  }

  function pointInImage(e: PointerEvent): Point {
    return screenToImage(view(), [e.offsetX * dpr, e.offsetY * dpr]);
  }

  /** From this size on screen, in CSS px, a box that is kept gets an outline:
   * filled, it would hide the picture it keeps. */
  const OUTLINE_FROM = 24;

  const isLarge = ([x0, y0, x1, y1]: ScreenBox) =>
    Math.min(x1 - x0, y1 - y0) >= OUTLINE_FROM * dpr;

  /** Where the boxes of the strokes are on the canvas, without the lines. */
  function strokeBoxes(list: StrokeData[]): ScreenBox[] {
    const now = view();
    return list.flatMap(({ boxes, points, radii }) =>
      points.flatMap((a, i) => {
        if (!boxes || i % 2 !== 0 || i + 1 >= points.length || (radii?.[i / 2] ?? 0) > 0) return [];
        return [boxOf(imageToScreen(now, a), imageToScreen(now, points[i + 1]))];
      }),
    );
  }

  /** White on a dark line, to be seen on any picture. */
  function drawOutlines(boxes: ScreenBox[]) {
    const edges = boxes.flatMap(([x0, y0, x1, y1]) => [
      { ax: x0, ay: y0, bx: x1, by: y0 },
      { ax: x1, ay: y0, bx: x1, by: y1 },
      { ax: x1, ay: y1, bx: x0, by: y1 },
      { ax: x0, ay: y1, bx: x0, by: y0 },
    ]);
    for (const [r, color] of [
      [2.5, [0, 0, 0, 0.6]],
      [1, [1, 1, 1, 0.9]],
    ] as [number, [number, number, number, number]][]) {
      renderer?.drawStrokes(edges.map((edge) => ({ ...edge, r })), color, canvas.width, canvas.height);
    }
  }

  /** Image-space stroke -> screen-space capsule segments for drawStrokes().
   * Leaves out the large boxes, which get an outline. */
  function strokeSegments(list: StrokeData[]): StrokeSegment[] {
    const segs: StrokeSegment[] = [];
    const now = view();
    const toScreen = (p: Point) => imageToScreen(now, p);
    for (const s of list) {
      if (s.boxes) {
        // The renderer draws lines with round ends; as thick as the box is
        // narrow, one covers a small box but for the corners.
        for (let i = 0; i + 1 < s.points.length; i += 2) {
          const thick = s.radii?.[i / 2] ?? 0;
          if (thick > 0) {
            const [[ax, ay], [bx, by]] = [toScreen(s.points[i]), toScreen(s.points[i + 1])];
            segs.push({ ax, ay, bx, by, r: thick * zoom });
            continue;
          }
          const box = boxOf(toScreen(s.points[i]), toScreen(s.points[i + 1]));
          if (isLarge(box)) continue;
          const [x0, y0, x1, y1] = box;
          const r = Math.min(x1 - x0, y1 - y0) / 2;
          segs.push({ ax: x0 + r, ay: y0 + r, bx: x1 - r, by: y1 - r, r });
        }
        continue;
      }
      const r = s.radius * zoom;
      if (s.points.length === 1) {
        const [x, y] = toScreen(s.points[0]);
        segs.push({ ax: x, ay: y, bx: x, by: y, r });
        continue;
      }
      for (let i = 1; i < s.points.length; i++) {
        const [ax, ay] = toScreen(s.points[i - 1]);
        const [bx, by] = toScreen(s.points[i]);
        segs.push({ ax, ay, bx, by, r });
      }
    }
    return segs;
  }

  function tilePaths(healed: boolean = showHealed) {
    return visibleTiles(info.levels, view()).map(({ level, tx, ty, ...place }) => ({
      ...place,
      path: healed
        ? healedTilePath(info.id, revs, level, tx, ty)
        : originalTilePath(info.id, level, tx, ty),
      probPath: probTilePath(info.id, revs, level, tx, ty),
    }));
  }

  function frame() {
    if (!running) return; // stopped on unmount; do not re-arm the rAF loop
    if (renderer && needsFrame) {
      needsFrame = false;
      // Only over the scan: on the cleaned frame they would cover what the
      // operator is there to see.
      const marksShown = showing === "marks";
      const project = (marks: MarkPlace[], minR: number) => ringsFor(marks, view(), minR);
      // Red is what will be cleaned: not the specks that are too small, nor a
      // mark that is kept. Where that is not known the tint goes everywhere:
      // with marks that are not listed, and while the slider moves.
      const known = !unlisted && !(refreshPending && overlay.minArea <= 1);
      const keptBoxes = marksShown ? strokeBoxes(erases) : [];
      const tint = {
        enabled: marksShown,
        threshold: overlay.threshold,
        within: known ? project(shown, 0) : undefined,
        except: keptBoxes,
      };
      if (wipeActive) {
        // Original left of the divider, healed right; each pass clears and
        // draws only its own scissored band, then a thin line marks the
        // divider itself.
        const divider = Math.round(canvas.width * wipeT);
        renderer.draw(tilePaths(false), canvas.width, canvas.height, tint, {
          x0: 0,
          x1: divider,
        });
        renderer.draw(tilePaths(true), canvas.width, canvas.height, tint, {
          x0: divider,
          x1: canvas.width,
        });
        renderer.drawStrokes(
          [{ ax: divider, ay: 0, bx: divider, by: canvas.height, r: 1.5 }],
          [1.0, 1.0, 1.0, 0.9],
          canvas.width,
          canvas.height,
        );
      } else {
        renderer.draw(tilePaths(), canvas.width, canvas.height, tint);
      }
      // Dimmed while a slider refetch is in flight, for both colors below, so
      // the operator can see the drawn circles are stale rather than trusting
      // them at full strength.
      const alpha = refreshPending ? 0.35 : 1.0;
      // Rings go with the marks at every zoom rather than vanishing above 50%
      // zoom -- the operator twice reported the old zoom cutoff as a bug.
      if (marksShown) {
        const { single, groups } = plainRings;
        const rings = [
          ...project(single, RING_RADIUS),
          ...project(groups, RING_RADIUS),
          ...project(groups, GROUP_RADIUS),
        ];
        renderer.drawRings(
          rings,
          [...RING_COLORS.detected, alpha],
          canvas.width,
          canvas.height,
        );
      }
      // Also on the cleaned frame: z goes from one repair to the next there.
      if (marksShown || removable.length > 0) {
        // What delete would keep is amber, so the operator can see it
        // before pressing. A few px larger than the plain ring, so that the
        // highlight is visible even where it sits right beside a red one.
        const amber = project(removable, RING_RADIUS);
        renderer.drawRings(
          amber.map((ring) => ({ ...ring, r: ring.r + 4 })),
          [...RING_COLORS.chosen, alpha],
          canvas.width,
          canvas.height,
        );
      }
      if (region) {
        const now = view();
        const [x0, y0, x1, y1] = region;
        drawOutlines([boxOf(imageToScreen(now, [x0, y0]), imageToScreen(now, [x1, y1]))]);
      }
      // Strokes go with the marks: together they are what will be cleaned.
      // The in-progress stroke (not yet committed to `strokes`) is appended so
      // painting gives live feedback.
      if (marksShown) {
        const allStrokes =
          painting && livePoints.length > 0
            ? [
                ...strokes,
                { erase: brushMode === "erase", radius: brushRadius, points: livePoints },
              ]
            : strokes;
        const paintSegs = strokeSegments(allStrokes.filter((s) => !s.erase));
        const eraseSegs = strokeSegments(allStrokes.filter((s) => s.erase));
        if (paintSegs.length > 0) {
          renderer.drawStrokes(paintSegs, [1.0, 0.72, 0.24, 0.35], canvas.width, canvas.height);
        }
        if (eraseSegs.length > 0) {
          renderer.drawStrokes(eraseSegs, [0.91, 0.9, 0.89, 0.35], canvas.width, canvas.height);
        }
        const large = keptBoxes.filter(isLarge);
        if (large.length > 0) drawOutlines(large);
        if (brushMode !== "off") {
          const [x, y] = imageToScreen(view(), [cursorX, cursorY]);
          renderer.drawRings(
            [{ x, y, r: brushRadius * zoom }],
            [1.0, 1.0, 1.0, 0.9],
            canvas.width,
            canvas.height,
          );
        }
      }
    }
    rafId = requestAnimationFrame(frame);
  }

  function clampCenter() {
    centerX = Math.min(Math.max(centerX, 0), info.width);
    centerY = Math.min(Math.max(centerY, 0), info.height);
  }

  function clampZoom(z: number): number {
    return Math.min(Math.max(z, 0.01), 8);
  }

  function zoomAt(factor: number, sx: number, sy: number) {
    // keep the image point under (sx, sy) stationary
    const [wasX, wasY] = screenToImage(view(), [sx, sy]);
    zoom = clampZoom(zoom * factor);
    const [isX, isY] = screenToImage(view(), [sx, sy]);
    centerX += wasX - isX;
    centerY += wasY - isY;
    clampCenter();
    requestFrame();
  }

  function zoomFit() {
    zoom = fitZoom(info.levels[0], info.orientation, canvas.width, canvas.height);
    centerX = info.width / 2;
    centerY = info.height / 2;
    clampCenter();
    requestFrame();
  }

  function zoomActual() {
    zoom = 1;
    clampCenter();
    requestFrame();
  }

  function zoomIn() {
    zoomAt(1.25, canvas.width / 2, canvas.height / 2);
  }

  function zoomOut() {
    zoomAt(1 / 1.25, canvas.width / 2, canvas.height / 2);
  }

  /** Toggles paint/erase brush mode. Shared by the b/e key branches and the
   * palette buttons, so it carries the full behavior those keys relied on:
   * flipping the mode off if it's already active, and -- only when turning a
   * brush on from off -- seeding the cursor at the current view center so the
   * brush ring appears somewhere visible immediately. */
  function toggleBrush(mode: "paint" | "erase") {
    // Painting changes the marks, so those are what it has to show.
    show("marks");
    regionMode = false;
    region = null;
    const turningOn = brushMode === "off";
    brushMode = brushMode === mode ? "off" : mode;
    if (turningOn && brushMode !== "off") {
      cursorX = centerX;
      cursorY = centerY;
    }
    requestFrame();
  }

  // Shared by the `c` key and the Compare button. No-op without healed
  // tiles to show. Turning the wipe on clears the brush and the wholesale
  // (space) toggle, which both contend for the same canvas.
  function toggleWipe() {
    if (!healedAvailable) return;
    wipeActive = !wipeActive;
    if (wipeActive) {
      showHealed = false;
      brushMode = "off";
    }
    requestFrame();
  }

  function moveDivider(to: number) {
    wipeT = Math.min(1, Math.max(0, to));
    requestFrame();
  }

  function onDividerKey(e: KeyboardEvent) {
    const step = e.shiftKey ? 0.1 : 0.01;
    const target = {
      ArrowLeft: wipeT - step,
      ArrowDown: wipeT - step,
      ArrowRight: wipeT + step,
      ArrowUp: wipeT + step,
      PageDown: wipeT - 0.1,
      PageUp: wipeT + 0.1,
      Home: 0,
      End: 1,
    }[e.key];
    if (target === undefined || e.metaKey || e.ctrlKey || e.altKey) return;
    e.preventDefault();
    moveDivider(target);
  }

  /** Toggles the defect overlay tint. Mutates the `overlay` prop in place --
   * it's a $state object owned by App, and this is the same mutation path
   * the m key has always used, so App's reactivity picks it up the same way. */
  function toggleOverlay() {
    show(showing === "marks" ? "original" : "marks");
  }

  function onWheel(e: WheelEvent) {
    e.preventDefault();
    // Not offsetX: the pointer may be on the divider.
    const { left, top } = canvas.getBoundingClientRect();
    const [x, y] = [e.clientX - left, e.clientY - top];
    zoomAt(wheelZoomFactor(e.deltaY, e.ctrlKey), x * dpr, y * dpr);
  }

  function onPointerMove(e: PointerEvent) {
    if (brushMode !== "off") {
      const [ix, iy] = pointInImage(e);
      cursorX = ix;
      cursorY = iy;
      if (painting) {
        const last = livePoints[livePoints.length - 1];
        // Bound stroke size: skip points that barely moved from the last
        // captured one (2 image px), rather than one per pointermove.
        if (!last || Math.hypot(ix - last[0], iy - last[1]) >= 2) {
          livePoints.push([ix, iy]);
        }
      }
      requestFrame();
      return;
    }
    if (regionStart) {
      region = boxOf(regionStart, pointInImage(e));
      requestFrame();
      return;
    }
    if (!dragging) {
      overMark = showing === "marks" && markAt([e.offsetX * dpr, e.offsetY * dpr]) !== undefined;
      return;
    }
    if (pressedAt) {
      // A hand is never quite still during a click.
      if (Math.hypot(e.offsetX - pressedAt[0], e.offsetY - pressedAt[1]) < CLICK_SLACK) return;
      pressedAt = null;
    }
    // e.movementX/Y are CSS px but zoom relates image px to device px
    // (canvas.width is device px, see resize()), so convert to device px
    // here too or panning under-shoots by 1/dpr on HiDPI displays.
    moveCenter(-e.movementX * dpr, -e.movementY * dpr);
  }

  /** Moves the view by a step on the canvas, in its px. */
  function moveCenter(dx: number, dy: number) {
    const [x, y] = toImage(info.orientation, [dx / zoom, dy / zoom]);
    centerX += x;
    centerY += y;
    clampCenter();
    requestFrame();
  }

  /** What a drag on the image does now; some keys go by it. */
  export function dragMode(): DragMode {
    if (brushMode !== "off") return "brush";
    return regionMode || region ? "area" : "pan";
  }

  /** Ends what the operator is in the middle of; false when that is nothing. */
  export function leave(): boolean {
    if (dragMode() === "pan") return false;
    // The area goes first and its mode next, so one press undoes one thing.
    if (brushMode !== "off") brushMode = "off";
    else if (region) region = null;
    else regionMode = false;
    requestFrame();
    return true;
  }

  function toggleHealed() {
    if (!healedAvailable) return;
    // From the wipe, back to the scan: the two ways to compare don't stack.
    showHealed = !wipeActive && !showHealed;
    wipeActive = false;
    requestFrame();
  }

  /** Moves the image, or the brush while there is one. */
  function move(dx: number, dy: number, fast: boolean) {
    if (brushMode !== "off") {
      const step = (fast ? 64 : 16) / zoom;
      const [x, y] = toImage(info.orientation, [dx * step, dy * step]);
      cursorX += x;
      cursorY += y;
      requestFrame();
    } else moveCenter(dx * 64, dy * 64);
  }

  function resizeBrush(direction: 1 | -1) {
    brushRadius = stepRadius(brushRadius, direction);
    requestFrame();
  }

  const actions: Record<ViewerAction, (fast: boolean) => void> = {
    toggleHealed,
    toggleWipe,
    toggleOverlay,
    nextMark: () => cycleDetection(1),
    previousMark: () => cycleDetection(-1),
    // Not while brushing: marks vanishing under a stroke would surprise more
    // than nothing happening.
    removeMarks: () => brushMode === "off" && removeSelected(),
    selectArea: toggleRegionMode,
    selectView,
    zoomIn,
    zoomOut,
    zoomFit,
    zoomActual,
    panLeft: (fast) => move(-1, 0, fast),
    panRight: (fast) => move(1, 0, fast),
    panUp: (fast) => move(0, -1, fast),
    panDown: (fast) => move(0, 1, fast),
    paint: () => toggleBrush("paint"),
    erase: () => toggleBrush("erase"),
    brushSmaller: () => resizeBrush(-1),
    brushLarger: () => resizeBrush(1),
    stamp: () => commitStroke([[cursorX, cursorY]]),
  };

  /** Runs a shortcut; see shortcuts.ts. `fast` is shift held down. */
  export function perform(action: ViewerAction, fast: boolean) {
    actions[action](fast);
  }

  let glError: string | null = $state(null);

  /** Starts to draw, or to draw again after a failure. */
  function startRenderer() {
    if (renderer) {
      renderer.restart();
      return;
    }
    try {
      renderer = new TileRenderer(canvas);
    } catch (e) {
      // Not thrown on: while mounting that would silently break this component
      // AND freeze sibling template updates.
      reportGlError(String(e));
      return;
    }
    renderer.onTileLoaded = requestFrame;
    renderer.onRestart = reportGlError;
    reportGlError(null);
    requestFrame();
  }

  function reportGlError(error: string | null) {
    glError = error;
    if (error) void ipc.logJsError(`viewer: ${error}`).catch(() => {});
  }

  onMount(() => {
    const resize = () => {
      const ratio = window.devicePixelRatio || 1;
      // On a display with another ratio the scan keeps its size to the eye.
      if (ratio !== dpr) zoom = clampZoom((zoom * ratio) / dpr);
      dpr = ratio;
      canvas.width = canvas.clientWidth * dpr;
      canvas.height = canvas.clientHeight * dpr;
      requestFrame();
    };
    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(canvas);
    const stopWatching = watchPixelRatio(window, resize);
    startRenderer();
    zoom = fitZoom(info.levels[0], info.orientation, canvas.width, canvas.height);
    requestFrame();
    // The Viewer only exists in the DOM while `info` is set (App gates it
    // behind `{#if info}`), so mount time is exactly the null->set
    // transition of a fresh open or roll swap -- never a frame-to-frame
    // navigation within an already-open roll, since those reuse this same
    // persistent instance. Focus here, once, so that the keyboard starts at
    // the image.
    canvas.focus();
    rafId = requestAnimationFrame(frame);
    return () => {
      // The Viewer unmounts on mode switches (roll opened, everything
      // closed). Without stopping the render loop and dropping the GL
      // context, each unmount leaks a WebGL context and an orphaned rAF
      // loop -- WebKit caps live contexts near 16, then crashes.
      running = false;
      cancelAnimationFrame(rafId);
      ro.disconnect();
      stopWatching();
      renderer?.dispose();
      renderer = undefined;
    };
  });
</script>

<div class="viewer-canvas-wrap">
  <!-- svelte-ignore a11y_no_interactive_element_to_noninteractive_role --
       "application" is the role for an area with its own keyboard handling:
       it makes a screen reader pass the keys on, which is what this canvas
       needs. Svelte counts it as non-interactive because ARIA files it under
       document structure. -->
  <canvas
    bind:this={canvas}
    role="application"
    aria-label="Scan. Press question mark for the keyboard shortcuts."
    tabindex="0"
    class={{
      brushing: brushMode !== "off" && !showHealed,
      selecting: regionMode,
      "over-mark": overMark && brushMode === "off" && !regionMode,
      "focus-area": true,
    }}
    onwheel={onWheel}
    onpointerdown={(e) => {
      canvas.setPointerCapture(e.pointerId);
      if (brushMode !== "off") {
        // Compute from the event directly rather than trusting cursorX/Y: a
        // pointerdown with no preceding pointermove over the canvas (the very
        // first click) would otherwise start the stroke at their stale (0,0)
        // init value instead of the actual click position.
        const [ix, iy] = pointInImage(e);
        cursorX = ix;
        cursorY = iy;
        painting = true;
        livePoints = [[ix, iy]];
        requestFrame();
        return;
      }
      if (regionMode || e.shiftKey) {
        show("marks");
        regionStart = pointInImage(e);
        region = null;
        current = -1;
        requestFrame();
        return;
      }
      dragging = true;
      pressedAt = [e.offsetX, e.offsetY];
    }}
    onpointerup={() => {
      if (pressedAt) clickAt([pressedAt[0] * dpr, pressedAt[1] * dpr]);
      pressedAt = null;
      dragging = false;
      regionStart = null;
      if (painting) {
        painting = false;
        commitStroke(livePoints);
        livePoints = [];
        requestFrame();
      }
    }}
    onpointercancel={() => {
      pressedAt = null;
      dragging = false;
      regionStart = null;
      painting = false;
      livePoints = [];
    }}
    onpointermove={onPointerMove}
  ></canvas>
  <div class="focus-line"></div>
  {#if glError}
    <div role="alert" class="gl-error">
      <p>The image cannot be shown: {glError}</p>
      <button
        class="btn"
        onclick={() => {
          startRenderer();
          if (!glError) canvas.focus();
        }}>Try again</button
      >
    </div>
  {/if}
  {#if wipeActive}
    <div
      class="divider"
      role="slider"
      tabindex="0"
      aria-label="Compare divider"
      aria-orientation="horizontal"
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={wipePercent}
      aria-valuetext={`${wipePercent}% before, ${100 - wipePercent}% after cleaning`}
      style:left={`${wipeT * 100}%`}
      onwheel={onWheel}
      onpointerdown={(e) => {
        e.currentTarget.setPointerCapture(e.pointerId);
        wipeDragging = true;
      }}
      onpointermove={(e) => {
        if (!wipeDragging) return;
        const { left, width } = canvas.getBoundingClientRect();
        moveDivider((e.clientX - left) / width);
      }}
      onpointerup={() => (wipeDragging = false)}
      onpointercancel={() => (wipeDragging = false)}
      onkeydown={onDividerKey}
    ></div>
  {/if}
  {#if !glError}
    <div class="palette zoom-palette">
      <button class="btn" title="Zoom out (-)" aria-label="Zoom out" onclick={zoomOut}>&minus;</button>
      <span class="zoom-readout">{Math.round(zoom * 100)}%</span>
      <button class="btn" title="Zoom in (+)" aria-label="Zoom in" onclick={zoomIn}>+</button>
      <button class="btn" title="Fit (0)" aria-label="Fit to window" onclick={zoomFit}>Fit</button>
      <button class="btn" title="100% (1)" aria-label="Actual size" onclick={zoomActual}>1:1</button>
    </div>
  {/if}
</div>

<style>
  .viewer-canvas-wrap {
    position: relative;
    overflow: hidden; /* the divider sticks out at either end */
    width: 100%;
    height: 100%;
  }
  canvas {
    width: 100%;
    height: 100%;
    display: block;
    background: var(--surround);
    touch-action: none;
    cursor: grab;
  }
  canvas.brushing {
    cursor: none;
  }
  canvas.selecting {
    cursor: crosshair;
  }
  canvas.over-mark {
    cursor: pointer;
  }
  /* The line itself is drawn with the image; this is what takes hold of it. */
  .divider {
    position: absolute;
    top: 0;
    bottom: 0;
    width: 24px;
    margin-left: -12px;
    cursor: ew-resize;
    touch-action: none;
  }
  .divider::after {
    content: "";
    position: absolute;
    top: 50%;
    left: 8px;
    width: 8px;
    height: 40px;
    margin-top: -20px;
    border-radius: var(--radius-1);
    background: var(--text-1);
    border: 1px solid var(--bg-0);
  }
  .divider:focus-visible {
    outline: 3px solid var(--focus);
    outline-offset: -3px;
  }
  .palette {
    position: absolute;
    bottom: var(--space-3);
    display: flex;
    align-items: center;
    gap: var(--space-1);
    padding: var(--space-1);
    background: var(--bg-1);
    border: 1px solid var(--border);
    border-radius: var(--radius-1);
  }
  .zoom-palette {
    right: var(--space-3);
  }
  .zoom-readout {
    min-width: 4ch;
    text-align: center;
    font-size: var(--text-sm);
    color: var(--text-2);
    font-variant-numeric: tabular-nums;
  }
  .gl-error {
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    padding: var(--space-4);
    background: var(--bg-1);
    color: var(--err);
  }
  .gl-error p {
    margin: 0 0 var(--space-3) 0;
    overflow-wrap: anywhere;
  }

  /* Inside the frame of .focus-area, which a light picture would swallow. */
  .focus-line {
    display: none;
    position: absolute;
    inset: 2px;
    border: 1px solid var(--bg-0);
    pointer-events: none;
  }
  :global(:root[data-keyboard]) canvas:focus + .focus-line {
    display: block;
  }
</style>
