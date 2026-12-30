<script lang="ts">
  import { onMount, untrack } from "svelte";
  import Icon from "./Icon.svelte";
  import { ipc, type Bbox, type ImageInfo, type Mark, type MarkFilter, type MarkList } from "./ipc";
  import { describeMark, describeRegion, MAX_LISTED, sameFilter } from "./marks";
  import { groupMarks, GROUP_RADIUS, RING_RADIUS } from "./rings";
  import { fitZoom, visibleTiles, ringsFor, wheelZoomFactor, TILE } from "./viewport";
  import { TileRenderer, type StrokeSegment } from "./renderer";
  import { healedTilePath, originalTilePath, probTilePath, type TileRevs } from "./tilerevs";
  import {
    screenToImage,
    stepRadius,
    pushStroke,
    chunkPoints,
    MAX_POINTS_PER_STROKE,
    MAX_STROKES,
    type StrokeData,
  } from "./brush";
  import { watchPixelRatio } from "./pixelratio";
  import { eraseBoxes, isInside, nextCurrentAfterRemoval, withoutErased } from "./detections";

  interface Overlay extends MarkFilter {
    enabled: boolean;
  }

  let {
    info,
    overlay,
    detected,
    revs,
    onRequestDetect,
    onRequestHeal,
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
    onRequestDetect: () => void;
    onRequestHeal: () => void;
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
  let dragging = false;
  let needsFrame = true;
  let running = true;
  let rafId = 0;

  let detections: Mark[] = $state.raw([]);
  // Of all marks, of which `detections` lists the most prominent.
  let detectedTotal = $state(0);
  /** The marks with a ring: live detections once a detect has run (even when
   * empty -- raising the threshold to zero components must not resurrect
   * stale boxes), otherwise the bboxes the roll scan stored; either way
   * without the ones the operator removed. The largest and surest come first,
   * which is the order z goes through them. */
  const listed: (Partial<Mark> & { bbox: Bbox })[] = $derived(
    detected ? detections : (bboxes ?? []).map((bbox) => ({ bbox })),
  );
  const shown = $derived(withoutErased(listed, strokes));
  // Index into `shown` of the mark z and shift-z selected; -1 for none.
  let current = $state(-1);
  const selected = $derived(shown[current]);

  // The area selected for removing the marks in it, in image px.
  let region: Bbox | null = $state.raw(null);
  // On: a plain drag selects an area. Shift-drag does so at any time.
  let regionMode = $state(false);
  // Where the drag that is selecting an area began.
  let regionStart: [number, number] | null = null;
  const inRegion = $derived(region ? shown.filter((m) => isInside(m.bbox, region!)) : []);
  /** What delete would remove now. */
  const removable = $derived(region ? inRegion : selected ? [selected] : []);

  const plainRings = $derived(
    groupMarks(
      shown.filter((m) => m !== selected && !(region && isInside(m.bbox, region))).map((m) => m.bbox),
      zoom,
    ),
  );
  let showHealed = $state(false);
  // Wipe compare (c): a draggable vertical divider, original left, healed
  // right. Exclusive with the brush (entering either exits the other) and
  // with the SPACE wholesale toggle (space exits wipe). `wipeT` is the
  // divider position as a fraction of canvas width.
  let wipeActive = $state(false);
  let wipeT = $state(0.5);
  // $state: the `wipe-grab` class binding reads it reactively (unlike
  // `dragging`/`painting`, which only gate imperative handlers).
  let wipeDragging = $state(false);
  // True while the pointer hovers within grab range of the divider (and not
  // dragging), so the canvas can show the ew-resize cursor -- the "you can
  // grab this" affordance the plain divider line alone doesn't give.
  let wipeHover = $state(false);
  /** Grab tolerance around the divider, canvas px. */
  const WIPE_GRAB = 8;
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

  // Exposed to App (via bind:this) for its status line. Svelte 5 disallows
  // exporting a $derived value directly from a component; a getter function
  // is the supported instance-API shape, so App reads it each render.
  export function brushStatus(): string | null {
    if (brushMode === "off") return null;
    return `${brushMode === "paint" ? "brush" : "erase"} ${Math.round(brushRadius)}px`;
  }

  /** The selected mark in words, for App's status line like the above. */
  export function selectionStatus(): string | null {
    if (region) return describeRegion(inRegion.length);
    return selected ? describeMark(current, shown.length, selected) : null;
  }

  /** Shows the healed frame, as space does. */
  export function showHeal() {
    if (!healedAvailable) return;
    wipeActive = false;
    showHealed = true;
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
    detections = [];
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
      zoom = fitZoom(info.levels[0], canvas.width, canvas.height);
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
    const { id } = info;
    let list: MarkList | null = null;
    try {
      list = await ipc.components(id, filter);
    } catch {
      // no detection run yet; leave detections empty until `detect` succeeds
    }
    if (info.id !== id) return; // another frame's marks
    refreshPending = false;
    if (list) setDetections(list, filter);
    else {
      detections = [];
      current = -1;
      requestFrame();
    }
  }

  /** Feeds detections the caller already fetched (the activation probe's own
   * `components` call) straight into the viewer, instead of App awaiting a
   * second `refreshDetections` call that would re-invoke `components` with
   * the identical arguments. Same net effect as `refreshDetections` on
   * success -- detections replace, cycling resets,
   * a redraw is requested -- minus the invoke. `filter` records as
   * `lastFetched` so the slider $effect below recognizes these
   * detections are already current for that filter and, when the caller
   * flips `detected` right after this call, does not schedule a redundant
   * debounced refetch. */
  export function setDetections(list: MarkList, filter: MarkFilter) {
    detections = list.marks;
    detectedTotal = list.total;
    current = -1;
    lastFetched = filter;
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
    zoom = Math.min(1, fitZoom(withMargin, canvas.width, canvas.height));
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
    if (detected && !(lastFetched && sameFilter(filter, lastFetched))) {
      refreshPending = true;
      refreshTimer = setTimeout(() => {
        refreshDetections(filter);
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

  const STROKE_LIMIT = "stroke limit reached for this frame; undo or heal to continue";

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

  /** Removes the marks in the selected area, or the selected mark: one erase
   * stroke over all of them, which `shown` then leaves out. */
  function removeSelected() {
    if (removable.length === 0) return;
    if (strokes.length >= MAX_STROKES) {
      onBrushLimit?.(STROKE_LIMIT);
      return;
    }
    const boxes = removable.map((mark) => mark.bbox);
    // With more marks than the list holds, the area has some without a ring.
    const unlisted = detected ? detectedTotal > listed.length : listed.length >= MAX_LISTED;
    if (region && unlisted) boxes.push(region);
    const next = pushStroke(strokes, redoStrokes, eraseBoxes(boxes));
    const removed = region ? -1 : current;
    onStrokesChange?.(next.strokes, next.redo);
    region = null;
    current = removed === -1 ? -1 : nextCurrentAfterRemoval(removed, shown.length);
    requestFrame();
  }

  function toggleRegionMode() {
    regionMode = !regionMode;
    if (regionMode) brushMode = "off";
    else region = null;
    requestFrame();
  }

  /** The keyboard's way to select an area: the part of the image in view. */
  function selectView() {
    const [halfW, halfH] = [canvas.width / 2 / zoom, canvas.height / 2 / zoom];
    region = [centerX - halfW, centerY - halfH, centerX + halfW, centerY + halfH];
    current = -1;
    requestFrame();
  }

  function pointInImage(e: PointerEvent): [number, number] {
    const dpr = window.devicePixelRatio || 1;
    const [x, y] = [e.offsetX * dpr, e.offsetY * dpr];
    return screenToImage(x, y, zoom, centerX, centerY, canvas.width, canvas.height);
  }

  /** Image-space stroke -> screen-space capsule segments for drawStrokes(). */
  function strokeSegments(list: StrokeData[]): StrokeSegment[] {
    const segs: StrokeSegment[] = [];
    const toScreen = (p: [number, number]): [number, number] => [
      (p[0] - centerX) * zoom + canvas.width / 2,
      (p[1] - centerY) * zoom + canvas.height / 2,
    ];
    for (const s of list) {
      if (s.boxes) {
        // The renderer draws lines with round ends; as thick as the box is
        // narrow, one covers it but for the corners.
        for (let i = 0; i + 1 < s.points.length; i += 2) {
          const [[x0, y0], [x1, y1]] = [s.points[i], s.points[i + 1]].map(toScreen);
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
    return visibleTiles(info.levels, zoom, centerX, centerY, canvas.width, canvas.height).map(
      (t) => {
        const l = info.levels[t.level];
        const tileW = Math.min(l.width - t.tx * TILE, TILE);
        const tileH = Math.min(l.height - t.ty * TILE, TILE);
        return {
          path: healed
            ? healedTilePath(info.id, revs, t.level, t.tx, t.ty)
            : originalTilePath(info.id, t.level, t.tx, t.ty),
          probPath: probTilePath(info.id, revs, t.level, t.tx, t.ty),
          screenX: t.screenX,
          screenY: t.screenY,
          screenW: t.screenW,
          screenH: t.screenH,
          tileW,
          tileH,
        };
      },
    );
  }

  function frame() {
    if (!running) return; // stopped on unmount; do not re-arm the rAF loop
    if (renderer && needsFrame) {
      needsFrame = false;
      if (wipeActive) {
        // Original left of the divider, healed right; each pass clears and
        // draws only its own scissored band, then a thin line marks the
        // divider itself.
        const divider = Math.round(canvas.width * wipeT);
        renderer.draw(tilePaths(false), canvas.width, canvas.height, overlay, {
          x0: 0,
          x1: divider,
        });
        renderer.draw(tilePaths(true), canvas.width, canvas.height, overlay, {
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
        renderer.draw(tilePaths(), canvas.width, canvas.height, overlay);
      }
      // Rings mark defects; they follow the overlay toggle (m) at every zoom
      // rather than vanishing above 50% zoom -- the operator twice reported
      // the old zoom cutoff as a bug.
      if (overlay.enabled) {
        // Dimmed while a slider refetch is in flight, for both colors
        // below, so the operator can see the drawn circles are stale rather
        // than trusting them at full strength.
        const alpha = refreshPending ? 0.35 : 1.0;
        const project = (boxes: Bbox[], minR: number) =>
          ringsFor(boxes, zoom, centerX, centerY, canvas.width, canvas.height, minR);
        const { single, groups } = plainRings;
        const rings = [
          ...project(single, RING_RADIUS),
          ...project(groups, RING_RADIUS),
          ...project(groups, GROUP_RADIUS),
        ];
        // --detect red; app.css token is the CSS-side mirror.
        renderer.drawRings(rings, [1.0, 0.05, 0.05, alpha], canvas.width, canvas.height);
        // What delete would remove is amber, so the operator can see it
        // before pressing: mirrors --accent (app.css) and the paint-stroke
        // amber used for brush strokes below. A few px larger than the plain
        // ring, so that the highlight is visible even where it sits right
        // beside a red one.
        const amber = project(removable.map((m) => m.bbox), RING_RADIUS);
        renderer.drawRings(
          amber.map((ring) => ({ ...ring, r: ring.r + 4 })),
          [1.0, 0.72, 0.24, alpha],
          canvas.width,
          canvas.height,
        );
      }
      if (region) {
        const toScreen = (x: number, y: number) => ({
          x: (x - centerX) * zoom + canvas.width / 2,
          y: (y - centerY) * zoom + canvas.height / 2,
        });
        const a = toScreen(region[0], region[1]);
        const b = toScreen(region[2], region[3]);
        const edges = [
          [a.x, a.y, b.x, a.y],
          [b.x, a.y, b.x, b.y],
          [b.x, b.y, a.x, b.y],
          [a.x, b.y, a.x, a.y],
        ].map(([ax, ay, bx, by]) => ({ ax, ay, bx, by, r: 1 }));
        // White on a dark line, to be seen on any picture.
        for (const [grow, color] of [
          [1.5, [0, 0, 0, 0.6]],
          [0, [1, 1, 1, 0.9]],
        ] as [number, [number, number, number, number]][]) {
          const lines = edges.map((edge) => ({ ...edge, r: edge.r + grow }));
          renderer.drawStrokes(lines, color, canvas.width, canvas.height);
        }
      }
      // Strokes are edit state, not a detector overlay: they stay visible
      // regardless of the `m` tint toggle. The in-progress stroke (not yet
      // committed to `strokes`) is appended so painting gives live feedback.
      // The healed "after" view is the exception: strokes annotate the
      // BEFORE state and sit exactly over the healed pixels the operator is
      // trying to inspect, so the space toggle shows the result unobscured.
      // Same rule for the wipe: its whole point is inspecting the healed
      // side, and strokes painted across the divider would obscure it.
      if (!showHealed && !wipeActive) {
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
        if (brushMode !== "off") {
          const cx = (cursorX - centerX) * zoom + canvas.width / 2;
          const cy = (cursorY - centerY) * zoom + canvas.height / 2;
          renderer.drawRings(
            [{ x: cx, y: cy, r: brushRadius * zoom }],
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
    const next = clampZoom(zoom * factor);
    // keep the image point under (sx, sy) stationary
    const ix = centerX + (sx - canvas.width / 2) / zoom;
    const iy = centerY + (sy - canvas.height / 2) / zoom;
    zoom = next;
    centerX = ix - (sx - canvas.width / 2) / zoom;
    centerY = iy - (sy - canvas.height / 2) / zoom;
    clampCenter();
    requestFrame();
  }

  function zoomFit() {
    zoom = fitZoom(info.levels[0], canvas.width, canvas.height);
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
    // Brushing annotates the BEFORE state; the wipe shows the AFTER. They
    // can't both own the canvas, so turning the brush on drops the wipe.
    if (wipeActive) wipeActive = false;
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

  /** Toggles the defect overlay tint. Mutates the `overlay` prop in place --
   * it's a $state object owned by App, and this is the same mutation path
   * the m key has always used, so App's reactivity picks it up the same way. */
  function toggleOverlay() {
    overlay.enabled = !overlay.enabled;
    requestFrame();
  }

  function onWheel(e: WheelEvent) {
    e.preventDefault();
    zoomAt(wheelZoomFactor(e.deltaY, e.ctrlKey), e.offsetX * dpr, e.offsetY * dpr);
  }

  function onPointerMove(e: PointerEvent) {
    if (wipeDragging) {
      // Clamped a hair inside the edges so the divider can always be
      // grabbed again -- at exactly 0 or 1 half its grab zone is offscreen.
      wipeT = Math.min(0.99, Math.max(0.01, (e.offsetX * dpr) / canvas.width));
      requestFrame();
      return;
    }
    // Cursor affordance: only meaningful when the wipe is on and the brush
    // isn't (the brush owns the cursor via its own class).
    if (wipeActive && brushMode === "off") {
      wipeHover = Math.abs(e.offsetX * dpr - canvas.width * wipeT) <= WIPE_GRAB * dpr;
    } else if (wipeHover) {
      wipeHover = false;
    }
    if (brushMode !== "off") {
      const [ix, iy] = screenToImage(
        e.offsetX * dpr,
        e.offsetY * dpr,
        zoom,
        centerX,
        centerY,
        canvas.width,
        canvas.height,
      );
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
      const [x, y] = pointInImage(e);
      const [sx, sy] = regionStart;
      region = [Math.min(sx, x), Math.min(sy, y), Math.max(sx, x), Math.max(sy, y)];
      requestFrame();
      return;
    }
    if (!dragging) return;
    // e.movementX/Y are CSS px but zoom relates image px to device px
    // (canvas.width is device px, see resize()), so convert to device px
    // here too or panning under-shoots by 1/dpr on HiDPI displays.
    centerX -= (e.movementX * dpr) / zoom;
    centerY -= (e.movementY * dpr) / zoom;
    clampCenter();
    requestFrame();
  }

  function onKey(e: KeyboardEvent) {
    if (e.key === "d") {
      e.preventDefault();
      onRequestDetect();
      return;
    } else if (e.key === "m") {
      e.preventDefault();
      toggleOverlay();
      return;
    // Plain z/Z only: with cmd/ctrl held this must fall through untouched so
    // the event bubbles to App's window-level undo/redo handler instead of
    // cycling detections and undoing a stroke on the same keypress.
    } else if ((e.key === "z" || e.key === "Z") && !e.metaKey && !e.ctrlKey) {
      e.preventDefault();
      cycleDetection(e.key === "z" ? 1 : -1);
      return;
    // Never while brushing: Delete has no meaning there, but removing marks
    // out from under an in-progress stroke would surprise the operator more
    // than doing nothing.
    } else if ((e.key === "Delete" || e.key === "Backspace") && removable.length > 0 && brushMode === "off") {
      e.preventDefault();
      removeSelected();
      return;
    } else if (e.key === "r") {
      e.preventDefault();
      toggleRegionMode();
      return;
    } else if (e.key === "Enter" && regionMode) {
      e.preventDefault();
      selectView();
      return;
    } else if (e.key === "Escape" && region) {
      e.preventDefault();
      region = null;
      requestFrame();
      return;
    } else if (e.key === "Escape" && regionMode) {
      e.preventDefault();
      toggleRegionMode();
      return;
    } else if (e.key === "h") {
      e.preventDefault();
      onRequestHeal();
      return;
    } else if (e.key === " ") {
      if (healedAvailable) {
        e.preventDefault();
        if (wipeActive) {
          // Space is the wholesale toggle; leaving the wipe first keeps the
          // two compare modes from stacking confusingly.
          wipeActive = false;
          showHealed = false;
        } else {
          showHealed = !showHealed;
        }
        requestFrame();
      }
      return;
    } else if (e.key === "c") {
      if (healedAvailable) {
        e.preventDefault();
        toggleWipe();
      }
      return;
    } else if (e.key === "b" || e.key === "e") {
      e.preventDefault();
      toggleBrush(e.key === "b" ? "paint" : "erase");
      return;
    } else if (e.key === "Escape" && brushMode !== "off") {
      e.preventDefault();
      brushMode = "off";
      requestFrame();
      return;
    } else if ((e.key === "[" || e.key === "]") && brushMode !== "off") {
      e.preventDefault();
      brushRadius = stepRadius(brushRadius, e.key === "]" ? 1 : -1);
      requestFrame();
      return;
    } else if (brushMode !== "off" && e.key.startsWith("Arrow")) {
      e.preventDefault();
      const step = (e.shiftKey ? 64 : 16) / zoom;
      if (e.key === "ArrowLeft") cursorX -= step;
      else if (e.key === "ArrowRight") cursorX += step;
      else if (e.key === "ArrowUp") cursorY -= step;
      else if (e.key === "ArrowDown") cursorY += step;
      requestFrame();
      return;
    } else if (brushMode !== "off" && e.key === "Enter") {
      e.preventDefault();
      commitStroke([[cursorX, cursorY]]);
      return;
    }
    const pan = 64 / zoom;
    if (e.key === "ArrowLeft") centerX -= pan;
    else if (e.key === "ArrowRight") centerX += pan;
    else if (e.key === "ArrowUp") centerY -= pan;
    else if (e.key === "ArrowDown") centerY += pan;
    else if (e.key === "+" || e.key === "=") zoomAt(1.25, canvas.width / 2, canvas.height / 2);
    else if (e.key === "-") zoomAt(1 / 1.25, canvas.width / 2, canvas.height / 2);
    else if (e.key === "0") {
      zoomFit();
    } else if (e.key === "1") zoomActual();
    else return;
    e.preventDefault();
    clampCenter();
    requestFrame();
  }

  let glError: string | null = $state(null);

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
    try {
      renderer = new TileRenderer(canvas);
    } catch (e) {
      // A mount-time throw would silently break this component AND freeze
      // sibling template updates; fail visibly instead. The global error
      // hook in main.ts additionally forwards this to the dev terminal.
      glError = String(e);
      throw e;
    }
    renderer.onTileLoaded = requestFrame;
    zoom = fitZoom(info.levels[0], canvas.width, canvas.height);
    requestFrame();
    // The Viewer only exists in the DOM while `info` is set (App gates it
    // behind `{#if info}`), so mount time is exactly the null->set
    // transition of a fresh open or roll swap -- never a frame-to-frame
    // navigation within an already-open roll, since those reuse this same
    // persistent instance. Focus here, once, so d/h/space/arrows/+/-/0/1
    // work immediately without an initial click.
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

{#if glError}
  <p role="alert" class="gl-error">Viewer failed to start: {glError}</p>
{/if}
<div class="viewer-canvas-wrap">
  <!-- svelte-ignore a11y_no_interactive_element_to_noninteractive_role --
       "application" is the role for an area with its own keyboard handling:
       it makes a screen reader pass the keys on, which is what this canvas
       needs. Svelte counts it as non-interactive because ARIA files it under
       document structure. -->
  <canvas
    bind:this={canvas}
    role="application"
    aria-label="Scan viewer: arrows pan, plus and minus zoom, 0 fits, 1 is 100%, d detects, m toggles overlay, z and shift-z cycle defects, r selects an area, delete or backspace removes the selected defect or all in the area, h heals, space toggles before and after, c toggles the wipe compare and its divider drags, b paints, e erases, bracket keys size the brush, arrows nudge it and enter stamps while brushing, cmd-z undoes, escape exits, shift-cmd-z redoes"
    tabindex="0"
    class={{
      brushing: brushMode !== "off" && !showHealed,
      selecting: regionMode,
      "wipe-grab": (wipeHover || wipeDragging) && brushMode === "off",
    }}
    onwheel={onWheel}
    onpointerdown={(e) => {
      canvas.setPointerCapture(e.pointerId);
      if (wipeActive) {
        const x = e.offsetX * dpr;
        // Grabbing at or near the divider drags it; anywhere else keeps the
        // normal pan, so the wipe never steals navigation.
        if (Math.abs(x - canvas.width * wipeT) <= WIPE_GRAB * dpr) {
          wipeDragging = true;
          return;
        }
      }
      if (brushMode !== "off") {
        // Compute from the event directly rather than trusting cursorX/Y: a
        // pointerdown with no preceding pointermove over the canvas (the very
        // first click) would otherwise start the stroke at their stale (0,0)
        // init value instead of the actual click position.
        const [ix, iy] = screenToImage(
          e.offsetX * dpr,
          e.offsetY * dpr,
          zoom,
          centerX,
          centerY,
          canvas.width,
          canvas.height,
        );
        cursorX = ix;
        cursorY = iy;
        painting = true;
        livePoints = [[ix, iy]];
        requestFrame();
        return;
      }
      if (regionMode || e.shiftKey) {
        regionStart = pointInImage(e);
        region = null;
        current = -1;
        requestFrame();
        return;
      }
      dragging = true;
    }}
    onpointerup={() => {
      dragging = false;
      regionStart = null;
      wipeDragging = false;
      if (painting) {
        painting = false;
        commitStroke(livePoints);
        livePoints = [];
        requestFrame();
      }
    }}
    onpointercancel={() => {
      dragging = false;
      regionStart = null;
      wipeDragging = false;
      painting = false;
      livePoints = [];
    }}
    onpointermove={onPointerMove}
    onkeydown={onKey}
  ></canvas>
  {#if !glError}
    <div class="palette tool-palette">
      <button
          class={["btn", { "btn-toggle-on": brushMode === "paint" }]}
          title="Paint mask (b)"
          aria-label="Paint mask"
          aria-pressed={brushMode === "paint"}
          onclick={() => {
            toggleBrush("paint");
            canvas.focus();
          }}><Icon name="paint" /> Paint</button
        >
        <button
          class={["btn", { "btn-toggle-on": brushMode === "erase" }]}
          title="Erase mask (e)"
          aria-label="Erase mask"
          aria-pressed={brushMode === "erase"}
          onclick={() => {
            toggleBrush("erase");
            canvas.focus();
          }}><Icon name="erase" /> Erase</button
        >
        <button
          class={["btn", { "btn-toggle-on": overlay.enabled }]}
          title="Overlay (m)"
          aria-label="Toggle defect overlay"
          aria-pressed={overlay.enabled}
          onclick={() => {
            toggleOverlay();
            canvas.focus();
          }}><Icon name="overlay" /> Overlay</button
        >
        <button
          class={["btn", { "btn-toggle-on": wipeActive }]}
          title="Compare healed with a draggable wipe (c)"
          aria-label="Compare healed with a wipe"
          aria-pressed={wipeActive}
          disabled={!healedAvailable}
          onclick={() => {
            toggleWipe();
            canvas.focus();
          }}><Icon name="compare" /> Compare</button
        >
        <button
          class={["btn", { "btn-toggle-on": regionMode }]}
          title="Select an area and remove all marks in it (r, or shift-drag)"
          aria-pressed={regionMode}
          onclick={() => {
            toggleRegionMode();
            canvas.focus();
          }}><Icon name="select" /> Area</button
        >
        {#if removable.length > 0}
          <button
            class="btn"
            title="They will not be healed; cmd-z brings them back (delete)"
            onclick={() => {
              removeSelected();
              canvas.focus();
            }}
            >Remove {removable.length === 1
              ? "mark"
              : `${removable.length.toLocaleString("en")} marks`}</button
          >
        {/if}
        {#if brushMode !== "off"}
          <span class="radius-readout">{brushRadius}px</span>
        {/if}
    </div>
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
  canvas.wipe-grab {
    cursor: ew-resize;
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
  .tool-palette {
    left: var(--space-3);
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
  .radius-readout {
    min-width: 5ch;
    text-align: center;
    font-size: var(--text-sm);
    color: var(--text-2);
    font-variant-numeric: tabular-nums;
  }
  .gl-error {
    color: var(--err);
    padding: var(--space-4);
    margin: 0;
  }

  canvas:focus-visible {
    outline: 3px solid var(--focus);
    outline-offset: -3px;
  }
</style>
