import type { MarkPlace } from "./ipc";

export const TILE = 512;

export interface Level {
  width: number;
  height: number;
}

export type Point = [number, number];

/** How a scan has to be turned to be upright, numbered as in EXIF; 1 is not
 * at all. Only the view turns: strokes, marks and exports all keep to the
 * pixels as they are stored. */
export type Orientation = 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8;

/** What the canvas shows: which part of the image, how large, which way up. */
export interface View {
  orientation: Orientation;
  /** Canvas px per image px. */
  zoom: number;
  /** The image point in the middle of the canvas. */
  centerX: number;
  centerY: number;
  canvasW: number;
  canvasH: number;
}

/** Per orientation, where one step right and one step down in the stored
 * image lead on the upright one: [right x, right y, down x, down y]. */
const TURNS: Record<Orientation, [number, number, number, number]> = {
  1: [1, 0, 0, 1],
  2: [-1, 0, 0, 1],
  3: [-1, 0, 0, -1],
  4: [1, 0, 0, -1],
  5: [0, 1, 1, 0],
  6: [0, 1, -1, 0],
  7: [0, -1, -1, 0],
  8: [0, -1, 1, 0],
};

/** A step in the stored image as a step on the upright one. */
export function toDisplay(orientation: Orientation, [x, y]: Point): Point {
  const [rightX, rightY, downX, downY] = TURNS[orientation];
  return [x * rightX + y * downX, x * rightY + y * downY];
}

/** The way back. */
export function toImage(orientation: Orientation, [x, y]: Point): Point {
  const [rightX, rightY, downX, downY] = TURNS[orientation];
  return [x * rightX + y * rightY, x * downX + y * downY];
}

/** Where an image point is on the canvas. */
export function imageToScreen(view: View, [x, y]: Point): Point {
  const [dx, dy] = toDisplay(view.orientation, [x - view.centerX, y - view.centerY]);
  return [dx * view.zoom + view.canvasW / 2, dy * view.zoom + view.canvasH / 2];
}

/** The image point at a place on the canvas. */
export function screenToImage(view: View, [x, y]: Point): Point {
  const [dx, dy] = toImage(view.orientation, [x - view.canvasW / 2, y - view.canvasH / 2]);
  return [view.centerX + dx / view.zoom, view.centerY + dy / view.zoom];
}

/** The box with two opposite corners in any order. Turning a box by quarters
 * keeps its sides straight, but not which corner is the first. */
export function boxOf([ax, ay]: Point, [bx, by]: Point): [number, number, number, number] {
  return [Math.min(ax, bx), Math.min(ay, by), Math.max(ax, bx), Math.max(ay, by)];
}

/** The part of the image the canvas covers, which may stick out of it. */
export function imageInView(view: View): [number, number, number, number] {
  return boxOf(screenToImage(view, [0, 0]), screenToImage(view, [view.canvasW, view.canvasH]));
}

export interface TileRef {
  level: number;
  tx: number;
  ty: number;
  /** In px of its level; less than TILE at the far edges. */
  width: number;
  height: number;
  /** Where the corners of the stored tile are on the canvas: top left, top
   * right, bottom left, bottom right. */
  corners: [Point, Point, Point, Point];
}

/** Level i covers 2^i image px per own px. */
export function pickLevel(levels: Level[], zoom: number): number {
  const ideal = Math.floor(-Math.log2(Math.max(zoom, 1e-6)));
  return Math.min(Math.max(ideal, 0), levels.length - 1);
}

/** The zoom at which a stretch of the image, given as stored, just fits. */
export function fitZoom(
  { width, height }: Level,
  orientation: Orientation,
  canvasW: number,
  canvasH: number,
): number {
  const [w, h] = toDisplay(orientation, [width, height]).map(Math.abs);
  return Math.min(canvasW / w, canvasH / h);
}

const WHEEL_ZOOM_CLAMP = 1.35;
// A detented mouse wheel notch reports deltaY = +/-120; size k so that
// exactly hits the clamp, i.e. exp(120 * k) == WHEEL_ZOOM_CLAMP.
const WHEEL_ZOOM_K = Math.log(WHEEL_ZOOM_CLAMP) / 120;
const WHEEL_ZOOM_K_CTRL = WHEEL_ZOOM_K * 5;

/**
 * Multiplicative zoom factor for one wheel event. Trackpads emit streams
 * of small-delta events, so a fixed per-event factor (the old 1.15) races
 * away; scaling with delta magnitude keeps trackpads gentle while a
 * detented mouse wheel still moves a full clamped step per notch. Pinch
 * arrives as wheel-with-ctrlKey in WKWebView and needs a stronger
 * response to feel 1:1 with the gesture.
 */
export function wheelZoomFactor(deltaY: number, ctrlKey: boolean): number {
  const k = ctrlKey ? WHEEL_ZOOM_K_CTRL : WHEEL_ZOOM_K;
  const factor = Math.exp(-deltaY * k);
  return Math.min(Math.max(factor, 1 / WHEEL_ZOOM_CLAMP), WHEEL_ZOOM_CLAMP);
}

function tilesForLevel(levels: Level[], level: number, view: View, ring: number): TileRef[] {
  const l = levels[level];
  const scale = 2 ** level; // level px -> level-0 px
  const [x0, y0, x1, y1] = imageInView(view).map((v) => v / scale / TILE);
  const gridX = Math.ceil(l.width / TILE);
  const gridY = Math.ceil(l.height / TILE);
  const tx0 = Math.max(Math.floor(x0) - ring, 0);
  const ty0 = Math.max(Math.floor(y0) - ring, 0);
  const tx1 = Math.min(Math.ceil(x1) + ring, gridX);
  const ty1 = Math.min(Math.ceil(y1) + ring, gridY);
  const out: TileRef[] = [];
  for (let ty = ty0; ty < ty1; ty++) {
    for (let tx = tx0; tx < tx1; tx++) {
      const [left, top] = [tx * TILE, ty * TILE];
      const width = Math.min(l.width - left, TILE);
      const height = Math.min(l.height - top, TILE);
      const at = (x: number, y: number) => imageToScreen(view, [x * scale, y * scale]);
      out.push({
        level,
        tx,
        ty,
        width,
        height,
        corners: [
          at(left, top),
          at(left + width, top),
          at(left, top + height),
          at(left + width, top + height),
        ],
      });
    }
  }
  return out;
}

export interface Ring {
  x: number;
  y: number;
  r: number;
  /** A long ring goes around a line instead of a point: from its middle,
   * (x, y), this far to either end. */
  arm?: Point;
}

/** Projects one mark, in image pixels, to a screen-space ring.
 * Unfiltered -- the caller decides whether an offscreen ring is worth
 * drawing. */
export function ringForMark({ bbox, outline }: MarkPlace, view: View, minR: number): Ring {
  if (outline) {
    const [ax, ay] = imageToScreen(view, outline.from);
    const [bx, by] = imageToScreen(view, outline.to);
    return {
      x: (ax + bx) / 2,
      y: (ay + by) / 2,
      r: Math.max(outline.radius * view.zoom, minR),
      arm: [(bx - ax) / 2, (by - ay) / 2],
    };
  }
  const [x0, y0, x1, y1] = bbox;
  const [x, y] = imageToScreen(view, [(x0 + x1) / 2, (y0 + y1) / 2]);
  const extent = Math.max(x1 - x0, y1 - y0);
  return { x, y, r: Math.max((extent / 2) * view.zoom, minR) };
}

function ringOnscreen(ring: Ring, canvasW: number, canvasH: number): boolean {
  const [reachX, reachY] = (ring.arm ?? [0, 0]).map((length) => Math.abs(length) + ring.r);
  return (
    ring.x + reachX >= 0 &&
    ring.x - reachX <= canvasW &&
    ring.y + reachY >= 0 &&
    ring.y - reachY <= canvasH
  );
}

/** Maps marks to screen-space ring markers.
 * Filters out rings whose bounding circle doesn't intersect the canvas. */
export function ringsFor(marks: MarkPlace[], view: View, minR: number): Ring[] {
  return marks
    .map((mark) => ringForMark(mark, view, minR))
    .filter((ring) => ringOnscreen(ring, view.canvasW, view.canvasH));
}

/** Tiles to draw, coarse underlay first, then the sharp level, with a
 * one-tile prefetch ring on the sharp level. */
export function visibleTiles(levels: Level[], view: View): TileRef[] {
  const sharp = pickLevel(levels, view.zoom);
  const coarse = sharp + 1 < levels.length ? tilesForLevel(levels, sharp + 1, view, 0) : [];
  return [...coarse, ...tilesForLevel(levels, sharp, view, 1)];
}
