/** Pure helpers for removing detected marks. A removed mark is one an erase
 * stroke covers: the stroke is what keeps it from healing, what undo takes
 * back and what the sidecar remembers, so whether a mark is still there is
 * worked out from the strokes and never stored beside them. */

import type { StrokeData } from "./brush";
import { boxOf, type Point } from "./viewport";
import type { Bbox, MarkPlace, Outline } from "./ipc";

/** Healing reaches this many px beyond a detected mark; mirrors
 * HEAL_DILATE_RADIUS in app/src-tauri/src/heal_pipeline.rs. A mark is only
 * gone when that rim is erased too. */
const HEAL_REACH = 2;

/** Erased around a mark: the rim that would heal, and any soft edge. */
const ERASE_PAD = 4;

/** Bounds the work on strokes from a sidecar someone else wrote. */
const MAX_TESTS = 10_000_000;

/** Mirrors MAX_RADIUS in app/src-tauri/src/masks.rs. */
const MAX_LINE_RADIUS = 512;

/** What to erase for a long mark, if it leaves more of the picture alone than
 * the box around the mark does. */
function lineOver({ bbox: [x0, y0, x1, y1], outline }: MarkPlace): Outline | null {
  if (!outline) return null;
  const { from, to } = outline;
  const radius = outline.radius + ERASE_PAD;
  const length = Math.hypot(to[0] - from[0], to[1] - from[1]);
  const box = (x1 - x0 + 2 * ERASE_PAD) * (y1 - y0 + 2 * ERASE_PAD);
  const smaller = 2 * radius * length + Math.PI * radius ** 2 < box;
  return smaller && radius <= MAX_LINE_RADIUS ? { from, to, radius } : null;
}

/** One erase stroke over all of `marks`, so that one undo brings them back. */
export function eraseMarks(marks: MarkPlace[]): StrokeData {
  const lines = marks.map(lineOver);
  const stroke: StrokeData = {
    erase: true,
    radius: 1, // means nothing for boxes, but the backend checks it
    points: marks.flatMap(({ bbox: [x0, y0, x1, y1] }, i): [number, number][] => {
      const line = lines[i];
      if (line) return [line.from, line.to];
      return [
        [x0 - ERASE_PAD, y0 - ERASE_PAD],
        [x1 + ERASE_PAD, y1 + ERASE_PAD],
      ];
    }),
    boxes: true,
  };
  if (lines.some((line) => line)) stroke.radii = lines.map((line) => line?.radius ?? 0);
  return stroke;
}

interface Shape {
  bounds: Bbox;
  /** The ends of a line segment `radius` thick; a box fills its bounds. */
  line?: { ax: number; ay: number; bx: number; by: number; radius: number };
}

function lineShape([ax, ay]: Point, [bx, by]: Point, radius: number): Shape {
  const [x0, y0, x1, y1] = boxOf([ax, ay], [bx, by]);
  const bounds: Bbox = [x0 - radius, y0 - radius, x1 + radius, y1 + radius];
  return { bounds, line: { ax, ay, bx, by, radius } };
}

function shapesOf({ points, radius, boxes, radii }: StrokeData): Shape[] {
  if (boxes) {
    return points.flatMap((a, i) => {
      if (i % 2 !== 0 || i + 1 >= points.length) return [];
      const thick = radii?.[i / 2] ?? 0;
      const b = points[i + 1];
      return [thick > 0 ? lineShape(a, b, thick) : { bounds: boxOf(a, b) }];
    });
  }
  const starts = points.length === 1 ? points : points.slice(0, -1);
  return starts.map((a, i) => lineShape(a, points[i + 1] ?? a, radius));
}

/** Whether all points within `reach` of these four, and all between them, lie
 * in the shape. */
function covers({ bounds, line }: Shape, corners: Point[], reach: number): boolean {
  // First, as most strokes are nowhere near the mark, and plain numbers, as
  // this runs millions of times.
  for (const corner of corners) {
    const x = corner[0];
    const y = corner[1];
    if (x - reach < bounds[0] || y - reach < bounds[1]) return false;
    if (x + reach > bounds[2] || y + reach > bounds[3]) return false;
  }
  if (!line) return true;
  // A thick line is convex: with the outermost points, the rest is inside.
  const { ax, ay, bx, by, radius } = line;
  const [dx, dy] = [bx - ax, by - ay];
  const lengthSq = dx * dx + dy * dy;
  return corners.every(([x, y]) => {
    const along = lengthSq > 0 ? ((x - ax) * dx + (y - ay) * dy) / lengthSq : 0;
    const t = Math.min(Math.max(along, 0), 1);
    return Math.hypot(x - ax - t * dx, y - ay - t * dy) + reach <= radius;
  });
}

/** What of a mark would heal, as points and how far around them: its box, and
 * the outline of a long one. Each holds all of it. */
function healedParts({ bbox: [x0, y0, x1, y1], outline }: MarkPlace): [Point[], number][] {
  const [left, top, right, bottom] = [
    x0 - HEAL_REACH,
    y0 - HEAL_REACH,
    x1 + HEAL_REACH,
    y1 + HEAL_REACH,
  ];
  const box: Point[] = [
    [left, top],
    [right, top],
    [left, bottom],
    [right, bottom],
  ];
  if (!outline) return [[box, 0]];
  // Healing reaches as far in x and y at once.
  return [
    [box, 0],
    [[outline.from, outline.to], outline.radius + HEAL_REACH * Math.SQRT2],
  ];
}

/** The marks no erase stroke covers completely. One that is partly erased
 * still heals in part, so it stays. A quick answer, for one that disappears
 * as it is removed: only the backend knows a mark's own pixels, and whether
 * several strokes cover it together. */
export function withoutErased<M extends MarkPlace>(marks: M[], strokes: StrokeData[]): M[] {
  const shapes = strokes.filter((s) => s.erase).flatMap(shapesOf);
  if (shapes.length === 0 || marks.length === 0) return marks;
  const tested = shapes.slice(-Math.floor(MAX_TESTS / marks.length));
  return marks.filter((mark) => {
    const parts = healedParts(mark);
    return !tested.some((shape) => parts.some(([corners, reach]) => covers(shape, corners, reach)));
  });
}

/** Whether `strokes` starts with the strokes in `start`. */
export function startsWith(strokes: StrokeData[], start: StrokeData[]): boolean {
  return start.every((stroke, i) => stroke === strokes[i]);
}

/** Whether a mark's middle is in `region`: a mark on the edge belongs to one
 * side only. */
export function isInside([x0, y0, x1, y1]: Bbox, region: Bbox): boolean {
  const [x, y] = [(x0 + x1) / 2, (y0 + y1) / 2];
  return x >= region[0] && x < region[2] && y >= region[1] && y < region[3];
}

/** Picks the `current` cycling index after the ring at `removedIndex` is
 * deleted from a list that had it removed, given `remainingCount` (the
 * count AFTER removal). Every ring after the removed one shifts down one
 * slot, so the same numeric index now names the next ring -- landing there
 * keeps cycling moving forward instead of jumping back to the start. Wraps
 * to 0 if the removed ring was last, and to -1 once none remain. */
export function nextCurrentAfterRemoval(removedIndex: number, remainingCount: number): number {
  if (remainingCount <= 0) return -1;
  return removedIndex % remainingCount;
}
