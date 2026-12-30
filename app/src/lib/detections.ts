/** Pure helpers for removing detected marks. A removed mark is one an erase
 * stroke covers: the stroke is what keeps it from healing, what undo takes
 * back and what the sidecar remembers, so whether a mark is still there is
 * worked out from the strokes and never stored beside them. */

import type { StrokeData } from "./brush";
import type { Bbox } from "./ipc";

/** Healing reaches this many px beyond a detected mark; mirrors
 * HEAL_DILATE_RADIUS in app/src-tauri/src/heal_pipeline.rs. A mark is only
 * gone when that rim is erased too. */
const HEAL_REACH = 2;

/** Erased around a mark: the rim that would heal, and any soft edge. */
const ERASE_PAD = 4;

/** Bounds the work on strokes from a sidecar someone else wrote. */
const MAX_TESTS = 20_000_000;

/** One erase stroke over all of `boxes`, so that one undo brings them back. */
export function eraseBoxes(boxes: Bbox[]): StrokeData {
  return {
    erase: true,
    radius: 1, // means nothing for boxes, but the backend checks it
    points: boxes.flatMap(([x0, y0, x1, y1]): [number, number][] => [
      [x0 - ERASE_PAD, y0 - ERASE_PAD],
      [x1 + ERASE_PAD, y1 + ERASE_PAD],
    ]),
    boxes: true,
  };
}

interface Shape {
  bounds: Bbox;
  /** The ends of a line segment `radius` thick; a box fills its bounds. */
  line?: { ax: number; ay: number; bx: number; by: number; radius: number };
}

function shapesOf({ points, radius, boxes }: StrokeData): Shape[] {
  if (boxes) {
    return points.flatMap(([ax, ay], i) => {
      if (i % 2 !== 0 || i + 1 >= points.length) return [];
      const [bx, by] = points[i + 1];
      const bounds: Bbox = [Math.min(ax, bx), Math.min(ay, by), Math.max(ax, bx), Math.max(ay, by)];
      return [{ bounds }];
    });
  }
  const starts = points.length === 1 ? points : points.slice(0, -1);
  return starts.map(([ax, ay], i) => {
    const [bx, by] = points[i + 1] ?? points[i];
    const bounds: Bbox = [
      Math.min(ax, bx) - radius,
      Math.min(ay, by) - radius,
      Math.max(ax, bx) + radius,
      Math.max(ay, by) + radius,
    ];
    return { bounds, line: { ax, ay, bx, by, radius } };
  });
}

function covers({ bounds, line }: Shape, [x0, y0, x1, y1]: Bbox): boolean {
  if (x0 < bounds[0] || y0 < bounds[1] || x1 > bounds[2] || y1 > bounds[3]) return false;
  if (!line) return true;
  // A thick line is convex: with its corners, the whole box is inside.
  const { ax, ay, bx, by, radius } = line;
  const [dx, dy] = [bx - ax, by - ay];
  const lengthSq = dx * dx + dy * dy;
  const inside = (x: number, y: number) => {
    const along = lengthSq > 0 ? ((x - ax) * dx + (y - ay) * dy) / lengthSq : 0;
    const t = Math.min(Math.max(along, 0), 1);
    return Math.hypot(x - ax - t * dx, y - ay - t * dy) <= radius;
  };
  return inside(x0, y0) && inside(x1, y0) && inside(x0, y1) && inside(x1, y1);
}

/** The marks no erase stroke covers completely. One that is partly erased
 * still heals in part, so it stays. */
export function withoutErased<M extends { bbox: Bbox }>(marks: M[], strokes: StrokeData[]): M[] {
  const shapes = strokes.filter((s) => s.erase).flatMap(shapesOf);
  if (shapes.length === 0 || marks.length === 0) return marks;
  const tested = shapes.slice(-Math.floor(MAX_TESTS / marks.length));
  return marks.filter(({ bbox: [x0, y0, x1, y1] }) => {
    const healed: Bbox = [x0 - HEAL_REACH, y0 - HEAL_REACH, x1 + HEAL_REACH, y1 + HEAL_REACH];
    return !tested.some((shape) => covers(shape, healed));
  });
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
