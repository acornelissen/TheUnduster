/** Thins the rings out when the view is zoomed out: hundreds of rings that
 * cannot get smaller would otherwise cover the picture they annotate. */

import type { MarkPlace } from "./ipc";
import type { Point, Ring } from "./viewport";

/** Smallest ring, in canvas px, so that a speck's ring is still seen. */
export const RING_RADIUS = 12;
/** The outer ring of a group; the two together read as "several". */
export const GROUP_RADIUS = 18;
/** Closest that two groups get, in canvas px. */
const SPACING = 4 * RING_RADIUS;

type Rgb = [number, number, number];

/** Of the lines around marks, 0 to 1 as WebGL wants them; contrast.test.ts
 * checks them. */
export const RING_COLORS: Record<"detected" | "chosen" | "edge", Rgb> = {
  detected: [1, 0.05, 0.05], // --detect
  /** What delete would remove; the amber of a painted stroke. */
  chosen: [1, 0.72, 0.24],
  /** Along both sides of every ring. A scan can have any colour, and red on
   * mid grey is hard to see; red on this is not. */
  edge: [0.08, 0.08, 0.08], // --bg-0
};

/** Whether a point on the canvas is on a ring or in it, give or take what a
 * pointer needs. */
export function isOnRing({ x, y, r, arm = [0, 0] }: Ring, [px, py]: Point): boolean {
  const [dx, dy] = [px - x, py - y];
  const lengthSq = arm[0] ** 2 + arm[1] ** 2;
  // Nearest point of the line from one end to the other, the middle being 0.
  const along = lengthSq > 0 ? (dx * arm[0] + dy * arm[1]) / lengthSq : 0;
  const t = Math.min(1, Math.max(-1, along));
  return Math.hypot(dx - t * arm[0], dy - t * arm[1]) <= r + 4;
}

export interface MarkGroups {
  /** Marks with a ring of their own. */
  single: MarkPlace[];
  /** One mark, the most prominent, for each group of several. */
  groups: MarkPlace[];
}

/** The middle of a mark, and how far it reaches from there. */
function extent({ bbox: [x0, y0, x1, y1], outline }: MarkPlace) {
  if (outline) {
    const { from, to, radius } = outline;
    const half = Math.hypot(to[0] - from[0], to[1] - from[1]) / 2;
    return { x: (from[0] + to[0]) / 2, y: (from[1] + to[1]) / 2, reach: half + radius };
  }
  return { x: (x0 + x1) / 2, y: (y0 + y1) / 2, reach: Math.max(x1 - x0, y1 - y0) / 2 };
}

/** Groups marks that are close together on screen. Below 100% only, and never
 * a mark that is itself larger than the smallest ring. `marks` come most
 * prominent first. Goes by distances in the image, so panning does not
 * regroup anything. */
export function groupMarks(marks: MarkPlace[], zoom: number): MarkGroups {
  if (zoom >= 1) return { single: marks, groups: [] };
  const single: MarkPlace[] = [];
  const spacing = SPACING / zoom;
  const leaders: { mark: MarkPlace; x: number; y: number; count: number }[] = [];
  // Leaders by grid square, so that each mark only looks at its neighbours.
  const squares = new Map<string, typeof leaders>();
  for (const mark of marks) {
    const { x, y, reach } = extent(mark);
    if (reach * zoom > RING_RADIUS) {
      single.push(mark);
      continue;
    }
    const [column, row] = [Math.floor(x / spacing), Math.floor(y / spacing)];
    const near = [-1, 0, 1]
      .flatMap((dx) => [-1, 0, 1].map((dy) => squares.get(`${column + dx},${row + dy}`) ?? []))
      .flat()
      .find((leader) => Math.hypot(leader.x - x, leader.y - y) < spacing);
    if (near) {
      near.count++;
      continue;
    }
    const leader = { mark, x, y, count: 1 };
    leaders.push(leader);
    const key = `${column},${row}`;
    squares.set(key, [...(squares.get(key) ?? []), leader]);
  }
  for (const leader of leaders) if (leader.count === 1) single.push(leader.mark);
  return { single, groups: leaders.filter((l) => l.count > 1).map((l) => l.mark) };
}
