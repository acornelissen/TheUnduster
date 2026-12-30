/** Thins the rings out when the view is zoomed out: hundreds of rings that
 * cannot get smaller would otherwise cover the picture they annotate. */

import type { Bbox } from "./ipc";

/** Smallest ring, in canvas px, so that a speck's ring is still seen. */
export const RING_RADIUS = 12;
/** The outer ring of a group; the two together read as "several". */
export const GROUP_RADIUS = 18;
/** Closest that two groups get, in canvas px. */
const SPACING = 4 * RING_RADIUS;

export interface MarkGroups {
  /** Marks with a ring of their own. */
  single: Bbox[];
  /** One mark, the most prominent, for each group of several. */
  groups: Bbox[];
}

/** Groups marks that are close together on screen. Below 100% only, and never
 * a mark that is itself larger than the smallest ring. `boxes` come most
 * prominent first. Goes by distances in the image, so panning does not
 * regroup anything. */
export function groupMarks(boxes: Bbox[], zoom: number): MarkGroups {
  if (zoom >= 1) return { single: boxes, groups: [] };
  const single: Bbox[] = [];
  const spacing = SPACING / zoom;
  const leaders: { box: Bbox; x: number; y: number; count: number }[] = [];
  // Leaders by grid square, so that each mark only looks at its neighbours.
  const squares = new Map<string, typeof leaders>();
  for (const box of boxes) {
    const [x0, y0, x1, y1] = box;
    if ((Math.max(x1 - x0, y1 - y0) / 2) * zoom > RING_RADIUS) {
      single.push(box);
      continue;
    }
    const [x, y] = [(x0 + x1) / 2, (y0 + y1) / 2];
    const [column, row] = [Math.floor(x / spacing), Math.floor(y / spacing)];
    const near = [-1, 0, 1]
      .flatMap((dx) => [-1, 0, 1].map((dy) => squares.get(`${column + dx},${row + dy}`) ?? []))
      .flat()
      .find((leader) => Math.hypot(leader.x - x, leader.y - y) < spacing);
    if (near) {
      near.count++;
      continue;
    }
    const leader = { box, x, y, count: 1 };
    leaders.push(leader);
    const key = `${column},${row}`;
    squares.set(key, [...(squares.get(key) ?? []), leader]);
  }
  for (const leader of leaders) if (leader.count === 1) single.push(leader.box);
  return { single, groups: leaders.filter((l) => l.count > 1).map((l) => l.box) };
}
