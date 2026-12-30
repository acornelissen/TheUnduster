/** Words and numbers for the marks the detector found. */

import type { Mark, MarkFilter } from "./ipc";

/** Mirrors MAX_COMPONENTS in app/src-tauri/src/images.rs. */
export const MAX_LISTED = 2000;

/** Past what the app lists the exact number says little, but that there are
 * more must be clear. */
export function formatCount(total: number): string {
  if (total > MAX_LISTED) return `${MAX_LISTED.toLocaleString("en")}+`;
  return total.toLocaleString("en");
}

export function sameFilter(a: MarkFilter, b: MarkFilter): boolean {
  return a.threshold === b.threshold && a.minArea === b.minArea;
}

/** The stops of the "Smallest mark" slider, in pixels. Doubling, because the
 * step from 2 to 4 px matters as much as the one from 128 to 256. */
export const MIN_AREAS = [0, 2, 4, 8, 16, 32, 64, 128, 256, 512];

/** The stop for a stored value; one between two stops takes the lower. */
export function minAreaStop(minArea: number): number {
  return MIN_AREAS.filter((area) => area <= minArea).length - 1;
}

export function minAreaLabel(minArea: number): string {
  return minArea > 1 ? `${minArea} px` : "any size";
}

function countMarks(count: number): string {
  return count === 1 ? "1 mark" : `${count.toLocaleString("en")} marks`;
}

/** What the status bar says about a selected area. `others` are marks outside
 * it that delete takes along. */
export function describeRegion(inside: number, others: number): string {
  if (inside === 0) return "no marks in the selected area";
  const them = inside === 1 ? "it" : "them";
  const more = others > 0 ? ` and ${countMarks(others)} next to ${them}` : "";
  return `${countMarks(inside)} in the selected area (delete removes ${them}${more})`;
}

/** What the status bar says about the selected mark. The size and confidence
 * of a mark the roll scan stored are only known once the frame's detection is
 * loaded. `others` are marks that delete takes along. */
export function describeMark(
  position: number,
  listed: number,
  mark: Partial<Mark>,
  others: number,
): string {
  const parts = [`mark ${position + 1} of ${listed.toLocaleString("en")}`];
  if (mark.area !== undefined && mark.confidence !== undefined) {
    parts.push(`${mark.area.toLocaleString("en")} px`, `${Math.round(mark.confidence * 100)}% sure`);
  }
  if (others > 0) parts.push(`delete also removes ${countMarks(others)} next to it`);
  return parts.join(", ");
}
