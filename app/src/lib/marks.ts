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

/** What the status bar says about a selected area. */
export function describeRegion(inside: number): string {
  if (inside === 0) return "no marks in the selected area";
  const them = inside === 1 ? "1 mark" : `${inside.toLocaleString("en")} marks`;
  return `${them} in the selected area (delete removes ${inside === 1 ? "it" : "them"})`;
}

/** What the status bar says about the selected mark. The size and confidence
 * of a mark the roll scan stored are only known once the frame's detection is
 * loaded. */
export function describeMark(position: number, listed: number, mark: Partial<Mark>): string {
  const place = `mark ${position + 1} of ${listed.toLocaleString("en")}`;
  if (mark.area === undefined || mark.confidence === undefined) return place;
  const size = `${mark.area.toLocaleString("en")} px`;
  return `${place}, ${size}, ${Math.round(mark.confidence * 100)}% sure`;
}
