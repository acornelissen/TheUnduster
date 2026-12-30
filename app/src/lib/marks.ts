/** Words and numbers for the marks the detector found. */

import type { Mark } from "./ipc";

/** Mirrors MAX_COMPONENTS in app/src-tauri/src/images.rs. */
export const MAX_LISTED = 2000;

/** Past what the app lists the exact number says little, but that there are
 * more must be clear. */
export function formatCount(total: number): string {
  if (total > MAX_LISTED) return `${MAX_LISTED.toLocaleString("en")}+`;
  return total.toLocaleString("en");
}

/** What the status bar says about the selected mark. The size and confidence
 * of a mark the roll scan stored are only known once the frame's detection is
 * loaded. */
export function describeMark(position: number, listed: number, mark?: Mark): string {
  const place = `mark ${position + 1} of ${listed.toLocaleString("en")}`;
  if (!mark) return place;
  const size = `${mark.area.toLocaleString("en")} px`;
  return `${place}, ${size}, ${Math.round(mark.confidence * 100)}% sure`;
}
