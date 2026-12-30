/** Pure heal-state decisions extracted from App.svelte. App keeps the glue
 * (resolving the frame key, reading the stroke store); the comparison logic
 * lives here so its edges have direct test coverage. */

import type { MarkFilter } from "./ipc";
import { sameFilter } from "./marks";

/** What a heal was made from: the marks that counted and the number of
 * strokes. Captured at the moment a heal was produced, it is what the
 * on-screen healed pixels actually match. */
export interface HealCapture extends MarkFilter {
  strokeCount: number;
  /** The marks have been found anew since, by another detector. */
  outdated?: boolean;
}

/** True when the displayed frame's heal no longer matches its inputs: a
 * slider moved or the stroke count changed since the heal that produced
 * what's on screen was captured. No capture (never healed, or the entry was
 * cleared by a re-heal) is never stale -- there is nothing on screen to be
 * stale against. Display-only: SPACE still toggles the existing
 * before/after; a re-heal overwrites the capture and clears this naturally. */
export function isHealStale(captured: HealCapture | undefined, current: HealCapture): boolean {
  if (!captured) return false;
  if (captured.outdated) return true;
  return !sameFilter(captured, current) || current.strokeCount !== captured.strokeCount;
}
