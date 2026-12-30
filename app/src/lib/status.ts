/** Pure composition helpers for the three-zone status bar. App.svelte wires
 * these to its own state via `$derived`; kept here (rather than inline in
 * the component) so the composition logic -- activity priority order in
 * particular -- has direct test coverage without mounting Svelte. */

import type { HealingEngine } from "./ipc";
import { formatCount, minAreaLabel } from "./marks";

export interface ActivityInput {
  /** The model being downloaded, and how far it is. */
  download: { name: string; progress: string } | null;
  exporting: boolean;
  exportDetail: string | null;
  isHealing: boolean;
  healProgress: { done: number; total: number } | null;
  isDetecting: boolean;
  detectProgress: { done: number; total: number } | null;
  roll: boolean;
  scanDone: boolean;
  scannedCount: number;
  totalCount: number;
}

/** Single-slot activity string, highest priority first: model download >
 * exporting > current-frame healing > current-frame detecting > roll
 * scanning > null (idle). */
export function composeActivity(input: ActivityInput): string | null {
  if (input.download) {
    return `downloading ${input.download.name} ${input.download.progress}`;
  }
  if (input.exporting) {
    return input.exportDetail ? `exporting · ${input.exportDetail}` : "exporting";
  }
  if (input.isHealing) {
    return input.healProgress
      ? `healing ${input.healProgress.done}/${input.healProgress.total}`
      : "healing";
  }
  if (input.isDetecting) {
    return input.detectProgress
      ? `detecting (${input.detectProgress.done}/${input.detectProgress.total} tiles)`
      : "detecting";
  }
  if (input.roll && !input.scanDone) {
    return `scanning ${input.scannedCount}/${input.totalCount}`;
  }
  return null;
}

export interface LeftZoneInput {
  fileName: string | null;
  position: { index: number; total: number } | null;
  defectCount: number | null;
  threshold: number;
  minArea: number;
  /** The registry holds live healed tiles for this frame right now -- SPACE
   * has something to toggle. */
  healed: boolean;
  /** The on-disk heal cache has an entry matching this frame's CURRENT
   * inputs (an evicted or reopened frame's heal would replay instantly),
   * independent of whether the registry happens to hold live tiles too.
   * `healed` implies this is also true in practice, but the two are passed
   * separately rather than pre-ORed by the caller: the fragment they
   * produce differs (see below), so composeLeft needs both to pick the
   * right one, not just "is there any heal indication at all". */
  healedCached: boolean;
  healStale: boolean;
  brushStatus: string | null;
  /** The mark z and shift-z selected, in words. */
  selection: string | null;
}

/** Frame-identity string for the left zone: file name, roll position,
 * defect count at the current threshold (or "not yet detected" while none
 * exists), the healed-state indicator, the stale-heal hint (frame state,
 * not activity -- stale-heal only ever occurs on already-healed frames, so
 * it follows directly after), and the live brush status (frame-interaction
 * state, e.g. "brush 24px"). The single-export note lives as a toast (see
 * lib/toasts.ts), not here.
 *
 * The healed indicator is two-state: `healed` (registry has live tiles)
 * gets the full "healed (space compares)" hint, since SPACE genuinely has
 * something to toggle. `healedCached` alone (cache matches, but nothing
 * live -- an evicted or reopened frame) gets the bare "healed" word: the
 * hint would be a lie until the frame is reactivated and the cache actually
 * replays. */
export function composeLeft(input: LeftZoneInput): string {
  if (!input.fileName) return "";
  const parts = [input.fileName];
  if (input.position) {
    parts.push(`${input.position.index + 1}/${input.position.total}`);
  }
  if (input.defectCount !== null) {
    const noun = input.defectCount === 1 ? "defect" : "defects";
    const size = input.minArea > 1 ? `, ${minAreaLabel(input.minArea)} and up` : "";
    parts.push(`${formatCount(input.defectCount)} ${noun} at ${input.threshold.toFixed(2)}${size}`);
  } else {
    parts.push("not yet detected");
  }
  if (input.healed) {
    parts.push("healed (space compares)");
  } else if (input.healedCached) {
    parts.push("healed");
  }
  if (input.healStale) {
    parts.push("heal stale (h re-heals)");
  }
  if (input.selection) {
    parts.push(input.selection);
  }
  if (input.brushStatus) {
    parts.push(input.brushStatus);
  }
  return parts.join(" · ");
}

/** One message for all the frames a scan could not check. */
export function describeScanFailures(fileNames: string[]): string {
  const NAMED = 3;
  const named = fileNames.slice(0, NAMED).join(", ");
  const rest = fileNames.length > NAMED ? ` and ${fileNames.length - NAMED} more` : "";
  const noun = fileNames.length === 1 ? "frame" : "frames";
  return `${fileNames.length} ${noun} could not be checked for dust: ${named}${rest}. The log says why.`;
}

export interface RightZoneInput {
  roll: boolean;
  approvedCount: number;
  totalCount: number;
  queuedJobCount: number;
  /** Which engine a heal would run with right now. "lama" is the real
   * inpainting model; "placeholder" is the mean-fill dev fixture -- every
   * heal produces a flat grey fill on brushed areas instead of an actual
   * inpaint; "no-model" means none is loaded, and every mark is filled from
   * the film around it: right for dust and thin scratches, rough for a large
   * mark over detail. Persistent and
   * impossible to miss on purpose (unlike `composeActivity`'s single
   * transient slot, which real activity like exporting or detecting would
   * otherwise push this out of), so it lives in the always-visible right
   * zone instead -- in ALL three states, not just the warning ones, so the
   * operator can always answer "what is healing my frames". */
  healingEngine: HealingEngine;
  /** Where the dust detector runs; null without one. */
  detector: "CoreML" | "CPU" | null;
}

const HEALING_ENGINE_LABEL: Record<HealingEngine, string> = {
  lama: "healing: LaMa",
  placeholder: "healing: placeholder model",
  "no-model": "healing: without the model",
};

/** What the heal buttons add to their name when the result will be less than
 * it could be. */
export const HEALING_HINT: Record<HealingEngine, string> = {
  lama: "",
  placeholder: " · placeholder healing model: download the real one for quality results",
  "no-model":
    " · fills marks from the film around them; for large marks, download the healing model",
};

const DETECTOR_LABEL = {
  CoreML: "detection: CoreML (fast)",
  CPU: "detection: processor only (slower)",
};

/** Counts string for the right zone: the healing-engine indicator, what the
 * detector runs on, roll approval progress, and queued job count -- in that order, so the engine
 * indicator (the placeholder warning especially) is never the part
 * truncated by the zone's overflow ellipsis. */
export function composeRight(input: RightZoneInput): string {
  const parts: string[] = [
    HEALING_ENGINE_LABEL[input.healingEngine],
    input.detector ? DETECTOR_LABEL[input.detector] : "detection: no model",
  ];
  if (input.roll) {
    parts.push(`${input.approvedCount}/${input.totalCount} approved`);
  }
  if (input.queuedJobCount > 0) {
    const noun = input.queuedJobCount === 1 ? "job" : "jobs";
    parts.push(`${input.queuedJobCount} ${noun} queued`);
  }
  return parts.join(" · ");
}
