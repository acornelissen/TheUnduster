/** Pure composition helpers for the three-zone status bar. App.svelte wires
 * these to its own state via `$derived`; kept here (rather than inline in
 * the component) so the composition logic -- activity priority order in
 * particular -- has direct test coverage without mounting Svelte. */

import { formatCount, minAreaLabel } from "./marks";

export interface ActivityInput {
  modelStatus: "loaded" | "available" | "missing" | "downloading" | "fixture";
  modelProgressText: string;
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
  if (input.modelStatus === "downloading") {
    return `downloading healing model ${input.modelProgressText}`;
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
  return parts.join("  ");
}

/** One message for all the frames a scan could not check. */
export function describeScanFailures(fileNames: string[]): string {
  const NAMED = 3;
  const named = fileNames.slice(0, NAMED).join(", ");
  const rest = fileNames.length > NAMED ? ` and ${fileNames.length - NAMED} more` : "";
  const noun = fileNames.length === 1 ? "frame" : "frames";
  return `${fileNames.length} ${noun} could not be checked for dust: ${named}${rest}. The log says why.`;
}

/** Human-readable download progress for the healing model: "82 / 207 MB
 * (39%)" when the server sent a content length, plain "82 MB" when it did
 * not (a zero total counts as unknown too). Whole megabytes -- at 207MB the
 * decimals are noise. Shared by the status bar's activity line and the
 * Model toolbar group's progress bar. */
export function formatModelProgress(received: number, total: number | null): string {
  const mb = (n: number) => Math.floor(n / (1024 * 1024));
  if (total !== null && total > 0) {
    return `${mb(received)} / ${mb(total)} MB (${Math.floor((received / total) * 100)}%)`;
  }
  return `${mb(received)} MB`;
}

export interface RightZoneInput {
  roll: boolean;
  approvedCount: number;
  totalCount: number;
  queuedJobCount: number;
  /** Which engine a heal would run with right now. "lama" is the real
   * inpainting model; "placeholder" is the mean-fill dev fixture -- every
   * heal produces a flat grey fill on brushed areas instead of an actual
   * inpaint; "classical" means no inpainting model is loaded at all, so
   * only tiny defects get healed (classical fill). Persistent and
   * impossible to miss on purpose (unlike `composeActivity`'s single
   * transient slot, which real activity like exporting or detecting would
   * otherwise push this out of), so it lives in the always-visible right
   * zone instead -- in ALL three states, not just the warning ones, so the
   * operator can always answer "what is healing my frames". */
  healingEngine: "lama" | "placeholder" | "classical";
}

/** Which engine a heal would run with right now, from the model status the
 * Model toolbar group renders. "loaded" is real LaMa; "fixture" is the
 * mean-fill placeholder; "missing"/"available"/"downloading" all mean
 * nothing is loaded, i.e. classical fill only. (Dev-build nuance: during a
 * download started FROM the fixture state this briefly reads "classical"
 * while the fixture would still heal -- an accepted transient, healing
 * mid-download is rare.) Feeds `composeRight`'s `healingEngine`, the heal
 * button warnings, and the placeholder export toast, so all three agree. */
export function healingEngineFor(
  modelStatus: ActivityInput["modelStatus"],
): RightZoneInput["healingEngine"] {
  if (modelStatus === "loaded") return "lama";
  if (modelStatus === "fixture") return "placeholder";
  return "classical";
}

const HEALING_ENGINE_LABEL: Record<RightZoneInput["healingEngine"], string> = {
  lama: "healing: LaMa",
  placeholder: "healing: placeholder model",
  classical: "healing: classical only",
};

/** Counts string for the right zone: the healing-engine indicator, roll
 * approval progress, and queued job count -- in that order, so the engine
 * indicator (the placeholder warning especially) is never the part
 * truncated by the zone's overflow ellipsis. */
export function composeRight(input: RightZoneInput): string {
  const parts: string[] = [HEALING_ENGINE_LABEL[input.healingEngine]];
  if (input.roll) {
    parts.push(`${input.approvedCount}/${input.totalCount} approved`);
  }
  if (input.queuedJobCount > 0) {
    const noun = input.queuedJobCount === 1 ? "job" : "jobs";
    parts.push(`${input.queuedJobCount} ${noun} queued`);
  }
  return parts.join("  ");
}
