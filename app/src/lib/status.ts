/** What the top bar says about work in progress. Kept out of App.svelte so
 * that the order of priority can be tested without mounting it. */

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
    return `Downloading the ${input.download.name} ${input.download.progress}`;
  }
  if (input.exporting) {
    return input.exportDetail ? `Exporting ${input.exportDetail}` : "Exporting";
  }
  if (input.isHealing) {
    return input.healProgress
      ? `Cleaning ${input.healProgress.done} of ${input.healProgress.total}`
      : "Cleaning";
  }
  if (input.isDetecting) {
    return input.detectProgress
      ? `Looking for dust ${input.detectProgress.done} of ${input.detectProgress.total}`
      : "Looking for dust";
  }
  if (input.roll && !input.scanDone) {
    return `Looking for dust, frame ${input.scannedCount} of ${input.totalCount}`;
  }
  return null;
}

/** One message for all the frames a scan could not search. */
export function describeScanFailures(fileNames: string[]): string {
  const NAMED = 3;
  const named = fileNames.slice(0, NAMED).join(", ");
  const rest = fileNames.length > NAMED ? ` and ${fileNames.length - NAMED} more` : "";
  const noun = fileNames.length === 1 ? "frame" : "frames";
  return `${fileNames.length} ${noun} could not be searched for dust: ${named}${rest}. The log says why.`;
}
