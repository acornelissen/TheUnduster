/** The "Export approved" conversation with the backend: enqueue, and when the
 * backend refuses a folder, ask the operator and try again. Kept out of
 * App.svelte (which supplies the real invoke and dialog) so every answer the
 * operator can give has direct test coverage. */

/** Mirrors `ExportEnqueueOutcome` in lib.rs. */
export type ExportOutcome =
  | { outcome: "queued"; queued: number; skipped: number }
  | { outcome: "holds_scans"; subfolder: string };

export interface Question {
  title: string;
  message: string;
  okLabel: string;
}

/** Resolves to what was queued, or null when the operator declined. */
export async function enqueueExport(
  destDir: string,
  enqueue: (destDir: string) => Promise<ExportOutcome>,
  ask: (question: Question) => Promise<boolean>,
): Promise<{ queued: number; skipped: number } | null> {
  for (;;) {
    const result = await enqueue(destDir);
    if (result.outcome === "queued") return result;
    const agreed = await ask({
      title: "This folder holds your original scans",
      message: `TheUnduster never replaces an original. Export to this folder instead?\n\n${result.subfolder}`,
      okLabel: "Export there",
    });
    if (!agreed) return null;
    destDir = result.subfolder;
  }
}

/** Default name for a single export. Not the scan's own name: the save dialog
 * usually opens in the scan's folder, where that name is always refused. */
export function healedFileName(scanName: string): string {
  const dot = scanName.lastIndexOf(".");
  if (dot <= 0) return `${scanName}-healed`;
  return `${scanName.slice(0, dot)}-healed${scanName.slice(dot)}`;
}
