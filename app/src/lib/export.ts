/** The "Export approved" conversation with the backend: enqueue, and when the
 * backend refuses a folder, ask the operator and try again. Kept out of
 * App.svelte (which supplies the real invoke and dialog) so every answer the
 * operator can give has direct test coverage. */

/** What JPEG scans are written as. Mirrors `ExportFormat` in fd-io; other
 * scans keep their format whatever this says. */
export type ExportFormat = "tiff" | "png" | "keep_source";

/** The operator's choice as it was stored. A TIFF without one: saving a JPEG
 * again loses a little everywhere, not only where something was healed. */
export function storedFormat(stored: string | null): ExportFormat {
  return stored === "png" || stored === "keep_source" ? stored : "tiff";
}

export function isJpeg(fileName: string): boolean {
  return /\.jpe?g$/i.test(fileName);
}

/** Mirrors `ExportEnqueueOutcome` in export_commands.rs. */
export type ExportOutcome =
  | { outcome: "queued"; queued: number; skipped: number }
  | { outcome: "holds_scans"; subfolder: string }
  | { outcome: "conflicts"; files: string[] }
  | { outcome: "without_detector"; files: string[] };

export interface Question {
  title: string;
  message: string;
  okLabel: string;
}

/** How many names a question lists before it says "and N more". */
const LISTED_FILES = 8;

function listOf(files: string[]): string {
  const more = files.length > LISTED_FILES ? `\nand ${files.length - LISTED_FILES} more` : "";
  return files.slice(0, LISTED_FILES).join("\n") + more;
}

function conflictQuestion(files: string[]): Question {
  const one = files.length === 1;
  return {
    title: one ? "Replace an existing file?" : `Replace ${files.length} existing files?`,
    message: `${one ? "This file is" : "These files are"} already in the folder and did not come from this roll's last export, or changed since:\n\n${listOf(files)}\n\nReplacing cannot be undone.`,
    okLabel: "Replace",
  };
}

function withoutDetectorQuestion(files: string[]): Question {
  const one = files.length === 1;
  return {
    title: one ? "Replace a more complete export?" : `Replace ${files.length} more complete exports?`,
    message: `${one ? "This file was" : "These files were"} exported while a dust detector was installed. There is none now, so ${one ? "the new file" : "new files"} would only have your painted marks repaired:\n\n${listOf(files)}\n\nReplacing cannot be undone.`,
    okLabel: "Replace",
  };
}

/** What was queued, and where the conversation ended up: exporting again with
 * the same `destDir` and `replace` asks nothing twice. */
export interface QueuedExport {
  queued: number;
  skipped: number;
  destDir: string;
  replace: string[];
}

/** Resolves to what was queued, or null when the operator declined. `replace`
 * lists the files the operator agreed to replace before. */
export async function enqueueExport(
  destDir: string,
  enqueue: (destDir: string, replace: string[]) => Promise<ExportOutcome>,
  ask: (question: Question) => Promise<boolean>,
  replace: string[] = [],
): Promise<QueuedExport | null> {
  // `replace` holds exactly the names the operator was shown. A file that
  // turns up after the question is not in it, so the backend asks again.
  for (;;) {
    const result = await enqueue(destDir, replace);
    if (result.outcome === "queued") {
      return { queued: result.queued, skipped: result.skipped, destDir, replace };
    }
    if (result.outcome === "holds_scans") {
      const agreed = await ask({
        title: "This folder holds your original scans",
        message: `TheUnduster never replaces an original. Export to this folder instead?\n\n${result.subfolder}`,
        okLabel: "Export there",
      });
      if (!agreed) return null;
      destDir = result.subfolder;
      replace = [];
    } else {
      const question = result.outcome === "conflicts" ? conflictQuestion : withoutDetectorQuestion;
      if (!(await ask(question(result.files)))) return null;
      replace = [...replace, ...result.files];
    }
  }
}

/** Default name for a single export, whose extension decides the kind of
 * file. Not the scan's own name: the save dialog usually opens in the scan's
 * folder, where that name is always refused. */
export function healedFileName(scanName: string, format: ExportFormat): string {
  const dot = scanName.lastIndexOf(".");
  if (dot <= 0) return `${scanName}-healed`;
  const lossless = { tiff: ".tif", png: ".png", keep_source: null }[format];
  const extension = (isJpeg(scanName) && lossless) || scanName.slice(dot);
  return `${scanName.slice(0, dot)}-healed${extension}`;
}
