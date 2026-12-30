import { vi } from "vitest";

/** A file of this repository, by its path from app/. For what Vite will not
 * import as text: it serves nothing from outside app/, and Vitest empties
 * style sheets. Typed here because the project has no Node types. */
export async function readFile(path: string): Promise<string> {
  const fs = await vi.importActual<{ readFileSync(path: string, encoding: "utf8"): string }>(
    "node:fs",
  );
  return fs.readFileSync(path, "utf8");
}
