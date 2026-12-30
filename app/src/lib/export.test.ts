import { describe, expect, it, vi } from "vitest";
import { enqueueExport, healedFileName, type ExportOutcome, type Question } from "./export";

const queued: ExportOutcome = { outcome: "queued", queued: 2, skipped: 1 };
const holdsScans: ExportOutcome = {
  outcome: "holds_scans",
  subfolder: "/roll/Unduster export",
};

/** Plays back one backend answer per call. */
function backend(...outcomes: ExportOutcome[]) {
  return vi.fn(async (_destDir: string) => outcomes.shift()!);
}

function operator(answer: boolean) {
  return vi.fn(async (_q: Question) => answer);
}

describe("enqueueExport", () => {
  it("asks nothing when the folder is fine", async () => {
    const ask = operator(true);
    const result = await enqueueExport("/out", backend(queued), ask);
    expect(result).toMatchObject({ queued: 2, skipped: 1 });
    expect(ask).not.toHaveBeenCalled();
  });

  it("offers the subfolder when the folder holds the scans", async () => {
    const enqueue = backend(holdsScans, queued);
    const ask = operator(true);
    const result = await enqueueExport("/roll", enqueue, ask);
    expect(result).toMatchObject({ queued: 2 });
    expect(ask.mock.calls[0][0].message).toContain("/roll/Unduster export");
    expect(enqueue.mock.calls[1][0]).toBe("/roll/Unduster export");
  });

  it("queues nothing when the operator declines the subfolder", async () => {
    const enqueue = backend(holdsScans, queued);
    expect(await enqueueExport("/roll", enqueue, operator(false))).toBeNull();
    expect(enqueue).toHaveBeenCalledTimes(1);
  });
});

describe("healedFileName", () => {
  it("never returns the scan's own name, and keeps the extension", () => {
    expect(healedFileName("a.tif")).toBe("a-healed.tif");
    expect(healedFileName("roll.01.TIFF")).toBe("roll.01-healed.TIFF");
    expect(healedFileName("noext")).toBe("noext-healed");
  });
});
