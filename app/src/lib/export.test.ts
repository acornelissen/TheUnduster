import { describe, expect, it, vi } from "vitest";
import { enqueueExport, healedFileName, type ExportOutcome, type Question } from "./export";

const queued: ExportOutcome = { outcome: "queued", queued: 2, skipped: 1 };
const holdsScans: ExportOutcome = {
  outcome: "holds_scans",
  subfolder: "/roll/Unduster export",
};

/** Plays back one backend answer per call. */
function backend(...outcomes: ExportOutcome[]) {
  return vi.fn(async (_destDir: string, _replace: string[]) => outcomes.shift()!);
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

describe("enqueueExport with files in the way", () => {
  const conflicts: ExportOutcome = { outcome: "conflicts", files: ["a.tif", "b.tif"] };

  it("asks once for the whole batch and retries with the named files", async () => {
    const enqueue = backend(conflicts, queued);
    const ask = operator(true);
    expect(await enqueueExport("/out", enqueue, ask)).toMatchObject({ queued: 2 });
    expect(ask).toHaveBeenCalledTimes(1);
    expect(ask.mock.calls[0][0].message).toContain("a.tif\nb.tif");
    expect(enqueue.mock.calls.map((c) => c[1])).toEqual([[], ["a.tif", "b.tif"]]);
  });

  it("queues nothing when the operator declines", async () => {
    const enqueue = backend(conflicts, queued);
    expect(await enqueueExport("/out", enqueue, operator(false))).toBeNull();
    expect(enqueue).toHaveBeenCalledTimes(1);
  });

  it("does not carry permissions over to the offered subfolder", async () => {
    const enqueue = backend(conflicts, holdsScans, queued);
    await enqueueExport("/roll", enqueue, operator(true));
    expect(enqueue.mock.calls[2]).toEqual(["/roll/Unduster export", []]);
  });

  it("keeps a long list short", async () => {
    const files = Array.from({ length: 30 }, (_, i) => `f${i}.tif`);
    const ask = operator(false);
    await enqueueExport("/out", backend({ outcome: "conflicts", files }), ask);
    expect(ask.mock.calls[0][0].title).toContain("30");
    expect(ask.mock.calls[0][0].message).toContain("and 22 more");
    expect(ask.mock.calls[0][0].message).not.toContain("f29.tif");
  });
});

describe("healedFileName", () => {
  it("never returns the scan's own name, and keeps the extension", () => {
    expect(healedFileName("a.tif")).toBe("a-healed.tif");
    expect(healedFileName("roll.01.TIFF")).toBe("roll.01-healed.TIFF");
    expect(healedFileName("noext")).toBe("noext-healed");
  });
});
