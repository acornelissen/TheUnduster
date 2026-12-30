import { describe, expect, it, vi } from "vitest";
import { enqueueExport, healedFileName, isJpeg, storedFormat, type ExportOutcome, type Question } from "./export";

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

  it("asks again, in other words, before undoing what a detector found", async () => {
    const poorer: ExportOutcome = { outcome: "without_detector", files: ["c.tif"] };
    const enqueue = backend(conflicts, poorer, queued);
    const ask = operator(true);
    await enqueueExport("/out", enqueue, ask);
    expect(ask.mock.calls[1][0].message).toContain("dust detector");
    expect(ask.mock.calls[1][0].message).toContain("c.tif");
    expect(enqueue.mock.calls[2][1]).toEqual(["a.tif", "b.tif", "c.tif"]);

    const declined = backend(poorer, queued);
    expect(await enqueueExport("/out", declined, operator(false))).toBeNull();
    expect(declined).toHaveBeenCalledTimes(1);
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
    for (const format of ["tiff", "png", "keep_source"] as const) {
      expect(healedFileName("a.tif", format)).toBe("a-healed.tif");
      expect(healedFileName("roll.01.TIFF", format)).toBe("roll.01-healed.TIFF");
      expect(healedFileName("noext", format)).toBe("noext-healed");
    }
  });

  it("has the extension of what a JPEG scan is saved as", () => {
    expect(healedFileName("a.jpg", "tiff")).toBe("a-healed.tif");
    expect(healedFileName("roll.01.JPEG", "png")).toBe("roll.01-healed.png");
    expect(healedFileName("a.JPG", "keep_source")).toBe("a-healed.JPG");
  });
});

describe("the format for JPEG scans", () => {
  it("is lossless unless something else was stored", () => {
    expect(storedFormat(null)).toBe("tiff");
    expect(storedFormat("nonsense")).toBe("tiff");
    expect(storedFormat("png")).toBe("png");
    expect(storedFormat("keep_source")).toBe("keep_source");
  });

  it("concerns names the Rust side takes for JPEG", () => {
    expect(["a.jpg", "a.JPEG", "a.b.Jpg"].every(isJpeg)).toBe(true);
    expect(["a.tif", "jpg", "a.jpg.png", "a.jpe"].some(isJpeg)).toBe(false);
  });
});
