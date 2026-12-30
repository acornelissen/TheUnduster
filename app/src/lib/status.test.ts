import { describe, expect, it } from "vitest";
import {
  composeActivity,
  describeScanFailures,
} from "./status";

describe("composeActivity", () => {
  const base = {
    download: null,
    exporting: false,
    exportDetail: null,
    isHealing: false,
    healProgress: null,
    isDetecting: false,
    detectProgress: null,
    roll: false,
    scanDone: true,
    scannedCount: 0,
    totalCount: 0,
  };

  it("is null when nothing is happening", () => {
    expect(composeActivity(base)).toBeNull();
  });

  it("prioritizes model downloading over everything else", () => {
    expect(
      composeActivity({
        ...base,
        download: { name: "cleaning model", progress: "42%" },
        exporting: true,
        isHealing: true,
        isDetecting: true,
      }),
    ).toBe("Downloading the cleaning model 42%");
  });

  it("prioritizes exporting over healing/detecting", () => {
    expect(
      composeActivity({
        ...base,
        exporting: true,
        exportDetail: "raw0002.jpg: cleaning 3 of 9",
        isHealing: true,
        isDetecting: true,
      }),
    ).toBe("Exporting raw0002.jpg: cleaning 3 of 9");
  });

  it("renders exporting without per-frame detail when none is available", () => {
    expect(composeActivity({ ...base, exporting: true, exportDetail: null })).toBe("Exporting");
  });

  it("prioritizes current-frame healing over detecting", () => {
    expect(
      composeActivity({
        ...base,
        isHealing: true,
        healProgress: { done: 34, total: 87 },
        isDetecting: true,
      }),
    ).toBe("Cleaning 34 of 87");
  });

  it("renders healing without progress counts when none are available yet", () => {
    expect(composeActivity({ ...base, isHealing: true, healProgress: null })).toBe("Cleaning");
  });

  it("falls back to detecting when nothing higher-priority is active", () => {
    expect(composeActivity({ ...base, isDetecting: true })).toBe("Looking for dust");
  });

  it("shows tile progress while detecting once it is available", () => {
    expect(
      composeActivity({
        ...base,
        isDetecting: true,
        detectProgress: { done: 12, total: 870 },
      }),
    ).toBe("Looking for dust 12 of 870");
  });

  it("renders detecting without tile counts when none are available yet", () => {
    expect(composeActivity({ ...base, isDetecting: true, detectProgress: null })).toBe(
      "Looking for dust",
    );
  });

  it("prioritizes current-frame healing over a detecting tile progress", () => {
    expect(
      composeActivity({
        ...base,
        isHealing: true,
        healProgress: { done: 34, total: 87 },
        isDetecting: true,
        detectProgress: { done: 12, total: 870 },
      }),
    ).toBe("Cleaning 34 of 87");
  });

  it("falls back to roll scanning when the roll has not finished scanning", () => {
    expect(
      composeActivity({ ...base, roll: true, scanDone: false, scannedCount: 3, totalCount: 8 }),
    ).toBe("Looking for dust, frame 3 of 8");
  });

  it("is null once roll scanning has finished and nothing else is active", () => {
    expect(
      composeActivity({ ...base, roll: true, scanDone: true, scannedCount: 8, totalCount: 8 }),
    ).toBeNull();
  });
});

describe("describeScanFailures", () => {
  it("names a few and counts the rest", () => {
    expect(describeScanFailures(["a.tif", "b.tif"])).toContain(
      "2 frames could not be searched for dust: a.tif, b.tif. ",
    );
    expect(describeScanFailures(["a.tif"])).toContain("1 frame could not");
    expect(describeScanFailures(["a", "b", "c", "d", "e"])).toContain("a, b, c and 2 more.");
  });
});
