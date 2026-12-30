import { describe, expect, it } from "vitest";
import { foundAlmostNothing } from "./film";

describe("foundAlmostNothing", () => {
  // Marks found on public scans, see ALMOST_NOTHING.
  it("suspects a roll looked at the wrong way round", () => {
    expect(foundAlmostNothing([58, 39, 8, 155, 136])).toBe(true);
    expect(foundAlmostNothing([176, 11, 3])).toBe(true);
  });

  it("leaves the right type alone, dusty or cleaned", () => {
    expect(foundAlmostNothing([1233, 2615, 887, 529, 774])).toBe(false);
    expect(foundAlmostNothing([155, 593, 1119])).toBe(false);
  });

  it("goes by the roll, not by one frame of it", () => {
    expect(foundAlmostNothing([0, 0, 0, 0, 9000])).toBe(true);
    expect(foundAlmostNothing([0, 700, 800, 900, 650])).toBe(false);
  });

  it("says nothing about no frames", () => {
    expect(foundAlmostNothing([])).toBe(false);
  });
});
