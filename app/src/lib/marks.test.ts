import { describe, expect, it } from "vitest";
import { describeMark, formatCount, minAreaLabel, MIN_AREAS, minAreaStop } from "./marks";

describe("formatCount", () => {
  it("is exact up to what the app lists and open-ended beyond", () => {
    expect([0, 999, 1234, 2000, 2001, 168_000].map(formatCount)).toEqual([
      "0",
      "999",
      "1,234",
      "2,000",
      "2,000+",
      "2,000+",
    ]);
  });
});

describe("the smallest mark", () => {
  it("finds the stop for a stored size", () => {
    expect(MIN_AREAS.map(minAreaStop)).toEqual(MIN_AREAS.map((_, stop) => stop));
    expect([1, 3, 9999].map(minAreaStop)).toEqual([0, 1, MIN_AREAS.length - 1]);
  });

  it("is named for what it leaves out", () => {
    expect([0, 1, 2, 512].map(minAreaLabel)).toEqual(["any size", "any size", "2 px", "512 px"]);
  });
});

describe("describeMark", () => {
  it("gives the place, size and confidence", () => {
    const mark = { bbox: [0, 0, 9, 9] as [number, number, number, number], area: 1042, confidence: 0.914 };
    expect(describeMark(2, 1500, mark)).toBe("mark 3 of 1,500, 1,042 px, 91% sure");
  });

  it("leaves out what a stored mark does not know", () => {
    expect(describeMark(0, 4, {})).toBe("mark 1 of 4");
  });
});
