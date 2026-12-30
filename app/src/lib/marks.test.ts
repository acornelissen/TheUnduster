import { describe, expect, it } from "vitest";
import { describeMark, describeRegion, formatCount, minAreaLabel, MIN_AREAS, minAreaStop } from "./marks";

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
    expect(describeMark(2, 1500, mark, 0)).toBe("Mark 3 of 1,500, 1,042 px, 91% sure");
    expect(describeMark(2, 1500, mark, 38)).toBe(
      "Mark 3 of 1,500, 1,042 px, 91% sure, with 38 marks next to it",
    );
  });

  it("leaves out what a stored mark does not know", () => {
    expect(describeMark(0, 4, {}, 0)).toBe("Mark 1 of 4");
  });
});

describe("describeRegion", () => {
  it("says what is kept, inside the area and next to it", () => {
    expect(describeRegion(0, 0)).toBe("No marks in the selected area");
    expect(describeRegion(1, 0)).toBe("1 mark in the selected area");
    expect(describeRegion(12, 1)).toBe(
      "12 marks in the selected area, and 1 mark next to them",
    );
  });
});
