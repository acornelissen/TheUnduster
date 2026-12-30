import { describe, expect, it } from "vitest";
import { describeMark, formatCount } from "./marks";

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

describe("describeMark", () => {
  it("gives the place, size and confidence", () => {
    const mark = { bbox: [0, 0, 9, 9] as [number, number, number, number], area: 1042, confidence: 0.914 };
    expect(describeMark(2, 1500, mark)).toBe("mark 3 of 1,500, 1,042 px, 91% sure");
  });

  it("leaves out what a stored mark does not know", () => {
    expect(describeMark(0, 4)).toBe("mark 1 of 4");
  });
});
