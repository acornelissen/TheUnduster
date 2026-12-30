import { describe, expect, it } from "vitest";
import { isHealStale } from "./heal";

describe("isHealStale", () => {
  const captured = { threshold: 0.5, minArea: 4, strokeCount: 2 };

  it("is not stale when nothing changed", () => {
    expect(isHealStale(captured, { ...captured })).toBe(false);
  });

  it("is stale when the threshold has moved", () => {
    expect(isHealStale(captured, { ...captured, threshold: 0.6 })).toBe(true);
  });

  it("is stale when the smallest mark has changed", () => {
    expect(isHealStale(captured, { ...captured, minArea: 0 })).toBe(true);
  });

  it("is stale when the stroke count has changed", () => {
    expect(isHealStale(captured, { ...captured, strokeCount: 3 })).toBe(true);
    expect(isHealStale(captured, { ...captured, strokeCount: 1 })).toBe(true);
  });

  it("is stale when another detector took over", () => {
    expect(isHealStale({ ...captured, outdated: true }, captured)).toBe(true);
  });

  it("is never stale without a capture (never healed or just re-healed)", () => {
    expect(isHealStale(undefined, captured)).toBe(false);
  });
});
