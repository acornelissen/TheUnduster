import { describe, expect, it } from "vitest";
import {
  healedTilePath,
  isOutdatedTile,
  latestRevs,
  originalTilePath,
  probTilePath,
} from "./tilerevs";

describe("tile paths", () => {
  it("changes the healed and probability paths with the revision, not the original's", () => {
    const first = { healed: 1, probs: 1 };
    const second = { healed: 2, probs: 3 };
    expect(originalTilePath(7, 0, 1, 2)).toBe("/7/0/1/2");
    expect(healedTilePath(7, first, 0, 1, 2)).toBe("/healed/7/1/0/1/2");
    expect(healedTilePath(7, second, 0, 1, 2)).toBe("/healed/7/2/0/1/2");
    expect(probTilePath(7, second, 0, 1, 2)).toBe("/probs/7/3/0/1/2");
  });

  it("has no probability path before a detection", () => {
    expect(probTilePath(7, { healed: 0, probs: 0 }, 0, 1, 2)).toBeNull();
  });
});

describe("latestRevs", () => {
  it("never goes back when an older report arrives late", () => {
    expect(latestRevs({ healed: 2, probs: 1 }, { healed: 1, probs: 3 })).toEqual({
      healed: 2,
      probs: 3,
    });
    expect(latestRevs(undefined, { healed: 0, probs: 1 })).toEqual({ healed: 0, probs: 1 });
  });
});

describe("isOutdatedTile", () => {
  const revs = { healed: 12, probs: 2 };
  it("picks out replaced tiles of this image only", () => {
    expect(isOutdatedTile("/healed/7/11/0/0/0", 7, revs)).toBe(true);
    expect(isOutdatedTile("/healed/7/1/0/0/0", 7, revs)).toBe(true);
    expect(isOutdatedTile("/probs/7/1/0/0/0", 7, revs)).toBe(true);
    expect(isOutdatedTile("/healed/7/12/0/0/0", 7, revs)).toBe(false);
    expect(isOutdatedTile("/probs/7/2/0/0/0", 7, revs)).toBe(false);
    expect(isOutdatedTile("/7/0/0/0", 7, revs)).toBe(false);
    expect(isOutdatedTile("/healed/70/1/0/0/0", 7, revs)).toBe(false);
  });
});
