import { describe, expect, it } from "vitest";
import type { StrokeData } from "./brush";
import { eraseMarks, isInside, nextCurrentAfterRemoval, withoutErased } from "./detections";
import type { Bbox, MarkPlace } from "./ipc";

const mark = (...bbox: Bbox) => ({ bbox });
const erase = (radius: number, ...points: [number, number][]): StrokeData => ({
  erase: true,
  radius,
  points,
});

describe("withoutErased", () => {
  const speck = mark(100, 100, 110, 110);
  const scratch = mark(200, 100, 900, 140);

  it("removes what a deletion covers and nothing else", () => {
    const marks = [speck, scratch, mark(120, 100, 130, 110)];
    expect(withoutErased(marks, [eraseMarks([speck, scratch])])).toEqual([marks[2]]);
  });

  it("brings them back when the stroke is undone", () => {
    expect(withoutErased([speck], [])).toEqual([speck]);
  });

  it("removes a mark brushed over completely, but not one half erased", () => {
    // The corners of the 14 px that heal are 9.9 px from the middle.
    expect(withoutErased([speck], [erase(10, [105, 105])])).toEqual([]);
    expect(withoutErased([speck], [erase(9, [105, 105])])).toEqual([speck]);
    expect(withoutErased([scratch], [erase(30, [190, 120], [910, 120])])).toEqual([]);
    expect(withoutErased([scratch], [erase(30, [190, 120], [600, 120])])).toEqual([scratch]);
  });

  describe("with a long slanted mark", () => {
    const slanted: MarkPlace = {
      bbox: [100, 100, 900, 900],
      outline: { from: [100, 100], to: [900, 900], radius: 3 },
    };
    const inItsBox = [mark(700, 200, 710, 210), mark(490, 540, 500, 550)];

    it("removes it and not what lies in its box", () => {
      expect(withoutErased([slanted, ...inItsBox], [eraseMarks([slanted])])).toEqual(inItsBox);
      const both = eraseMarks([inItsBox[0], slanted]);
      expect(withoutErased([slanted, ...inItsBox], [both])).toEqual([inItsBox[1]]);
    });

    it("goes when it is brushed over from end to end", () => {
      expect(withoutErased([slanted], [erase(8, [98, 98], [902, 902])])).toEqual([]);
      expect(withoutErased([slanted], [erase(8, [98, 98], [800, 800])])).toEqual([slanted]);
      expect(withoutErased([slanted], [erase(5, [98, 98], [902, 902])])).toEqual([slanted]);
    });
  });

  it("ignores painted strokes", () => {
    const paint = { ...erase(500, [105, 105]), erase: false };
    expect(withoutErased([speck], [paint])).toEqual([speck]);
  });

  it("gives up on an endless sidecar rather than hanging", () => {
    const points = Array.from({ length: 4096 }, (_, i): [number, number] => [i % 2 ? 1e6 : -1e6, 5000]);
    const strokes = Array.from({ length: 100 }, () => erase(5, ...points));
    const marks = Array.from({ length: 2000 }, () => speck);
    const start = performance.now();
    expect(withoutErased(marks, strokes)).toHaveLength(2000);
    expect(performance.now() - start).toBeLessThan(2000);
  });
});

describe("eraseMarks", () => {
  it("covers a mark with a little room, whichever way it lies", () => {
    expect(eraseMarks([mark(10, 20, 30, 24)]).points).toEqual([
      [6, 16],
      [34, 28],
    ]);
  });
});

describe("what is erased for a long mark", () => {
  it("is a line along it, next to the boxes of others", () => {
    const slanted: MarkPlace = {
      bbox: [100, 100, 300, 300],
      outline: { from: [100, 100], to: [300, 300], radius: 3 },
    };
    expect(eraseMarks([mark(10, 20, 30, 24), slanted])).toMatchObject({
      boxes: true,
      points: [
        [6, 16],
        [34, 28],
        [100, 100],
        [300, 300],
      ],
      radii: [0, 7],
    });
  });

  it("is still the box where that is smaller", () => {
    const level: MarkPlace = {
      bbox: [100, 100, 300, 104],
      outline: { from: [100, 102], to: [300, 102], radius: 2 },
    };
    expect(eraseMarks([level])).toEqual({
      erase: true,
      radius: 1,
      boxes: true,
      points: [
        [96, 96],
        [304, 108],
      ],
    });
  });
});

describe("isInside", () => {
  it("goes by the middle of the mark", () => {
    const region: Bbox = [0, 0, 100, 100];
    expect(isInside([80, 80, 118, 118], region)).toBe(true);
    expect(isInside([80, 80, 122, 122], region)).toBe(false);
  });
});

describe("nextCurrentAfterRemoval", () => {
  it("lands on the ring that shifted into the removed slot", () => {
    // 3 rings, index 1 removed, 2 remain -> the old index-2 ring is now at 1
    expect(nextCurrentAfterRemoval(1, 2)).toBe(1);
  });

  it("wraps to 0 when the last ring in the list was removed", () => {
    expect(nextCurrentAfterRemoval(2, 2)).toBe(0);
  });

  it("returns -1 when nothing remains", () => {
    expect(nextCurrentAfterRemoval(0, 0)).toBe(-1);
  });

  it("stays at 0 removing the only ring's neighbor down to one", () => {
    expect(nextCurrentAfterRemoval(0, 1)).toBe(0);
  });
});
