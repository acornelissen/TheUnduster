import { describe, expect, it } from "vitest";
import type { Bbox } from "./ipc";
import { groupMarks } from "./rings";

const speck = (x: number, y: number): Bbox => [x - 2, y - 2, x + 2, y + 2];

describe("groupMarks", () => {
  it("gives every mark its ring at 100% and closer", () => {
    const boxes = [speck(100, 100), speck(103, 100)];
    expect(groupMarks(boxes, 1)).toEqual({ single: boxes, groups: [] });
  });

  it("groups neighbours under the most prominent one when zoomed out", () => {
    const boxes = [speck(500, 500), speck(560, 500), speck(1500, 500)];
    expect(groupMarks(boxes, 0.1)).toEqual({ single: [boxes[2]], groups: [boxes[0]] });
    // Far enough apart on screen at half size: nothing to group.
    expect(groupMarks([boxes[0], speck(600, 500)], 0.5).groups).toEqual([]);
  });

  it("finds a neighbour on the other side of a grid line", () => {
    // Squares are 480 image px wide at this zoom.
    const boxes = [speck(478, 478), speck(482, 482)];
    expect(groupMarks(boxes, 0.1).groups).toEqual([boxes[0]]);
  });

  it("never hides a mark that is large on screen", () => {
    const scratch: Bbox = [0, 480, 1000, 520];
    const boxes = [scratch, speck(500, 500)];
    expect(groupMarks(boxes, 0.1).single).toEqual(boxes);
  });

  it("leaves the picture visible however many marks there are", () => {
    const boxes = Array.from({ length: 2000 }, (_, i) => speck((i % 50) * 80, Math.floor(i / 50) * 75));
    const { single, groups } = groupMarks(boxes, 0.2); // 800 x 600 on screen
    const covered = groups.length * Math.PI * 18 ** 2 + single.length * Math.PI * 12 ** 2;
    expect(covered / (800 * 600)).toBeLessThan(0.5);
  });
});
