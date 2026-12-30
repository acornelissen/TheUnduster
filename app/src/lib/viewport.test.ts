import { describe, expect, it } from "vitest";
import type { MarkPlace, Outline } from "./ipc";
import {
  boxOf,
  fitZoom,
  imageInView,
  imageToScreen,
  pickLevel,
  ringForMark,
  ringsFor,
  screenToImage,
  toDisplay,
  toImage,
  visibleTiles,
  wheelZoomFactor,
  type Level,
  type Orientation,
  type View,
} from "./viewport";

const ORIENTATIONS: Orientation[] = [1, 2, 3, 4, 5, 6, 7, 8];

/** Centred on image point (1000, 600) at 100%, on an 800 x 600 canvas. */
const view = (change: Partial<View> = {}): View => ({
  orientation: 1,
  zoom: 1,
  centerX: 1000,
  centerY: 600,
  canvasW: 800,
  canvasH: 600,
  ...change,
});

const LEVELS: Level[] = [
  { width: 2000, height: 1200 },
  { width: 1000, height: 600 },
  { width: 500, height: 300 },
];

describe("pickLevel", () => {
  it("uses level 0 at 100% and above", () => {
    expect(pickLevel(LEVELS, 1)).toBe(0);
    expect(pickLevel(LEVELS, 2.5)).toBe(0);
  });
  it("steps down as zoom halves", () => {
    expect(pickLevel(LEVELS, 0.5)).toBe(1);
    expect(pickLevel(LEVELS, 0.25)).toBe(2);
  });
  it("clamps to the coarsest level", () => {
    expect(pickLevel(LEVELS, 0.01)).toBe(2);
  });
});

describe("fitZoom", () => {
  it("fits the long edge", () => {
    expect(fitZoom(LEVELS[0], 1, 1000, 1000)).toBeCloseTo(0.5);
    expect(fitZoom(LEVELS[0], 1, 4000, 300)).toBeCloseTo(0.25);
  });
  it("goes by the upright size", () => {
    expect(fitZoom(LEVELS[0], 3, 4000, 300)).toBeCloseTo(0.25);
    expect(fitZoom(LEVELS[0], 6, 600, 1000)).toBeCloseTo(0.5);
  });
});

describe("orientation", () => {
  // EXIF 2.3, tag 274: which side of the upright picture the stored first row
  // and first column are on.
  it.each([
    [1, "top", "left"],
    [2, "top", "right"],
    [3, "bottom", "right"],
    [4, "bottom", "left"],
    [5, "left", "top"],
    [6, "right", "top"],
    [7, "right", "bottom"],
    [8, "left", "bottom"],
  ] as [Orientation, string, string][])("%i has its first row at the %s", (o, row, column) => {
    const side = ([x, y]: number[]) => (x < 0 ? "left" : x > 0 ? "right" : y < 0 ? "top" : "bottom");
    expect(side(toDisplay(o, [0, -1]))).toBe(row);
    expect(side(toDisplay(o, [-1, 0]))).toBe(column);
  });

  it.each(ORIENTATIONS)("%i leads back to the same place", (orientation) => {
    const [x, y] = toImage(orientation, toDisplay(orientation, [3, -7]));
    expect([x, y]).toEqual([3, -7]);
    const turned = view({ orientation, zoom: 0.3 });
    for (const point of [[0, 0], [1999, 3], [150.5, 1200]] as [number, number][]) {
      const back = screenToImage(turned, imageToScreen(turned, point));
      expect(back[0]).toBeCloseTo(point[0]);
      expect(back[1]).toBeCloseTo(point[1]);
    }
  });

  it.each(ORIENTATIONS)("%i draws the tiles without gaps or overlaps", (orientation) => {
    const zoom = fitZoom(LEVELS[0], orientation, 800, 600);
    const tiles = visibleTiles(LEVELS, view({ orientation, zoom })).filter((t) => t.level === 1);
    expect(tiles).toHaveLength(4);
    const boxes = tiles.map((t) => boxOf(t.corners[0], t.corners[3]));
    const area = boxes.reduce((sum, [x0, y0, x1, y1]) => sum + (x1 - x0) * (y1 - y0), 0);
    const around = boxes.reduce((a, b) => [
      Math.min(a[0], b[0]),
      Math.min(a[1], b[1]),
      Math.max(a[2], b[2]),
      Math.max(a[3], b[3]),
    ]);
    const [w, h] = orientation < 5 ? [2000, 1200] : [1200, 2000];
    expect(around[2] - around[0]).toBeCloseTo(w * zoom);
    expect(around[3] - around[1]).toBeCloseTo(h * zoom);
    expect(area).toBeCloseTo(w * h * zoom * zoom);
    expect(around[0]).toBeCloseTo((800 - w * zoom) / 2);
  });

  it("puts the first stored pixel at the top right of a scan that lies on its side", () => {
    const [tile] = visibleTiles(LEVELS, view({ orientation: 6, zoom: 0.3 })).filter(
      (t) => t.level === 1,
    );
    const [topLeft, topRight, bottomLeft] = tile.corners;
    expect(topLeft).toEqual([400 + 600 * 0.3, 300 - 1000 * 0.3]);
    expect(topRight[1]).toBeGreaterThan(topLeft[1]);
    expect(bottomLeft[0]).toBeLessThan(topLeft[0]);
  });
});

describe("screenToImage", () => {
  it("maps the middle of the canvas to that of the view", () => {
    expect(screenToImage(view({ zoom: 0.5 }), [400, 300])).toEqual([1000, 600]);
  });
  it("scales offsets by zoom", () => {
    // 100 canvas px right of the middle at zoom 0.5 = 200 image px
    expect(screenToImage(view({ zoom: 0.5 }), [500, 300])).toEqual([1200, 600]);
  });
});

describe("imageInView", () => {
  it("is as wide as the canvas is high for a scan on its side", () => {
    expect(imageInView(view({ orientation: 8 }))).toEqual([700, 200, 1300, 1000]);
  });
});

describe("visibleTiles", () => {
  it("covers the viewport at 100% around the center", () => {
    const tiles = visibleTiles(LEVELS, view());
    const sharp = tiles.filter((t) => t.level === 0);
    expect(sharp.length).toBeGreaterThan(0);
    // viewport spans image px 600..1400 x 300..900 -> tiles 1..2 x 0..1
    const keys = new Set(sharp.map((t) => `${t.tx},${t.ty}`));
    for (const k of ["1,0", "2,0", "1,1", "2,1"]) {
      expect(keys.has(k)).toBe(true);
    }
  });

  it("orders coarse level before sharp level", () => {
    const tiles = visibleTiles(LEVELS, view());
    const levels = tiles.map((t) => t.level);
    const firstSharp = levels.indexOf(0);
    const lastCoarse = levels.lastIndexOf(1);
    expect(lastCoarse).toBeLessThan(firstSharp === -1 ? Infinity : firstSharp);
  });

  it("never emits tiles outside the grid", () => {
    const tiles = visibleTiles(LEVELS, view({ zoom: 0.1, canvasW: 4000, canvasH: 4000 }));
    for (const t of tiles) {
      const l = LEVELS[t.level];
      expect(t.tx).toBeGreaterThanOrEqual(0);
      expect(t.ty).toBeGreaterThanOrEqual(0);
      expect(t.tx).toBeLessThan(Math.ceil(l.width / 512));
      expect(t.ty).toBeLessThan(Math.ceil(l.height / 512));
    }
  });

  it("screen rects scale with zoom", () => {
    const [first] = visibleTiles(LEVELS, view()).filter(
      (t) => t.level === 0,
    );
    expect(first.corners[1][0] - first.corners[0][0]).toBeCloseTo(512);
    const [half] = visibleTiles(LEVELS, view({ zoom: 0.5 })).filter(
      (t) => t.level === 1,
    );
    // level-1 tile is 512 level-1 px = 1024 level-0 px, at zoom 0.5 -> 512 screen px
    expect(half.corners[1][0] - half.corners[0][0]).toBeCloseTo(512);
  });
});

describe("ringsFor", () => {
  it("maps a centered bbox to the canvas center", () => {
    // canvas 800x600, viewport centered at image (1000, 600), zoom 1:
    // a bbox centered exactly at (1000, 600) maps to screen (400, 300).
    const rings = ringsFor([{ bbox: [980, 580, 1020, 620] }], view(), 12);
    expect(rings).toHaveLength(1);
    expect(rings[0].x).toBeCloseTo(400);
    expect(rings[0].y).toBeCloseTo(300);
    // bbox extent is 40x40 image px; at zoom 1, radius = max(20, 12) = 20
    expect(rings[0].r).toBeCloseTo(20);
  });

  it("enforces the minimum radius for small defects", () => {
    const rings = ringsFor([{ bbox: [998, 598, 1002, 602] }], view(), 12);
    expect(rings[0].r).toBeCloseTo(12);
  });

  it("scales radius with zoom", () => {
    const rings = ringsFor([{ bbox: [980, 580, 1020, 620] }], view({ zoom: 0.5 }), 12);
    // extent 40 image px * zoom 0.5 / 2 = 10, below minR -> clamped to 12
    expect(rings[0].r).toBeCloseTo(12);
    const rings2 = ringsFor([{ bbox: [900, 500, 1100, 700] }], view({ zoom: 0.5 }), 12);
    // extent 200 image px * zoom 0.5 / 2 = 50
    expect(rings2[0].r).toBeCloseTo(50);
  });

  it("filters bboxes fully offscreen", () => {
    const rings = ringsFor(
      [
        { bbox: [980, 580, 1020, 620] }, // centered, onscreen
        { bbox: [10000, 10000, 10010, 10010] }, // far offscreen
      ],
      view(),
      12,
    );
    expect(rings).toHaveLength(1);
  });

  it("keeps a long ring whose middle is out of view", () => {
    const outline = { from: [1390, 600], to: [3000, 600], radius: 2 } as Outline;
    expect(ringsFor([{ bbox: [1390, 598, 3000, 602], outline }], view(), 12)).toHaveLength(1);
  });

  it("keeps a ring whose circle still overlaps the canvas edge", () => {
    // bbox center maps just past the right edge, but its radius reaches back in
    const rings = ringsFor([{ bbox: [1390, 580, 1430, 620] }], view(), 12);
    // screen x = (1410 - 1000) * 1 + 400 = 810, r = max(20, 12) = 20;
    // circle spans 790..830, canvas right edge is 800 -> still overlaps
    expect(rings).toHaveLength(1);
  });
});

describe("ringForMark", () => {
  it("matches what ringsFor computes for the same box", () => {
    const ring = ringForMark({ bbox: [980, 580, 1020, 620] }, view(), 12);
    expect(ring.x).toBeCloseTo(400);
    expect(ring.y).toBeCloseTo(300);
    expect(ring.r).toBeCloseTo(20);
  });

  it("goes along a long mark, and turns with the picture", () => {
    const scratch: MarkPlace = {
      bbox: [900, 500, 1100, 700],
      outline: { from: [900, 700], to: [1100, 500], radius: 3 },
    };
    const ring = ringForMark(scratch, view({ zoom: 0.5 }), 12);
    expect(ring).toEqual({ x: 400, y: 300, r: 12, arm: [50, -50] });
    const turned = ringForMark(scratch, view({ orientation: 6 }), 2);
    expect(turned).toEqual({ x: 400, y: 300, r: 3, arm: [100, 100] });
  });

  it("does not filter offscreen boxes, unlike ringsFor", () => {
    const offscreen: MarkPlace = { bbox: [10000, 10000, 10010, 10010] };
    expect(ringsFor([offscreen], view(), 12)).toHaveLength(0);
    const ring = ringForMark(offscreen, view(), 12);
    expect(ring.x).toBeGreaterThan(800);
    expect(ring.y).toBeGreaterThan(600);
  });
});

describe("wheelZoomFactor", () => {
  it("is 1 for zero delta", () => {
    expect(wheelZoomFactor(0, false)).toBe(1);
  });

  it("zooms in on negative delta, out on positive, proportionally", () => {
    expect(wheelZoomFactor(-40, false)).toBeGreaterThan(1);
    expect(wheelZoomFactor(40, false)).toBeLessThan(1);
    // small trackpad delta moves less than a large one
    expect(wheelZoomFactor(-4, false)).toBeLessThan(wheelZoomFactor(-40, false));
  });

  it("clamps a detented mouse-wheel notch", () => {
    expect(wheelZoomFactor(-120, false)).toBe(1.35);
    expect(wheelZoomFactor(120, false)).toBe(1 / 1.35);
  });

  it("responds more strongly to pinch (ctrlKey) at the same delta", () => {
    expect(wheelZoomFactor(-10, true)).toBeGreaterThan(wheelZoomFactor(-10, false));
  });
});
