// @vitest-environment jsdom
import { fireEvent, screen } from "@testing-library/svelte";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { drawnRings } from "./lib/__mocks__/renderer";
import type { Bbox, Mark } from "./lib/ipc";
import { drag, drawn, openRoll, press, settled } from "./test/app";
import { startBackend, type FakeBackend } from "./test/backend";

vi.mock("./lib/renderer");

/** Near the top left of the stored image, so near the top right of the one
 * on screen. */
const SPECK: Mark = { bbox: [780, 580, 820, 620], area: 1600, confidence: 0.9 };
// The upright 3000 x 4000 image fits the 1000 x 750 canvas at this zoom.
const ZOOM = 750 / 4000;
const SPECK_ON_SCREEN: [number, number] = [500 + (1500 - 600) * ZOOM, 800 * ZOOM];

let backend: FakeBackend;
beforeEach(async () => {
  backend = startBackend();
  backend.on("activate_frame", () => ({
    id: 1,
    width: 4000,
    height: 3000,
    levels: [
      { width: 4000, height: 3000 },
      { width: 2000, height: 1500 },
    ],
    revs: { healed: 0, probs: 1 },
    orientation: 6,
    profile_ignored: false,
  }));
  backend.on("components", () => ({ total: 1, marks: [SPECK] }));
  await openRoll();
  await settled();
});

const lastStroke = () => backend.callsTo("set_frame_strokes").at(-1)!.strokes.at(-1);

function around([[x0, y0], [x1, y1]]: [number, number][], [ax, ay, bx, by]: Bbox) {
  expect(x0).toBeCloseTo(ax);
  expect(y0).toBeCloseTo(ay);
  expect(x1).toBeCloseTo(bx);
  expect(y1).toBeCloseTo(by);
}

describe("a scan that lies on its side", () => {
  it("has its rings where the marks are on the upright picture", async () => {
    await drawn();
    const [ring] = drawnRings()[0].rings;
    expect(ring.x).toBeCloseTo(SPECK_ON_SCREEN[0]);
    expect(ring.y).toBeCloseTo(SPECK_ON_SCREEN[1]);
  });

  it("keeps strokes in the coordinates of the stored image", async () => {
    await press("b");
    const [x, y] = SPECK_ON_SCREEN;
    // Downwards on screen is to the right as stored.
    await drag([x, y], [x, y + 100 * ZOOM]);
    around(lastStroke().points, [800, 600, 900, 600]);
  });

  it("pans, zooms and moves the brush the way the screen lies", async () => {
    await press("1"); // around the middle, stored (2000, 1500)
    await press("ArrowRight"); // 64 px further right is 64 stored rows back
    await press("b");
    await press("ArrowDown"); // 16 px down is 16 stored columns on
    await press("Enter");
    expect(lastStroke().points).toEqual([[2016, 1436]]);
  });

  it("keeps what is under the pointer there while zooming", async () => {
    const [clientX, clientY] = SPECK_ON_SCREEN;
    await fireEvent.wheel(screen.getByRole("application"), { deltaY: -120, clientX, clientY });
    await drawn();
    const [ring] = drawnRings()[0].rings;
    expect(ring.x).toBeCloseTo(clientX);
    expect(ring.y).toBeCloseTo(clientY);
  });

  it("selects the area under the pointer", async () => {
    const [x, y] = SPECK_ON_SCREEN;
    await drag([x - 20, y - 20], [x + 20, y + 20], { shiftKey: true });
    await press("Delete");
    around(lastStroke().points, [776, 576, 824, 624]);
  });

  it("fills the canvas with a mark by its upright size", async () => {
    // 100 wide on screen: 800 px of height leave room to spare at 100%.
    backend.on("components", () => ({
      total: 1,
      marks: [{ ...SPECK, bbox: [0, 0, 1500, 100] }],
    }));
    await press(".");
    await settled();
    await press("z");
    await drawn();
    const ring = drawnRings().at(-1)!.rings[0];
    expect(ring.r - 4).toBeCloseTo(750 / 1.2 / 2);
    expect([ring.x, ring.y]).toEqual([500, 375]);
  });
});
