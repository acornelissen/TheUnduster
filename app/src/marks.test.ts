// @vitest-environment jsdom
import { fireEvent, render, screen, waitFor } from "@testing-library/svelte";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App.svelte";
import type { Mark, Outline } from "./lib/ipc";
import { drawnRings, drawnStrokes, drawnTint } from "./lib/__mocks__/renderer";
import { drag, drawn, framePanel, openRoll, press, settled } from "./test/app";
import { frame, GENERATION, startBackend, type FakeBackend } from "./test/backend";

vi.mock("./lib/renderer");

let backend: FakeBackend;

const mark = (x: number, y: number, size: number): Mark => ({
  bbox: [x, y, x + size, y + size],
  area: size * size,
  confidence: 0.9,
});
const MARKS = [mark(1000, 1000, 40), mark(3000, 2000, 20), mark(200, 300, 4)];

beforeEach(() => {
  backend = startBackend();
  backend.on("components", () => ({ total: MARKS.length, marks: MARKS }));
});

async function openDetectedRoll() {
  await openRoll();
  await settled();
}

const status = () => framePanel().textContent;

describe("the smallest mark", () => {
  const slider = () => screen.getByRole<HTMLInputElement>("slider", { name: /smaller than/ });

  it("is sent for the frame, applied to its marks, and named", async () => {
    await openDetectedRoll();
    expect(slider().getAttribute("aria-valuetext")).toBe("any size");
    await fireEvent.input(slider(), { target: { value: "3" } });
    expect(slider().getAttribute("aria-valuetext")).toBe("8 px");
    await waitFor(() => expect(backend.callsTo("set_frame_threshold")).toHaveLength(1));
    expect(backend.callsTo("set_frame_threshold")[0]).toEqual({
      index: 0,
      threshold: 0.5,
      minArea: 8,
      generation: GENERATION,
    });
    expect(backend.callsTo("components").at(-1)).toMatchObject({ threshold: 0.5, minArea: 8 });
    expect(status()).toContain("smaller than 8 px");
  });

  it("belongs to the frame", async () => {
    await openDetectedRoll();
    await fireEvent.input(slider(), { target: { value: "3" } });
    await press(".");
    await settled();
    expect(slider().getAttribute("aria-valuetext")).toBe("any size");
    await press(",");
    await settled();
    expect(slider().getAttribute("aria-valuetext")).toBe("8 px");
    // Also saved, though the frame was left right after.
    await waitFor(() => expect(backend.callsTo("set_frame_threshold")).toHaveLength(1));
  });
});

describe("the smallest mark a frame starts with", () => {
  const slider = () => screen.getByRole<HTMLInputElement>("slider", { name: /smaller than/ });
  const found = (index: number, min_area: number) =>
    backend.emit("roll-progress", { index, count: 3, bboxes: [], min_area, generation: GENERATION });

  it("comes with the first search, and the panel says so", async () => {
    await openDetectedRoll();
    expect(status()).toContain("Specks of any size are marked.");
    await found(0, 32);
    await found(1, 16);
    await settled();
    expect(slider().getAttribute("aria-valuetext")).toBe("32 px");
    expect(status()).toContain("Specks smaller than 32 px are left out.");
    await waitFor(() =>
      expect(backend.callsTo("components").at(-1)).toMatchObject({ id: 100, minArea: 32 }),
    );
    // The app's choice is not the operator's: nothing to save.
    expect(backend.callsTo("set_frame_threshold")).toEqual([]);
    await press(".");
    await settled();
    expect(slider().getAttribute("aria-valuetext")).toBe("16 px");
  });

  it("does not replace one that was just set", async () => {
    await openDetectedRoll();
    await fireEvent.input(slider(), { target: { value: "3" } });
    await found(0, 32);
    await settled();
    expect(slider().getAttribute("aria-valuetext")).toBe("8 px");
    await waitFor(() =>
      expect(backend.callsTo("set_frame_threshold")).toMatchObject([{ index: 0, minArea: 8 }]),
    );
  });

  it("goes with the marks of another detector", async () => {
    await openDetectedRoll();
    await found(0, 32);
    await backend.emit("roll-revised", {
      generation: GENERATION,
      frames: [{ index: 0, threshold: 0.5, min_area: 0, look_again: false }],
    });
    await found(0, 8);
    await backend.emit("job-done", { kind: "detect", index: 0, generation: GENERATION });
    await settled();
    expect(slider().getAttribute("aria-valuetext")).toBe("8 px");
  });

  it("comes with the search of a single scan", async () => {
    backend.on("components", () => Promise.reject("no detection"));
    backend.on("detect", ({ id }) => {
      backend.on("components", () => ({ total: MARKS.length, marks: MARKS }));
      return { id, min_area: 16 };
    });
    backend.on("plugin:dialog|open", () => "/scans/one.tif");
    render(App);
    await fireEvent.click(screen.getAllByRole("button", { name: "Open scan" })[0]);
    await fireEvent.click(await screen.findByRole("button", { name: "Look for dust" }));
    await settled();
    expect(slider().getAttribute("aria-valuetext")).toBe("16 px");
    expect(backend.callsTo("components").at(-1)).toMatchObject({ minArea: 16 });
  });
});

describe("the red tint", () => {
  it("is only on marks that will be cleaned", async () => {
    await openDetectedRoll();
    await drawn();
    const at = () => drawnTint()!.within?.map(({ x, y }) => [x, y]);
    // The 4000 x 3000 image fits the 1000 x 750 canvas at a quarter.
    expect(at()).toEqual([[255, 255], [752.5, 502.5], [50.5, 75.5]]);
    await drag([100, 100], [900, 700], { shiftKey: true });
    await press("Delete");
    await drawn();
    expect(at()).toEqual([[50.5, 75.5]]);
  });

  it("is everywhere when some marks are not listed", async () => {
    backend.on("components", () => ({ total: 168_000, marks: MARKS }));
    await openDetectedRoll();
    await drawn();
    expect(drawnTint()).toMatchObject({ enabled: true, within: undefined });
  });
});

describe("going through the marks", () => {
  it("shows what a scan finds on the frame that is open", async () => {
    let scanned = false;
    backend.on("components", () =>
      scanned ? { total: 3, marks: MARKS } : Promise.reject("no detection"),
    );
    await openDetectedRoll();
    expect(status()).not.toContain("marks to clean");
    scanned = true;
    await backend.emit("tiles-revised", { id: 100, revs: { healed: 0, probs: 1 } });
    await settled();
    expect(status()).toContain("3 marks to clean");
    await press("z");
    expect(status()).toContain("Mark 1 of 3, 1,600 px, 90% sure");
  });

  it("says there are more than it lists", async () => {
    backend.on("components", () => ({ total: 168_000, marks: MARKS }));
    await openDetectedRoll();
    expect(status()).toContain("2,000+ marks to clean");
  });

  it("starts at the most prominent one and describes it", async () => {
    await openDetectedRoll();
    await press("z");
    expect(status()).toContain("Mark 1 of 3, 1,600 px, 90% sure");
    await press("Z", { shiftKey: true });
    expect(status()).toContain("Mark 3 of 3, 16 px");
  });

  it("ignores marks that arrive for a frame it has left", async () => {
    await openDetectedRoll();
    let answer = (_: unknown) => {};
    backend.on("components", () => new Promise((resolve) => (answer = resolve)));
    await backend.emit("job-queued", { kind: "detect", index: 0, generation: 7 });
    await backend.emit("job-done", { kind: "detect", index: 0, generation: 7 });
    backend.on("components", () => ({ total: 1, marks: [mark(5, 5, 5)] }));
    await press(".");
    await settled();
    answer({ total: 3, marks: MARKS });
    await settled();
    expect(status()).toContain("1 mark to clean");
    await press("z");
    expect(status()).toContain("Mark 1 of 1, 25 px");
  });
});

describe("removing marks", () => {
  // The 4000 x 3000 image fits the 1000 x 750 canvas at a quarter.
  const overTheFirstTwo: [[number, number], [number, number]] = [
    [100, 100],
    [900, 700],
  ];
  const sentStrokes = () => backend.callsTo("set_frame_strokes").at(-1)!.strokes;
  const removeButton = () => screen.queryByRole("button", { name: /^Keep (this|these)/ });

  it("removes every mark in the area dragged over, and one undo brings them back", async () => {
    await openDetectedRoll();
    await drag(...overTheFirstTwo, { shiftKey: true });
    expect(status()).toContain("2 marks in the selected area");
    expect(removeButton()!.textContent!.trim()).toBe("Keep these 2 marks");
    await press("Delete");
    expect(status()).toContain("1 mark to clean");
    expect(sentStrokes()).toEqual([
      {
        erase: true,
        radius: 1,
        boxes: true,
        points: [
          [996, 996],
          [1044, 1044],
          [2996, 1996],
          [3024, 2024],
        ],
      },
    ]);
    await press("z", { metaKey: true });
    expect(status()).toContain("3 marks to clean");
    expect(sentStrokes()).toEqual([]);
  });

  it("works without a mouse", async () => {
    await openDetectedRoll();
    await press("r");
    await press("Enter");
    expect(status()).toContain("3 marks in the selected area");
    await press("Backspace");
    expect(status()).toContain("No marks to clean");
    await press("Escape");
    expect(screen.getByRole("button", { name: "Keep marks in an area" }).getAttribute("aria-pressed")).toBe("false");
  });

  it("includes the marks the list has no room for", async () => {
    backend.on("components", () => ({ total: 9000, marks: MARKS }));
    await openDetectedRoll();
    await drag([200, 200], [300, 300], { shiftKey: true });
    await press("Delete");
    expect(sentStrokes()[0].points).toEqual([
      [996, 996],
      [1044, 1044],
      [796, 796],
      [1204, 1204],
    ]);
  });

  it("outlines a large area that is kept, and shows the picture in it", async () => {
    backend.on("components", () => ({ total: 9000, marks: MARKS }));
    await openDetectedRoll();
    await drag([200, 200], [300, 300], { shiftKey: true });
    await press("Delete");
    await drawn();
    // The area and the 4 px around it, at a quarter of its size.
    const [near, far] = [199, 301];
    const lines = drawnStrokes().filter(({ ax, ay, bx, by }) => Math.hypot(bx - ax, by - ay) > 50);
    expect(new Set(lines.map(({ ax, ay, bx, by }) => [ax, ay, bx, by].join()))).toEqual(
      new Set([
        [near, near, far, near].join(),
        [far, near, far, far].join(),
        [far, far, near, far].join(),
        [near, far, near, near].join(),
      ]),
    );
    // Nothing thick enough to hide the picture.
    expect(Math.max(...drawnStrokes().map(({ r }) => r))).toBeLessThan(10);
    // Thousands are left elsewhere, so the tint is everywhere but there.
    expect(drawnTint()).toMatchObject({ enabled: true, within: undefined });
    expect(drawnTint()!.except).toContainEqual([near, near, far, far]);

    await press("z", { metaKey: true });
    await drawn();
    expect(drawnStrokes()).toEqual([]);
    expect(drawnTint()!.except).toEqual([]);
  });

  it("removes the selected mark and goes on to the next", async () => {
    await openDetectedRoll();
    await press("z");
    await fireEvent.click(removeButton()!);
    expect(status()).toContain("2 marks to clean");
    expect(status()).toContain("Mark 1 of 2, 400 px");
    expect(document.activeElement).toBe(screen.getByRole("application"));
  });

  it("shows beforehand which other marks a long slanted one takes along", async () => {
    // Its box spans the picture. Two specks lie in it, one of them listed first.
    const slanted: Mark = { bbox: [100, 100, 3900, 2900], area: 9000, confidence: 0.9 };
    const outside = mark(3950, 20, 10);
    const marks = [mark(500, 2500, 100), slanted, mark(3000, 300, 10), outside];
    backend.on("components", () => ({ total: marks.length, marks }));
    await openDetectedRoll();
    await press("z");
    await press("z");
    expect(status()).toContain("Mark 2 of 4");
    expect(status()).toContain("with 2 marks next to it");
    expect(removeButton()!.textContent!.trim()).toBe("Keep these 3 marks");
    await drawn();
    const [plain, amber] = drawnRings();
    expect([plain.rings.length, amber.rings.length]).toEqual([1, 3]);
    await press("Delete");
    expect(status()).toContain("1 mark to clean");
    expect(status()).toContain("Mark 1 of 1");
  });

  it("leaves the marks beside a long slanted one alone", async () => {
    const outline = { from: [100, 100], to: [3900, 2900], radius: 3 } as Outline;
    const slanted: Mark = { bbox: [98, 98, 3902, 2902], area: 9000, confidence: 0.9, outline };
    const marks = [slanted, mark(500, 2500, 100), mark(3000, 300, 10)];
    backend.on("components", () => ({ total: marks.length, marks }));
    await openDetectedRoll();
    await press("z");
    expect(removeButton()!.textContent!.trim()).toBe("Keep this mark");
    await drawn();
    const [plain, amber] = drawnRings();
    expect([plain.rings.length, amber.rings.length]).toEqual([2, 1]);
    expect(amber.rings[0].arm).toBeDefined();
    await press("Delete");
    expect(status()).toContain("2 marks to clean");
    expect(sentStrokes()).toEqual([
      { erase: true, radius: 1, boxes: true, points: [[100, 100], [3900, 2900]], radii: [7] },
    ]);
  });

  describe("asks the backend what is left", () => {
    /** Answers by the number of strokes it is asked with. */
    const answering = (...totals: number[]) =>
      backend.on("components", ({ strokes }) => {
        const total = totals[strokes.length];
        return { total, marks: strokes.length > 0 ? [mark(200, 300, 4)] : MARKS };
      });

    it("and counts the unlisted ones an area took too", async () => {
      answering(2700, 900);
      await openDetectedRoll();
      await drag(...overTheFirstTwo, { shiftKey: true });
      await press("Delete");
      await waitFor(() => expect(status()).toContain("900 marks to clean"));
      expect(backend.callsTo("components").at(-1)!.strokes).toEqual(sentStrokes());
      const asked = backend.callsTo("components").length;
      await press("z", { metaKey: true });
      expect(status()).toContain("2,000+ marks to clean"); // at once, from before
      await press("z", { metaKey: true, shiftKey: true });
      expect(status()).toContain("900 marks to clean");
      expect(backend.callsTo("components")).toHaveLength(asked);
    });

    it("and counts the unlisted ones that were removed when the frame was last open", async () => {
      answering(2700, 900);
      const strokes = [{ erase: true, radius: 1, boxes: true, points: [[900, 900], [3100, 2100]] }];
      backend.on("open_roll", ({ dir }) => ({
        dir,
        frames: [frame(0, { strokes })],
        generation: GENERATION,
        notice: null,
        film: "negative",
      }));
      await openDetectedRoll();
      expect(status()).toContain("900 marks to clean");
    });

    it("and goes by its own answer when the backend has none", async () => {
      backend.on("components", ({ strokes }) =>
        strokes.length > 0
          ? Promise.reject("too many large brush strokes to apply")
          : { total: 3, marks: MARKS },
      );
      await openDetectedRoll();
      await press("z");
      await press("Delete");
      const asked = backend.callsTo("components").length;
      await waitFor(() => expect(backend.callsTo("components").length).toBeGreaterThan(asked));
      await settled();
      expect(status()).toContain("2 marks to clean");
    });

    it("and drops a mark that several strokes cover together", async () => {
      answering(3, 3, 1);
      await openDetectedRoll();
      await press("e");
      await drag([10, 10], [20, 10]);
      await drag([10, 20], [20, 20]);
      expect(status()).toContain("3 marks to clean");
      await waitFor(() => expect(status()).toContain("1 mark to clean"));
    });

    it("and does not mix a new detection with the one before", async () => {
      answering(3, 1);
      await openDetectedRoll();
      await press("z");
      await press("Delete");
      let answer = (_: unknown) => {};
      backend.on("components", () => new Promise((resolve) => (answer = resolve)));
      await backend.emit("job-queued", { kind: "detect", index: 0, generation: 7 });
      await backend.emit("job-done", { kind: "detect", index: 0, generation: 7 });
      expect(status()).toContain("2 marks to clean"); // until the answer is here
      answer({ total: 7, marks: [mark(200, 300, 4)] });
      await settled();
      expect(status()).toContain("7 marks to clean");
      await press("z", { metaKey: true });
      expect(status()).toContain("7 marks to clean"); // not the 3 of before
    });

    it("and keeps the selected mark selected", async () => {
      backend.on("components", ({ strokes }) => ({ total: 3 - strokes.length, marks: MARKS }));
      await openDetectedRoll();
      await press("z");
      await press("Delete");
      await press("z");
      expect(status()).toContain("Mark 2 of 2");
      const asked = backend.callsTo("components").length;
      await waitFor(() => expect(backend.callsTo("components").length).toBeGreaterThan(asked));
      await settled();
      expect(status()).toContain("Mark 2 of 2");
    });
  });

  it("keeps removed marks away when the marks are fetched again", async () => {
    await openDetectedRoll();
    await press("z");
    await press("Delete");
    await fireEvent.input(screen.getByRole("slider", { name: "How much to clean" }), {
      target: { value: "0.4" },
    });
    await waitFor(() => expect(status()).toContain("2 marks to clean"));
    await press("0"); // z had zoomed in on the first one
    await drawn();
    expect(drawnRings().flatMap((pass) => pass.rings)).toHaveLength(2);
  });

  it("works on the marks a scan stored, before any detection is loaded", async () => {
    backend.on("components", () => Promise.reject("no detection"));
    backend.on("open_roll", ({ dir }) => ({
      dir,
      film: "negative",
      frames: [frame(0, { defect_count: 3, bboxes: MARKS.map((m) => m.bbox) })],
      generation: GENERATION,
      notice: null,
    }));
    await openRoll();
    await press("z");
    expect(status()).toContain("Mark 1 of 3");
    await press("Delete");
    expect(status()).toContain("Mark 1 of 2");
    expect(sentStrokes()).toHaveLength(1);
  });
});
