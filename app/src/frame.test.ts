// @vitest-environment jsdom
/** The way of one frame: marks, cleaning, a look at the result, the next. */
import { cleanup, fireEvent, screen } from "@testing-library/svelte";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Mark } from "./lib/ipc";
import { drag, framePanel, mainButton, openRoll, press, settled } from "./test/app";
import { frame, GENERATION, startBackend, type FakeBackend } from "./test/backend";

vi.mock("./lib/renderer");

const mark = (x: number, y: number, size: number): Mark => ({
  bbox: [x, y, x + size, y + size],
  area: size * size,
  confidence: 0.9,
});
const MARKS = [mark(1000, 1000, 40), mark(3000, 2000, 20), mark(200, 300, 4)];

let backend: FakeBackend;
beforeEach(() => {
  backend = startBackend();
  backend.on("components", () => ({ total: MARKS.length, marks: MARKS }));
});
afterEach(cleanup);

const heals = () => backend.callsTo("enqueue_job").filter((job) => job.kind === "heal");
const strokes = () => backend.callsTo("set_frame_strokes").at(-1)?.strokes ?? [];
const showing = () =>
  ["Original", "Marks", "Cleaned"].find(
    (name) => screen.getByRole("button", { name }).ariaPressed === "true",
  );
const states = () =>
  screen.getAllByRole("option").map((o) => o.getAttribute("aria-label")!.split(", ")[1]);

async function opened() {
  await openRoll();
  await settled();
}

/** The cleaning of frame `index`, on screen as image `id`, ends. */
async function cleaned(id: number, index: number) {
  const job = { kind: "heal", index, generation: GENERATION };
  await backend.emit("job-started", job);
  await backend.emit("tiles-revised", { id, revs: { healed: 1, probs: 0 } });
  await backend.emit("job-done", job);
  await settled();
}

describe("cleaning", () => {
  it("never starts by itself", async () => {
    await opened();
    await backend.emit("roll-done", { generation: GENERATION, detector_problem: null });
    for (const key of [".", ".", ",", " ", "z", "m"]) await press(key);
    await new Promise((done) => setTimeout(done, 300));
    expect(heals()).toEqual([]);
    expect(mainButton().textContent).toBe("Clean this frame");
  });

  it("starts with the button, for the frame on screen, and shows the result", async () => {
    await opened();
    await fireEvent.click(mainButton());
    await settled();
    expect(heals()).toEqual([{ kind: "heal", index: 0, front: true }]);
    expect(mainButton().textContent).toBe("Cleaning");
    await fireEvent.click(mainButton());
    expect(heals()).toHaveLength(1);
    await cleaned(100, 0);
    expect(showing()).toBe("Cleaned");
    expect(mainButton().textContent).toBe("Looks good, next frame");
  });

  it("can be stopped, and started again", async () => {
    await opened();
    await fireEvent.click(mainButton());
    await fireEvent.click(screen.getByRole("button", { name: "Stop" }));
    expect(backend.callsTo("cancel_job")).toEqual([{ kind: "heal", index: 0 }]);
    await backend.emit("job-cancelled", { kind: "heal", index: 0, generation: GENERATION });
    expect(mainButton().textContent).toBe("Clean this frame");
  });

  it("goes back to its button when the queue does not take it", async () => {
    await opened();
    backend.on("enqueue_job", () => Promise.reject("no worker"));
    await fireEvent.click(mainButton());
    await settled();
    expect(mainButton().textContent).toBe("Clean this frame");
  });

  it("does not take the marks away from somebody who is painting", async () => {
    await opened();
    await fireEvent.click(mainButton());
    await press("b");
    await cleaned(100, 0);
    expect(showing()).toBe("Marks");
  });

  it("is not done anew for a frame that was cleaned before", async () => {
    backend.on("healed_cached_all", () => [false, true, false]);
    backend.on("heal_cached", ({ index }) => index === 1);
    await opened();
    await press(".");
    await settled();
    await new Promise((done) => setTimeout(done, 300));
    expect(heals()).toEqual([{ kind: "heal", index: 1, front: true }]); // from the cache
    await cleaned(101, 1);
    expect(showing()).toBe("Cleaned");
  });
});

describe("a check", () => {
  it("needs a cleaned frame", async () => {
    await opened();
    await press("a");
    expect(backend.callsTo("approve_frame")).toEqual([]);
    expect(screen.getAllByText("Clean this frame first, then check it off")).not.toEqual([]);
  });

  it("goes on to the next frame that needs one", async () => {
    backend.on("open_roll", ({ dir }) => ({
      dir,
      film: "negative",
      frames: [frame(0), frame(1, { approved: true }), frame(2)],
      generation: GENERATION,
      notice: null,
    }));
    await opened();
    await cleaned(100, 0);
    await fireEvent.click(mainButton());
    await settled();
    expect(backend.callsTo("approve_frame").map((call) => call.index)).toEqual([0]);
    expect(framePanel().textContent).toContain("Frame 3 of 3");
    expect(states()[0]).toBe("Checked");
    expect(screen.getByText("2 of 3 checked")).toBeTruthy();
    expect(screen.getByRole("button", { name: "Export 2 frames..." })).toBeTruthy();
  });

  it("no longer counts once the marks change", async () => {
    await opened();
    await fireEvent.click(mainButton());
    await cleaned(100, 0);
    await press("a");
    expect(states()[0]).toBe("Checked");
    await press("m");
    await drag([255, 255], [255, 255]);
    expect(strokes()).toHaveLength(1);
    expect(backend.callsTo("unapprove_frame").map((call) => call.index)).toEqual([0]);
    expect(mainButton().textContent).toBe("Clean again");
  });
});

it("the open button's choices go away with escape or a press elsewhere", async () => {
  await opened();
  const choices = () => screen.queryByRole("button", { name: "Open scan" });
  for (const close of [
    () => press("Escape"),
    () => fireEvent.pointerDown(screen.getByRole("heading", { name: "Frame 1 of 3" })),
  ]) {
    await fireEvent.click(screen.getByRole("button", { name: "Open..." }));
    expect(choices()).not.toBeNull();
    await close();
    expect(choices()).toBeNull();
  }
});

describe("return", () => {
  it("presses the main button, and still stamps a brush", async () => {
    await opened();
    (document.activeElement as HTMLElement | null)?.blur();
    await press("Enter");
    await settled();
    expect(heals()).toHaveLength(1);
    cleanup();
    await opened();
    await press("b");
    await press("Enter");
    expect(strokes()).toHaveLength(1);
    expect(heals()).toHaveLength(1);
  });

  it("leaves a control that uses return itself alone", async () => {
    await opened();
    const more = screen.getByText("More options");
    more.focus();
    await press("Enter");
    await press(" ");
    await settled();
    expect(heals()).toEqual([]);
  });

  it("has to be pressed again for the next step, not held", async () => {
    await opened();
    screen.getByRole("application").focus();
    await press("Enter", { repeat: true });
    mainButton().focus();
    const held = new KeyboardEvent("keydown", {
      key: "Enter",
      repeat: true,
      bubbles: true,
      cancelable: true,
    });
    mainButton().dispatchEvent(held);
    await settled();
    expect(held.defaultPrevented).toBe(true); // or the browser clicks it
    expect(heals()).toEqual([]);
  });

  it("does not press a button that a side panel covers", async () => {
    await opened();
    await backend.emit("menu", "showQueue");
    await press("Enter");
    await settled();
    expect(heals()).toEqual([]);
    await fireEvent.click(screen.getByRole("button", { name: "Close Queue" }));
    await press("Enter");
    await settled();
    expect(heals()).toHaveLength(1);
  });

  it("does not do anything twice on a button that has the focus", async () => {
    await opened();
    mainButton().focus();
    await press("Enter"); // the browser clicks it
    await settled();
    expect(heals()).toEqual([]);
  });
});

// The 4000 x 3000 image fits the 1000 x 750 canvas at a quarter.
describe("a click on the picture", () => {
  it("keeps the mark under it, and undo takes that back", async () => {
    await opened();
    await drag([255, 255], [256, 255]); // a hand moves a little
    expect(framePanel().textContent).toContain("2 marks to clean");
    expect(strokes()).toHaveLength(1);
    expect(strokes()[0].erase).toBe(true);
    await fireEvent.click(screen.getByRole("button", { name: "Undo" }));
    expect(framePanel().textContent).toContain("3 marks to clean");
  });

  it("does nothing beside a mark, when dragging, or without the marks", async () => {
    await opened();
    await drag([500, 100], [500, 100]);
    await drag([255, 255], [300, 300]);
    await press("0");
    await press("m");
    expect(showing()).toBe("Original");
    await drag([255, 255], [255, 255]);
    expect(strokes()).toEqual([]);
  });

  it("goes closer on a ring that stands for several", async () => {
    const close = [mark(1000, 1000, 4), mark(1012, 1000, 4), mark(1024, 1000, 4)];
    backend.on("components", () => ({ total: 3, marks: close }));
    await opened();
    const zoom = () => document.querySelector(".zoom-palette")!.textContent;
    const before = zoom();
    await drag([253, 250], [253, 250]);
    expect(strokes()).toEqual([]);
    await vi.waitFor(() => expect(zoom()).not.toBe(before));
  });
});
