// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/svelte";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App.svelte";
import { drag, openRoll, press, settled } from "./test/app";
import { frame, GENERATION, modelReport, startBackend, type FakeBackend } from "./test/backend";

vi.mock("./lib/renderer");

let backend: FakeBackend;
beforeEach(() => {
  localStorage.clear();
  backend = startBackend();
  backend.on("open_roll", ({ dir }) => ({
    dir,
    film: null,
    frames: [frame(0), frame(1), frame(2)],
    generation: GENERATION,
    notice: null,
  }));
});
afterEach(cleanup);

const panel = () => screen.queryByRole("form", { name: "Film type" });
const hint = () => screen.queryByRole("region", { name: "Film type may be wrong" });
const radio = (name: RegExp) => within(panel()!).getByRole<HTMLInputElement>("radio", { name });
const click = (name: string | RegExp) => fireEvent.click(screen.getByRole("button", { name }));

/** The scan counts `count` marks on every frame and ends. */
async function scanFinds(count: number) {
  for (const index of [0, 1, 2]) {
    await backend.emit("roll-progress", { index, count, bboxes: [], min_area: 0, generation: GENERATION });
  }
  await backend.emit("roll-done", { generation: GENERATION, detector_problem: null });
}

describe("the film type of a roll", () => {
  it("is asked for before anything is looked for", async () => {
    await openRoll();
    await settled();
    expect(radio(/^Negative.*light specks/).checked).toBe(true);
    expect(radio(/^Slide.*dark specks/).checked).toBe(false);
    await fireEvent.click(radio(/^Slide/));
    expect(backend.callsTo("set_film")).toEqual([]);
    await click("Look for dust");
    await settled();
    expect(backend.callsTo("set_film")).toEqual([
      { index: null, film: "slide", generation: GENERATION },
    ]);
    expect(backend.calls.map((c) => c.cmd).slice(-2)).toEqual(["set_film", "scan_roll"]);
    expect(panel()).toBeNull();
  });

  it("starts from the last answer, and still asks", async () => {
    localStorage.setItem("film-type", "slide");
    await openRoll();
    await settled();
    expect(radio(/^Slide/).checked).toBe(true);
    expect(backend.callsTo("set_film")).toEqual([]);
  });

  it("does not stand in the way of the picture", async () => {
    await openRoll();
    await settled();
    expect(panel()!.contains(document.activeElement)).toBe(false);
    await press(".");
    await settled();
    expect(backend.callsTo("activate_frame").at(-1)).toMatchObject({ index: 1 });
    await press("b");
    expect(screen.getByRole("button", { name: "Clean a spot" }).ariaPressed).toBe("true");
    await press("Escape");
    expect(panel()).not.toBeNull();
    await press("Escape");
    expect(panel()).toBeNull();
    // It comes back when somebody wants dust found.
    await press("d");
    await settled();
    expect(panel()!.contains(document.activeElement)).toBe(true);
    expect(backend.callsTo("enqueue_job").filter((job) => job.kind === "detect")).toEqual([]);
  });

  it("is not asked for without a detector", async () => {
    backend.on("model_status", () => modelReport({ "film-dust": { state: "missing" } }));
    await openRoll();
    await settled();
    expect(panel()).toBeNull();
  });

  it("can be changed for the roll or for one frame", async () => {
    await openRoll();
    await settled();
    await click("Look for dust");
    await settled();
    await press("f");
    expect(document.activeElement).toBe(radio(/^Negative/));
    await fireEvent.click(radio(/^Slide/));
    await click("Only this frame");
    await settled();
    expect(backend.callsTo("set_film").at(-1)).toMatchObject({ index: 0, film: "slide" });
    expect(screen.getByRole("button", { name: "Slide or raw film" })).toBeTruthy();
    await press(".");
    await settled();
    await click("Negative film");
    await fireEvent.click(radio(/^Slide/));
    await click("Use for the roll");
    await settled();
    expect(backend.callsTo("set_film").at(-1)).toMatchObject({ index: null, film: "slide" });
    expect(backend.callsTo("scan_roll")).toHaveLength(4);
  });

  it("leaves letters to the shortcuts while a choice has the focus", async () => {
    await openRoll();
    await settled();
    radio(/^Negative/).focus();
    await press(".");
    await settled();
    expect(backend.callsTo("activate_frame")).toHaveLength(2);
    await press("ArrowDown");
    expect(panel()).not.toBeNull();
  });
});

describe("a roll on which almost nothing was found", () => {
  it("may have the wrong film type, which one press changes", async () => {
    await openRoll();
    await settled();
    await click("Look for dust");
    await settled();
    await scanFinds(3);
    expect(hint()).not.toBeNull();
    expect(backend.callsTo("set_film")).toHaveLength(1);
    await click("Change to slide or raw and look again");
    await settled();
    expect(backend.callsTo("set_film").at(-1)).toMatchObject({ index: null, film: "slide" });
    // The operator has decided; asking again would send them in circles.
    await scanFinds(3);
    expect(hint()).toBeNull();
  });

  it("is questioned even when a frame of it cannot be read", async () => {
    await openRoll();
    await settled();
    await click("Look for dust");
    await settled();
    const message = "not an image";
    await backend.emit("roll-frame-error", { index: 1, message, generation: GENERATION });
    for (const index of [0, 2]) {
      await backend.emit("roll-progress", { index, count: 3, bboxes: [], min_area: 0, generation: GENERATION });
    }
    await backend.emit("roll-done", { generation: GENERATION, detector_problem: null });
    expect(hint()).not.toBeNull();
  });

  it("is only questioned after a scan of all of it", async () => {
    await openRoll();
    await settled();
    await click("Look for dust");
    await settled();
    await backend.emit("roll-done", { generation: GENERATION, detector_problem: null });
    expect(hint()).toBeNull();
  });

  it("is told from one with dust", async () => {
    await openRoll();
    await settled();
    await click("Look for dust");
    await settled();
    await scanFinds(600);
    expect(hint()).toBeNull();
  });
});

it("loads the marks of the frame on screen once the scan has them", async () => {
  await openRoll();
  await settled();
  await click("Look for dust");
  await settled();
  const detects = () => backend.callsTo("enqueue_job").filter((job) => job.kind === "detect");
  await backend.emit("roll-progress", { index: 1, count: 4, bboxes: [], min_area: 0, generation: GENERATION });
  expect(detects()).toEqual([]);
  await backend.emit("roll-progress", { index: 0, count: 4, bboxes: [], min_area: 0, generation: GENERATION });
  expect(detects()).toEqual([{ kind: "detect", index: 0, front: true }]);
});

describe("a single scan", () => {
  it("is asked about too, and looked at when that is known", async () => {
    backend.on("plugin:dialog|open", () => "/scans/one.tif");
    render(App);
    await fireEvent.click(screen.getAllByRole("button", { name: "Open scan" })[0]);
    await waitFor(() => expect(panel()).not.toBeNull());
    expect(panel()!.textContent).toContain("What kind of film is this?");
    expect(backend.callsTo("detect")).toEqual([]);
    await click("Look for dust");
    await settled();
    expect(backend.callsTo("set_image_film")).toEqual([{ id: 100, film: "negative" }]);
    expect(backend.callsTo("detect")).toEqual([{ id: 100 }]);
  });

  it("does not take an answer it could not act on while a heal runs", async () => {
    backend.on("plugin:dialog|open", () => "/scans/one.tif");
    let finish = () => {};
    backend.on("heal_frame", () => new Promise<object>((done) => (finish = () => done({}))));
    render(App);
    await fireEvent.click(screen.getAllByRole("button", { name: "Open scan" })[0]);
    await waitFor(() => expect(panel()).not.toBeNull());
    await press("b");
    await drag([100, 100], [120, 100]);
    await press("Escape");
    await press("h");
    await settled();
    expect(backend.callsTo("heal_frame")).toHaveLength(1);
    const look = () => within(panel()!).getByRole<HTMLButtonElement>("button", { name: /dust/ });
    expect(look().disabled).toBe(true);
    finish();
    await settled();
    expect(look().disabled).toBe(false);
  });
});
