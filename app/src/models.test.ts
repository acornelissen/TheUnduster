// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, within } from "@testing-library/svelte";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App.svelte";
import { openRoll, press, settled } from "./test/app";
import { frame, GENERATION, modelReport, startBackend, type FakeBackend } from "./test/backend";

vi.mock("./lib/renderer");

let backend: FakeBackend;
let states: Record<string, object>;
beforeEach(() => {
  backend = startBackend();
  states = { lama: { state: "missing" }, "film-dust": { state: "missing" } };
  backend.on("model_status", () => modelReport(states));
});
afterEach(cleanup);

const statusBar = () => document.querySelector(".zone-right-text")!.textContent;
const offer = () => screen.queryByRole("region", { name: "Dust detector needed" });
const list = () => screen.queryByRole("region", { name: "Models" });
const inOffer = (name: string | RegExp) => within(offer()!).getByRole("button", { name });
const inList = (name: string | RegExp) => within(list()!).getByRole("button", { name });
const downloads = () => backend.callsTo("download_model");

/** The backend's side of a download that made it. */
async function finish(id: string) {
  delete states[id];
  await backend.emit("model-done", { asset: id });
  await settled();
}

describe("the models panel", () => {
  it("says what each model is, and downloads only on a click", async () => {
    render(App);
    await settled();
    expect(list()).toBeNull();
    await fireEvent.click(screen.getByRole("button", { name: "Models" }));
    const text = list()!.textContent!;
    expect(text).toContain("MIT licence");
    expect(text).toContain("198 MB");
    expect(text).toContain("only suggests marks: look them over");
    expect(text).toContain("Not on this computer");
    expect(downloads()).toEqual([]);

    await fireEvent.click(inList("Download (198 MB): healing model"));
    expect(downloads()).toEqual([{ asset: "lama" }]);
    const half = { asset: "lama", received: 104_022_408, total: 208_044_816 };
    await backend.emit("model-progress", half);
    expect(within(list()!).getByRole("progressbar").getAttribute("aria-valuenow")).toBe("50");
    expect(document.querySelector(".zone-activity")!.textContent).toContain(
      "downloading healing model 99 / 198 MB (50%)",
    );
    await finish("lama");
    expect(within(list()!).queryByRole("progressbar")).toBeNull();
    expect(statusBar()).toContain("healing: LaMa");
  });

  it("lets a download be cancelled, and tried again when it fails", async () => {
    render(App);
    await settled();
    await press("Escape");
    await fireEvent.click(screen.getByRole("button", { name: "Models" }));
    await fireEvent.click(inList("Download (12 MB): dust detector"));
    await fireEvent.click(inList("Cancel the download of the dust detector"));
    expect(backend.callsTo("cancel_model_download")).toEqual([{ asset: "film-dust" }]);
    expect(list()!.textContent).toContain("Cancelling");
    await backend.emit("model-cancelled", { asset: "film-dust" });
    await settled();

    await fireEvent.click(inList("Download (12 MB): dust detector"));
    states["film-dust"] = { state: "failed", reason: "no connection" };
    await backend.emit("model-error", { asset: "film-dust", message: "no connection" });
    await settled();
    expect(list()!.textContent).toContain("no connection");
    await fireEvent.click(inList("Try again (12 MB): dust detector"));
    expect(downloads()).toHaveLength(3);
    await press("Escape");
    expect(list()).toBeNull();
  });
});

describe("a roll without the dust detector", () => {
  it("is offered the download, and scanned once it is there", async () => {
    await openRoll();
    await settled();
    expect(offer()!.textContent).toContain("still paint over marks");
    expect(downloads()).toEqual([]);
    expect(backend.callsTo("scan_roll")).toHaveLength(1);
    await fireEvent.click(inOffer("Download (12 MB): dust detector"));
    await finish("film-dust");
    expect(offer()).toBeNull();
    expect(backend.callsTo("scan_roll")).toHaveLength(2);
    expect(statusBar()).toContain("detection: CoreML (fast)");
  });

  it("can go without, until it is needed", async () => {
    await openRoll();
    await settled();
    await fireEvent.click(inOffer("Not now"));
    expect(offer()).toBeNull();
    await press("d");
    expect(offer()).not.toBeNull();
    expect(backend.callsTo("enqueue_job").filter((job) => job.kind === "detect")).toEqual([]);
    await fireEvent.click(inOffer("Not now"));
    await press("h");
    await settled();
    expect(offer()).not.toBeNull();
    expect(backend.callsTo("enqueue_job").filter((job) => job.kind === "heal")).toEqual([]);
  });

  it("still heals what is painted", async () => {
    const stroke = { erase: false, radius: 9, points: [[10, 10]] };
    backend.on("open_roll", ({ dir }) => ({
      dir,
      film: null,
      frames: [frame(0, { strokes: [stroke] })],
      generation: GENERATION,
      notice: null,
    }));
    await openRoll();
    await settled();
    await press("h");
    await settled();
    expect(backend.callsTo("enqueue_job")).toContainEqual({ kind: "heal", index: 0, front: true });
  });
});

it("says in the status bar when detection has to do with the processor", async () => {
  states = {};
  backend.on("model_status", () => ({
    ...modelReport(states),
    detector: { name: "CPU", summary: "It is slower.", fallback_reason: "no such device" },
  }));
  render(App);
  await settled();
  expect(statusBar()).toContain("detection: processor only (slower)");
  await fireEvent.click(screen.getByRole("button", { name: "Models" }));
  expect(list()!.textContent).toContain("no such device");
  expect(screen.queryByRole("button", { name: "Get models" })).toBeNull();
});

it("reports a model that is there and does not work", async () => {
  states = { lama: { state: "damaged", reason: "the file has other content" } };
  render(App);
  await settled();
  expect(screen.getByRole("alert").textContent).toContain(
    "The healing model does not work: the file has other content",
  );
});
