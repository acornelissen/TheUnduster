// @vitest-environment jsdom
import { fireEvent, render, screen } from "@testing-library/svelte";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App.svelte";
import { GENERATION, startBackend, type FakeBackend } from "./test/backend";

vi.mock("./lib/renderer");

let backend: FakeBackend;

beforeEach(() => {
  backend = startBackend();
});

/** Opens a roll the way the operator does, up to its first frame on screen. */
async function openRoll() {
  render(App);
  await fireEvent.click(screen.getAllByRole("button", { name: "Open roll" })[0]);
  await screen.findByRole("application");
}

/** Lets everything that is only waiting for a mocked answer finish. */
function settled() {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

describe("opening a roll", () => {
  it("shows its frames and the first one's image", async () => {
    await openRoll();
    expect(screen.getAllByRole("option").map((o) => o.textContent?.trim())).toEqual([
      "raw0.tif",
      "raw1.tif",
      "raw2.tif",
    ]);
    expect(backend.callsTo("activate_frame")).toEqual([{ index: 0, generation: 7 }]);
    expect(backend.callsTo("scan_roll")).toHaveLength(1);
  });

  it("says why when it fails", async () => {
    backend.on("open_roll", () => Promise.reject("/scans/roll: permission denied"));
    render(App);
    await fireEvent.click(screen.getAllByRole("button", { name: "Open roll" })[0]);
    expect((await screen.findByRole("alert")).textContent).toContain("permission denied");
  });
});

describe("several jobs on one frame", () => {
  const job = (kind: string, index = 0) => ({ kind, index, generation: GENERATION });
  const label = (index: number) =>
    screen.getAllByRole("option")[index].getAttribute("aria-label") ?? "";

  it("reports a failed export after a heal of the same frame", async () => {
    await openRoll();
    await backend.emit("job-queued", job("heal"));
    await backend.emit("job-queued", job("export"));
    await backend.emit("job-started", job("heal"));
    await backend.emit("job-done", job("heal"));
    await backend.emit("job-started", job("export"));
    expect(label(0)).toContain("export running");
    await backend.emit("job-error", { ...job("export"), message: "disk full" });
    expect((await screen.findByRole("alert")).textContent).toContain("raw0.tif: disk full");
    expect(label(0)).not.toContain("export");
  });

  it("keeps showing a running heal while a prefetch waits", async () => {
    await openRoll();
    await backend.emit("job-queued", job("heal"));
    await backend.emit("job-started", job("heal"));
    await backend.emit("job-queued", job("prefetch"));
    expect(label(0)).toContain("heal running");
    expect(screen.getByRole("button", { name: "Healing..." })).toBeTruthy();
  });

  it("reports an error for a job it never saw queued", async () => {
    await openRoll();
    await backend.emit("job-error", { ...job("export", 1), message: "disk full" });
    expect((await screen.findByRole("alert")).textContent).toContain("raw1.tif: disk full");
  });

  it("only logs a failed prefetch, which nobody asked for", async () => {
    await openRoll();
    await backend.emit("job-error", { ...job("prefetch", 1), message: "truncated file" });
    expect(screen.queryByRole("alert")).toBeNull();
    const log = document.getElementById("activity-log-panel")!;
    expect(log.textContent).toContain("raw1.tif: truncated file");
  });

  it("ignores jobs of a roll that is gone", async () => {
    await openRoll();
    await backend.emit("job-queued", { ...job("heal"), generation: GENERATION - 1 });
    await backend.emit("job-error", {
      ...job("heal"),
      generation: GENERATION - 1,
      message: "disk full",
    });
    expect(label(0)).not.toContain("heal");
    expect(screen.queryByRole("alert")).toBeNull();
  });
});

describe("brush strokes", () => {
  it("numbers every list before sending it, and names the roll", async () => {
    await openRoll();
    const canvas = screen.getByRole("application");
    await fireEvent.keyDown(canvas, { key: "b" });
    await fireEvent.keyDown(canvas, { key: "Enter" });
    await fireEvent.keyDown(canvas, { key: "Enter" });
    const sent = backend.callsTo("set_frame_strokes");
    expect(sent.map((args) => args.strokes.length)).toEqual([1, 2]);
    expect(sent[1].seq).toBeGreaterThan(sent[0].seq);
    expect(sent[0].generation).toBe(GENERATION);
  });

  it("are saved before a heal is queued", async () => {
    let saved = () => {};
    backend.on("set_frame_strokes", () => new Promise<void>((resolve) => (saved = resolve)));
    await openRoll();
    const canvas = screen.getByRole("application");
    await fireEvent.keyDown(canvas, { key: "b" });
    await fireEvent.keyDown(canvas, { key: "Enter" });
    await fireEvent.keyDown(canvas, { key: "h" });
    const heals = () => backend.callsTo("enqueue_job").filter((job) => job.kind === "heal");
    await settled();
    expect(heals()).toEqual([]);
    saved();
    await settled();
    expect(heals()).toHaveLength(1);
  });
});

describe("frames and folders that do not open", () => {
  const approve = () => screen.getByRole<HTMLButtonElement>("button", { name: "Approve" });

  it("says so when a folder has no scans in it", async () => {
    backend.on("open_roll", ({ dir }) => ({ dir, frames: [], generation: GENERATION, notice: null }));
    render(App);
    await fireEvent.click(screen.getAllByRole("button", { name: "Open roll" })[0]);
    expect(await screen.findByText(/no TIFF, PNG or JPEG scans/i)).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Approve" })).toBeNull();
  });

  it("shows the reason instead of the frame before it, and tries again", async () => {
    await openRoll();
    const opened = backend.callsTo("activate_frame").length;
    backend.on("activate_frame", () => Promise.reject("raw1.tif: truncated file"));
    await fireEvent.click(screen.getAllByRole("option")[1]);
    expect((await screen.findByRole("alert")).textContent).toContain("truncated file");
    expect(screen.queryByRole("application")).toBeNull();
    expect(approve().disabled).toBe(true);
    await fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    await settled();
    expect(backend.callsTo("activate_frame").slice(opened)).toEqual([
      { index: 1, generation: GENERATION },
      { index: 1, generation: GENERATION },
    ]);
  });

  it("does not approve a frame that is not on screen yet", async () => {
    await openRoll();
    backend.on("activate_frame", () => new Promise(() => {}));
    await fireEvent.keyDown(document.body, { key: "." });
    await fireEvent.keyDown(document.body, { key: "a" });
    expect(backend.callsTo("approve_frame")).toEqual([]);
  });

  it("lets go of a single scan when a roll replaces it", async () => {
    render(App);
    backend.on("plugin:dialog|open", () => "/scans/one.tif");
    await fireEvent.click(screen.getAllByRole("button", { name: "Open scan" })[0]);
    await screen.findByRole("application");
    backend.on("plugin:dialog|open", () => "/scans/roll");
    await fireEvent.click(screen.getByRole("button", { name: "Open roll" }));
    await screen.findAllByRole("option");
    await settled();
    expect(backend.callsTo("close_image")).toEqual([{ id: 100 }]);
  });

  it("keeps the roll on screen when a scan does not open", async () => {
    await openRoll();
    backend.on("open_image", () => Promise.reject("one.tif: not a TIFF"));
    backend.on("plugin:dialog|open", () => "/scans/one.tif");
    await fireEvent.click(screen.getByRole("button", { name: "Open scan" }));
    await screen.findByRole("alert");
    expect(screen.getAllByRole("option")).toHaveLength(3);
    expect(screen.getByRole("application")).toBeTruthy();
    expect(backend.callsTo("close_roll")).toEqual([]);
  });
});
