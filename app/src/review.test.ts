// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/svelte";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App.svelte";
import { openRoll, press, settled } from "./test/app";
import { frame, GENERATION, startBackend, type FakeBackend } from "./test/backend";

vi.mock("./lib/renderer");

let backend: FakeBackend;
beforeEach(() => {
  backend = startBackend();
  backend.on("open_roll", ({ dir }) => ({
    dir,
    film: "negative",
    frames: [0, 1, 2].map((index) => frame(index, { approved: true })),
    generation: GENERATION,
    notice: null,
  }));
  backend.on("enqueue_exports", () => ({ outcome: "queued", queued: 3, skipped: 0 }));
});
afterEach(cleanup);

const panel = () => screen.queryByRole("region", { name: "Heals to look at" });
const button = (name: string | RegExp) => within(panel()!).getByRole("button", { name });
const job = (kind: string, index: number) => ({ kind, index, generation: GENERATION });

/** Exports the roll; the backend holds back `indices`. */
async function exportWithHeld(...indices: number[]) {
  await openRoll();
  await fireEvent.click(screen.getByRole("button", { name: "Export approved" }));
  await waitFor(() => expect(backend.callsTo("enqueue_exports")).toHaveLength(1));
  await settled();
  for (const index of indices) {
    await backend.emit("job-started", job("export", index));
    await backend.emit("export-held", { index, generation: GENERATION });
    await backend.emit("job-done", job("export", index));
  }
}

/** The heal job of the frame on screen ends, as image `id`. */
async function healLands(id: number, index: number) {
  await backend.emit("job-started", job("heal", index));
  await backend.emit("tiles-revised", { id, revs: { healed: 1, probs: 0 } });
  await backend.emit("job-done", job("heal", index));
}

describe("a heal nobody looked at", () => {
  it("is listed when an export holds it back", async () => {
    await openRoll();
    expect(panel()).toBeNull();
    cleanup();
    await exportWithHeld(1, 2);
    expect(panel()!.textContent).toContain("2 frames were not exported");
    expect(button("raw1.tif not seen")).toBeTruthy();
  });

  it("is shown healed by one button, and reported as seen", async () => {
    await exportWithHeld(1);
    await fireEvent.click(button("Show next"));
    await waitFor(() =>
      expect(backend.callsTo("enqueue_job")).toContainEqual({ kind: "heal", index: 1, front: true }),
    );
    expect(backend.callsTo("heal_shown")).toEqual([]);
    await healLands(101, 1);
    await settled();
    expect(backend.callsTo("heal_shown")).toEqual([{ id: 101, rev: 1 }]);
    expect(button("raw1.tif seen")).toBeTruthy();

    // Everything seen: a plain export, to the folder chosen before.
    await fireEvent.click(button("Export"));
    await waitFor(() => expect(backend.callsTo("enqueue_exports")).toHaveLength(2));
    expect(backend.callsTo("enqueue_exports")[1]).toMatchObject({ destDir: "/scans/roll" });
    expect(backend.callsTo("accept_held_heals")).toEqual([]);
    expect(panel()).toBeNull();
  });

  it("can be exported anyway", async () => {
    await exportWithHeld(1, 2);
    await fireEvent.click(button("Export anyway"));
    await waitFor(() => expect(backend.callsTo("enqueue_exports")).toHaveLength(2));
    expect(backend.callsTo("accept_held_heals")).toEqual([
      { indices: [1, 2], generation: GENERATION },
    ]);
  });

  it("does not have to be agreed to again for a file already agreed on", async () => {
    let answers = [
      { outcome: "conflicts", files: ["raw1.tif"] },
      { outcome: "queued", queued: 3, skipped: 0 },
      { outcome: "queued", queued: 1, skipped: 2 },
    ];
    backend.on("enqueue_exports", () => answers.shift());
    backend.on("plugin:dialog|message", () => "Replace");
    backend.on("plugin:dialog|confirm", () => true);
    await openRoll();
    await fireEvent.click(screen.getByRole("button", { name: "Export approved" }));
    await waitFor(() => expect(backend.callsTo("enqueue_exports")).toHaveLength(2));
    await settled();
    await backend.emit("export-held", { index: 1, generation: GENERATION });
    await fireEvent.click(button("Export anyway"));
    await waitFor(() => expect(backend.callsTo("enqueue_exports")).toHaveLength(3));
    expect(backend.callsTo("enqueue_exports")[2].replace).toEqual(["raw1.tif"]);
  });

  it("is forgotten when the frame is no longer approved, or for now", async () => {
    await exportWithHeld(0, 1);
    await press("a", { shiftKey: true });
    expect(panel()!.textContent).toContain("1 frame was not exported");
    await fireEvent.click(button("Not now"));
    expect(panel()).toBeNull();
  });
});

describe("a single scan's heal nobody looked at", () => {
  const scanPanel = () => screen.queryByRole("region", { name: "Heal to look at" });
  const exportScan = async () => {
    await fireEvent.click(screen.getByRole("button", { name: "Export" }));
    await settled();
  };

  /** A healed scan whose export is held as heal `rev`. */
  async function heldScan(rev: number) {
    render(App);
    backend.on("plugin:dialog|open", () => "/scans/one.tif");
    backend.on("plugin:dialog|save", () => "/out/one.tif");
    await fireEvent.click(screen.getAllByRole("button", { name: "Open scan" })[0]);
    await screen.findByRole("application");
    await backend.emit("tiles-revised", { id: 100, revs: { healed: 1, probs: 0 } });
    backend.on("export_frame", () => ({ outcome: "held", rev }));
    await exportScan();
  }

  it("is shown, and written after one yes", async () => {
    // The event with the new revision can come later than the answer.
    await heldScan(2);
    expect(backend.callsTo("export_frame")[0]).toMatchObject({ dest: "/out/one.tif", seen: null });
    expect(scanPanel()!.textContent).toContain("Not saved yet");
    expect(
      [...document.querySelectorAll("[aria-live=polite] p")].map((p) => p.textContent),
    ).toContain("After healing");

    backend.on("export_frame", () => ({ outcome: "written", changed_pixels: 5, rehealed: false }));
    await fireEvent.click(screen.getByRole("button", { name: "Export anyway" }));
    await settled();
    // To the file chosen before, without another dialog.
    expect(backend.callsTo("plugin:dialog|save")).toHaveLength(1);
    expect(backend.callsTo("export_frame")[1]).toMatchObject({ dest: "/out/one.tif", seen: 2 });
    expect(scanPanel()).toBeNull();
  });

  it("does not have to be agreed to once it was on screen", async () => {
    await heldScan(1);
    await fireEvent.click(within(scanPanel()!).getByRole("button", { name: "Not now" }));
    expect(scanPanel()).toBeNull();
    await exportScan();
    expect(backend.callsTo("export_frame")[1].seen).toBe(1);
  });

  it.each(["the save dialog", "the heal"])(
    "is not written, and that is said, when another scan was opened during %s",
    async (during) => {
      await heldScan(1);
      backend.on(during === "the heal" ? "export_frame" : "plugin:dialog|save", async () => {
        await fireEvent.click(screen.getByRole("button", { name: "Open scan" }));
        await settled();
        return during === "the heal" ? { outcome: "held", rev: 2 } : "/out/one.tif";
      });
      const before = backend.callsTo("export_frame").length;
      await exportScan();
      // Seen as well as heard.
      await screen.findAllByText("the scan was closed; nothing exported");
      expect(backend.callsTo("export_frame")).toHaveLength(before + (during === "the heal" ? 1 : 0));
      expect(scanPanel()).toBeNull();
    },
  );

  it("is forgotten with the scan", async () => {
    await heldScan(1);
    await fireEvent.click(screen.getByRole("button", { name: "Open scan" }));
    await settled();
    expect(scanPanel()).toBeNull();
    await backend.emit("tiles-revised", { id: 101, revs: { healed: 1, probs: 0 } });
    await exportScan();
    expect(backend.callsTo("export_frame")[1]).toMatchObject({ id: 101, seen: null });
  });
});

describe("looking at a heal", () => {
  it("counts for the whole before and after toggle and the wipe", async () => {
    await openRoll();
    await healLands(100, 0);
    expect(backend.callsTo("heal_shown")).toEqual([]);
    await press("c");
    await settled();
    expect(backend.callsTo("heal_shown")).toEqual([{ id: 100, rev: 1 }]);
    // A new heal while the wipe is on is on screen at once.
    await backend.emit("tiles-revised", { id: 100, revs: { healed: 2, probs: 0 } });
    await settled();
    expect(backend.callsTo("heal_shown")).toHaveLength(2);
  });
});

describe("the compare divider", () => {
  it("is a slider that the keyboard moves", async () => {
    await openRoll();
    await healLands(100, 0);
    await press("c");
    const divider = screen.getByRole("slider", { name: "Compare divider" });
    const value = () => Number(divider.getAttribute("aria-valuenow"));
    expect(value()).toBe(50);
    divider.focus();
    await press("ArrowRight");
    expect(value()).toBe(51);
    await press("ArrowLeft", { shiftKey: true });
    expect(value()).toBe(41);
    expect(divider.getAttribute("aria-valuetext")).toBe("41% before, 59% after healing");
    await press("Home");
    await press("ArrowLeft");
    expect(value()).toBe(0);
    await press("End");
    expect(value()).toBe(100);
    // Its own keys only: the rest still are shortcuts.
    await press("c");
    expect(screen.queryByRole("slider", { name: "Compare divider" })).toBeNull();
  });
});
