// @vitest-environment jsdom
import { cleanup, fireEvent, screen } from "@testing-library/svelte";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { openRoll, press, settled } from "./test/app";
import { frame, GENERATION, startBackend, type FakeBackend } from "./test/backend";

vi.mock("./lib/renderer");

let backend: FakeBackend;
beforeEach(() => {
  backend = startBackend();
  backend.on("components", () => ({ total: 9, marks: [] }));
  backend.on("open_roll", ({ dir }) => ({
    dir,
    film: "negative",
    frames: [0, 1].map((index) => frame(index, { approved: true, defect_count: 9 })),
    generation: GENERATION,
    notice: null,
  }));
});
afterEach(cleanup);

const status = () => document.querySelector(".zone-left")!.textContent;
const label = (index: number) => screen.getAllByRole("option")[index].getAttribute("aria-label");
const revise = () =>
  backend.emit("roll-revised", {
    generation: GENERATION,
    frames: [0, 1].map((index) => ({ index, threshold: 0.3, look_again: true })),
  });

it("starts over with the marks of another detector", async () => {
  await openRoll();
  await settled();
  expect(status()).toContain("9 defects at 0.50");
  backend.on("components", () => Promise.reject("no detection"));
  await revise();
  expect(status()).toContain("not yet detected");
  expect(screen.getByRole<HTMLInputElement>("slider", { name: /Sensitivity/ }).value).toBe("0.3");
  expect(label(1)).toBe("raw1.tif, scanning, approved, look again");
  await backend.emit("roll-progress", { index: 0, count: 4, bboxes: [], generation: GENERATION });
  expect(status()).toContain("4 defects at 0.30");
});

it("takes the second look from the button and from the key", async () => {
  await openRoll();
  await revise();
  await fireEvent.click(screen.getByRole("button", { name: "Approve again" }));
  expect(screen.getByRole("button", { name: "Unapprove" })).toBeTruthy();
  await press(".");
  await settled();
  await press("a");
  expect(backend.callsTo("approve_frame").map((args) => args.index)).toEqual([0, 1]);
  expect(label(1)).toBe("raw1.tif, scanning, approved");
});

it("says that a heal from the old marks is out of date", async () => {
  await openRoll();
  await settled();
  const job = { kind: "heal", index: 0, generation: GENERATION };
  await backend.emit("job-started", job);
  await backend.emit("tiles-revised", { id: 100, revs: { healed: 1, probs: 1 } });
  await backend.emit("job-done", job);
  expect(status()).not.toContain("heal stale");
  await backend.emit("roll-revised", {
    generation: GENERATION,
    frames: [{ index: 0, threshold: 0.5, look_again: true }],
  });
  expect(status()).toContain("heal stale");
});
