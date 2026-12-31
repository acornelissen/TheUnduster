// @vitest-environment jsdom
import { cleanup, fireEvent, screen } from "@testing-library/svelte";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { framePanel, mainButton, openRoll, press, settled } from "./test/app";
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

const status = () => framePanel().textContent;
const label = (index: number) => screen.getAllByRole("option")[index].getAttribute("aria-label");
const revise = () =>
  backend.emit("roll-revised", {
    generation: GENERATION,
    frames: [0, 1].map((index) => ({ index, threshold: 0.3, min_area: 0, look_again: true })),
  });

it("starts over with the marks of another detector", async () => {
  await openRoll();
  await settled();
  expect(status()).toContain("9 marks to clean");
  backend.on("components", () => Promise.reject("no detection"));
  await revise();
  expect(status()).not.toContain("9 marks");
  expect(label(1)).toBe("raw1.tif, Check again");
  await backend.emit("roll-progress", { index: 0, count: 4, bboxes: [], min_area: 0, generation: GENERATION });
  expect(status()).toContain("4 marks to clean");
  expect(screen.getByRole<HTMLInputElement>("slider", { name: "How much to clean" }).value).toBe("0.7");
});

it("takes the second look from the button and from the key, once the frame is cleaned", async () => {
  await openRoll();
  await settled();
  await revise();
  await settled();
  await press("a");
  expect(backend.callsTo("approve_frame")).toEqual([]);
  for (const index of [0, 1]) {
    const job = { kind: "heal", index, generation: GENERATION };
    await backend.emit("job-started", job);
    await backend.emit("tiles-revised", { id: 100 + index, revs: { healed: 1, probs: 2 } });
    await backend.emit("job-done", job);
    await settled();
    if (index === 0) await fireEvent.click(mainButton()); // goes on to the other one
    else await press("a");
    await settled();
  }
  expect(backend.callsTo("approve_frame").map((args) => args.index)).toEqual([0, 1]);
  expect(label(1)).toBe("raw1.tif, Checked");
});

it("says that a heal from the old marks is out of date", async () => {
  await openRoll();
  await settled();
  const job = { kind: "heal", index: 0, generation: GENERATION };
  await backend.emit("job-started", job);
  await backend.emit("tiles-revised", { id: 100, revs: { healed: 1, probs: 1 } });
  await backend.emit("job-done", job);
  expect(status()).not.toContain("have changed since this was cleaned");
  await backend.emit("roll-revised", {
    generation: GENERATION,
    frames: [{ index: 0, threshold: 0.5, min_area: 0, look_again: true }],
  });
  await backend.emit("roll-progress", { index: 0, count: 4, bboxes: [], min_area: 0, generation: GENERATION });
  expect(status()).toContain("have changed since this was cleaned");
});
