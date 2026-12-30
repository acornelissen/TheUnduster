// @vitest-environment jsdom
import { screen } from "@testing-library/svelte";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { Mark } from "./lib/ipc";
import { openRoll, press, settled } from "./test/app";
import { startBackend, type FakeBackend } from "./test/backend";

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

const status = () => document.querySelector(".zone-left")!.textContent;

describe("going through the marks", () => {
  it("says there are more than it lists", async () => {
    backend.on("components", () => ({ total: 168_000, marks: MARKS }));
    await openDetectedRoll();
    expect(status()).toContain("2,000+ defects at 0.50");
  });

  it("starts at the most prominent one and describes it", async () => {
    await openDetectedRoll();
    await press("z");
    expect(status()).toContain("mark 1 of 3, 1,600 px, 90% sure");
    await press("Z", { shiftKey: true });
    expect(status()).toContain("mark 3 of 3, 16 px");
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
    expect(status()).toContain("1 defect at");
    await press("z");
    expect(status()).toContain("mark 1 of 1, 25 px");
  });
});
