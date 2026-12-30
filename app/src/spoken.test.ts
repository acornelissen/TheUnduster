// @vitest-environment jsdom
import { cleanup, fireEvent, screen } from "@testing-library/svelte";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { framePanel, mainButton, openRoll, press, settled } from "./test/app";
import { GENERATION, startBackend, type FakeBackend } from "./test/backend";

vi.mock("./lib/renderer");

let backend: FakeBackend;
beforeEach(() => {
  backend = startBackend();
});
afterEach(cleanup);

const spoken = () =>
  [...document.querySelectorAll("[aria-live=polite] p")].map((p) => p.textContent);
const job = { kind: "heal", index: 0, generation: GENERATION };

describe("what a screen reader hears", () => {
  it("is the frame, and what happens to it", async () => {
    backend.on("components", () => ({ total: 0, marks: [] }));
    await openRoll();
    await settled();
    expect(spoken()).toContain("raw0.tif, 1 of 3");
    await press(".");
    await settled();
    expect(spoken()).toContain("raw1.tif, 2 of 3");
    await press("a");
    expect(spoken().at(-1)).toBe("raw1.tif, 2 of 3, checked");
  });

  it("is the start of a job, not each step of it", async () => {
    await openRoll();
    await backend.emit("job-started", job);
    await backend.emit("heal-progress", { id: 100, done: 1, total: 900 });
    await backend.emit("heal-progress", { id: 100, done: 2, total: 900 });
    expect(spoken().filter((line) => line?.startsWith("Cleaning"))).toEqual(["Cleaning"]);
    await backend.emit("tiles-revised", { id: 100, revs: { healed: 1, probs: 0 } });
    await backend.emit("job-done", job);
    expect(spoken()).toContain("Cleaned");
    await press(" ");
    expect(spoken().at(-1)).toBe("After cleaning");
  });
});

describe("a colour profile that cannot be used", () => {
  it("is mentioned while such a frame is on screen", async () => {
    let id = 100;
    const levels = [{ width: 4000, height: 3000 }];
    backend.on("activate_frame", () => ({
      id: id++,
      ...levels[0],
      levels,
      revs: { healed: 0, probs: 0 },
      orientation: 1,
      profile_ignored: id === 101,
    }));
    await openRoll();
    await settled();
    const note = "Colours are approximate: the scan's colour profile could not be used";
    const bar = () => framePanel().textContent;
    expect(spoken()).toContain(note);
    expect(bar()).toContain(note);
    await press(".");
    await settled();
    expect(bar()).not.toContain(note);
  });
});

describe("the focus", () => {
  it("returns to the button after the shortcuts list closes", async () => {
    await openRoll();
    const button = mainButton();
    button.focus();
    await press("?");
    expect(document.activeElement).not.toBe(button);
    await press("Escape");
    expect(document.activeElement).toBe(button);
  });

  it("stays on the main button from one step to the next", async () => {
    await openRoll();
    const button = mainButton();
    button.focus();
    await backend.emit("job-started", job);
    expect(button.textContent).toBe("Cleaning");
    expect(document.activeElement).toBe(button);
    expect(mainButton()).toBe(button);
  });

  it("is still on the main button after a step to the next frame", async () => {
    await openRoll();
    mainButton().focus();
    let opened = (_: unknown) => {};
    backend.on("activate_frame", () => new Promise((resolve) => (opened = resolve)));
    await press(".");
    await settled();
    expect(mainButton().getAttribute("aria-disabled")).toBe("true");
    expect(document.activeElement).toBe(mainButton());
    opened({
      id: 200,
      width: 4000,
      height: 3000,
      levels: [{ width: 4000, height: 3000 }],
      revs: { healed: 0, probs: 0 },
      orientation: 1,
      profile_ignored: false,
    });
    await settled();
    expect(document.activeElement).toBe(mainButton());
  });

  it("goes to the image when a panel with it closes", async () => {
    await openRoll();
    await backend.emit("export-held", { index: 1, generation: GENERATION });
    const button = screen.getByRole("button", { name: "Not now" });
    button.focus();
    await fireEvent.click(button);
    await settled();
    expect(document.activeElement).toBe(screen.getByRole("application"));
  });
});
