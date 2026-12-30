// @vitest-environment jsdom
import { cleanup, fireEvent, screen, within } from "@testing-library/svelte";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { openRoll, press, settled } from "./test/app";
import { startBackend, type FakeBackend } from "./test/backend";

vi.mock("./lib/renderer");

let backend: FakeBackend;
beforeEach(() => {
  backend = startBackend();
  localStorage.clear();
});
afterEach(cleanup);

const heals = () => backend.callsTo("enqueue_job").filter((job) => job.kind === "heal").length;
const dialog = () => screen.queryByRole("dialog", { name: "Keyboard shortcuts" });

describe("shortcuts", () => {
  it("work wherever the focus is", async () => {
    await openRoll();
    const places = [
      screen.getByRole("application"),
      screen.getByRole("button", { name: "Paint mask" }),
      screen.getByRole("slider", { name: /Sensitivity/ }),
      screen.getByRole("option", { selected: true }),
    ];
    for (const [i, place] of places.entries()) {
      place.focus();
      await press("h");
      await settled();
      expect(heals()).toBe(i + 1);
    }
    (document.activeElement as HTMLElement).blur();
    await press("h");
    await settled();
    expect(heals()).toBe(places.length + 1);
  });

  it("leave a focused control its own keys", async () => {
    await openRoll();
    await backend.emit("tiles-revised", { id: 100, revs: { healed: 1, probs: 0 } });
    const paint = screen.getByRole("button", { name: "Paint mask" });
    paint.focus();
    await press(" ");
    await settled();
    expect(backend.callsTo("heal_shown")).toEqual([]);
    screen.getByRole("application").focus();
    await press(" ");
    await settled();
    expect(backend.callsTo("heal_shown")).toHaveLength(1);
  });

  it("do nothing behind the shortcuts list", async () => {
    await openRoll();
    await press("?");
    expect(dialog()).not.toBeNull();
    await press("h");
    await press("a");
    await settled();
    expect(heals()).toBe(0);
    expect(backend.callsTo("approve_frame")).toEqual([]);
    await press("Escape");
    expect(dialog()).toBeNull();
  });

  it("do not approve a frame on cmd-a", async () => {
    await openRoll();
    await press("a", { metaKey: true });
    expect(backend.callsTo("approve_frame")).toEqual([]);
  });

  it("can be limited to the image, but for those speech cannot type", async () => {
    await openRoll();
    await fireEvent.click(screen.getByRole("button", { name: "Shortcuts" }));
    await fireEvent.click(within(dialog()!).getByRole("checkbox"));
    await press("Escape");
    screen.getByRole("button", { name: "Paint mask" }).focus();
    await press("h");
    await settled();
    expect(heals()).toBe(0);
    screen.getByRole("application").focus();
    await press("h");
    await settled();
    expect(heals()).toBe(1);
    expect(localStorage.getItem("keys-on-image-only")).toBe("true");
  });

  it("end one thing for each press of escape", async () => {
    await openRoll();
    await fireEvent.click(screen.getByRole("button", { name: "Log" }));
    await press("b");
    const paint = screen.getByRole("button", { name: "Paint mask" });
    expect(paint.getAttribute("aria-pressed")).toBe("true");
    await press("Escape");
    expect(paint.getAttribute("aria-pressed")).toBe("false");
    const log = screen.getByRole("button", { name: "Log" });
    expect(log.getAttribute("aria-expanded")).toBe("true");
    await press("Escape");
    expect(log.getAttribute("aria-expanded")).toBe("false");
  });
});
