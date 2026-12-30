// @vitest-environment jsdom
import { cleanup, screen } from "@testing-library/svelte";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import menuRs from "../src-tauri/src/menu.rs?raw";
import type { FileCommand, PanelCommand } from "./lib/ipc";
import { SHORTCUTS } from "./lib/shortcuts";
import { openRoll, press, settled } from "./test/app";
import { startBackend, type FakeBackend } from "./test/backend";

vi.mock("./lib/renderer");

/** Everything the menu bar sends here: id, label and accelerator. */
const items = [
  ...menuRs.matchAll(/(?:always|image|roll|item)\((?:app, )?"(\w+)", "([^"]+)", "([^"]*)"/g),
].map(([, id, label, keys]) => ({ id, label, keys }));

describe("the menu bar", () => {
  it("offers only what the window can do", () => {
    const own: Record<FileCommand | PanelCommand, true> = {
      openScan: true,
      openRoll: true,
      export: true,
      resetRollDecisions: true,
      deleteRollData: true,
      showModels: true,
      showQueue: true,
      showActivity: true,
    };
    const known = [...Object.keys(own), ...SHORTCUTS.map((s) => s.action)];
    expect(items.length).toBeGreaterThan(15);
    for (const { id } of items) expect(known).toContain(id);
  });

  // The webview sees a key first and the menu gets the rest. A key that did
  // one thing here and another there would do both, one after the other.
  it("shares its keys with the same shortcut or with none", () => {
    for (const { id, keys } of items.filter((item) => item.keys !== "")) {
      expect(keys).toMatch(/^CmdOrCtrl\+/);
      const [, shift, key] = keys.match(/^CmdOrCtrl\+(Shift\+)?(.)$/)!;
      const same = SHORTCUTS.filter(
        (s) => s.cmd && s.keys.includes(key.toLowerCase()) && !!s.shift === !!shift,
      );
      for (const shortcut of same) expect(shortcut.action).toBe(id);
    }
    for (const { action, cmd } of SHORTCUTS.filter((s) => s.cmd)) {
      expect(items.find((item) => item.id === action)?.keys !== "", action).toBe(cmd);
    }
  });
});

describe("a menu item", () => {
  let backend: FakeBackend;
  beforeEach(() => {
    backend = startBackend();
    backend.on("components", () => ({ total: 0, marks: [] }));
  });
  afterEach(cleanup);

  const heals = () => backend.callsTo("enqueue_job").filter((job) => job.kind === "heal").length;
  const strokes = () => backend.callsTo("set_frame_strokes").at(-1)?.strokes.length;

  it("does what its shortcut does", async () => {
    await openRoll();
    await settled();
    await backend.emit("menu", "approve");
    expect(backend.callsTo("approve_frame")).toHaveLength(1);
    await backend.emit("menu", "heal");
    await settled();
    expect(heals()).toBe(1);
  });

  it("does nothing behind the shortcuts list, but to close it", async () => {
    await openRoll();
    await backend.emit("menu", "help");
    expect(screen.queryByRole("dialog")).not.toBeNull();
    await backend.emit("menu", "heal");
    await settled();
    expect(heals()).toBe(0);
    await backend.emit("menu", "help");
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("undoes one stroke, and the key takes itself off the menu", async () => {
    await openRoll();
    await press("b");
    await press("Enter");
    await press("Enter");
    expect(strokes()).toBe(2);
    await backend.emit("menu", "undo");
    expect(strokes()).toBe(1);
    // Handled here means the menu never sees it.
    const undo = new KeyboardEvent("keydown", {
      key: "z",
      metaKey: true,
      bubbles: true,
      cancelable: true,
    });
    document.activeElement!.dispatchEvent(undo);
    expect(undo.defaultPrevented).toBe(true);
    expect(strokes()).toBe(0);
  });

  it("leaves undo in a text field to the field", async () => {
    await openRoll();
    await press("b");
    await press("Enter");
    const field = document.body.appendChild(document.createElement("input"));
    field.focus();
    document.execCommand = vi.fn(() => true);
    await backend.emit("menu", "undo");
    expect(document.execCommand).toHaveBeenCalledWith("undo");
    expect(strokes()).toBe(1);
    field.remove();
  });

  it("is on only while it can act", async () => {
    const state = () => backend.callsTo("set_menu_state").at(-1);
    await openRoll();
    expect(backend.callsTo("set_menu_state")[0]).toEqual({
      image: false,
      roll: false,
      export: false,
    });
    expect(state()).toEqual({ image: true, roll: true, export: false });
    await backend.emit("menu", "approve");
    await settled();
    expect(state()).toEqual({ image: true, roll: true, export: true });
  });
});
