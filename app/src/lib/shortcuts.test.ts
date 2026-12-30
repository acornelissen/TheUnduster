// @vitest-environment jsdom
import { describe, expect, it, vi } from "vitest";
import {
  findShortcut,
  isSingleCharacter,
  keepsKey,
  panelSections,
  SHORTCUTS,
  type Situation,
} from "./shortcuts";

const viewing: Situation = { drag: "pan", roll: true };
const press = (key: string, extra: object = {}) => ({
  key,
  shiftKey: false,
  metaKey: false,
  ctrlKey: false,
  ...extra,
});
const action = (key: string, extra: object = {}, now = viewing) =>
  findShortcut(press(key, extra), now)?.action;

describe("findShortcut", () => {
  it("tells shift and cmd apart on letters", () => {
    expect(action("z")).toBe("nextMark");
    expect(action("Z", { shiftKey: true })).toBe("previousMark");
    expect(action("z", { metaKey: true })).toBe("undo");
    expect(action("Z", { metaKey: true, shiftKey: true })).toBe("redo");
  });

  it("leaves the system's own cmd and ctrl combinations alone", () => {
    expect(action("a", { metaKey: true })).toBeUndefined();
    expect(action("c", { ctrlKey: true })).toBeUndefined();
  });

  it("is not confused by caps lock, or by keys typed with shift", () => {
    expect(action("Z")).toBe("nextMark");
    expect(action("?", { shiftKey: true })).toBe("help");
    expect(action("+", { shiftKey: true })).toBe("zoomIn");
  });

  it("offers only what applies now", () => {
    expect(action("Enter")).toBeUndefined();
    expect(action("Enter", {}, { drag: "brush", roll: true })).toBe("stamp");
    expect(action("Enter", {}, { drag: "area", roll: true })).toBe("selectView");
    expect(action(".", {}, { drag: "pan", roll: false })).toBeUndefined();
    expect(action("d", {}, { drag: null, roll: true })).toBeUndefined();
    expect(action("?", {}, { drag: null, roll: false })).toBe("help");
  });
});

describe("keepsKey", () => {
  const element = (html: string) => {
    document.body.innerHTML = html;
    return document.body.firstElementChild;
  };

  it("leaves a control the keys it works with, and no others", () => {
    const slider = element('<input type="range">');
    expect(keepsKey(slider, "ArrowLeft")).toBe(true);
    expect(keepsKey(slider, "h")).toBe(false);
    const button = element("<button></button>");
    expect(keepsKey(button, " ")).toBe(true);
    expect(keepsKey(button, "Enter")).toBe(true);
    expect(keepsKey(button, "z")).toBe(false);
    expect(keepsKey(element('<div role="log"></div>'), "ArrowDown")).toBe(true);
  });

  it("leaves a text field everything", () => {
    expect(keepsKey(element("<input>"), "a")).toBe(true);
    expect(keepsKey(element("<textarea></textarea>"), "?")).toBe(true);
    expect(keepsKey(document.body, "a")).toBe(false);
  });
});

describe("the list", () => {
  it("mentions every shortcut", () => {
    const texts = panelSections().flatMap((s) => s.lines.map((line) => line.text));
    expect(new Set(texts)).toEqual(new Set(SHORTCUTS.map((s) => s.text)));
    expect(texts).toHaveLength(new Set(texts).size);
  });

  it("is the one in the manual", async () => {
    // Vite serves nothing from outside app/, and there are no Node types here.
    const fs = await vi.importActual<{ readFileSync(path: string, encoding: "utf8"): string }>(
      "node:fs",
    );
    const manual = fs.readFileSync("../docs/user-manual.md", "utf8");
    for (const { section, lines } of panelSections()) {
      const rows = lines.map(({ keys, text }) => `| ${keys.map((k) => `\`${k}\``).join(" ")} | ${text} |`);
      const table = [`**${section}**`, "", "| Key | Action |", "| --- | --- |", ...rows].join("\n");
      expect(manual).toContain(table);
    }
  });

  it("knows which ones speech input can set off", () => {
    const single = SHORTCUTS.filter(isSingleCharacter).map((s) => s.action);
    expect(single).toContain("heal");
    expect(single).toContain("help");
    for (const safe of ["toggleHealed", "undo", "leave", "panLeft"]) {
      expect(single).not.toContain(safe);
    }
  });
});
