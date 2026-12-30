/** Every keyboard shortcut, in one table: App.svelte acts on it and
 * ShortcutsPanel.svelte lists it, so the two cannot disagree. */

export type AppAction =
  | "main"
  | "detect"
  | "heal"
  | "filmType"
  | "previousFrame"
  | "nextFrame"
  | "approve"
  | "unapprove"
  | "undo"
  | "redo"
  | "help"
  | "leave";

export type ViewerAction =
  | "toggleHealed"
  | "toggleWipe"
  | "toggleOverlay"
  | "nextMark"
  | "previousMark"
  | "removeMarks"
  | "selectArea"
  | "selectView"
  | "zoomIn"
  | "zoomOut"
  | "zoomFit"
  | "zoomActual"
  | "panLeft"
  | "panRight"
  | "panUp"
  | "panDown"
  | "paint"
  | "erase"
  | "brushSmaller"
  | "brushLarger"
  | "stamp";

type Section = "Viewer" | "Brush" | "Roll" | "Everywhere";
/** What a drag on the image does. */
export type DragMode = "pan" | "brush" | "area";

interface Shortcut {
  section: Section;
  /** As in KeyboardEvent.key, letters in lower case. */
  keys: string[];
  /** Letters only: with other keys, shift may be needed to type them. */
  shift?: boolean;
  cmd?: boolean;
  /** Only while a drag does this. */
  when?: DragMode;
  action: AppAction | ViewerAction;
  text: string;
}

/** Of two rows with the same key, the first that applies counts. Rows that
 * share a text are one line in the panel. */
export const SHORTCUTS: Shortcut[] = [
  {
    section: "Viewer",
    keys: ["Enter"],
    when: "pan",
    action: "main",
    text: "Press the orange button",
  },
  { section: "Viewer", keys: ["d"], action: "detect", text: "Look for dust" },
  { section: "Viewer", keys: ["f"], action: "filmType", text: "Film type" },
  { section: "Viewer", keys: ["h"], action: "heal", text: "Clean this frame" },
  { section: "Viewer", keys: [" "], action: "toggleHealed", text: "Before and after cleaning" },
  { section: "Viewer", keys: ["c"], action: "toggleWipe", text: "Compare with a divider" },
  { section: "Viewer", keys: ["m"], action: "toggleOverlay", text: "Show or hide the marks" },
  { section: "Viewer", keys: ["z"], action: "nextMark", text: "Next or previous mark" },
  {
    section: "Viewer",
    keys: ["z"],
    shift: true,
    action: "previousMark",
    text: "Next or previous mark",
  },
  {
    section: "Viewer",
    keys: ["r"],
    action: "selectArea",
    text: "Select an area by dragging (or shift-drag)",
  },
  {
    section: "Viewer",
    keys: ["Enter"],
    when: "area",
    action: "selectView",
    text: "Select all in view, while selecting an area",
  },
  {
    section: "Viewer",
    keys: ["Delete", "Backspace"],
    action: "removeMarks",
    text: "Keep the selected marks as they are",
  },
  { section: "Viewer", keys: ["+", "="], action: "zoomIn", text: "Zoom in or out" },
  { section: "Viewer", keys: ["-"], action: "zoomOut", text: "Zoom in or out" },
  { section: "Viewer", keys: ["0"], action: "zoomFit", text: "Fit the window" },
  { section: "Viewer", keys: ["1"], action: "zoomActual", text: "Actual size" },
  { section: "Viewer", keys: ["ArrowLeft"], action: "panLeft", text: "Move the image" },
  { section: "Viewer", keys: ["ArrowRight"], action: "panRight", text: "Move the image" },
  { section: "Viewer", keys: ["ArrowUp"], action: "panUp", text: "Move the image" },
  { section: "Viewer", keys: ["ArrowDown"], action: "panDown", text: "Move the image" },

  { section: "Brush", keys: ["b"], action: "paint", text: "Clean a spot" },
  { section: "Brush", keys: ["e"], action: "erase", text: "Keep a spot" },
  {
    section: "Brush",
    keys: ["["],
    when: "brush",
    action: "brushSmaller",
    text: "Smaller or larger brush",
  },
  {
    section: "Brush",
    keys: ["]"],
    when: "brush",
    action: "brushLarger",
    text: "Smaller or larger brush",
  },
  { section: "Brush", keys: ["Enter"], when: "brush", action: "stamp", text: "Stamp one dot" },

  { section: "Roll", keys: [","], action: "previousFrame", text: "Previous or next frame" },
  { section: "Roll", keys: ["."], action: "nextFrame", text: "Previous or next frame" },
  { section: "Roll", keys: ["a"], action: "approve", text: "Check off this frame" },
  { section: "Roll", keys: ["a"], shift: true, action: "unapprove", text: "Leave this frame out" },

  { section: "Everywhere", keys: ["z"], cmd: true, action: "undo", text: "Undo" },
  { section: "Everywhere", keys: ["z"], cmd: true, shift: true, action: "redo", text: "Redo" },
  { section: "Everywhere", keys: ["?"], action: "help", text: "Show or hide this list" },
  {
    section: "Everywhere",
    keys: ["Escape"],
    action: "leave",
    text: "Put the tool away, or close a panel",
  },
];

type KeyPress = Pick<KeyboardEvent, "key" | "shiftKey" | "metaKey" | "ctrlKey">;

export interface Situation {
  /** An image is on screen, and this is what a drag on it does. */
  drag: DragMode | null;
  roll: boolean;
}

export function findShortcut(e: KeyPress, now: Situation): Shortcut | undefined {
  // With caps lock on, letters arrive in upper case without shift.
  const key = e.key.length === 1 ? e.key.toLowerCase() : e.key;
  const isLetter = /^[a-z]$/.test(key);
  return SHORTCUTS.find(
    (s) =>
      s.keys.includes(key) &&
      !e.ctrlKey &&
      e.metaKey === (s.cmd ?? false) &&
      (!isLetter || e.shiftKey === (s.shift ?? false)) &&
      (s.when === undefined || s.when === now.drag) &&
      (s.section === "Everywhere" || (s.section === "Roll" ? now.roll : now.drag !== null)),
  );
}

/** Letters, digits and punctuation without cmd. Speech input can type these by
 * accident, so they can be limited to the image (WCAG 2.1.4). */
export function isSingleCharacter(s: Shortcut): boolean {
  return !s.cmd && s.keys.some((key) => key.length === 1 && key !== " ");
}

const SCROLL_KEYS = ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "PageUp", "PageDown"];

/** Whether the focused element has its own use for a key. */
export function keepsKey(target: EventTarget | null, key: string): boolean {
  if (!(target instanceof HTMLElement)) return false;
  if (target.matches("textarea, select, [contenteditable]")) return true;
  if (target.matches("input")) {
    const type = (target as HTMLInputElement).type;
    if (type === "range") return [...SCROLL_KEYS, "Home", "End"].includes(key);
    if (type === "radio") return [...SCROLL_KEYS, " ", "Enter"].includes(key);
    if (type !== "checkbox") return true;
    return key === " ";
  }
  if (target.matches("button, a, summary")) return key === " " || key === "Enter";
  // The log and the queue scroll.
  if (target.matches("[role=log], [role=region]")) return key === " " || SCROLL_KEYS.includes(key);
  return false;
}

const KEY_NAMES: Record<string, string> = {
  " ": "space",
  ArrowLeft: "arrows",
  ArrowRight: "arrows",
  ArrowUp: "arrows",
  ArrowDown: "arrows",
  Escape: "esc",
};

export interface PanelLine {
  keys: string[];
  text: string;
}

/** The table as the panel shows it. */
export function panelSections(): { section: Section; lines: PanelLine[] }[] {
  const sections = new Map<Section, Map<string, Set<string>>>();
  for (const s of SHORTCUTS) {
    const lines = sections.get(s.section) ?? new Map<string, Set<string>>();
    sections.set(s.section, lines);
    const names = lines.get(s.text) ?? new Set<string>();
    lines.set(s.text, names);
    const prefix = `${s.shift ? "shift-" : ""}${s.cmd ? "cmd-" : ""}`;
    // "=" is "+" without shift: accepted, not worth a mention.
    for (const key of s.keys.filter((k) => k !== "=")) {
      names.add(prefix + (KEY_NAMES[key] ?? key.toLowerCase()));
    }
  }
  return [...sections].map(([section, lines]) => ({
    section,
    lines: [...lines].map(([text, keys]) => ({ text, keys: [...keys] })),
  }));
}
