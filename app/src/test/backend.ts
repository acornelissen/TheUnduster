/** The Rust side of the app, faked at the Tauri IPC boundary: component tests
 * run the real App.svelte against it. Import it only from tests that run in
 * jsdom, and call `startBackend` before rendering. */

import { clearMocks, mockIPC, mockWindows } from "@tauri-apps/api/mocks";
import { emit } from "@tauri-apps/api/event";
import { tick } from "svelte";
import { vi } from "vitest";

type Args = Record<string, any>;
type Handler = (args: Args) => unknown;

export interface FakeBackend {
  /** Every command received, oldest first. */
  calls: { cmd: string; args: Args }[];
  callsTo(cmd: string): Args[];
  /** Replaces the answer to one command. */
  on(cmd: string, handler: Handler): void;
  emit(event: string, payload?: unknown): Promise<void>;
}

export const GENERATION = 7;

export function frame(index: number, extra: object = {}) {
  return {
    index,
    file_name: `raw${index}.tif`,
    threshold: 0.5,
    min_area: 0,
    approved: false,
    look_again: false,
    film: null,
    exported: false,
    defect_count: null,
    bboxes: null,
    strokes: [],
    redo_strokes: [],
    ...extra,
  };
}

const MODELS = [
  { id: "lama", name: "cleaning model", size: 208_044_816, licence: "Apache-2.0" },
  { id: "film-dust", name: "dust detector", size: 12_251_351, licence: "MIT" },
];

/** Both models ready, apart from what `states` says by asset id. */
export function modelReport(states: Record<string, object> = {}) {
  const missing = (id: string) => id in states;
  return {
    assets: MODELS.map((model) => ({
      ...model,
      licence_url: "https://example.org/licence",
      attribution: "Somebody",
      state: "ready",
      ...states[model.id],
    })),
    detector: missing("film-dust")
      ? null
      : { name: "CoreML", summary: "It runs on the graphics processor.", fallback_reason: null },
    healing: missing("lama") ? "no-model" : "lama",
  };
}

/** What the backend says about an image it opened. */
export function image(id: number) {
  return {
    id,
    width: 4000,
    height: 3000,
    levels: [
      { width: 4000, height: 3000 },
      { width: 2000, height: 1500 },
    ],
    revs: { healed: 0, probs: 0 },
    orientation: 1,
    profile_ignored: false,
  };
}

/** Answers like a freshly opened roll of three frames with a real healing
 * model and no detections yet. */
function defaults(): Record<string, Handler> {
  let images = 100;
  const next = () => image(images++);
  return {
    model_status: () => modelReport(),
    open_roll: ({ dir }) => ({
      dir,
      film: "negative",
      frames: [frame(0), frame(1), frame(2)],
      generation: GENERATION,
      notice: null,
    }),
    open_image: next,
    activate_frame: next,
    components: () => Promise.reject("no detection"),
    heal_cached: () => false,
    healed_cached_all: () => [],
    queue_snapshot: () => [],
    set_frame_threshold: () => null,
    "plugin:dialog|open": () => "/scans/roll",
  };
}

/** jsdom lays nothing out and lacks these; the app needs them to exist. */
function fillBrowserGaps() {
  vi.stubGlobal("matchMedia", () => ({
    matches: false,
    addEventListener() {},
    removeEventListener() {},
  }));
  vi.stubGlobal(
    "ResizeObserver",
    class {
      observe() {}
      disconnect() {}
    },
  );
  Element.prototype.scrollIntoView = () => {};
  Element.prototype.setPointerCapture = () => {};
  HTMLDialogElement.prototype.showModal = function () {
    this.open = true;
  };
  vi.spyOn(Element.prototype, "clientWidth", "get").mockReturnValue(1000);
  vi.spyOn(Element.prototype, "clientHeight", "get").mockReturnValue(750);
}

export function startBackend(): FakeBackend {
  clearMocks();
  fillBrowserGaps();
  const handlers = defaults();
  const calls: FakeBackend["calls"] = [];
  mockWindows("main");
  mockIPC(
    (cmd, args) => {
      calls.push({ cmd, args: args as Args });
      return handlers[cmd]?.(args as Args);
    },
    { shouldMockEvents: true },
  );
  return {
    calls,
    callsTo: (cmd) => calls.filter((c) => c.cmd === cmd).map((c) => c.args),
    on: (cmd, handler) => (handlers[cmd] = handler),
    async emit(event, payload) {
      await emit(event, payload);
      await tick();
    },
  };
}
