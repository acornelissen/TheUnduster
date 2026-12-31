/** The whole boundary with the Rust side: one typed function per command and
 * one payload type per event. Nothing else calls `invoke` or `listen`, so a
 * wrong name or a forgotten argument is a type error or a failing test
 * (ipc.test.ts compares this file with the Rust source). */

import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import type { StrokeData } from "./brush";
import type { PathKind } from "./drop";
import type { ExportFormat, ExportOutcome } from "./export";
import type { Film } from "./film";
import type { ModelReport } from "./model";
import type { AppAction, ViewerAction } from "./shortcuts";
import type { TileRevs } from "./tilerevs";
import type { Level, Orientation, Point } from "./viewport";

/** x0, y0, x1, y1 in image pixels. */
export type Bbox = [number, number, number, number];

/** Which detected pixels count as marks, on screen and for healing alike. */
export interface MarkFilter {
  threshold: number;
  /** Marks of fewer pixels are left alone; 0 keeps all. */
  minArea: number;
}

/** A line with round ends that holds all of a long mark, in image pixels. */
export interface Outline {
  from: Point;
  to: Point;
  /** Half its thickness. */
  radius: number;
}

/** Where a mark is. */
export interface MarkPlace {
  bbox: Bbox;
  /** Only of a long mark, and not of one a roll scan stored. */
  outline?: Outline;
}

/** One thing the detector found. */
export interface Mark extends MarkPlace {
  /** In image pixels. */
  area: number;
  /** The detector's highest probability in it, 0 to 1. */
  confidence: number;
}

export interface MarkList {
  /** Of all marks, listed or not. */
  total: number;
  /** The largest and surest first, up to 2,000. */
  marks: Mark[];
}

export interface ImageInfo {
  id: number;
  width: number;
  height: number;
  levels: Level[];
  revs: TileRevs;
  /** Width, height and everything else here are of the stored image. */
  orientation: Orientation;
  /** Its colour profile could not be used. */
  profile_ignored: boolean;
}

export interface FrameInfo {
  index: number;
  file_name: string;
  threshold: number;
  min_area: number;
  approved: boolean;
  /** Approved before the marks were found anew; still approved, but nothing
   * leaves before somebody looks. */
  look_again: boolean;
  /** Set only on a frame that differs from its roll. */
  film: Film | null;
  exported: boolean;
  defect_count: number | null;
  bboxes: Bbox[] | null;
  strokes: StrokeData[];
  redo_strokes: StrokeData[];
  /** Why the scan could not check this frame. Not from the Rust side, which
   * tries such a frame again each time the roll is opened. */
  error?: string;
}

export interface RollInfo {
  dir: string;
  /** Null until the operator said so; nothing is looked for till then. */
  film: Film | null;
  frames: FrameInfo[];
  /** Goes up with every roll opened or closed. Comes back on every roll and
   * job event, which is how one from a roll that is gone gets dropped. */
  generation: number;
  /** Some of the remembered decisions could not be read. */
  notice: string | null;
}

export type JobKind = "detect" | "heal" | "export" | "prefetch";

/** One background job. Frame indices mean nothing without the generation. */
export interface JobId {
  kind: JobKind;
  index: number;
  generation: number;
}

/** What fills in the marks: the cleaning model, the stub of a debug build, or
 * without a model the film around them. */
export type HealingEngine = "lama" | "placeholder" | "no-model";

export type SingleExport =
  | {
      outcome: "written";
      changed_pixels: number;
      /** The heal on screen no longer matched the settings, so the scan was
       * healed again before writing. */
      rehealed: boolean;
    }
  /** Not written: nobody has looked at this heal, revision `rev`. */
  | { outcome: "held"; rev: number };

/** What the menu bar has beside the actions with a shortcut. */
export type FileCommand =
  | "openScan"
  | "openRoll"
  | "export"
  | "resetRollDecisions"
  | "deleteRollData";

/** Panels that only the menu opens at any time. */
export type PanelCommand = "showModels" | "showQueue" | "showActivity";

export type MenuCommand = FileCommand | PanelCommand | AppAction | ViewerAction;

/** Every event the Rust side emits, and what it carries. */
export interface AppEvents {
  "app-progress": { id: number; stage: string };
  "tiles-revised": { id: number; revs: TileRevs };
  "detect-progress": { id: number; done: number; total: number };
  "heal-progress": { id: number; done: number; total: number };
  "roll-thumb": { index: number; generation: number };
  /** These frames go by another detector now: their counts and marks are out
   * of date. */
  "roll-revised": {
    generation: number;
    frames: { index: number; threshold: number; min_area: number; look_again: boolean }[];
  };
  "roll-progress": {
    index: number;
    count: number | null;
    bboxes: Bbox[] | null;
    min_area: number;
    generation: number;
  };
  "roll-frame-error": { index: number; message: string; generation: number };
  "roll-done": { generation: number; detector_problem: string | null };
  "job-queued": JobId;
  "job-started": JobId;
  "job-done": JobId;
  "job-cancelled": JobId;
  "job-error": JobId & { message: string };
  "queue-idle": { generation: number };
  "export-frame-stage": { index: number; stage: string; generation: number };
  "export-heal-progress": { index: number; done: number; total: number; generation: number };
  /** Not written: nobody has looked at this heal. */
  "export-held": { index: number; generation: number };
  "export-progress": { index: number; generation: number; engine: HealingEngine };
  "model-progress": { asset: string; received: number; total: number };
  "model-done": { asset: string };
  "model-cancelled": { asset: string };
  "model-error": { asset: string; message: string };
  menu: MenuCommand;
}

/** Subscribes until the returned function is called, which is the shape
 * `$effect` wants. */
export function onEvent<K extends keyof AppEvents>(
  name: K,
  handler: (payload: AppEvents[K]) => void,
): () => void {
  const unlisten = listen<AppEvents[K]>(name, (e) => handler(e.payload));
  return () => {
    void unlisten.then((stop) => stop());
  };
}

export const ipc = {
  logJsError: (message: string) => invoke<void>("log_js_error", { message }),
  /** Which menu items can act: those for the image on screen, those for a
   * roll, and Export. */
  setMenuState: (image: boolean, roll: boolean, canExport: boolean) =>
    invoke<void>("set_menu_state", { image, roll, export: canExport }),
  pathKind: (path: string) => invoke<PathKind>("path_kind", { path }),

  openImage: (path: string) => invoke<ImageInfo>("open_image", { path }),
  closeImage: (id: number) => invoke<void>("close_image", { id }),
  detect: (id: number) => invoke<{ id: number; min_area: number }>("detect", { id }),
  /** Of a scan opened by itself. Lets go of what was found as another type. */
  setImageFilm: (id: number, film: Film) => invoke<void>("set_image_film", { id, film }),
  /** The marks that are left with these strokes. */
  components: (id: number, filter: MarkFilter, strokes: StrokeData[]) =>
    invoke<MarkList>("components", { id, ...filter, strokes }),
  healFrame: (id: number, filter: MarkFilter, strokes: StrokeData[]) =>
    invoke<unknown>("heal_frame", { id, ...filter, strokes }),
  /** `seen` is the revision of the heal the operator last looked at or agreed
   * to; the scan is only written if that is the one it gets. */
  exportFrame: (
    id: number,
    dest: string,
    filter: MarkFilter,
    strokes: StrokeData[],
    seen: number | null,
  ) => invoke<SingleExport>("export_frame", { id, dest, ...filter, strokes, seen }),

  openRoll: (dir: string) => invoke<RollInfo>("open_roll", { dir }),
  closeRoll: () => invoke<void>("close_roll"),
  resetRollDecisions: () => invoke<void>("reset_roll_decisions"),
  deleteRollData: () => invoke<string>("delete_roll_data"),
  scanRoll: () => invoke<void>("scan_roll"),

  /** Null when the roll was replaced while the frame was opening. */
  activateFrame: (index: number, generation: number) =>
    invoke<ImageInfo | null>("activate_frame", { index, generation }),
  /** For the whole roll when `index` is null. Applies with the next
   * `scanRoll`. */
  setFilm: (index: number | null, film: Film, generation: number) =>
    invoke<void>("set_film", { index, film, generation }),
  /** Resolves to the new count, null when there was nothing to count. */
  setFrameThreshold: (index: number, filter: MarkFilter, generation: number) =>
    invoke<number | null>("set_frame_threshold", { index, ...filter, generation }),
  /** `seq` must go up with every call: of two that cross on the way, the
   * higher one stays. */
  setFrameStrokes: (
    index: number,
    strokes: StrokeData[],
    redoStrokes: StrokeData[],
    seq: number,
    generation: number,
  ) => invoke<void>("set_frame_strokes", { index, strokes, redoStrokes, seq, generation }),
  approveFrame: (index: number, approved: boolean, generation: number) =>
    invoke<void>("approve_frame", { index, approved, generation }),
  unapproveFrame: (index: number, generation: number) =>
    invoke<void>("unapprove_frame", { index, generation }),
  /** The operator is looking at this heal, so an export may write it. */
  healShown: (id: number, rev: number) => invoke<void>("heal_shown", { id, rev }),
  /** Lets an export write the held heals of these frames unseen. */
  acceptHeldHeals: (indices: number[], generation: number) =>
    invoke<void>("accept_held_heals", { indices, generation }),
  healCached: (index: number) => invoke<boolean>("heal_cached", { index }),
  healedCachedAll: () => invoke<boolean[]>("healed_cached_all"),

  /** `front`: ahead of everything that is waiting. */
  enqueueJob: (kind: JobKind, index: number, front: boolean) =>
    invoke<void>("enqueue_job", { kind, index, front }),
  enqueueExports: (destDir: string, force: boolean, replace: string[], format: ExportFormat) =>
    invoke<ExportOutcome>("enqueue_exports", { destDir, force, replace, format }),
  queueSnapshot: () => invoke<JobId[]>("queue_snapshot"),
  cancelJob: (kind: JobKind, index: number) => invoke<void>("cancel_job", { kind, index }),
  cancelAllJobs: () => invoke<void>("cancel_all_jobs"),

  modelStatus: () => invoke<ModelReport>("model_status"),
  downloadModel: (asset: string) => invoke<void>("download_model", { asset }),
  cancelModelDownload: (asset: string) => invoke<void>("cancel_model_download", { asset }),
};
