/** Id of the healing model in the backend's asset table. The download commands
 * take it, and every `model-*` event names the asset it is about. */
export const HEALING_MODEL = "lama";

/** The backend's `inpainter_status`: what is installed, whether or not a
 * download is running. "fixture" is the debug-only stub. */
export type InstalledModel = "loaded" | "available" | "missing" | "fixture";

/** The download is kept apart from what is installed, not stored as one more
 * status: ending it then always uncovers a status the operator can act on. */
export interface ModelState {
  installed: InstalledModel;
  download: { received: number; total: number | null; cancelling: boolean } | null;
}

export type ModelStatus = InstalledModel | "downloading";

export function modelStatusOf(state: ModelState): ModelStatus {
  return state.download ? "downloading" : state.installed;
}

export function downloadStarted(state: ModelState): ModelState {
  return { ...state, download: { received: 0, total: null, cancelling: false } };
}

export function downloadProgressed(
  state: ModelState,
  received: number,
  total: number | null,
): ModelState {
  return state.download ? { ...state, download: { ...state.download, received, total } } : state;
}

/** Only the backend knows whether the cancel beat the end of the download, so
 * a cancelled one stays on screen until its terminal event. */
export function downloadCancelling(state: ModelState, cancelling: boolean): ModelState {
  return state.download ? { ...state, download: { ...state.download, cancelling } } : state;
}

/** Done, cancelled or failed. */
export function downloadEnded(state: ModelState): ModelState {
  return { ...state, download: null };
}

/** Safe at any time: a download running meanwhile stays on screen. */
export function installedReported(state: ModelState, installed: InstalledModel): ModelState {
  return { ...state, installed };
}

/** One row of the backend's asset table. */
export type ModelAsset = {
  id: string;
  name: string;
  size: number;
  licence: string;
  licence_url: string;
  attribution: string;
} & (
  | { state: "missing" | "ready" }
  | { state: "downloading"; received: number; total: number }
  | { state: "damaged" | "failed"; reason: string }
);

/** The backend's `model_status`. */
export interface ModelReport {
  assets: ModelAsset[];
  /** What the loaded detector runs on, null without a detector. */
  detector: { name: "CoreML" | "CPU"; summary: string; fallback_reason: string | null } | null;
}
