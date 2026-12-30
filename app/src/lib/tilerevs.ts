/** Tile URLs per layer. The healed and probability layers are rewritten under
 * the same image id by every re-heal and re-detect, so their URLs carry the
 * backend's revision: a URL is also the texture cache key, and without the
 * revision the old pixels would answer for the new ones. */

/** Mirrors the backend's `images::TileRevs`; 0 means the layer has no pixels. */
export interface TileRevs {
  healed: number;
  probs: number;
}

/** Revisions reach the app both with an image and by event, in either order,
 * and they only ever grow: the higher one is the current one. */
export function latestRevs(known: TileRevs | undefined, reported: TileRevs): TileRevs {
  return {
    healed: Math.max(known?.healed ?? 0, reported.healed),
    probs: Math.max(known?.probs ?? 0, reported.probs),
  };
}

export function originalTilePath(id: number, level: number, tx: number, ty: number): string {
  return `/${id}/${level}/${tx}/${ty}`;
}

export function healedTilePath(
  id: number,
  revs: TileRevs,
  level: number,
  tx: number,
  ty: number,
): string {
  return `/healed/${id}/${revs.healed}/${level}/${tx}/${ty}`;
}

/** Null while nothing has been detected, so there is nothing to fetch. */
export function probTilePath(
  id: number,
  revs: TileRevs,
  level: number,
  tx: number,
  ty: number,
): string | null {
  return revs.probs === 0 ? null : `/probs/${id}/${revs.probs}/${level}/${tx}/${ty}`;
}

/** True for a healed or probability tile of image `id` that `revs` replaced. */
export function isOutdatedTile(path: string, id: number, revs: TileRevs): boolean {
  const outdated = (layer: string, rev: number) =>
    path.startsWith(`/${layer}/${id}/`) && !path.startsWith(`/${layer}/${id}/${rev}/`);
  return outdated("healed", revs.healed) || outdated("probs", revs.probs);
}
