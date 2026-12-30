/** Calls `changed` whenever the window's device pixel ratio does, which is
 * when it moves to another kind of display. That changes no element's CSS
 * size, so a ResizeObserver does not notice. Returns a function that stops. */
export function watchPixelRatio(
  win: Pick<Window, "devicePixelRatio" | "matchMedia">,
  changed: () => void,
): () => void {
  let query: MediaQueryList;
  // A query only tells when the ratio leaves its own value, so every change
  // needs a new one.
  const watch = () => {
    query = win.matchMedia(`(resolution: ${win.devicePixelRatio}dppx)`);
    query.addEventListener("change", onChange, { once: true });
  };
  const onChange = () => {
    watch();
    changed();
  };
  watch();
  return () => query.removeEventListener("change", onChange);
}
