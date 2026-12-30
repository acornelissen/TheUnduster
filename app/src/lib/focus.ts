/** Sets `data-keyboard` on the page while the operator uses the keyboard, for
 * the frame around a large area that has the focus (`.focus-area` in app.css).
 * `:focus-visible` will not do there: it also matches when the app gives the
 * image the focus, and a frame around the picture would then be there from
 * the start. Watches until the returned function is called. */
export function watchKeyboard(): () => void {
  const { dataset } = document.documentElement;
  function onKey(e: KeyboardEvent) {
    // Shift and cmd are held for a click too, and cmd-z is no way to move.
    if (["Shift", "Meta", "Control", "Alt"].includes(e.key) || e.metaKey || e.ctrlKey) return;
    dataset.keyboard = "";
  }
  function onPointer() {
    delete dataset.keyboard;
  }
  document.addEventListener("keydown", onKey, true);
  document.addEventListener("pointerdown", onPointer, true);
  return () => {
    document.removeEventListener("keydown", onKey, true);
    document.removeEventListener("pointerdown", onPointer, true);
    onPointer();
  };
}

/** Puts the focus somewhere sensible when the control that had it goes away.
 * The browser drops it on the page then, and a keyboard user has to start
 * over from the top. */

function isGone(el: HTMLElement): boolean {
  return !el.isConnected || el.matches(":disabled") || el.closest("[hidden]") !== null;
}

/** Watches until the returned function is called. `fallbacks` are tried in
 * order after the surroundings of the control itself. */
export function keepFocus(fallbacks: () => (HTMLElement | null)[]): () => void {
  let last: HTMLElement | null = null;
  // Looked up while the control is still there: it cannot be asked later.
  let surroundings: HTMLElement | null = null;
  // A control that is switched off, and where its focus went meanwhile. Every
  // step to another frame switches the toolbar off until the frame is open.
  let lent: { from: HTMLElement; to: HTMLElement } | null = null;

  function onFocus(e: FocusEvent) {
    last = e.target instanceof HTMLElement ? e.target : null;
    surroundings = last?.parentElement?.closest<HTMLElement>("[tabindex='0']") ?? null;
  }

  /** The operator has gone on from where the focus went, so it stays there. */
  function onUse() {
    lent = null;
  }

  function restore() {
    if (lent && !isGone(lent.from)) {
      const { from, to } = lent;
      lent = null;
      if (document.activeElement === to) from.focus();
      return;
    }
    if (!last || !isGone(last)) return;
    const focused = document.activeElement;
    if (focused !== document.body && focused !== last && focused !== null) return;
    // A closed panel: back to the button that opens it.
    const panel = last.closest("[hidden][id]");
    const opener = panel && document.querySelector<HTMLElement>(`[aria-controls="${panel.id}"]`);
    const next = [opener, surroundings, ...fallbacks()].find((el) => el && !isGone(el));
    const from = last;
    last = null;
    next?.focus();
    if (next && from.isConnected) lent = { from, to: next };
  }

  const observer = new MutationObserver(restore);
  document.addEventListener("focusin", onFocus);
  document.addEventListener("keydown", onUse, true);
  document.addEventListener("pointerdown", onUse, true);
  observer.observe(document.body, {
    subtree: true,
    childList: true,
    attributeFilter: ["disabled", "hidden"],
  });
  return () => {
    document.removeEventListener("focusin", onFocus);
    document.removeEventListener("keydown", onUse, true);
    document.removeEventListener("pointerdown", onUse, true);
    observer.disconnect();
  };
}
