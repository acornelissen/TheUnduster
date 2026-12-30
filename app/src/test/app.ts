/** What component tests do with the running app; see backend.ts. */

import { fireEvent, render, screen } from "@testing-library/svelte";
import App from "../App.svelte";

/** Opens a roll the way the operator does, up to its first frame on screen. */
export async function openRoll() {
  render(App);
  await fireEvent.click(screen.getAllByRole("button", { name: "Open roll" })[0]);
  await screen.findByRole("application");
}

/** Lets everything that is only waiting for a mocked answer finish. */
export function settled() {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

/** Presses a key the way a person does: wherever the focus is. */
export async function press(key: string, init: KeyboardEventInit = {}) {
  await fireEvent.keyDown(document.activeElement ?? document.body, { key, ...init });
}
