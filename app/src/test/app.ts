/** What component tests do with the running app; see backend.ts. */

import { fireEvent, render, screen } from "@testing-library/svelte";
import App from "../App.svelte";

/** Opens a roll the way the operator does, up to its first frame on screen. */
export async function openRoll() {
  render(App);
  await fireEvent.click(screen.getAllByRole("button", { name: "Open roll" })[0]);
  await screen.findByRole("application");
}

/** Opens something else than what is open, through the button in the top bar. */
export async function openInstead(what: "Open roll" | "Open scan") {
  await fireEvent.click(screen.getByRole("button", { name: "Open..." }));
  await fireEvent.click(screen.getByRole("button", { name: what }));
}

/** The panel beside the picture. */
export const framePanel = () => screen.getByRole("region", { name: "This frame" });

/** The button with the next step, whatever it says now. */
export const mainButton = () => framePanel().querySelector<HTMLButtonElement>(".main")!;

/** Lets everything that is only waiting for a mocked answer finish. */
export function settled() {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

/** Drags over the canvas, in canvas px. */
export async function drag(from: [number, number], to: [number, number], init: MouseEventInit = {}) {
  const canvas = screen.getByRole("application");
  const at = async (type: string, [offsetX, offsetY]: [number, number]) => {
    const event = new MouseEvent(type, { bubbles: true, ...init });
    Object.defineProperties(event, { offsetX: { value: offsetX }, offsetY: { value: offsetY } });
    await fireEvent(canvas, event);
  };
  await at("pointerdown", from);
  await at("pointermove", to);
  await at("pointerup", to);
}

/** Lets the canvas draw what changed. */
export function drawn() {
  return new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
}

/** Presses a key the way a person does: wherever the focus is. */
export async function press(key: string, init: KeyboardEventInit = {}) {
  await fireEvent.keyDown(document.activeElement ?? document.body, { key, ...init });
}
