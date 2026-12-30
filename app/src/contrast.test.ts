import { describe, expect, it } from "vitest";
import { RING_COLORS } from "./lib/rings";
import { readFile } from "./test/files";

type Rgb = [number, number, number];

const css = await readFile("src/app.css");
const tokens = new Map(
  [...css.matchAll(/(--[\w-]+):\s*(#[0-9a-f]{6}|rgba\([^)]*\))/g)].map((m) => [m[1], m[2]]),
);

/** The colour a token shows; a see-through one needs what is under it. */
function color(token: string, under?: Rgb): Rgb {
  const value = tokens.get(token);
  if (!value) throw new Error(`no colour ${token} in app.css`);
  if (value.startsWith("#")) {
    return [1, 3, 5].map((i) => parseInt(value.slice(i, i + 2), 16)) as Rgb;
  }
  const [r, g, b, alpha] = value.match(/[\d.]+/g)!.map(Number);
  if (!under) throw new Error(`${token} is see-through`);
  return [r, g, b].map((c, i) => c * alpha + under[i] * (1 - alpha)) as Rgb;
}

/** WCAG 2.2, "relative luminance" and "contrast ratio". */
function luminance(rgb: Rgb): number {
  const [r, g, b] = rgb
    .map((c) => c / 255)
    .map((c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4));
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

function contrast(a: Rgb, b: Rgb): number {
  const [light, dark] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return (light + 0.05) / (dark + 0.05);
}

const WHITE: Rgb = [255, 255, 255];
const CHROME = ["--bg-0", "--bg-1", "--bg-2", "--bg-3"];

it("computes contrast as WCAG does", () => {
  expect(contrast(WHITE, [0, 0, 0])).toBeCloseTo(21);
  expect(contrast([118, 118, 118], WHITE)).toBeCloseTo(4.54, 2);
});

describe("text is at least 4.5:1", () => {
  const pairs = [
    ...CHROME.flatMap((bg) => ["--text-1", "--text-2", "--err"].map((text) => [text, bg])),
    // Disabled buttons, which would be exempt.
    ["--text-3", "--bg-1"],
    ["--text-3", "--bg-2"],
    ["--accent", "--bg-1"],
    ["--ok", "--bg-1"],
    ["--on-accent", "--accent"],
    ["--on-accent", "--accent-hover"],
  ];
  it.each(pairs)("%s on %s", (text, bg) => {
    expect(contrast(color(text), color(bg))).toBeGreaterThanOrEqual(4.5);
  });

  it("on a button that is switched on", () => {
    const bg = color("--accent-soft", color("--bg-1"));
    expect(contrast(color("--accent"), bg)).toBeGreaterThanOrEqual(4.5);
  });

  // White is the worst picture that can be under these.
  it.each(["--text-1", "--text-2", "--ok", "--info", "--err", "--accent"])(
    "%s on a badge over a thumbnail",
    (text) => {
      expect(contrast(color(text), color("--badge", WHITE))).toBeGreaterThanOrEqual(4.5);
    },
  );

  it("on the loading screen over an image", () => {
    expect(contrast(color("--text-2"), color("--scrim", WHITE))).toBeGreaterThanOrEqual(4.5);
  });
});

describe("a ring on the image", () => {
  const bytes = (rgb: Rgb) => rgb.map((c) => Math.round(c * 255)) as Rgb;
  const { edge, ...lines } = RING_COLORS;

  // The edge is on both sides of the line, so the picture does not matter.
  it.each(Object.entries(lines))("%s is at least 3:1 on its edge", (_, line) => {
    expect(contrast(bytes(line), bytes(edge))).toBeGreaterThanOrEqual(3);
  });

  it("has the colours of app.css", () => {
    expect(bytes(RING_COLORS.detected)).toEqual(color("--detect"));
    expect(bytes(edge)).toEqual(color("--bg-0"));
  });
});

describe("controls and the focus ring are at least 3:1", () => {
  it.each([
    ...["--control", "--accent", "--focus"].flatMap((c) => ["--bg-0", "--bg-1", "--bg-2"].map((bg) => [c, bg])),
    ["--focus", "--surround"],
    ["--text-1", "--surround"],
  ])("%s on %s", (control, bg) => {
    expect(contrast(color(control), color(bg))).toBeGreaterThanOrEqual(3);
  });
});
