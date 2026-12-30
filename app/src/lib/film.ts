/** The film type: which way dust stands out in a scan. The detector cannot
 * tell, so the operator does. */

/** Mirrors `detect::Film`. */
export type Film = "negative" | "slide";

export const FILMS: Record<Film, { name: string; short: string; dust: string }> = {
  negative: {
    name: "Negative, inverted to a positive",
    short: "negative",
    dust: "Dust shows as light specks.",
  },
  slide: {
    name: "Slide, or a negative as it was scanned",
    short: "slide or raw",
    dust: "Dust shows as dark specks.",
  },
};

export function otherFilm(film: Film): Film {
  return film === "negative" ? "slide" : "negative";
}

/** Marks on the middle frame of a roll below which the film type may be wrong.
 * Eight public scans with dust (6 megapixels, film-dust 0.8) had 529 marks or
 * more with the right type, and 155 even after cleaning; with the wrong one,
 * five of them had 58 or fewer. */
const ALMOST_NOTHING = 100;

export function foundAlmostNothing(counts: number[]): boolean {
  if (counts.length === 0) return false;
  // The middle one: a single busy frame says nothing about the roll.
  const sorted = [...counts].sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length / 2)] < ALMOST_NOTHING;
}

const LAST_CHOICE = "film-type";

/** What the operator chose last, to start from. Never an answer by itself. */
export function lastFilm(): Film {
  return localStorage.getItem(LAST_CHOICE) === "slide" ? "slide" : "negative";
}

export function rememberFilm(film: Film) {
  localStorage.setItem(LAST_CHOICE, film);
}
