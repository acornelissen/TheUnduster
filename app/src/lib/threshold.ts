/** One slider value on its way to the sidecar, with the frame and roll it was
 * set for: both can have changed by the time it is written. */
export interface ThresholdSave {
  index: number;
  threshold: number;
  generation: number;
}

const SAVE_DELAY_MS = 300;

/** Debounced threshold writes, shared by the slider (which can wait) and heal
 * (which reads the persisted value, so it cannot). */
export class ThresholdSaver {
  private pending: ThresholdSave | null = null;
  private timer: ReturnType<typeof setTimeout> | undefined;
  private last: Promise<void> = Promise.resolve();

  /** `save` reports its own errors; a rejection only means "not written". */
  constructor(private save: (save: ThresholdSave) => Promise<void>) {}

  schedule(next: ThresholdSave): void {
    const { pending } = this;
    if (pending && (pending.index !== next.index || pending.generation !== next.generation)) {
      this.flush().catch(() => {}); // another frame's value: write it, do not replace it
    }
    clearTimeout(this.timer);
    this.pending = next;
    this.timer = setTimeout(() => this.flush().catch(() => {}), SAVE_DELAY_MS);
  }

  /** Writes a waiting value now. Resolves once everything scheduled so far is
   * written; rejects if it could not be, and keeps the value for the next try. */
  flush(): Promise<void> {
    clearTimeout(this.timer);
    const due = this.pending;
    this.pending = null;
    if (due) {
      // One at a time, so a slow older write cannot land after a newer one.
      this.last = this.last
        .catch(() => {})
        .then(() => this.save(due))
        .catch((e) => {
          this.pending ??= due;
          throw e;
        });
    }
    return this.last;
  }
}
