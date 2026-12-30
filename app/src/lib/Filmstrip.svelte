<script lang="ts">
  interface FrameInfo {
    index: number;
    file_name: string;
    threshold: number;
    approved: boolean;
    exported: boolean;
    defect_count: number | null;
    bboxes: [number, number, number, number][] | null;
    /** Why the scan could not check this frame. */
    error?: string;
  }

  let {
    frames,
    currentIndex,
    thumbVersions = {},
    jobStates = {},
    healedCached = {},
    scanning,
    onSelect,
  }: {
    frames: FrameInfo[];
    currentIndex: number;
    thumbVersions?: Record<number, number>;
    jobStates?: Record<
      number,
      { state: "queued" | "running"; kind: "detect" | "heal" | "export" | "prefetch" }
    >;
    /** Frame index -> true when the on-disk heal cache matches this frame's
     * current inputs (see App.svelte's `healedCached`). Absent/false entries
     * render no pip -- the common case (never healed, or the registry
     * doesn't hold live tiles and no cache probe has confirmed one). */
    healedCached?: Record<number, boolean>;
    /** The roll scan is still running, so a frame without a defect count is
     * waiting for one. Afterwards it is a frame that never got one. */
    scanning: boolean;
    onSelect: (index: number) => void;
  } = $props();

  let listEl: HTMLDivElement | undefined = $state();
  let focusIndex = $state(currentIndex);

  // Read once at component init, not per keypress/scroll.
  const prefersReducedMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const scrollBehavior: ScrollBehavior = prefersReducedMotion ? "auto" : "smooth";

  $effect(() => {
    focusIndex = currentIndex;
  });

  $effect(() => {
    // Scroll the current frame into view whenever it changes (keyboard
    // navigation via ,/. at the App level, or a filmstrip click).
    void currentIndex;
    const el = listEl?.querySelector(`[data-index="${currentIndex}"]`);
    el?.scrollIntoView({ block: "nearest", inline: "nearest", behavior: scrollBehavior });
  });

  function moveFocus(delta: number) {
    const next = Math.min(Math.max(focusIndex + delta, 0), frames.length - 1);
    focusIndex = next;
    const el = listEl?.querySelector<HTMLElement>(`[data-index="${next}"]`);
    el?.focus();
  }

  // Everything the badges say visually (color/title only, invisible to AT)
  // folded into each option's accessible name, so a screen reader hears
  // "raw0002.tif, 12 defects, approved, exported, healed, heal running"
  // instead of just the file name (TheUnduster-dm2 follow-up note).
  function frameLabel(frame: FrameInfo): string {
    const parts = [frame.file_name];
    if (frame.defect_count !== null) {
      parts.push(`${frame.defect_count} ${frame.defect_count === 1 ? "defect" : "defects"}`);
    } else if (frame.error) {
      parts.push(`failed: ${frame.error}`);
    } else {
      parts.push(scanning ? "scanning" : "not checked for dust");
    }
    if (frame.approved) parts.push("approved");
    if (frame.exported) parts.push("exported");
    if (healedCached[frame.index]) parts.push("healed");
    const job = jobStates[frame.index];
    if (job) parts.push(`${job.kind} ${job.state}`);
    return parts.join(", ");
  }

  function onKey(e: KeyboardEvent) {
    if (e.key === "ArrowRight" || e.key === "ArrowDown") {
      e.preventDefault();
      moveFocus(1);
    } else if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
      e.preventDefault();
      moveFocus(-1);
    } else if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      onSelect(focusIndex);
    }
  }
</script>

<div
  bind:this={listEl}
  class="filmstrip"
  role="listbox"
  aria-label="Roll frames"
>
  {#each frames as frame (frame.index)}
    <div
      id={`frame-${frame.index}`}
      data-index={frame.index}
      role="option"
      aria-label={frameLabel(frame)}
      aria-selected={frame.index === currentIndex}
      tabindex={frame.index === focusIndex ? 0 : -1}
      class="frame"
      class:current={frame.index === currentIndex}
      onclick={() => onSelect(frame.index)}
      onkeydown={onKey}
    >
      <div class="thumb-wrap">
        <img
          src={`tiles://localhost/thumb/${frame.index}?v=${thumbVersions[frame.index] ?? 0}`}
          alt=""
          class="thumb"
          onerror={(e) => ((e.currentTarget as HTMLImageElement).style.visibility = "hidden")}
          onload={(e) => ((e.currentTarget as HTMLImageElement).style.visibility = "visible")}
        />
        {#if frame.defect_count === null}
          {#if frame.error}
            <span class="badge failed-badge" title={`Failed: ${frame.error}`} aria-hidden="true">!</span>
          {:else if scanning}
            <span class="spinner" aria-hidden="true"></span>
          {/if}
        {:else}
          <span
            class="badge defect-chip"
            title={healedCached[frame.index] ? "Defect count · Healed" : "Defect count"}
          >
            {#if healedCached[frame.index]}
              <span class="healed-pip" aria-hidden="true">+</span>
            {/if}
            {frame.defect_count}
          </span>
        {/if}
        {#if frame.approved}
          <span class="badge approved-badge" title="Approved" aria-hidden="true">&#10003;</span>
        {/if}
        {#if frame.exported}
          <span class="badge exported-badge" title="Exported" aria-hidden="true">out</span>
        {/if}
        {#if jobStates[frame.index]?.state === "queued"}
          <span
            class="badge job-marker job-queued"
            class:job-detect={jobStates[frame.index].kind === "detect"}
            class:job-heal={jobStates[frame.index].kind === "heal"}
            class:job-export={jobStates[frame.index].kind === "export"}
            class:job-prefetch={jobStates[frame.index].kind === "prefetch"}
            title={`${jobStates[frame.index].kind} queued`}
            aria-hidden="true">&#9675;</span
          >
        {:else if jobStates[frame.index]?.state === "running"}
          <span
            class="badge job-marker job-running"
            class:job-detect={jobStates[frame.index].kind === "detect"}
            class:job-heal={jobStates[frame.index].kind === "heal"}
            class:job-export={jobStates[frame.index].kind === "export"}
            class:job-prefetch={jobStates[frame.index].kind === "prefetch"}
            title={`${jobStates[frame.index].kind} running`}
            aria-hidden="true">&#9679;</span
          >
        {/if}
      </div>
      <span class="name">{frame.file_name}</span>
    </div>
  {/each}
</div>

<style>
  .filmstrip {
    display: flex;
    gap: var(--space-2);
    overflow-x: auto;
    padding: var(--space-2);
    background: var(--bg-1);
    border-top: 1px solid var(--border);
  }
  .frame {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: var(--space-1);
    width: 140px;
    flex: 0 0 auto;
    cursor: pointer;
    border-radius: var(--radius-1);
    padding: var(--space-1);
  }
  .frame:hover .thumb-wrap {
    background: var(--bg-3);
  }
  .frame.current .thumb-wrap {
    border-color: var(--accent);
  }
  .frame:focus-visible {
    outline: 3px solid var(--focus);
    outline-offset: 1px;
  }
  .thumb-wrap {
    position: relative;
    width: 100%;
    max-width: 140px;
    height: 96px;
    background: var(--bg-0);
    border: 2px solid transparent;
    border-radius: var(--radius-1);
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
  }
  .thumb {
    width: 100%;
    height: 100%;
    object-fit: contain;
    display: block;
  }
  .spinner {
    position: absolute;
    bottom: 4px;
    right: 4px;
    width: 10px;
    height: 10px;
    border: 2px solid var(--text-2);
    border-top-color: var(--text-1);
    border-radius: 50%;
    animation: spin 0.8s linear infinite;
  }
  @keyframes spin {
    to {
      transform: rotate(360deg);
    }
  }
  .approved-badge {
    position: absolute;
    top: 2px;
    left: 2px;
    background: rgba(0, 0, 0, 0.75);
    color: var(--ok);
    line-height: 1;
  }
  .exported-badge {
    position: absolute;
    top: 2px;
    right: 2px;
    background: rgba(0, 0, 0, 0.75);
    color: var(--info);
    font-weight: 600;
    letter-spacing: 0.02em;
    text-transform: uppercase;
  }
  .failed-badge {
    position: absolute;
    bottom: 2px;
    right: 2px;
    background: rgba(0, 0, 0, 0.8);
    color: var(--err);
    font-weight: 700;
    line-height: 1;
  }
  .defect-chip {
    position: absolute;
    bottom: 2px;
    right: 2px;
    display: flex;
    align-items: center;
    gap: 2px;
    /* Near-black at 80%, matching the approved/exported badges: the old
       --bg-2 @ 85% backdrop left --text-1 at a borderline ~4.2:1 over
       bright thumbnail content; this floors the effective contrast well
       above AA regardless of the image underneath. */
    background: rgba(0, 0, 0, 0.8);
    color: var(--text-1);
  }
  /* Paired with the defect chip rather than a fifth corner (all four are
     already spoken for: approved, exported, job dot, defect count) -- a
     small "+" glyph inside the same pill, in --ok green like the approved
     checkmark, so "this frame's heal cache would replay instantly" reads
     as an addition to the defect count it sits beside. */
  .healed-pip {
    color: var(--ok);
    font-weight: 700;
    line-height: 1;
  }
  .job-marker {
    position: absolute;
    bottom: 2px;
    left: 2px;
    line-height: 1;
    background: transparent;
    padding: 0;
    text-shadow: 0 0 2px rgba(0, 0, 0, 0.9);
  }
  .job-running {
    animation: pulse 1.2s ease-in-out infinite;
  }
  /* Color by job kind -- applies to both the hollow (queued) and filled
     (running) dot so the kind is legible before hovering for the title. */
  .job-detect {
    color: var(--text-2);
  }
  .job-heal {
    color: var(--accent);
  }
  .job-export {
    color: var(--info);
  }
  /* Prefetch shares detect's grey: it's a quiet background warm-up, not an
     operator-requested action, so it doesn't need a color of its own -- the
     title text disambiguates on hover. */
  .job-prefetch {
    color: var(--text-2);
  }
  @keyframes pulse {
    0%,
    100% {
      opacity: 1;
    }
    50% {
      opacity: 0.4;
    }
  }
  .name {
    font-size: var(--text-xs);
    color: var(--text-2);
    max-width: 140px;
    width: 100%;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    text-align: center;
  }
</style>
