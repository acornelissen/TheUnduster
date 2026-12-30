<script lang="ts">
  import type { FrameInfo } from "./ipc";
  import type { JobStates } from "./jobstate";
  import { frameState } from "./stage";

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
    jobStates?: JobStates;
    /** Frame index -> true when the on-disk heal cache matches this frame's
     * current inputs (see App.svelte's `healedCached`). Absent/false entries
     * have none -- the common case (never healed, or no cache probe has
     * confirmed one). */
    healedCached?: Record<number, boolean>;
    /** The roll scan is still running, so a frame without a defect count is
     * waiting for one. Afterwards it is a frame that never got one. */
    scanning: boolean;
    onSelect: (index: number) => void;
  } = $props();

  let listEl: HTMLDivElement | undefined = $state();
  // Follows the frame on screen; the arrow keys move it away from there.
  let focusIndex = $derived(currentIndex);

  $effect(() => {
    // Scroll the current frame into view whenever it changes (keyboard
    // navigation via ,/. at the App level, or a filmstrip click).
    void currentIndex;
    const el = listEl?.querySelector(`[data-index="${currentIndex}"]`);
    // Asked each time: the setting can change while the app is open.
    const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    el?.scrollIntoView({
      block: "nearest",
      inline: "nearest",
      behavior: still ? "auto" : "smooth",
    });
  });

  function moveFocus(delta: number) {
    const next = Math.min(Math.max(focusIndex + delta, 0), frames.length - 1);
    focusIndex = next;
    const el = listEl?.querySelector<HTMLElement>(`[data-index="${next}"]`);
    el?.focus();
  }

  const states = $derived(
    frames.map((frame) =>
      frameState(frame, jobStates, healedCached[frame.index] ?? false, scanning),
    ),
  );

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
    {const state = $derived(states[frame.index])}
    <div
      id={`frame-${frame.index}`}
      data-index={frame.index}
      role="option"
      aria-label={[frame.file_name, state.text, frame.error].filter(Boolean).join(", ")}
      title={[frame.file_name, frame.error].filter(Boolean).join("\n")}
      aria-selected={frame.index === currentIndex}
      tabindex={frame.index === focusIndex ? 0 : -1}
      class={["frame", { current: frame.index === currentIndex }]}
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
      </div>
      <span class={["state", state.tone]}>
        {#if state.tone === "done"}<span aria-hidden="true">&#10003;</span>{/if}
        {state.text}
      </span>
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
    height: 84px;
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
  .state {
    font-size: var(--text-sm);
    color: var(--text-2);
    white-space: nowrap;
  }
  .current .state {
    color: var(--text-1);
  }
  .state.done {
    color: var(--ok);
  }
  .state.todo,
  .state.busy {
    color: var(--accent);
  }
  .state.problem {
    color: var(--err);
  }
</style>
