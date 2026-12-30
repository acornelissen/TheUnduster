<script lang="ts">
  import { describeHeld, nextUnseen, type HeldFrames } from "./review";

  let {
    held,
    names,
    currentIndex,
    onShow,
    onExport,
    onDismiss,
  }: {
    held: HeldFrames;
    /** File names by frame index. */
    names: string[];
    currentIndex: number;
    onShow: (index: number) => void;
    onExport: () => void;
    onDismiss: () => void;
  } = $props();

  const indices = $derived(Object.keys(held).map(Number));
  const next = $derived(nextUnseen(held, currentIndex));
</script>

<!-- In the layout, not over it: the frames have to stay visible to be
     reviewed. -->
<section class="review" aria-label="Heals to look at">
  <p role="status">{describeHeld(held)}</p>
  <ul>
    {#each indices as index (index)}
      <li>
        <button
          class="btn frame"
          aria-current={index === currentIndex ? "true" : undefined}
          onclick={() => onShow(index)}
        >
          {names[index]}
          <span class="state">{held[index] ? "seen" : "not seen"}</span>
        </button>
      </li>
    {/each}
  </ul>
  <div class="actions">
    {#if next !== null}
      <button class="btn btn-primary" onclick={() => onShow(next)}>Show next</button>
      <button class="btn" onclick={onExport}>Export anyway</button>
    {:else}
      <button class="btn btn-primary" onclick={onExport}>Export</button>
    {/if}
    <button class="btn" title="The next export asks again" onclick={onDismiss}>Not now</button>
  </div>
</section>

<style>
  .review {
    display: flex;
    align-items: center;
    gap: var(--space-3);
    padding: var(--space-2) var(--space-3);
    background: var(--bg-1);
    border-top: 1px solid var(--accent);
    font-size: var(--text-sm);
  }
  p {
    margin: 0;
    flex: 0 1 auto;
  }
  ul {
    flex: 1;
    min-width: 0;
    display: flex;
    flex-wrap: wrap;
    gap: var(--space-1);
    max-height: 90px;
    overflow-y: auto;
    margin: 0;
    padding: var(--space-1);
    list-style: none;
  }
  .frame[aria-current] {
    box-shadow: inset 0 0 0 1px var(--accent);
  }
  .state {
    color: var(--text-2);
  }
  .actions {
    display: flex;
    gap: var(--space-2);
  }
  .actions .btn {
    white-space: nowrap;
  }
</style>
