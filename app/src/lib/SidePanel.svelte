<script lang="ts">
  import type { Snippet } from "svelte";

  let {
    id,
    title,
    open,
    onClose,
    children,
  }: { id: string; title: string; open: boolean; onClose: () => void; children: Snippet } =
    $props();
</script>

<!-- Over the panel of the frame, which has the same width, so nothing moves.
     Rendered from load and toggled with `hidden` rather than {#if}-mounted:
     buttons point aria-controls at this id, and a reference to an element that
     does not exist yet is invalid ARIA. -->
<div class="side-panel" {id} hidden={!open}>
  <header>
    <h2>{title}</h2>
    <button class="btn" aria-label={`Close ${title}`} onclick={onClose}>Close</button>
  </header>
  {@render children()}
</div>

<style>
  .side-panel {
    grid-area: panel;
    z-index: 2;
    display: flex;
    flex-direction: column;
    gap: var(--space-3);
    min-height: 0;
    width: var(--panel-width);
    padding: var(--space-4);
    background: var(--bg-1);
    border-left: 1px solid var(--border);
  }
  .side-panel[hidden] {
    display: none; /* a class would otherwise win from the browser's rule */
  }
  .side-panel > :global(:last-child) {
    flex: 1;
    min-height: 0;
    overflow-y: auto;
  }
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
  }
  h2 {
    margin: 0;
    font-size: var(--text-lg);
    font-weight: 600;
  }
</style>
