<script lang="ts">
  import { HELD_SCAN } from "./review";

  let {
    exporting,
    onExport,
    onDismiss,
  }: {
    exporting: boolean;
    onExport: () => void;
    onDismiss: () => void;
  } = $props();
</script>

<!-- In the layout like ReviewPanel, not a dialog: the image has to stay
     free to look at. -->
<section class="review" aria-label="Cleaned scan to look at">
  <p>{HELD_SCAN}</p>
  <button class="btn" disabled={exporting} onclick={onExport}>Save anyway</button>
  <button class="btn" onclick={onDismiss}>Not now</button>
</section>

<style>
  .review {
    display: flex;
    align-items: center;
    gap: var(--space-2);
    padding: var(--space-2) var(--space-3);
    background: var(--bg-1);
    border-top: 1px solid var(--border);
    font-size: var(--text-sm);
  }
  p {
    margin: 0;
    flex: 1;
  }
</style>
