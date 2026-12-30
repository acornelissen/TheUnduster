<script lang="ts">
  import type { ModelAsset } from "./model";
  import ModelDownload from "./ModelDownload.svelte";

  let {
    asset,
    cancelling,
    onDownload,
    onCancel,
    onDismiss,
  }: {
    asset: ModelAsset;
    cancelling: boolean;
    onDownload: (asset: ModelAsset) => void;
    onCancel: (asset: ModelAsset) => void;
    onDismiss: () => void;
  } = $props();
</script>

<section class="offer" aria-label="Dust detector needed">
  <p>
    Finding dust takes the dust detector, which is not ready on this computer. Without it you can
    still paint over marks and clean them.
  </p>
  <ModelDownload {asset} {cancelling} {onDownload} {onCancel} />
  <button class="btn" onclick={onDismiss}>
    {asset.state === "downloading" ? "Hide" : "Not now"}
  </button>
</section>

<style>
  .offer {
    display: flex;
    flex-direction: column;
    align-items: start;
    gap: var(--space-2);
    padding: var(--space-3);
    border-radius: var(--radius-2);
    background: var(--bg-2);
    font-size: var(--text-sm);
  }
  p {
    margin: 0;
  }
</style>
