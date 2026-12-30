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
    still paint over marks and heal them.
  </p>
  <ModelDownload {asset} {cancelling} {onDownload} {onCancel} />
  <button class="btn" onclick={onDismiss}>
    {asset.state === "downloading" ? "Hide" : "Not now"}
  </button>
</section>

<style>
  .offer {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--space-2) var(--space-3);
    padding: var(--space-2) var(--space-3);
    background: var(--bg-1);
    border-top: 1px solid var(--accent);
    font-size: var(--text-sm);
  }
  p {
    flex: 1 1 320px;
    margin: 0;
  }
</style>
