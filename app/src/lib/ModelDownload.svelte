<script lang="ts">
  import Icon from "./Icon.svelte";
  import { downloadText, megabytes, type ModelAsset } from "./model";

  let {
    asset,
    cancelling,
    onDownload,
    onCancel,
  }: {
    asset: ModelAsset;
    cancelling: boolean;
    onDownload: (asset: ModelAsset) => void;
    onCancel: (asset: ModelAsset) => void;
  } = $props();

  const action = $derived(
    `${"reason" in asset ? "Try again" : "Download"} (${megabytes(asset.size)} MB)`,
  );
</script>

<!-- The one place that starts a download, and always by a click. -->
{#if asset.state === "downloading"}
  <div class="download">
    <div
      class="track"
      role="progressbar"
      aria-valuenow={Math.floor((asset.received / asset.total) * 100)}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-label={`Download of the ${asset.name}`}
    >
      <div class="fill" style:width={`${(asset.received / asset.total) * 100}%`}></div>
    </div>
    <span class="text">{downloadText(asset.received, asset.total)}</span>
    <button
      class="btn"
      disabled={cancelling}
      aria-label={`Cancel the download of the ${asset.name}`}
      onclick={() => onCancel(asset)}
    >
      {cancelling ? "Cancelling" : "Cancel"}
    </button>
  </div>
{:else if asset.state !== "ready"}
  {#if "reason" in asset}
    <p class="reason">{asset.reason}</p>
  {/if}
  <button
    class="btn btn-primary"
    aria-label={`${action}: ${asset.name}`}
    onclick={() => onDownload(asset)}
  >
    <Icon name="download" />
    {action}
  </button>
{/if}

<style>
  .download {
    display: flex;
    align-items: center;
    gap: var(--space-2);
  }
  .track {
    flex: 1 1 80px;
    min-width: 80px;
    height: 4px;
    border-radius: var(--radius-1);
    background: var(--bg-3);
    overflow: hidden;
    box-shadow: inset 0 0 0 1px var(--control);
  }
  .fill {
    height: 100%;
    background: var(--accent);
  }
  .text {
    color: var(--text-2);
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
  }
  .reason {
    margin: 0;
    color: var(--err);
    overflow-wrap: anywhere;
  }
</style>
