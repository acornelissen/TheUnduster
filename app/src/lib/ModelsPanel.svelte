<script lang="ts">
  import { MODEL_USE, megabytes, type ModelAsset, type ModelReport } from "./model";
  import ModelDownload from "./ModelDownload.svelte";

  let {
    report,
    cancelling,
    id,
    open,
    onDownload,
    onCancel,
  }: {
    report: ModelReport | null;
    /** By asset id: a cancel that has not taken hold yet. */
    cancelling: Record<string, boolean>;
    id: string;
    open: boolean;
    onDownload: (asset: ModelAsset) => void;
    onCancel: (asset: ModelAsset) => void;
  } = $props();

  const STATES = {
    ready: "Ready",
    missing: "Not on this computer",
    downloading: "Downloading",
    damaged: "Damaged",
    failed: "Not working",
  };
</script>

<!-- svelte-ignore a11y_no_noninteractive_tabindex -- scrollable, and there
     from the start for aria-controls; see QueuePanel. -->
<div class="models-panel" {id} role="region" aria-label="Models" tabindex="0" hidden={!open}>
  <p class="intro">
    Two models do the work. They run on this computer, and your scans stay on it.
  </p>
  {#if report}
    <ul>
      {#each report.assets as asset (asset.id)}
        <li>
          <div class="row">
            <h2>{asset.name}</h2>
            <span class={["badge state", { ready: asset.state === "ready" }]}
              >{STATES[asset.state]}</span
            >
          </div>
          {#if MODEL_USE[asset.id]}
            <p>{MODEL_USE[asset.id]}</p>
          {/if}
          <p class="fine">
            {megabytes(asset.size)} MB. {asset.licence} licence. {asset.attribution}.
            <span class="url">{asset.licence_url}</span>
          </p>
          <ModelDownload
            {asset}
            cancelling={cancelling[asset.id] ?? false}
            {onDownload}
            {onCancel}
          />
        </li>
      {/each}
    </ul>
    {#if report.detector}
      <p class="fine">
        {report.detector.summary}
        {#if report.detector.fallback_reason}
          Reason: {report.detector.fallback_reason}
        {/if}
      </p>
    {/if}
  {:else}
    <p class="fine">Checking the models.</p>
  {/if}
</div>

<style>
  .models-panel {
    position: fixed;
    top: 0;
    right: 0;
    bottom: 26px; /* clears the status bar */
    width: 340px;
    max-width: 100vw;
    z-index: 90;
    background: var(--bg-1);
    border-left: 1px solid var(--border);
    overflow-y: auto;
    padding: var(--space-4);
    font-size: var(--text-sm);
    line-height: 1.45;
  }
  .models-panel[hidden] {
    display: none;
  }
  .models-panel:focus-visible {
    outline: 3px solid var(--focus);
    outline-offset: -3px; /* its edges are the window's */
  }
  p {
    margin: 0;
  }
  ul {
    list-style: none;
    margin: var(--space-4) 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: var(--space-4);
  }
  li {
    display: flex;
    flex-direction: column;
    align-items: stretch;
    gap: var(--space-2);
    padding-bottom: var(--space-4);
    border-bottom: 1px solid var(--border);
  }
  .row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: var(--space-2);
  }
  h2 {
    margin: 0;
    font-size: var(--text-lg);
    font-weight: 600;
  }
  h2::first-letter {
    text-transform: uppercase;
  }
  .state {
    background: var(--bg-2);
    color: var(--text-1);
  }
  .state.ready {
    color: var(--ok);
  }
  .fine {
    color: var(--text-2);
    overflow-wrap: anywhere;
  }
  .url {
    display: block;
    user-select: text;
  }
</style>
