<script lang="ts">
  let {
    left,
    activity,
    note = null,
    right,
    logOpen = false,
    onToggleLog = null,
    queueOpen = false,
    onToggleQueue = null,
    modelsOpen = false,
    onToggleModels,
    shortcutsOpen = false,
    onToggleShortcuts,
  }: {
    left: string;
    activity: string | null;
    /** About the image on screen; makes room while something is going on. */
    note?: string | null;
    right: string;
    logOpen?: boolean;
    onToggleLog?: (() => void) | null;
    queueOpen?: boolean;
    onToggleQueue?: (() => void) | null;
    modelsOpen?: boolean;
    onToggleModels: () => void;
    shortcutsOpen?: boolean;
    onToggleShortcuts: () => void;
  } = $props();
</script>

<div class="status-bar">
  <!-- None of this is live: progress changes several times a second. App
       announces what matters, see Announcer. -->
  <span class="zone zone-left" title={left}>{left}</span>
  <span class="zone zone-activity">
    {#if activity}
      <span class="dot" aria-hidden="true"></span>{activity}
    {:else if note}
      <span class="note">{note}</span>
    {/if}
  </span>
  <span class="zone zone-right" title={right}>{right}</span>
  <span class="buttons">
    <button
      class="btn btn-toggle"
      onclick={onToggleModels}
      aria-expanded={modelsOpen}
      aria-controls="models-panel"
    >
      Models
    </button>
    {#if onToggleQueue}
      <button
        class="btn btn-toggle"
        onclick={onToggleQueue}
        aria-expanded={queueOpen}
        aria-controls="job-queue-panel"
      >
        Queue
      </button>
    {/if}
    {#if onToggleLog}
      <button
        class="btn btn-toggle"
        onclick={onToggleLog}
        aria-expanded={logOpen}
        aria-controls="activity-log-panel"
      >
        Log
      </button>
    {/if}
    <button
      class="btn btn-toggle"
      title="Keyboard shortcuts (?)"
      aria-haspopup="dialog"
      aria-expanded={shortcutsOpen}
      onclick={onToggleShortcuts}
    >
      Shortcuts
    </button>
  </span>
</div>

<style>
  .status-bar {
    display: flex;
    align-items: center;
    gap: var(--space-3);
    height: 26px;
    padding: 0 var(--space-3);
    background: var(--bg-1);
    border-top: 1px solid var(--border);
    font-size: var(--text-sm);
    font-variant-numeric: tabular-nums;
  }
  .zone {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    min-width: 0;
  }
  .zone-left {
    color: var(--text-2);
  }
  .zone-activity {
    color: var(--text-1);
    flex: 1 1 auto;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: var(--space-1);
  }
  .note {
    color: var(--text-2);
    overflow: hidden;
    text-overflow: ellipsis;
  }
  /* The first to give way: it changes least, and all of it is in the panels. */
  .zone-right {
    color: var(--text-2);
    flex-shrink: 5;
  }
  .buttons {
    flex: 0 0 auto;
    display: flex;
    gap: var(--space-2);
  }
  .dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--accent);
    flex: 0 0 auto;
  }
  .btn-toggle {
    flex: 0 0 auto;
    font-size: var(--text-xs);
    min-height: 24px;
    padding: 0 var(--space-2);
  }
  .btn-toggle:focus-visible {
    outline-offset: -3px; /* the bar is too low to show it outside */
  }
</style>
