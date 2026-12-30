<script lang="ts">
  import SidePanel from "./SidePanel.svelte";

  interface LogEntry {
    id: number;
    time: string;
    level: string;
    message: string;
  }

  let {
    entries,
    id,
    open,
    onClose,
  }: { entries: LogEntry[]; id: string; open: boolean; onClose: () => void } = $props();

  // Newest-first: reverse a copy, never mutate the prop array.
  const reversed = $derived([...entries].reverse());
</script>

<!-- svelte-ignore a11y_no_noninteractive_tabindex -- role="log" is
     non-interactive by ARIA's book, but this is a scrollable region with no
     other focusable descendant; WKWebView won't let keyboard users scroll
     it without an explicit tabindex, which is the standard accessible
     pattern for scrollable regions (ARIA APG, MDN). -->
<!-- Not live, unlike other logs: App announces the same messages. -->
<SidePanel {id} title="Activity" {open} {onClose}>
<div class="focus-area" role="log" aria-live="off" aria-label="Activity log" tabindex="0">
  {#if reversed.length === 0}
    <p class="log-empty">Nothing has happened yet.</p>
  {:else}
    <ul>
      {#each reversed as entry (entry.id)}
        <li class={["log-entry", { "log-error": entry.level === "error" }]}>
          <span class="log-time">{entry.time}</span>
          <span class="log-message">{entry.message}</span>
        </li>
      {/each}
    </ul>
  {/if}
</div>
</SidePanel>

<style>
  .log-empty {
    color: var(--text-2);
    font-size: var(--text-sm);
    margin: 0;
  }
  ul {
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: var(--space-2);
  }
  .log-entry {
    display: flex;
    flex-direction: column;
    gap: 2px;
    font-size: var(--text-sm);
    border-bottom: 1px solid var(--border);
    padding-bottom: var(--space-2);
  }
  .log-time {
    color: var(--text-2);
    font-size: var(--text-xs);
    font-variant-numeric: tabular-nums;
  }
  .log-message {
    color: var(--text-1);
  }
  .log-error .log-message {
    color: var(--err);
  }
</style>
