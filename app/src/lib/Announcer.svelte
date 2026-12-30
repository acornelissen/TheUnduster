<script lang="ts">
  let { lines }: { lines: { id: number; text: string }[] } = $props();
</script>

<!-- What screen readers say about changes the operator would see. There from
     the start, because a live region that arrives together with its text is
     often not read. Each line is an element of its own, so a new one is read
     without the ones before it. -->
<div class="announcer" aria-live="polite">
  {#each lines as line (line.id)}
    <p>{line.text}</p>
  {/each}
</div>

<style>
  .announcer {
    position: absolute;
    top: 0;
    width: 1px;
    height: 1px;
    overflow: hidden;
    clip-path: inset(50%);
    white-space: nowrap;
  }
</style>
