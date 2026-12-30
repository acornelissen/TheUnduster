<script lang="ts">
  import { FILMS, otherFilm, type Film } from "./film";

  let {
    film,
    onChange,
    onDismiss,
  }: { film: Film; onChange: (film: Film) => void; onDismiss: () => void } = $props();

  const other = $derived(otherFilm(film));
</script>

<section class="hint" aria-label="Film type may be wrong">
  <p>
    Almost nothing was found on this roll. If you can see dust, the film type may be wrong: it is
    set to {FILMS[film].short}.
  </p>
  <button class="btn btn-primary" onclick={() => onChange(other)}>
    Change to {FILMS[other].short} and look again
  </button>
  <button class="btn" onclick={onDismiss}>Leave it</button>
</section>

<style>
  .hint {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--space-2);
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
