<script lang="ts">
  import { FILMS, lastFilm, type Film } from "./film";

  let {
    current,
    ofRoll,
    locked,
    onChoose,
    onDismiss,
  }: {
    /** Null while it has never been said. */
    current: Film | null;
    ofRoll: boolean;
    /** Work that depends on the type is running: the answer has to wait. */
    locked: boolean;
    /** `onlyFrame`: for the frame on screen, not for the roll. */
    onChoose: (film: Film, onlyFrame: boolean) => void;
    onDismiss: () => void;
  } = $props();

  // svelte-ignore state_referenced_locally -- where the choice starts
  let choice: Film = $state(current ?? lastFilm());
  let form: HTMLFormElement;

  /** For the shortcut. The panel never takes the focus by itself. */
  export function focus() {
    form.querySelector<HTMLInputElement>("input:checked")?.focus();
  }
</script>

<!-- In the layout, not over it: looking at the scan is how to tell, and
     painting goes on without an answer. -->
<form
  bind:this={form}
  id="film-panel"
  class="film"
  aria-label="Film type"
  onsubmit={(e) => {
    e.preventDefault();
    onChoose(choice, false);
  }}
>
  <fieldset>
    <legend>
      {current === null
        ? `What kind of film is this${ofRoll ? " roll" : ""}?`
        : "Film type. Changing it looks for dust again; your brush strokes and approvals stay."}
    </legend>
    {#each Object.entries(FILMS) as [film, { name, dust }] (film)}
      <label>
        <input type="radio" name="film" value={film} bind:group={choice} />
        <svg viewBox="0 0 24 24" width="24" height="24" aria-hidden="true">
          <rect class={film} width="24" height="24" rx="3" />
          <path class={["specks", film]} d="M7 8h.01 M16 6h.01 M12 17l3-2" />
        </svg>
        <span>{name}<span class="dust">{dust}</span></span>
      </label>
    {/each}
  </fieldset>
  <div class="actions">
    {#if current === null}
      <button class="btn btn-primary" disabled={locked}>Look for dust</button>
      <button class="btn" type="button" onclick={onDismiss}>Not now</button>
    {:else}
      <button class="btn btn-primary" disabled={locked}>
        {ofRoll ? "Use for the roll" : "Look again"}
      </button>
      {#if ofRoll}
        <button class="btn" type="button" onclick={() => onChoose(choice, true)}>
          Only this frame
        </button>
      {/if}
      <button class="btn" type="button" onclick={onDismiss}>Cancel</button>
    {/if}
  </div>
</form>

<style>
  .film {
    display: flex;
    flex-wrap: wrap;
    align-items: end;
    gap: var(--space-3);
    padding: var(--space-3);
    background: var(--bg-1);
    border-top: 1px solid var(--accent);
    font-size: var(--text-sm);
  }
  fieldset {
    flex: 1 1 480px;
    display: flex;
    flex-wrap: wrap;
    gap: var(--space-2);
    margin: 0;
    padding: 0;
    border: 0;
  }
  legend {
    margin-bottom: var(--space-2);
    padding: 0;
    font-size: var(--text-base);
  }
  label {
    flex: 1 1 240px;
    max-width: 400px;
    display: flex;
    align-items: center;
    gap: var(--space-2);
    padding: var(--space-2) var(--space-3);
    background: var(--bg-2);
    box-shadow: inset 0 0 0 1px var(--control);
    border-radius: var(--radius-2);
    cursor: pointer;
  }
  label:hover {
    background: var(--bg-3);
  }
  label:has(:checked) {
    box-shadow: inset 0 0 0 2px var(--accent);
  }
  label:has(:focus-visible) {
    outline: 3px solid var(--focus);
    outline-offset: 1px;
  }
  input {
    margin: 0;
    accent-color: var(--accent);
    outline: none; /* the label shows it */
  }
  svg {
    flex: 0 0 auto;
  }
  rect.negative {
    fill: #5a5a5a;
  }
  rect.slide {
    fill: #b8b8b8;
  }
  .specks {
    fill: none;
    stroke-width: 3;
    stroke-linecap: round;
  }
  .specks.negative {
    stroke: #fff;
  }
  .specks.slide {
    stroke: #111;
  }
  .dust {
    display: block;
    color: var(--text-2);
  }
  .actions {
    display: flex;
    gap: var(--space-2);
  }
  .actions .btn {
    white-space: nowrap;
  }
</style>
