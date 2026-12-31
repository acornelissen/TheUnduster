<script lang="ts">
  import type { Snippet } from "svelte";
  import { MIN_AREAS, minAreaLabel, minAreaStop } from "./marks";
  import { describeStage, type Stage } from "./stage";
  import type { Showing } from "./Viewer.svelte";

  interface Action {
    label: string;
    /** Missing while there is nothing to do but wait. */
    run?: () => void;
  }

  let {
    covered,
    title,
    fileName,
    stage,
    marks,
    reason,
    progress,
    main,
    other,
    question,
    notes,
    beforeMain,
    showing,
    canShowCleaned,
    onShow,
    threshold = $bindable(),
    minArea = $bindable(),
    onFilter,
    tool,
    brushSize,
    selected,
    selection,
    canUndo,
    canRedo,
    onTool,
  }: {
    /** Behind a side panel, where nothing in it can be seen. */
    covered: boolean;
    title: string;
    fileName: string;
    stage: Stage;
    marks: number | null;
    /** Why the frame could not be searched for dust. */
    reason?: string;
    progress: { done: number; total: number } | null;
    /** The one thing to do next; null while a question takes its place. */
    main: Action | null;
    other: Action | null;
    /** Something the operator has to answer before dust can be found. */
    question?: Snippet;
    notes?: Snippet;
    beforeMain?: Snippet;
    showing: Showing;
    canShowCleaned: boolean;
    onShow: (what: Showing) => void;
    threshold: number;
    minArea: number;
    onFilter: () => void;
    tool: "paint" | "erase" | "area" | null;
    brushSize: number;
    /** How many marks the operator has selected, and what they are. */
    selected: number;
    selection: string | null;
    canUndo: boolean;
    canRedo: boolean;
    onTool: (
      action:
        | "paint"
        | "erase"
        | "selectArea"
        | "brushSmaller"
        | "brushLarger"
        | "removeMarks"
        | "nextMark"
        | "previousMark"
        | "undo"
        | "redo",
    ) => void;
  } = $props();

  const VIEWS = [
    { what: "original", label: "Original" },
    { what: "marks", label: "Marks" },
    { what: "cleaned", label: "Cleaned" },
  ] as const;

  // What a click or drag on the picture does now.
  const hint = $derived.by(() => {
    if (tool === "paint") return " Paint over what should go.";
    if (tool === "erase") return " Paint over what must stay as it is.";
    if (tool === "area") return " Drag over an area to select its marks.";
    const clickable = showing === "marks" && (stage === "clean" || stage === "again") && marks;
    return clickable ? " Click a mark to keep it as it is." : "";
  });
  const line = $derived(describeStage(stage, marks) + hint);
</script>

<section class="frame-panel" aria-label="This frame" inert={covered}>
  <div class="scroll">
    <header>
      <h1>{title}</h1>
      <p class="file" title={fileName}>{fileName}</p>
      <p class="stage">{line}</p>
      {#if reason}<p class="reason">{reason}</p>{/if}
      {#if progress}
        <div
          class="progress"
          role="progressbar"
          aria-label={stage === "cleaning" ? "Cleaning" : "Looking for dust"}
          aria-valuemin={0}
          aria-valuemax={progress.total}
          aria-valuenow={progress.done}
        >
          <div style:width={`${(100 * progress.done) / Math.max(1, progress.total)}%`}></div>
        </div>
      {/if}
    </header>

    {@render question?.()}

    <div class="group" role="group" aria-labelledby="show-label">
      <h2 id="show-label">Show</h2>
      <div class="views">
        {#each VIEWS as { what, label } (what)}
          <button
            class={["btn", { "btn-toggle-on": showing === what }]}
            aria-pressed={showing === what}
            disabled={what === "cleaned" && !canShowCleaned}
            onclick={() => onShow(what)}>{label}</button
          >
        {/each}
      </div>
    </div>

    {#if marks !== null}
      <div class="group">
        <label for="how-much">How much to clean</label>
        <!-- The other way round than the number behind it, which says how sure
             the detector has to be. -->
        <input
          id="how-much"
          type="range"
          min="0.05"
          max="0.95"
          step="0.01"
          aria-valuetext={`${Math.round((1 - threshold) * 100)}%`}
          bind:value={
            () => Math.round((1 - threshold) * 100) / 100,
            (much) => (threshold = Math.round((1 - much) * 100) / 100)
          }
          oninput={onFilter}
        />
        <div class="ends" aria-hidden="true"><span>Less</span><span>More</span></div>
        <!-- Always there, or the slider for it would move while it is dragged. -->
        <p class="fine">
          {minArea > 1 ? `Specks smaller than ${minAreaLabel(minArea)} are left out.` : "Specks of any size are marked."}
          You can change that under More options.
        </p>
      </div>
    {/if}

    <div class="group" role="group" aria-labelledby="fix-label">
      <h2 id="fix-label">Fix by hand</h2>
      <div class="pair">
        <button
          class={["btn", { "btn-toggle-on": tool === "paint" }]}
          title="Paint over something the app missed (b)"
          aria-pressed={tool === "paint"}
          onclick={() => onTool("paint")}>Clean a spot</button
        >
        <button
          class={["btn", { "btn-toggle-on": tool === "erase" }]}
          title="Paint over something that must stay as it is (e)"
          aria-pressed={tool === "erase"}
          onclick={() => onTool("erase")}>Keep a spot</button
        >
      </div>
      {#if tool === "paint" || tool === "erase"}
        <div class="row">
          <span>Brush size</span>
          <button class="btn" title="[" aria-label="Smaller brush" onclick={() => onTool("brushSmaller")}>&minus;</button>
          <span class="number">{brushSize} px</span>
          <button class="btn" title="]" aria-label="Larger brush" onclick={() => onTool("brushLarger")}>+</button>
        </div>
      {/if}
      {#if selection}
        <p class="fine">{selection}</p>
        {#if selected > 0}
          <button class="btn" title="They will not be cleaned (delete)" onclick={() => onTool("removeMarks")}>
            Keep {selected === 1 ? "this mark" : `these ${selected.toLocaleString("en")} marks`}
          </button>
        {/if}
      {/if}
      {#if canUndo || canRedo}
        <div class="pair">
          <button class="btn" title="cmd-z" disabled={!canUndo} onclick={() => onTool("undo")}>Undo</button>
          <button class="btn" title="shift-cmd-z" disabled={!canRedo} onclick={() => onTool("redo")}>Redo</button>
        </div>
      {/if}
    </div>

    <details>
      <summary>More options</summary>
      {#if marks !== null}
        <div class="group">
          <label for="smallest" title="Marks smaller than this are left as they are">
            Ignore specks smaller than <span class="number">{minAreaLabel(minArea)}</span>
          </label>
          <input
            id="smallest"
            type="range"
            min="0"
            max={MIN_AREAS.length - 1}
            step="1"
            aria-valuetext={minAreaLabel(minArea)}
            bind:value={() => minAreaStop(minArea), (stop) => (minArea = MIN_AREAS[stop])}
            oninput={onFilter}
          />
        </div>
        <div class="pair">
          <button class="btn" title="shift-z" onclick={() => onTool("previousMark")}>Previous mark</button>
          <button class="btn" title="z" onclick={() => onTool("nextMark")}>Next mark</button>
        </div>
      {/if}
      <button
        class={["btn", { "btn-toggle-on": tool === "area" }]}
        title="Drag over an area to keep all marks in it (r, or shift-drag)"
        aria-pressed={tool === "area"}
        onclick={() => onTool("selectArea")}>Keep marks in an area</button
      >
      <button
        class={["btn", { "btn-toggle-on": showing === "divider" }]}
        title="Before on the left, after on the right (c)"
        aria-pressed={showing === "divider"}
        disabled={!canShowCleaned}
        onclick={() => onShow(showing === "divider" ? "cleaned" : "divider")}
        >Compare before and after</button
      >
    </details>

    {@render notes?.()}
  </div>

  <footer>
    {@render beforeMain?.()}
    {#if main}
      <!-- One button for every step, and never disabled while it waits: so it
           keeps the focus, and return can be pressed again for the next. -->
      <button
        class="btn btn-primary main"
        title="return"
        aria-disabled={main.run ? undefined : "true"}
        onkeydown={(e) => {
          // A held key would go through several steps, a check among them.
          if (e.repeat && e.key === "Enter") e.preventDefault();
        }}
        onclick={() => main.run?.()}>{main.label}</button
      >
    {/if}
    {#if other}
      <button class="btn" onclick={() => other.run?.()}>{other.label}</button>
    {/if}
  </footer>
</section>

<style>
  .frame-panel {
    grid-area: panel;
    display: flex;
    flex-direction: column;
    min-height: 0;
    width: var(--panel-width);
    background: var(--bg-1);
    border-left: 1px solid var(--border);
  }
  .scroll {
    flex: 1;
    min-height: 0;
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: var(--space-5);
    padding: var(--space-4);
  }
  header {
    display: flex;
    flex-direction: column;
    gap: var(--space-1);
  }
  h1 {
    margin: 0;
    font-size: var(--text-lg);
    font-weight: 600;
  }
  h2,
  label {
    margin: 0;
    font-size: var(--text-sm);
    font-weight: 500;
    color: var(--text-2);
  }
  p {
    margin: 0;
  }
  .file {
    color: var(--text-2);
    font-size: var(--text-sm);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .stage {
    margin-top: var(--space-1);
    line-height: 1.4;
    /* Two lines, so that the controls below stay put from step to step. */
    min-height: 2.8em;
  }
  .reason {
    color: var(--err);
    font-size: var(--text-sm);
    overflow-wrap: anywhere;
  }
  .progress {
    height: 4px;
    border-radius: var(--radius-1);
    background: var(--bg-3);
    overflow: hidden;
  }
  .progress div {
    height: 100%;
    background: var(--accent);
  }
  .group,
  details[open] {
    display: flex;
    flex-direction: column;
    gap: var(--space-2);
  }
  details[open] {
    gap: var(--space-3);
  }
  summary {
    font-size: var(--text-sm);
    color: var(--text-2);
    cursor: pointer;
    padding: var(--space-1) 0;
  }
  summary:focus-visible {
    outline: 3px solid var(--focus);
    outline-offset: 1px;
  }
  .views,
  .pair {
    display: grid;
    grid-auto-flow: column;
    grid-auto-columns: 1fr;
    gap: var(--space-1);
  }
  .views .btn,
  .pair .btn {
    padding-inline: var(--space-1);
  }
  .group input {
    width: 100%;
    margin: 0;
  }
  .ends {
    display: flex;
    justify-content: space-between;
    margin-top: calc(-1 * var(--space-2));
    font-size: var(--text-sm);
    color: var(--text-2);
  }
  .row {
    display: flex;
    align-items: center;
    gap: var(--space-2);
    font-size: var(--text-sm);
    color: var(--text-2);
  }
  .row span:first-child {
    margin-right: auto;
  }
  .number {
    min-width: 6ch;
    text-align: center;
    font-variant-numeric: tabular-nums;
    color: var(--text-1);
  }
  .fine {
    font-size: var(--text-sm);
    color: var(--text-2);
  }
  footer {
    display: flex;
    flex-direction: column;
    gap: var(--space-2);
    padding: var(--space-4);
    border-top: 1px solid var(--border);
  }
  .main {
    min-height: 40px;
    font-size: var(--text-lg);
    font-weight: 600;
  }
</style>
