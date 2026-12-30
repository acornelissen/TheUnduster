<script lang="ts">
  import type { ExportFormat } from "./export";

  let { format = $bindable() }: { format: ExportFormat } = $props();
</script>

<label>
  JPEG scans as
  <select
    class="btn"
    title="Saving a JPEG compresses the whole picture again, also where nothing was cleaned. A TIFF or PNG keeps every pixel outside the repairs as it was, in a larger file."
    bind:value={format}
  >
    <option value="tiff">TIFF (no further loss)</option>
    <option value="png">PNG (no further loss)</option>
    <option value="keep_source">JPEG (compressed again)</option>
  </select>
</label>

<style>
  label {
    display: flex;
    align-items: center;
    gap: var(--space-1);
    font-size: var(--text-sm);
  }
</style>
