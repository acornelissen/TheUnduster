<script module lang="ts">
  export type IconName = "scan" | "roll" | "close" | "download";

  const paths: Record<IconName, string> = {
    scan: "M4 5h16v14H4z M4 9h16",
    roll: "M3 7h13v10H3z M16 10h5v4h-5z M6 7v10 M13 7v10",
    close: "M6 6l12 12 M18 6L6 18",
    download: "M12 4v10 M8 10l4 4 4-4 M5 20h14",
  };
</script>

<script lang="ts">
  let { name }: { name: IconName } = $props();
</script>

<svg
  viewBox="0 0 24 24"
  width="14"
  height="14"
  fill="none"
  stroke="currentColor"
  stroke-width="1.5"
  stroke-linecap="round"
  stroke-linejoin="round"
  aria-hidden="true"
>
  <path d={paths[name]} />
</svg>
