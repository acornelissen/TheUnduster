import { vitePreprocess } from "@sveltejs/vite-plugin-svelte";

// Svelte 5.62 deprecated these two forms. They still work, and rewriting every
// use belongs in its own change, so keep them out of the warning baseline.
const deferredDeprecations = ["class_directive_deprecated", "const_tag_deprecated"];

export default {
  preprocess: vitePreprocess(),
  compilerOptions: {
    warningFilter: (warning) => !deferredDeprecations.includes(warning.code),
  },
};
