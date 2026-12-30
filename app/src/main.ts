import "./app.css";
import { mount } from "svelte";
import App from "./App.svelte";
import { ipc } from "./lib/ipc";

// Webview console output is invisible outside the web inspector; forward every
// uncaught error and rejection to the Rust side so runtime failures (which
// otherwise present as a silently broken UI) show up in the log file.
function reportError(kind: string, message: string) {
  void ipc.logJsError(`${kind}: ${message}`).catch(() => {});
}

window.addEventListener("error", (e) => {
  reportError("error", `${e.message} (${e.filename}:${e.lineno})`);
});
window.addEventListener("unhandledrejection", (e) => {
  reportError("unhandledrejection", String(e.reason));
});
// The policy in tauri.conf.json only applies to a built app, where nobody has
// a console open.
window.addEventListener("securitypolicyviolation", (e) => {
  reportError("blocked by the content security policy", `${e.effectiveDirective} ${e.blockedURI}`);
});

const app = mount(App, { target: document.getElementById("app")! });
export default app;
