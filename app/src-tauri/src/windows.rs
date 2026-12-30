//! The app's windows, none of which can leave the app: a page may not take its
//! window to another site, nor open a new one.

use tauri::webview::NewWindowResponse;
use tauri::{Manager, Theme, Url, WebviewUrl, WebviewWindow, WebviewWindowBuilder, WindowEvent};

const MAIN: &str = "main";
const NOTICES: &str = "notices";

/// Opens the main window as `tauri.conf.json` describes it. The configuration
/// has `create: false`, because only a builder can refuse navigation.
pub fn open_main(app: &tauri::AppHandle) -> tauri::Result<()> {
    let config = app.config().app.windows[0].clone();
    let window = build(WebviewWindowBuilder::from_config(app, &config)?)?;
    // The app ends with its last window. Were the notices still open, they
    // would keep running an app that can do nothing any more.
    let app = app.clone();
    window.on_window_event(move |event| {
        if matches!(event, WindowEvent::Destroyed) {
            app.exit(0);
        }
    });
    Ok(())
}

/// Puts the main window in front, for a menu item that does something there:
/// behind the notices or in the Dock, nobody would see what changed.
pub fn show_main(app: &tauri::AppHandle) -> tauri::Result<()> {
    match app.get_webview_window(MAIN) {
        Some(window) if !window.is_focused()? => bring_forward(&window),
        _ => Ok(()),
    }
}

/// Shows the licences of what the app is made of. The page is plain text and
/// its window has no capability, so it can call nothing.
pub fn show_notices(app: &tauri::AppHandle) -> tauri::Result<()> {
    if let Some(window) = app.get_webview_window(NOTICES) {
        return bring_forward(&window);
    }
    let page = WebviewUrl::App("third-party-notices.html".into());
    build(
        WebviewWindowBuilder::new(app, NOTICES, page)
            .title("Third-Party Notices")
            .inner_size(760.0, 720.0)
            .min_inner_size(400.0, 300.0)
            .theme(Some(Theme::Dark)),
    )?;
    Ok(())
}

fn bring_forward(window: &WebviewWindow) -> tauri::Result<()> {
    window.unminimize()?;
    window.set_focus()
}

fn build(
    builder: WebviewWindowBuilder<tauri::Wry, tauri::AppHandle>,
) -> tauri::Result<WebviewWindow> {
    builder
        .on_navigation(|url| is_own_page(url, tauri::is_dev()))
        .on_new_window(|_, _| NewWindowResponse::Deny)
        .build()
}

/// Whether `url` is a page of this app: the bundled frontend, or the dev
/// server in a development build.
fn is_own_page(url: &Url, dev: bool) -> bool {
    match url.scheme() {
        "tauri" => url.host_str() == Some("localhost"),
        "http" => dev && url.host_str() == Some("localhost") && url.port() == Some(1420),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn allowed(url: &str, dev: bool) -> bool {
        is_own_page(&url.parse().unwrap(), dev)
    }

    #[test]
    fn a_window_stays_on_the_apps_own_pages() {
        for dev in [false, true] {
            assert!(allowed("tauri://localhost/", dev));
            assert!(allowed("tauri://localhost/index.html", dev));
            for other in [
                "https://example.com/",
                "http://localhost/",
                "http://localhost:14200/",
                "https://localhost:1420/",
                "http://localhost.example.com:1420/",
                "tauri://example.com/",
                "file:///etc/passwd",
                "tiles://localhost/thumb/0",
                "data:text/html,x",
                "about:blank",
            ] {
                assert!(!allowed(other, dev), "{other}, dev: {dev}");
            }
        }
    }

    #[test]
    fn the_dev_server_counts_only_in_a_development_build() {
        assert!(allowed("http://localhost:1420/", true));
        assert!(!allowed("http://localhost:1420/", false));
    }
}
