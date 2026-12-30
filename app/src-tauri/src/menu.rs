//! The menu bar. An item that is not the system's own does what the webview
//! says it does: choosing it sends its id there, and the ids of actions that
//! have a shortcut are the ones in `app/src/lib/shortcuts.ts`.
//!
//! Every accelerator here includes cmd. The webview gets a key press first and
//! the menu only what the webview leaves alone, so an action with a row in the
//! shortcuts table and an accelerator still happens once. Plain letters stay
//! out of the menu: it would take them away from text fields.

use tauri::menu::{
    AboutMetadata, Menu, MenuEvent, MenuItem, MenuItemBuilder, SubmenuBuilder, HELP_SUBMENU_ID,
    WINDOW_SUBMENU_ID,
};
use tauri::{AppHandle, Emitter, Manager, Wry};

const SHOW_LOG: &str = "showLog";
const SHOW_NOTICES: &str = "showNotices";

/// The items that cannot always act, by what they need.
#[derive(Default)]
pub struct Conditional {
    image: Vec<MenuItem<Wry>>,
    roll: Vec<MenuItem<Wry>>,
    export: Vec<MenuItem<Wry>>,
}

pub fn build(app: &AppHandle) -> tauri::Result<Menu<Wry>> {
    let always = |id: &str, text: &str, keys: &str| item(app, id, text, keys, true);
    let mut needs = Conditional::default();
    let mut image = |id: &str, text: &str, keys: &str| {
        let item = item(app, id, text, keys, false)?;
        needs.image.push(item.clone());
        tauri::Result::Ok(item)
    };
    let mut roll = |id: &str, text: &str, keys: &str| {
        let item = item(app, id, text, keys, false)?;
        needs.roll.push(item.clone());
        tauri::Result::Ok(item)
    };

    let package = app.package_info();
    let about = AboutMetadata {
        name: Some(package.name.clone()),
        version: Some(package.version.to_string()),
        copyright: app.config().bundle.copyright.clone(),
        credits: Some("Free software under the GNU General Public License, version 3.".into()),
        ..Default::default()
    };
    let app_menu = SubmenuBuilder::new(app, &package.name)
        .about(Some(about))
        .separator()
        .services()
        .separator()
        .hide()
        .hide_others()
        .show_all()
        .separator()
        .quit()
        .build()?;

    let export = item(app, "export", "Export...", "CmdOrCtrl+E", false)?;
    needs.export.push(export.clone());
    let file = SubmenuBuilder::new(app, "File")
        .item(&always("openScan", "Open Scan...", "CmdOrCtrl+O")?)
        .item(&always("openRoll", "Open Roll...", "CmdOrCtrl+Shift+O")?)
        .separator()
        .item(&export)
        .separator()
        // No keys on purpose: these are rare, and hard to take back.
        .item(&roll("resetRollDecisions", "Reset Roll Decisions...", "")?)
        .item(&roll("deleteRollData", "Delete Roll Data...", "")?)
        .separator()
        .close_window()
        .build()?;

    // Undo and Redo are the brush's. In a text field, the webview passes them
    // on to the field.
    let edit = SubmenuBuilder::new(app, "Edit")
        .item(&image("undo", "Undo", "CmdOrCtrl+Z")?)
        .item(&image("redo", "Redo", "CmdOrCtrl+Shift+Z")?)
        .separator()
        .cut()
        .copy()
        .paste()
        .select_all()
        .build()?;

    let view = SubmenuBuilder::new(app, "View")
        .item(&image("zoomFit", "Fit in Window", "CmdOrCtrl+0")?)
        .item(&image("zoomActual", "Actual Size", "CmdOrCtrl+1")?)
        .item(&image("zoomIn", "Zoom In", "CmdOrCtrl+=")?)
        .item(&image("zoomOut", "Zoom Out", "CmdOrCtrl+-")?)
        .separator()
        .item(&image("toggleOverlay", "Show or Hide Marks", "")?)
        .item(&image("toggleHealed", "Before and After Cleaning", "")?)
        .item(&image("toggleWipe", "Compare with a Divider", "")?)
        .separator()
        .item(&always("showModels", "Models", "")?)
        .item(&always("showQueue", "Queue", "")?)
        .item(&always("showActivity", "Activity", "")?)
        .separator()
        .fullscreen()
        .build()?;

    let frame = SubmenuBuilder::new(app, "Frame")
        .item(&image("filmType", "Film Type", "")?)
        .item(&image("detect", "Look for Dust", "")?)
        .item(&image("heal", "Clean", "")?)
        .separator()
        .item(&roll("approve", "Check Off", "")?)
        .item(&roll("unapprove", "Leave Out of Export", "")?)
        .separator()
        .item(&roll("previousFrame", "Previous Frame", "")?)
        .item(&roll("nextFrame", "Next Frame", "")?)
        .build()?;

    let window = SubmenuBuilder::with_id(app, WINDOW_SUBMENU_ID, "Window")
        .minimize()
        .maximize()
        .separator()
        .bring_all_to_front()
        .build()?;

    let help = SubmenuBuilder::with_id(app, HELP_SUBMENU_ID, "Help")
        .item(&always("help", "Keyboard Shortcuts", "")?)
        .separator()
        .item(&always(SHOW_LOG, "Show Log in Finder", "")?)
        .item(&always(SHOW_NOTICES, "Third-Party Notices", "")?)
        .build()?;

    app.manage(needs);
    Menu::with_items(
        app,
        &[&app_menu, &file, &edit, &view, &frame, &window, &help],
    )
}

fn item(
    app: &AppHandle,
    id: &str,
    text: &str,
    keys: &str,
    enabled: bool,
) -> tauri::Result<MenuItem<Wry>> {
    let builder = MenuItemBuilder::with_id(id, text).enabled(enabled);
    if keys.is_empty() {
        builder.build(app)
    } else {
        builder.accelerator(keys).build(app)
    }
}

pub fn on_event(app: &AppHandle, event: MenuEvent) {
    match event.id().as_ref() {
        SHOW_LOG => crate::logfile::show_in_finder(),
        SHOW_NOTICES => {
            if let Err(e) = crate::windows::show_notices(app) {
                crate::logfile::line(&format!("the notices did not open: {e}"));
            }
        }
        id => {
            let _ = crate::windows::show_main(app);
            let _ = app.emit("menu", id);
        }
    }
}

/// Greys out what cannot act now. The webview tells when that changes.
#[tauri::command]
pub fn set_menu_state(
    needs: tauri::State<Conditional>,
    image: bool,
    roll: bool,
    export: bool,
) -> Result<(), String> {
    for (items, enabled) in [
        (&needs.image, image),
        (&needs.roll, roll),
        (&needs.export, export),
    ] {
        for item in items {
            item.set_enabled(enabled).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}
