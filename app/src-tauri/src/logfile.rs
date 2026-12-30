//! The app's log file, for finding out later what went wrong: how the app
//! started, panics, and every error the operator saw. It stays on this machine
//! and is small enough to attach to a bug report, so it names files but not
//! the folders they are in.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

const FILE_NAME: &str = "TheUnduster.log";
/// What `FILE_NAME` becomes when it is full. There is only ever one.
const OLD_FILE_NAME: &str = "TheUnduster.old.log";
const MAX_FILE_BYTES: u64 = 1_000_000;
const MAX_LINE_CHARS: usize = 2_000;
/// Messages the webview may log a minute, so that an error in a loop does not
/// push everything else out of the file.
const WEBVIEW_LINES_PER_MINUTE: u32 = 60;

static LOG: OnceLock<LogFile> = OnceLock::new();

/// Opens the log and sends panics there as well. Call first, so that a failed
/// start is logged too.
pub fn start(identifier: &str, version: &str) {
    if let Some(home) = std::env::home_dir() {
        // Where Tauri's `app_log_dir` points, which needs a running app.
        start_in(home.join("Library/Logs").join(identifier));
    }
    line(&format!(
        "started: version {version}{}, macOS {}, {}",
        if cfg!(debug_assertions) { " debug" } else { "" },
        macos_version(),
        std::env::consts::ARCH,
    ));
}

fn start_in(dir: PathBuf) {
    if LOG.set(LogFile::new(dir)).is_err() {
        return;
    }
    let print = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |panic| {
        if let Some(log) = LOG.get() {
            let thread = std::thread::current();
            let name = thread.name().unwrap_or("a thread");
            log.write(&capped(&format!("panic in {name}: {panic}")));
        }
        print(panic);
    }));
}

/// Logs one event, and prints it for whoever runs the app from a terminal.
pub fn line(text: &str) {
    let text = capped(text);
    eprintln!("{text}");
    if let Some(log) = LOG.get() {
        log.write(&text);
    }
}

/// For errors in the webview, which has no log of its own: uncaught ones and
/// the ones it shows the operator.
#[tauri::command]
pub fn log_js_error(message: String) {
    static QUOTA: Mutex<Quota> = Mutex::new(Quota::new());
    let answer = QUOTA
        .lock()
        .map_or(Answer::No, |mut quota| quota.ask(Instant::now()));
    match answer {
        Answer::Yes => line(&format!("window: {message}")),
        Answer::NoMore => line("window: too many errors, the rest of this minute is left out"),
        Answer::No => {}
    }
}

/// Selects the log in the Finder. Nothing outside this file has a say in what
/// gets opened.
pub fn show_in_finder() {
    let Some(log) = LOG.get() else { return };
    // Makes sure there is a file to show.
    line("log shown in the Finder");
    let path = log.dir.join(FILE_NAME);
    std::thread::spawn(move || {
        let opened = std::process::Command::new("/usr/bin/open")
            .arg("-R")
            .arg(path)
            .status();
        if let Err(e) = opened {
            line(&format!("the Finder did not open: {e}"));
        }
    });
}

struct LogFile {
    dir: PathBuf,
    max_bytes: u64,
    /// Held while writing, so that lines and rotations do not mix.
    writing: Mutex<()>,
}

impl LogFile {
    fn new(dir: PathBuf) -> Self {
        LogFile {
            dir,
            max_bytes: MAX_FILE_BYTES,
            writing: Mutex::new(()),
        }
    }

    /// Adds a line. A log that cannot be written is no reason to stop: there
    /// is nowhere to report it. Must not panic, as panics end up here.
    fn write(&self, text: &str) {
        let line = format!("{} {}\n", local_time(), clean(text));
        let _guard = self.writing.lock();
        let _ = self.append(line.as_bytes());
    }

    fn append(&self, line: &[u8]) -> std::io::Result<()> {
        let path = self.dir.join(FILE_NAME);
        let size = std::fs::metadata(&path).map_or(0, |m| m.len());
        if size > 0 && size + line.len() as u64 > self.max_bytes {
            std::fs::rename(&path, self.dir.join(OLD_FILE_NAME))?;
        }
        std::fs::create_dir_all(&self.dir)?;
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)?
            .write_all(line)
    }
}

/// A single line, without folders.
fn clean(text: &str) -> String {
    let home = std::env::home_dir();
    without_folders(text, home.as_deref())
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect()
}

fn capped(text: &str) -> String {
    match text.char_indices().nth(MAX_LINE_CHARS) {
        Some((end, _)) => format!("{}... (cut)", &text[..end]),
        None => text.to_string(),
    }
}

/// Reduces every absolute path to its last part. Paths may contain spaces, so
/// where one ends is a guess: at a line end, a quote, ": " or the next path.
/// When that is too late, the log loses some words, but never shows a folder.
fn without_folders(text: &str, home: Option<&Path>) -> String {
    let mut out = String::new();
    let mut rest = text;
    while let Some(start) = path_start(rest) {
        out.push_str(&rest[..start]);
        let path = &rest[start..];
        let end = ["\n", "\"", ": ", " /"]
            .iter()
            .filter_map(|stop| path.find(stop))
            .min()
            .unwrap_or(path.len());
        let name = path[..end].rfind('/').map_or(0, |slash| slash + 1);
        out.push_str(&path[name..end]);
        rest = &path[end..];
    }
    out.push_str(rest);
    // One that did not look like a path, for example in a file: address.
    match home.and_then(Path::to_str).filter(|home| home.len() > 1) {
        Some(home) => out.replace(home, "~"),
        None => out,
    }
}

/// A slash that begins something, and not one inside "8/16" or an address.
fn path_start(text: &str) -> Option<usize> {
    let mut before = ' ';
    for (i, c) in text.char_indices() {
        let begins = before.is_whitespace() || "\"'`([=<,;:".contains(before);
        let next = text[i..].chars().nth(1);
        if c == '/' && begins && next.is_some_and(|c| c != '/' && !c.is_whitespace()) {
            return Some(i);
        }
        before = c;
    }
    None
}

#[derive(Debug, PartialEq)]
enum Answer {
    Yes,
    /// The first refusal of a minute, worth a line of its own.
    NoMore,
    No,
}

struct Quota {
    minute: Option<Instant>,
    used: u32,
}

impl Quota {
    const fn new() -> Self {
        Quota {
            minute: None,
            used: 0,
        }
    }

    fn ask(&mut self, now: Instant) -> Answer {
        let over = |start: Instant| now.duration_since(start) >= Duration::from_secs(60);
        if self.minute.is_none_or(over) {
            self.minute = Some(now);
            self.used = 0;
        }
        self.used = self.used.saturating_add(1);
        match self.used {
            ..=WEBVIEW_LINES_PER_MINUTE => Answer::Yes,
            n if n == WEBVIEW_LINES_PER_MINUTE + 1 => Answer::NoMore,
            _ => Answer::No,
        }
    }
}

/// "2026-07-12 21:03:44 +0200"
fn local_time() -> String {
    let mut text = [0u8; 64];
    // SAFETY: both structs are plain data that localtime_r fills in, and
    // strftime writes at most the given number of bytes and returns how many.
    let len = unsafe {
        let now = libc::time(std::ptr::null_mut());
        let mut parts: libc::tm = std::mem::zeroed();
        libc::localtime_r(&now, &mut parts);
        libc::strftime(
            text.as_mut_ptr().cast(),
            text.len(),
            c"%Y-%m-%d %H:%M:%S %z".as_ptr(),
            &parts,
        )
    };
    String::from_utf8_lossy(&text[..len]).into_owned()
}

fn macos_version() -> String {
    let mut text = [0u8; 64];
    let mut len = text.len();
    // SAFETY: the kernel writes at most `len` bytes into `text`.
    let failed = unsafe {
        libc::sysctlbyname(
            c"kern.osproductversion".as_ptr(),
            text.as_mut_ptr().cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    } != 0;
    if failed {
        return "of an unknown version".to_string();
    }
    let version = String::from_utf8_lossy(&text[..len]);
    version.trim_end_matches('\0').to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stripped(text: &str) -> String {
        without_folders(text, Some(Path::new("/Users/jo")))
    }

    #[test]
    fn files_are_named_without_their_folders() {
        for (text, expected) in [
            (
                "/Users/jo/Client X/roll 1/a b.tif: No such file (os error 2)",
                "a b.tif: No such file (os error 2)",
            ),
            (
                "cannot open \"/Volumes/Jo's disk (2)/scan.tif\" now",
                "cannot open \"scan.tif\" now",
            ),
            ("moved /a/b.tif to /c/d.tif", "moved b.tif to d.tif"),
            (
                "panicked at /Users/jo/.cargo/x/src/lib.rs:3:9",
                "panicked at lib.rs:3:9",
            ),
            ("two\n/a/b/c.tif\nlines", "two\nc.tif\nlines"),
            ("source=/a/b.tif", "source=b.tif"),
            ("file:///Users/jo/x.js:1", "file://~/x.js:1"),
        ] {
            assert_eq!(stripped(text), expected);
        }
    }

    #[test]
    fn other_slashes_stay() {
        for text in [
            "8/16 bit",
            "https://example.com/a/b.onnx: timed out",
            "tauri://localhost/assets/index.js:12",
            "either / or",
            "/",
            "",
        ] {
            assert_eq!(stripped(text), text);
        }
    }

    #[test]
    fn an_entry_is_one_line_of_bounded_length() {
        let text = clean(&capped(&format!(
            "a\nb\r\tc\u{1b}[31m{}",
            "ü".repeat(5_000)
        )));
        assert!(text.starts_with("a b  c [31mü"), "{text}");
        assert!(text.ends_with("(cut)"));
        assert!(text.chars().count() < MAX_LINE_CHARS + 20);
    }

    #[test]
    fn a_full_log_makes_room_and_keeps_the_last_one() {
        let dir = tempfile::tempdir().unwrap();
        let log = LogFile {
            max_bytes: 200,
            ..LogFile::new(dir.path().join("logs"))
        };
        for i in 0..50 {
            log.write(&format!("entry {i}"));
        }
        let read = |name: &str| std::fs::read_to_string(log.dir.join(name)).unwrap();
        let (new, old) = (read(FILE_NAME), read(OLD_FILE_NAME));
        assert!(new.len() <= 200 && old.len() <= 200);
        assert!(new.ends_with("entry 49\n"), "{new}");
        let first_new = 50 - new.lines().count();
        assert!(
            old.ends_with(&format!("entry {}\n", first_new - 1)),
            "{old}"
        );
        assert_eq!(std::fs::read_dir(&log.dir).unwrap().count(), 2);
    }

    #[test]
    fn a_flood_from_the_webview_is_cut_off_until_the_next_minute() {
        let mut quota = Quota::new();
        let start = Instant::now();
        for _ in 0..WEBVIEW_LINES_PER_MINUTE {
            assert_eq!(quota.ask(start), Answer::Yes);
        }
        assert_eq!(quota.ask(start), Answer::NoMore);
        assert_eq!(quota.ask(start + Duration::from_secs(59)), Answer::No);
        assert_eq!(quota.ask(start + Duration::from_secs(60)), Answer::Yes);
    }

    /// The panic hook belongs to the whole process, so this test runs itself
    /// again in one of its own.
    #[test]
    fn a_panic_is_logged() {
        const DIR: &str = "UNDUSTER_TEST_LOG_DIR";
        if let Some(dir) = std::env::var_os(DIR) {
            start_in(dir.into());
            panic!("out of film in /Users/jo/roll/a.tif");
        }
        let dir = tempfile::tempdir().unwrap();
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "logfile::tests::a_panic_is_logged"])
            .env(DIR, dir.path())
            .output()
            .unwrap();
        assert!(!child.status.success());
        let log = std::fs::read_to_string(dir.path().join(FILE_NAME)).unwrap();
        assert!(log.contains("panic in logfile::tests::a_panic_is_logged: "));
        assert!(log.contains("logfile.rs:"), "{log}");
        assert!(log.trim_end().ends_with("out of film in a.tif"), "{log}");
    }
}
