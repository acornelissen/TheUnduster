//! The models the app downloads: what they are, where they are kept, the
//! check a file passes before it is loaded, and the download itself.

use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex, OnceLock, PoisonError};

use fd_heal::OutputRange;
use sha2::{Digest, Sha256};
use tauri::{Emitter, Manager, State};

use crate::detect::InpainterState;

pub enum Purpose {
    Detector,
    Inpainter { output: OutputRange },
}

/// One model the app can download. Every file is pinned by its hash, so a
/// host can only ever serve this file or fail.
pub struct ModelAsset {
    pub id: &'static str,
    pub purpose: Purpose,
    pub size: u64,
    pub sha256: &'static str,
    /// Tried in this order. They name a revision and never a branch, which
    /// could start serving another file.
    pub urls: &'static [&'static str],
    /// What earlier versions of the app called this file.
    pub old_name: Option<&'static str>,
}

pub static LAMA: ModelAsset = ModelAsset {
    id: "lama",
    // It writes 0 to 255, although it reads 0 to 1.
    purpose: Purpose::Inpainter {
        output: OutputRange::ZeroTo255,
    },
    size: 208_044_816,
    sha256: "1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6",
    urls: &["https://huggingface.co/Carve/LaMa-ONNX/resolve/c3c0c9e468934d62e79c329e35d82dd09ff8c444/lama_fp32.onnx"],
    old_name: Some("lama.onnx"),
};

/// film-dust v0.8.0. It can be downloaded, but nothing loads it yet: the app
/// cannot map a scan into this model's input. See `activate`.
pub static FILM_DUST: ModelAsset = ModelAsset {
    id: "film-dust",
    purpose: Purpose::Detector,
    size: 12_251_351,
    sha256: "cc800dc64b43312a8f31e89368c708805136e2b28443da5add10ab5d4a4581d2",
    urls: &[
        "https://huggingface.co/wgradkowski/film-dust/resolve/d0393389556966055ba4fd74bac60be8b6bd8106/model.onnx",
        "https://github.com/gradusnikov/film-dust/releases/download/v0.8.0/model.onnx",
    ],
    old_name: None,
};

pub static ASSETS: [&ModelAsset; 2] = [&LAMA, &FILM_DUST];

impl ModelAsset {
    /// Named after the content, so a newer version never mixes with an old
    /// file.
    fn file_name(&self) -> String {
        format!("{}-{}.onnx", self.id, &self.sha256[..16])
    }

    /// Where the file may be: its own name first, then the old one.
    fn paths_in(&self, dir: &Path) -> Vec<PathBuf> {
        std::iter::once(self.file_name())
            .chain(self.old_name.map(str::to_string))
            .map(|name| dir.join(name))
            .collect()
    }

    fn is_installed_in(&self, dir: &Path) -> bool {
        self.paths_in(dir).iter().any(|path| path.is_file())
    }
}

/// Where an asset stands.
#[derive(Clone, Debug, PartialEq)]
pub enum AssetState {
    Missing,
    /// On disk and checked. An inpainter is loaded as well.
    Ready,
    /// The file had the wrong content and was set aside.
    Damaged {
        reason: String,
    },
    Failed {
        reason: String,
    },
}

/// The models folder and the state of every asset.
pub struct ModelStore {
    /// Only known once the app is set up, which is after the store exists.
    dir: OnceLock<PathBuf>,
    states: Mutex<HashMap<&'static str, AssetState>>,
    startup_done: Mutex<bool>,
    startup_ended: Condvar,
}

#[cfg(test)]
impl Default for ModelStore {
    /// One that has nothing to load at startup.
    fn default() -> Self {
        let store = ModelStore::new();
        store.finish_startup();
        store
    }
}

impl ModelStore {
    pub fn new() -> Self {
        ModelStore {
            dir: OnceLock::new(),
            states: Mutex::new(HashMap::new()),
            startup_done: Mutex::new(false),
            startup_ended: Condvar::new(),
        }
    }

    pub fn dir(&self) -> Result<&Path, String> {
        self.dir
            .get()
            .map(PathBuf::as_path)
            .ok_or_else(|| "The folder for models could not be opened.".to_string())
    }

    pub fn state(&self, asset: &ModelAsset) -> AssetState {
        let states = self.states.lock().unwrap_or_else(PoisonError::into_inner);
        states.get(asset.id).cloned().unwrap_or(AssetState::Missing)
    }

    fn set_state(&self, asset: &'static ModelAsset, state: AssetState) {
        let mut states = self.states.lock().unwrap_or_else(PoisonError::into_inner);
        states.insert(asset.id, state);
    }

    /// Waits until the models found at startup are loaded or refused, a few
    /// seconds at most. Without this, a heal, a healed badge or an export
    /// skip check made right after launch would act as if none was installed.
    pub fn wait_for_startup(&self) {
        let done = self
            .startup_done
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let _done = self
            .startup_ended
            .wait_while(done, |done| !*done)
            .unwrap_or_else(PoisonError::into_inner);
    }

    fn finish_startup(&self) {
        *self
            .startup_done
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = true;
        self.startup_ended.notify_all();
    }
}

/// Ends the wait even when loading panics.
struct StartupGuard<R: tauri::Runtime>(tauri::AppHandle<R>);

impl<R: tauri::Runtime> Drop for StartupGuard<R> {
    fn drop(&mut self) {
        self.0.state::<ModelStore>().finish_startup();
    }
}

/// Checks and loads the installed models on a thread of its own: LaMa alone
/// takes two to three seconds, and the window should not wait for it.
pub fn load_at_startup(app: &tauri::AppHandle) {
    let guard = StartupGuard(app.clone());
    std::thread::spawn(move || {
        let app = &guard.0;
        match open_models_dir(app) {
            Ok(dir) => {
                // A crash or quit mid-download orphans a 100MB+ temp file; it
                // is never loaded, only wasted disk. The age gate makes this
                // safe next to another instance's live download.
                let hour = std::time::Duration::from_secs(3600);
                crate::cache::sweep_stale_temps(&dir, hour);
                let _ = app.state::<ModelStore>().dir.set(dir);
                for asset in ASSETS {
                    load_installed(app, asset);
                }
            }
            Err(e) => eprintln!("[models] no models folder: {e}"),
        }
        #[cfg(debug_assertions)]
        load_fixture_inpainter(app);
    });
}

/// `<app data dir>/models`, created on demand.
fn open_models_dir<R: tauri::Runtime>(app: &tauri::AppHandle<R>) -> Result<PathBuf, String> {
    let data = app.path().app_data_dir().map_err(|e| e.to_string())?;
    let dir = data.join("models");
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    Ok(dir)
}

/// The fixture makes dev builds report a loaded inpainter, which hides the
/// model-download UI entirely; the env var lets a dev session exercise the
/// missing/download states. `load_fixture` (not `load`) is the fixture-ness
/// detection seam: this is the one place that KNOWS it is falling back to the
/// mean-fill dev stub, so it records that fact explicitly rather than making
/// `inpainter_status` guess later by comparing file hashes.
#[cfg(debug_assertions)]
fn load_fixture_inpainter(app: &tauri::AppHandle) {
    let inpainter = app.state::<InpainterState>();
    if !inpainter.is_loaded() && std::env::var("UNDUSTER_NO_FIXTURE_INPAINT").is_err() {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../engine/fixtures");
        let _ = inpainter.load_fixture(&fixtures.join("tiny-inpaint.onnx"));
    }
}

/// Checks the asset's file, puts it to use and records how that went.
fn load_installed<R: tauri::Runtime>(
    app: &tauri::AppHandle<R>,
    asset: &'static ModelAsset,
) -> AssetState {
    let store = app.state::<ModelStore>();
    let loaded = match store.dir() {
        Ok(dir) => read_verified(dir, asset).and_then(|model| {
            activate(app, asset, &model).map_err(|reason| AssetState::Failed { reason })
        }),
        Err(reason) => Err(AssetState::Failed { reason }),
    };
    let state = match loaded {
        Ok(()) => AssetState::Ready,
        Err(state) => state,
    };
    if let AssetState::Damaged { reason } | AssetState::Failed { reason } = &state {
        eprintln!("[models] {}: {reason}", asset.id);
    }
    store.set_state(asset, state.clone());
    state
}

/// Hands a checked model to the part of the app that runs it. No other code
/// passes a downloaded file to ONNX Runtime.
fn activate<R: tauri::Runtime>(
    app: &tauri::AppHandle<R>,
    asset: &ModelAsset,
    model: &ModelBytes,
) -> Result<(), String> {
    match asset.purpose {
        Purpose::Inpainter { output } => app.state::<InpainterState>().load(model, output),
        // Load film-dust into `DetectorState` here once the engine can feed
        // it: `Purpose::Detector` then carries its `fd_infer::DetectorSpec`,
        // and the detector has to load from `model.bytes()`, not from a path.
        Purpose::Detector => Ok(()),
    }
}

/// Reads the asset's file and returns it only if it is the pinned one. A file
/// with other content is renamed, so it is never offered for loading again
/// and a new download has a free place. A good file under the old name gets
/// the current one.
fn read_verified(dir: &Path, asset: &ModelAsset) -> Result<ModelBytes, AssetState> {
    let mut problem = AssetState::Missing;
    for path in asset.paths_in(dir) {
        match check_file(&path, asset) {
            Ok(Some(model)) => {
                // Only a tidier name; the file works as it is.
                let _ = std::fs::rename(&path, dir.join(asset.file_name()));
                return Ok(model);
            }
            Ok(None) => {
                let mut aside = path.clone().into_os_string();
                aside.push(".damaged");
                let reason = match std::fs::rename(&path, &aside) {
                    Ok(()) => "The file was damaged and has been set aside. Download it again.",
                    Err(_) => "The file is damaged. Download it again.",
                };
                problem = AssetState::Damaged {
                    reason: reason.to_string(),
                };
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                problem = AssetState::Failed {
                    reason: format!("The file could not be read: {e}"),
                };
            }
        }
    }
    Err(problem)
}

/// `None` for a file that is not the pinned one.
fn check_file(path: &Path, asset: &ModelAsset) -> std::io::Result<Option<ModelBytes>> {
    if std::fs::metadata(path)?.len() != asset.size {
        return Ok(None);
    }
    let model = ModelBytes::read(path)?;
    Ok((hex_encode(&model.hash) == asset.sha256).then_some(model))
}

/// Single-flight guard plus cooperative cancel flag for
/// `download_inpaint_model`, mirroring the job queue's running/cancel pair:
/// begin clears any stale cancel, cancel only lands while a download runs,
/// and the download loop polls the flag between chunks.
#[derive(Default)]
pub struct ModelDownloadState {
    running: AtomicBool,
    cancel_requested: AtomicBool,
}

impl ModelDownloadState {
    /// Claims the single-flight flag (false -> true) and clears any cancel
    /// left over from a previous download. Returns false when a download is
    /// already running.
    pub fn try_begin(&self) -> bool {
        let won = self
            .running
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok();
        if won {
            self.cancel_requested.store(false, Ordering::SeqCst);
        }
        won
    }

    /// Clears both flags; called by the drop guard when the download task
    /// completes or unwinds.
    pub fn finish(&self) {
        self.cancel_requested.store(false, Ordering::SeqCst);
        self.running.store(false, Ordering::SeqCst);
    }

    /// Requests a cooperative abort of the running download, if any.
    /// Returns true when the request landed on a live download.
    pub fn request_cancel(&self) -> bool {
        if self.running.load(Ordering::SeqCst) {
            self.cancel_requested.store(true, Ordering::SeqCst);
            true
        } else {
            false
        }
    }

    /// True when the running download has been asked to stop; polled by the
    /// download loop between chunks.
    pub fn cancel_requested(&self) -> bool {
        self.cancel_requested.load(Ordering::SeqCst)
    }
}

/// Clears the download-in-progress flag when dropped, including on unwind,
/// so a panic anywhere in the download task can never wedge the single-flight
/// gate permanently. Mirrors `lib.rs`'s `ScanFlagGuard`.
struct DownloadFlagGuard(tauri::AppHandle);

impl Drop for DownloadFlagGuard {
    fn drop(&mut self) {
        self.0.state::<ModelDownloadState>().finish();
    }
}

#[derive(serde::Serialize, Clone)]
pub struct ModelProgress {
    pub received: u64,
    pub total: Option<u64>,
}

#[derive(serde::Serialize, Clone)]
pub struct ModelError {
    pub message: String,
}

/// File name for the in-progress download before it is verified and renamed
/// into place. The `tmp-unduster` marker keeps it visually distinct from a
/// real model file (and is what `cache::sweep_stale_temps` filters on); the pid
/// suffix keeps two app instances from clobbering each other's in-flight
/// download.
fn tmp_file_name(pid: u32) -> String {
    format!("lama.onnx.tmp-unduster-{pid}")
}

fn lama_tmp_path(app: &tauri::AppHandle) -> Result<PathBuf, String> {
    let dir = app.state::<ModelStore>().dir()?.to_path_buf();
    Ok(dir.join(tmp_file_name(std::process::id())))
}

/// A model file's content and its SHA-256. Hashing and loading both use these
/// bytes, so the hash cannot describe a file that was swapped in between.
///
/// Reading the whole file costs LaMa 140 MB more at its peak than loading it
/// by path (514 against 373 MB while loading), which its first heal passes
/// either way (960 MB).
pub struct ModelBytes {
    bytes: Vec<u8>,
    hash: [u8; 32],
}

impl ModelBytes {
    pub fn read(path: &Path) -> std::io::Result<ModelBytes> {
        let bytes = std::fs::read(path)?;
        let hash = Sha256::digest(&bytes).into();
        Ok(ModelBytes { bytes, hash })
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub fn hash(&self) -> [u8; 32] {
        self.hash
    }
}

/// Streams `path` through SHA-256 in 1MB chunks, returning the raw digest.
/// Streaming (rather than reading the whole file into memory) matters here:
/// the model is ~200MB.
pub fn file_sha256(path: &Path) -> Result<[u8; 32], String> {
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = file.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut result = [0u8; 32];
    result.copy_from_slice(&digest);
    Ok(result)
}

/// Streams `path` through SHA-256 in 1MB chunks and compares against
/// `expected_hex`. Streaming (rather than reading the whole file into
/// memory) matters here: the model is ~200MB.
pub fn verify_sha256(path: &Path, expected_hex: &str) -> Result<(), String> {
    let digest = file_sha256(path)?;
    let actual_hex = hex_encode(&digest);
    if actual_hex.eq_ignore_ascii_case(expected_hex) {
        Ok(())
    } else {
        Err(format!(
            "checksum mismatch: expected {expected_hex}, got {actual_hex}"
        ))
    }
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

/// Pure decision table behind `inpainter_status`, split out so the four
/// outcomes are directly testable without a `tauri::AppHandle` (which needs
/// a running app context to construct). `loaded`/`fixture` come from one
/// `InpainterState` observation each; `available` is the on-disk check.
///
/// `fixture` takes priority over `available`/`missing` whenever `loaded` is
/// true: the debug autoload always tries real LaMa first and only falls
/// back to the fixture when it is missing or failed to load, so "loaded as
/// fixture" already implies "not really available" from the operator's
/// point of view, regardless of what happens to be sitting on disk.
fn status_str(loaded: bool, fixture: bool, available: bool) -> &'static str {
    if loaded {
        if fixture {
            "fixture"
        } else {
            "loaded"
        }
    } else if available {
        "available"
    } else {
        "missing"
    }
}

/// Async like the next one, because it may wait for the startup load.
#[tauri::command(async)]
pub fn inpainter_status(
    store: State<'_, ModelStore>,
    inpainter: State<'_, InpainterState>,
) -> Result<String, String> {
    store.wait_for_startup();
    // `is_loaded` reads the hash mirror, not `inner`: a running heal holds
    // `inner` for its whole run, which would stall this for as long
    // (TheUnduster-2jv).
    let loaded = inpainter.is_loaded();
    let fixture = inpainter.is_fixture();
    let available = store.dir().is_ok_and(|dir| LAMA.is_installed_in(dir));
    Ok(status_str(loaded, fixture, available).to_string())
}

/// Why the installed LaMa was not loaded, if that is so. Asked for by the
/// frontend alongside `inpainter_status` at mount, so a failure at startup
/// reaches the operator and not only the terminal.
#[tauri::command(async)]
pub fn inpainter_load_error(store: State<'_, ModelStore>) -> Option<String> {
    store.wait_for_startup();
    match store.state(&LAMA) {
        AssetState::Damaged { reason } | AssetState::Failed { reason } => Some(reason),
        AssetState::Missing | AssetState::Ready => None,
    }
}

/// No chunk for this long means the connection stalled: fail the download
/// with a clear message instead of hanging forever (a stalled `reqwest::get`
/// used to wedge the single-flight flag until app restart). Also used as the
/// connect timeout -- reqwest's whole-request `timeout()` would be wrong for
/// a 207MB body, so stall detection is per chunk instead.
const DOWNLOAD_STALL_SECS: u64 = 30;

/// Runs the fallible body of the download: streams LaMa to a temp file,
/// verifies its checksum, renames it atomically into place, and loads it into
/// the inpainter. Split out so `download_inpaint_model` can guarantee
/// a terminal event (`model-done`, `model-cancelled`, or `model-error`) on
/// every exit path. A cancel request or a stall surfaces as `Err` here; the
/// caller reads the cancel flag to tell the two apart.
async fn run_download(app: &tauri::AppHandle) -> Result<(), String> {
    let tmp = lama_tmp_path(app)?;
    let final_path = tmp.with_file_name(LAMA.file_name());

    let client = reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(DOWNLOAD_STALL_SECS))
        .build()
        .map_err(|e| e.to_string())?;
    let response = client
        .get(LAMA.urls[0])
        .send()
        .await
        .map_err(|e| e.to_string())?;
    if !response.status().is_success() {
        return Err(format!("download failed: HTTP {}", response.status()));
    }
    let total = response.content_length();
    let mut received: u64 = 0;
    let mut file = tokio::fs::File::create(&tmp)
        .await
        .map_err(|e| e.to_string())?;
    let mut stream = response.bytes_stream();
    let mut last_emit = std::time::Instant::now();
    use futures_util::StreamExt;
    use tokio::io::AsyncWriteExt;
    loop {
        // Stall detection per chunk: a healthy download delivers chunks many
        // times a second, so 30s of silence is a dead connection, not a slow
        // one.
        let next = tokio::time::timeout(
            std::time::Duration::from_secs(DOWNLOAD_STALL_SECS),
            stream.next(),
        )
        .await
        .map_err(|_| format!("download stalled: no data for {DOWNLOAD_STALL_SECS}s"))?;
        let Some(chunk) = next else { break };
        let chunk = chunk.map_err(|e| e.to_string())?;
        if app.state::<ModelDownloadState>().cancel_requested() {
            return Err("download cancelled".to_string());
        }
        received += chunk.len() as u64;
        if received > LAMA.size {
            return Err("download exceeded the expected size".to_string());
        }
        file.write_all(&chunk).await.map_err(|e| e.to_string())?;
        if last_emit.elapsed().as_millis() > 250 {
            last_emit = std::time::Instant::now();
            let _ = app.emit("model-progress", ModelProgress { received, total });
        }
    }
    file.flush().await.map_err(|e| e.to_string())?;
    drop(file);

    let verify_path = tmp.clone();
    tauri::async_runtime::spawn_blocking(move || verify_sha256(&verify_path, LAMA.sha256))
        .await
        .map_err(|e| e.to_string())??;

    std::fs::rename(&tmp, &final_path).map_err(|e| e.to_string())?;

    let app = app.clone();
    let state = tauri::async_runtime::spawn_blocking(move || load_installed(&app, &LAMA))
        .await
        .map_err(|e| e.to_string())?;
    match state {
        AssetState::Damaged { reason } | AssetState::Failed { reason } => Err(reason),
        AssetState::Missing => Err("The file is gone.".to_string()),
        AssetState::Ready => Ok(()),
    }
}

#[tauri::command]
pub fn download_inpaint_model(app: tauri::AppHandle) -> Result<(), String> {
    if !app.state::<ModelDownloadState>().try_begin() {
        return Ok(()); // already running; idempotent from the caller's view
    }
    let app_for_task = app.clone();
    tauri::async_runtime::spawn(async move {
        let flag_guard = DownloadFlagGuard(app_for_task.clone());
        let result = run_download(&app_for_task).await;
        // Read the cancel flag BEFORE the guard drops and clears it: an Err
        // after a cancel request is the operator's own stop, not a failure
        // to toast about. Same decided-on-the-flag pattern as the job
        // worker's job-cancelled emit.
        let was_cancelled = app_for_task
            .state::<ModelDownloadState>()
            .cancel_requested();
        if result.is_err() {
            if let Ok(tmp) = lama_tmp_path(&app_for_task) {
                let _ = std::fs::remove_file(&tmp);
            }
        }
        // The terminal event brings the download button back, so everything a
        // retry would trip over goes first: the temp file it would share and
        // the flag that would swallow its request without any event at all.
        drop(flag_guard);
        let _ = match result {
            Ok(()) => app_for_task.emit("model-done", ()),
            Err(_) if was_cancelled => app_for_task.emit("model-cancelled", ()),
            Err(message) => app_for_task.emit("model-error", ModelError { message }),
        };
    });
    Ok(())
}

/// Requests a cooperative abort of the running model download; the download
/// loop notices between chunks (or its stall timeout fires first) and the
/// terminal `model-cancelled` event follows. A no-op when nothing is
/// downloading -- the outcome the operator wanted already holds.
#[tauri::command]
pub fn cancel_model_download(app: tauri::AppHandle) -> Result<(), String> {
    app.state::<ModelDownloadState>().request_cancel();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tauri::test::MockRuntime;

    #[test]
    fn every_asset_is_pinned_and_comes_over_https() {
        for asset in ASSETS {
            assert_eq!(asset.sha256.len(), 64);
            assert!(asset
                .sha256
                .bytes()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')));
            assert!(!asset.urls.is_empty());
            for url in asset.urls {
                assert!(url.starts_with("https://"), "{url}");
            }
        }
        assert_eq!(LAMA.file_name(), "lama-1faef5301d78db7d.onnx");
        assert_ne!(LAMA.id, FILM_DUST.id);
    }

    fn fixture(name: &str) -> Vec<u8> {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../engine/fixtures");
        std::fs::read(fixtures.join(name)).unwrap()
    }

    /// An inpainter whose pinned file is `content`.
    fn asset_of(content: &[u8]) -> &'static ModelAsset {
        Box::leak(Box::new(ModelAsset {
            id: "test",
            purpose: Purpose::Inpainter {
                output: OutputRange::ZeroToOne,
            },
            size: content.len() as u64,
            sha256: Box::leak(hex_encode(&Sha256::digest(content)).into_boxed_str()),
            urls: &[],
            old_name: Some("old.onnx"),
        }))
    }

    fn app_with_models_in(dir: &Path) -> tauri::App<MockRuntime> {
        let app = tauri::test::mock_app();
        let store = ModelStore::default();
        store.dir.set(dir.to_path_buf()).unwrap();
        app.manage(store);
        app.manage(InpainterState::default());
        app
    }

    #[test]
    fn a_file_with_the_pinned_content_is_loaded() {
        let dir = tempfile::tempdir().unwrap();
        let app = app_with_models_in(dir.path());
        let content = fixture("tiny-inpaint.onnx");
        let asset = asset_of(&content);
        assert_eq!(load_installed(app.handle(), asset), AssetState::Missing);

        std::fs::write(dir.path().join(asset.file_name()), &content).unwrap();
        assert_eq!(load_installed(app.handle(), asset), AssetState::Ready);
        assert_eq!(app.state::<ModelStore>().state(asset), AssetState::Ready);
        let hash: [u8; 32] = Sha256::digest(&content).into();
        assert_eq!(app.state::<InpainterState>().hash(), Some(hash));
    }

    #[test]
    fn a_file_with_other_content_is_set_aside_and_never_loaded() {
        let content = fixture("tiny-inpaint.onnx");
        let asset = asset_of(&content);
        let mut flipped = content.clone();
        *flipped.last_mut().unwrap() ^= 1;
        let mut longer = content.clone();
        longer.push(0);
        // The last one is a model that would load, only not the pinned one.
        for other in [flipped, longer, fixture("tiny-inpaint-fixed.onnx")] {
            for name in [asset.file_name(), "old.onnx".to_string()] {
                let dir = tempfile::tempdir().unwrap();
                let app = app_with_models_in(dir.path());
                std::fs::write(dir.path().join(&name), &other).unwrap();

                let state = load_installed(app.handle(), asset);
                assert!(matches!(state, AssetState::Damaged { .. }), "{state:?}");
                assert!(!app.state::<InpainterState>().is_loaded());
                assert!(!asset.is_installed_in(dir.path()));
                let aside = std::fs::read(dir.path().join(format!("{name}.damaged"))).unwrap();
                assert!(aside == other);
            }
        }
    }

    #[test]
    fn a_file_from_an_earlier_version_of_the_app_keeps_working() {
        let dir = tempfile::tempdir().unwrap();
        let app = app_with_models_in(dir.path());
        let content = fixture("tiny-inpaint.onnx");
        let asset = asset_of(&content);
        std::fs::write(dir.path().join("old.onnx"), &content).unwrap();
        assert_eq!(load_installed(app.handle(), asset), AssetState::Ready);
        assert!(app.state::<InpainterState>().is_loaded());
        // It has the current name from now on, and the next start finds it.
        assert!(!dir.path().join("old.onnx").exists());
        assert_eq!(load_installed(app.handle(), asset), AssetState::Ready);
    }

    #[test]
    fn a_model_that_does_not_load_is_a_failure_with_a_reason() {
        let dir = tempfile::tempdir().unwrap();
        let app = app_with_models_in(dir.path());
        let content = fixture("tiny-detector.onnx");
        let asset = asset_of(&content);
        std::fs::write(dir.path().join(asset.file_name()), &content).unwrap();
        let AssetState::Failed { reason } = load_installed(app.handle(), asset) else {
            panic!("a detector loaded as an inpainter");
        };
        assert!(reason.contains("mask"), "{reason}");
    }

    #[test]
    fn work_at_launch_waits_for_the_installed_models() {
        use std::sync::{mpsc, Arc};
        use std::time::Duration;

        let store = Arc::new(ModelStore::new());
        let (tx, rx) = mpsc::channel();
        let waiting = store.clone();
        std::thread::spawn(move || {
            waiting.wait_for_startup();
            tx.send(()).unwrap();
        });
        assert!(rx.recv_timeout(Duration::from_millis(100)).is_err());
        store.finish_startup();
        rx.recv_timeout(Duration::from_secs(5)).unwrap();
        store.wait_for_startup(); // once over, it stays over
    }

    #[test]
    fn sha256_verifies_and_rejects() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("blob.bin");
        std::fs::write(&p, b"the quick brown fox").unwrap();
        // shasum -a 256 of "the quick brown fox"
        let good = "9ecb36561341d18eb65484e833efea61edc74b84cf5e6ae1b81c63533e25fc8f";
        assert!(verify_sha256(&p, good).is_ok());
        let err = verify_sha256(&p, &good.replace('9', "a")).unwrap_err();
        assert!(err.contains("checksum"));
    }

    #[test]
    fn download_state_single_flights_and_cancels_only_while_running() {
        let s = ModelDownloadState::default();
        // Nothing running: a cancel request lands nowhere.
        assert!(!s.request_cancel());
        assert!(!s.cancel_requested());

        assert!(s.try_begin()); // wins the flag
        assert!(!s.try_begin()); // second caller loses
        assert!(s.request_cancel());
        assert!(s.cancel_requested());
        s.finish();
        assert!(!s.cancel_requested());

        // A stale cancel from a previous run must not abort the next one.
        assert!(s.try_begin());
        assert!(!s.cancel_requested());
        s.finish();
    }

    #[test]
    fn tmp_file_name_is_per_process_and_keeps_the_marker() {
        let a = tmp_file_name(123);
        let b = tmp_file_name(456);
        assert_ne!(a, b);
        for name in [&a, &b] {
            assert!(name.starts_with("lama.onnx.tmp-unduster"));
        }
        assert!(a.contains("123"));
    }

    #[test]
    fn status_str_reports_loaded_when_a_real_model_is_loaded() {
        assert_eq!(status_str(true, false, false), "loaded");
        assert_eq!(status_str(true, false, true), "loaded");
    }

    #[test]
    fn status_str_reports_fixture_when_the_loaded_model_is_the_dev_stub() {
        // Regardless of what happens to exist on disk: a fixture load means
        // the debug autoload already tried and failed (or found nothing) to
        // load real LaMa, so "available" would be misleading here.
        assert_eq!(status_str(true, true, false), "fixture");
        assert_eq!(status_str(true, true, true), "fixture");
    }

    #[test]
    fn status_str_reports_available_when_unloaded_but_the_file_exists() {
        assert_eq!(status_str(false, false, true), "available");
    }

    #[test]
    fn status_str_reports_missing_when_nothing_is_loaded_or_on_disk() {
        assert_eq!(status_str(false, false, false), "missing");
    }
}
