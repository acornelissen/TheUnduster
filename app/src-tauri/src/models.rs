//! The models the app downloads: what they are, where they are kept, and the
//! check a file passes before it is loaded. `model_download` gets them.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock, PoisonError};

use fd_heal::OutputRange;
use fd_infer::DetectorSpec;
use futures_util::future::{AbortHandle, AbortRegistration};
use sha2::{Digest, Sha256};
use tauri::{Manager, State};

use crate::detect::{DetectorProvider, DetectorState, InpainterState};

pub enum Purpose {
    Detector(DetectorSpec),
    Inpainter { output: OutputRange },
}

impl Purpose {
    /// For messages to the operator.
    pub fn name(&self) -> &'static str {
        match self {
            Purpose::Detector(_) => "dust detector",
            Purpose::Inpainter { .. } => "healing model",
        }
    }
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
    pub licence: &'static str,
    pub licence_url: &'static str,
    pub attribution: &'static str,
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
    licence: "Apache-2.0",
    licence_url: "https://github.com/advimman/lama/blob/main/LICENSE",
    attribution: "LaMa by Roman Suvorov and others, exported to ONNX by Carve",
    old_name: Some("lama.onnx"),
};

/// film-dust v0.8.0.
pub static FILM_DUST: ModelAsset = ModelAsset {
    id: "film-dust",
    purpose: Purpose::Detector(fd_infer::FILM_DUST),
    size: 12_251_351,
    sha256: "cc800dc64b43312a8f31e89368c708805136e2b28443da5add10ab5d4a4581d2",
    urls: &[
        "https://huggingface.co/wgradkowski/film-dust/resolve/d0393389556966055ba4fd74bac60be8b6bd8106/model.onnx",
        "https://github.com/gradusnikov/film-dust/releases/download/v0.8.0/model.onnx",
    ],
    licence: "MIT",
    licence_url: "https://github.com/gradusnikov/film-dust/blob/v0.8.0/LICENSE",
    attribution: "Copyright 2026 Wojciech Gradkowski and contributors",
    old_name: None,
};

pub static ASSETS: [&ModelAsset; 2] = [&LAMA, &FILM_DUST];

impl ModelAsset {
    pub fn by_id(id: &str) -> Result<&'static ModelAsset, String> {
        ASSETS
            .into_iter()
            .find(|asset| asset.id == id)
            .ok_or_else(|| format!("unknown model: {id}"))
    }

    /// Named after the content, so a newer version never mixes with an old
    /// file.
    pub fn file_name(&self) -> String {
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
#[derive(serde::Serialize, Clone, Debug, PartialEq)]
#[serde(tag = "state", rename_all = "lowercase")]
pub enum AssetState {
    Missing,
    Downloading {
        received: u64,
        total: u64,
    },
    /// On disk, checked and loaded.
    Ready,
    /// The file had the wrong content and was set aside.
    Damaged {
        reason: String,
    },
    Failed {
        reason: String,
    },
}

impl AssetState {
    /// What went wrong, if anything did.
    pub fn problem(&self) -> Option<&str> {
        match self {
            AssetState::Damaged { reason } | AssetState::Failed { reason } => Some(reason),
            AssetState::Missing | AssetState::Downloading { .. } | AssetState::Ready => None,
        }
    }
}

struct Download {
    received: u64,
    abort: AbortHandle,
}

/// The models folder and the state of every asset.
pub struct ModelStore {
    /// Only known once the app is set up, which is after the store exists.
    dir: OnceLock<PathBuf>,
    states: Mutex<HashMap<&'static str, AssetState>>,
    /// Kept apart from `states`, so a cancelled download uncovers what was
    /// true before it.
    downloads: Mutex<HashMap<&'static str, Download>>,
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
            downloads: Mutex::new(HashMap::new()),
            startup_done: Mutex::new(false),
            startup_ended: Condvar::new(),
        }
    }

    pub fn dir(&self) -> Result<&Path, String> {
        self.dir
            .get()
            .map(PathBuf::as_path)
            .ok_or_else(|| "There is no folder to keep models in.".to_string())
    }

    fn downloads(&self) -> MutexGuard<'_, HashMap<&'static str, Download>> {
        self.downloads
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Claims the asset for one download; `None` while another has it. The
    /// download stops when it runs under the returned registration.
    pub fn begin_download(&self, asset: &'static ModelAsset) -> Option<AbortRegistration> {
        let mut downloads = self.downloads();
        if downloads.contains_key(asset.id) {
            return None;
        }
        let (abort, registration) = AbortHandle::new_pair();
        downloads.insert(asset.id, Download { received: 0, abort });
        Some(registration)
    }

    pub fn set_received(&self, asset: &ModelAsset, received: u64) {
        if let Some(download) = self.downloads().get_mut(asset.id) {
            download.received = received;
        }
    }

    pub fn cancel_download(&self, asset: &ModelAsset) {
        if let Some(download) = self.downloads().get(asset.id) {
            download.abort.abort();
        }
    }

    pub fn end_download(&self, asset: &ModelAsset) {
        self.downloads().remove(asset.id);
    }

    pub fn state(&self, asset: &ModelAsset) -> AssetState {
        if let Some(download) = self.downloads().get(asset.id) {
            return AssetState::Downloading {
                received: download.received,
                total: asset.size,
            };
        }
        let states = self.states.lock().unwrap_or_else(PoisonError::into_inner);
        states.get(asset.id).cloned().unwrap_or(AssetState::Missing)
    }

    pub fn set_state(&self, asset: &'static ModelAsset, state: AssetState) {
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
/// takes two to three seconds, and the window should not wait for it. They
/// are kept in `<data_dir>/models`, which the first download creates.
pub fn load_at_startup<R: tauri::Runtime>(
    app: &tauri::AppHandle<R>,
    data_dir: tauri::Result<PathBuf>,
) {
    let guard = StartupGuard(app.clone());
    std::thread::spawn(move || {
        let app = &guard.0;
        match data_dir {
            Ok(data_dir) => {
                let dir = data_dir.join("models");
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

/// The fixture makes dev builds report a loaded inpainter, which hides the
/// model-download UI entirely; the env var lets a dev session exercise the
/// missing/download states. `load_fixture` (not `load`) is the fixture-ness
/// detection seam: this is the one place that KNOWS it is falling back to the
/// mean-fill dev stub, so it records that fact explicitly rather than making
/// `inpainter_status` guess later by comparing file hashes.
#[cfg(debug_assertions)]
fn load_fixture_inpainter<R: tauri::Runtime>(app: &tauri::AppHandle<R>) {
    let inpainter = app.state::<InpainterState>();
    if !inpainter.is_loaded() && std::env::var("UNDUSTER_NO_FIXTURE_INPAINT").is_err() {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../engine/fixtures");
        let _ = inpainter.load_fixture(&fixtures.join("tiny-inpaint.onnx"));
    }
}

/// Checks the asset's file, puts it to use and records how that went.
pub fn load_installed<R: tauri::Runtime>(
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
    if let Some(reason) = state.problem() {
        eprintln!("[models] {}: {reason}", asset.id);
    }
    if let Purpose::Detector(_) = asset.purpose {
        let problem = state.problem().map(str::to_string);
        app.state::<crate::DetectorLoadError>().set(problem);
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
        Purpose::Detector(spec) => app.state::<DetectorState>().load(model, spec),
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

pub(crate) fn hex_encode(bytes: &[u8]) -> String {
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
    store.state(&LAMA).problem().map(str::to_string)
}

/// One asset as the UI sees it.
#[derive(serde::Serialize)]
pub struct AssetStatus {
    id: &'static str,
    name: &'static str,
    size: u64,
    licence: &'static str,
    licence_url: &'static str,
    attribution: &'static str,
    #[serde(flatten)]
    state: AssetState,
}

#[derive(serde::Serialize)]
pub struct ModelStatus {
    assets: Vec<AssetStatus>,
    /// What the loaded detector runs on; `None` without a detector.
    detector: Option<DetectorProvider>,
}

/// Every model with its state. Right after launch this answers only when the
/// installed ones have been checked, so there is no "not known yet" to show.
#[tauri::command(async)]
pub fn model_status(
    store: State<'_, ModelStore>,
    detector: State<'_, DetectorState>,
) -> ModelStatus {
    store.wait_for_startup();
    let assets = ASSETS.map(|asset| AssetStatus {
        id: asset.id,
        name: asset.purpose.name(),
        size: asset.size,
        licence: asset.licence,
        licence_url: asset.licence_url,
        attribution: asset.attribution,
        state: store.state(asset),
    });
    ModelStatus {
        assets: assets.into(),
        detector: detector.provider(),
    }
}

#[cfg(test)]
pub(crate) mod tests {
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

    pub(crate) fn fixture(name: &str) -> Vec<u8> {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../engine/fixtures");
        std::fs::read(fixtures.join(name)).unwrap()
    }

    fn asset_of(content: &[u8]) -> &'static ModelAsset {
        asset_with(content, vec![])
    }

    /// An inpainter whose pinned file is `content`.
    pub(crate) fn asset_with(content: &[u8], urls: Vec<&'static str>) -> &'static ModelAsset {
        Box::leak(Box::new(ModelAsset {
            id: "test",
            purpose: Purpose::Inpainter {
                output: OutputRange::ZeroToOne,
            },
            size: content.len() as u64,
            sha256: Box::leak(hex_encode(&Sha256::digest(content)).into_boxed_str()),
            urls: urls.leak(),
            licence: "",
            licence_url: "",
            attribution: "",
            old_name: Some("old.onnx"),
        }))
    }

    pub(crate) fn app_with_models_in(dir: &Path) -> tauri::App<MockRuntime> {
        let app = tauri::test::mock_app();
        let store = ModelStore::default();
        store.dir.set(dir.to_path_buf()).unwrap();
        app.manage(store);
        app.manage(InpainterState::default());
        app.manage(DetectorState::default());
        app.manage(crate::DetectorLoadError::default());
        app
    }

    /// The stand-in for film-dust, fed the way film-dust is.
    pub(crate) fn detector_asset(content: &[u8]) -> &'static ModelAsset {
        Box::leak(Box::new(ModelAsset {
            id: "test-detector",
            purpose: Purpose::Detector(fd_infer::FILM_DUST),
            size: content.len() as u64,
            sha256: Box::leak(hex_encode(&Sha256::digest(content)).into_boxed_str()),
            urls: &[],
            licence: "",
            licence_url: "",
            attribution: "",
            old_name: None,
        }))
    }

    #[test]
    fn an_installed_detector_is_loaded_from_the_checked_file() {
        let dir = tempfile::tempdir().unwrap();
        let app = app_with_models_in(dir.path());
        let content = fixture("film-detector.onnx");
        let asset = detector_asset(&content);
        let path = dir.path().join(asset.file_name());
        let detector = app.state::<DetectorState>();

        std::fs::write(&path, b"damaged").unwrap();
        let state = load_installed(app.handle(), asset);
        assert!(matches!(state, AssetState::Damaged { .. }), "{state:?}");
        assert_eq!(detector.hash(), None);
        // A fault, not the normal state of having no detector.
        let problem = crate::models(app.handle()).detector_problem().unwrap();
        assert!(problem.contains("damaged"), "{problem}");

        std::fs::write(&path, &content).unwrap();
        assert_eq!(load_installed(app.handle(), asset), AssetState::Ready);
        let hash: [u8; 32] = Sha256::digest(&content).into();
        assert_eq!(detector.hash(), Some(hash));
        assert_eq!(crate::models(app.handle()).detector_problem(), None);
        // It is fed film transmission, which a grey model cannot take.
        let grey = detector_asset(&fixture("tiny-detector.onnx"));
        std::fs::write(
            dir.path().join(grey.file_name()),
            fixture("tiny-detector.onnx"),
        )
        .unwrap();
        let state = load_installed(app.handle(), grey);
        assert!(matches!(state, AssetState::Failed { .. }), "{state:?}");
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
    fn the_status_covers_every_state_and_the_detectors_provider() {
        let dir = tempfile::tempdir().unwrap();
        let app = app_with_models_in(dir.path());
        let store = app.state::<ModelStore>();
        let status = || {
            let status = model_status(app.state(), app.state());
            serde_json::to_value(status).unwrap()
        };
        let lama = |key: &str| status()["assets"][0][key].clone();

        assert_eq!(lama("id"), "lama");
        assert_eq!(lama("licence"), "Apache-2.0");
        assert_eq!(lama("state"), "missing");
        assert_eq!(status()["assets"][1]["id"], "film-dust");
        assert!(status()["detector"].is_null());

        let _registration = store.begin_download(&LAMA).unwrap();
        store.set_received(&LAMA, 7);
        assert_eq!(lama("state"), "downloading");
        assert_eq!(lama("received"), 7);
        assert_eq!(lama("total"), LAMA.size);
        store.end_download(&LAMA);

        store.set_state(&LAMA, AssetState::Ready);
        assert_eq!(lama("state"), "ready");
        let reason = "because".to_string();
        store.set_state(&LAMA, AssetState::Damaged { reason });
        assert_eq!(lama("state"), "damaged");
        let reason = "because".to_string();
        store.set_state(&LAMA, AssetState::Failed { reason });
        assert_eq!(lama("state"), "failed");
        assert_eq!(lama("reason"), "because");

        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../engine/fixtures");
        app.state::<DetectorState>()
            .load_fixture(&fixtures.join("cpu-only-detector.onnx"))
            .unwrap();
        let detector = &status()["detector"];
        assert_eq!(detector["name"], "CPU");
        let summary = detector["summary"].as_str().unwrap();
        let reason = detector["fallback_reason"].as_str().unwrap();
        assert!(summary.contains("slower") && !summary.contains(reason));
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
    fn work_right_after_launch_sees_what_the_startup_load_found() {
        let dir = tempfile::tempdir().unwrap();
        let models_dir = dir.path().join("models");
        std::fs::create_dir(&models_dir).unwrap();
        let damaged = models_dir.join("lama.onnx");
        std::fs::write(&damaged, b"not LaMa").unwrap();
        let app = tauri::test::mock_app();
        app.manage(ModelStore::new());
        app.manage(InpainterState::default());
        app.manage(DetectorState::default());
        app.manage(crate::DetectorLoadError::default());

        load_at_startup(app.handle(), Ok(dir.path().to_path_buf()));
        // No sleep: `models` itself has to wait for the load.
        crate::models(app.handle());
        let state = app.state::<ModelStore>().state(&LAMA);
        assert!(matches!(state, AssetState::Damaged { .. }), "{state:?}");
        assert!(!damaged.exists());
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
