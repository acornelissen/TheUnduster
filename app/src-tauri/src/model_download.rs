//! Downloads a model into the models folder. The host is not trusted: only
//! the pinned content ever gets the model's name (see `ModelAsset`).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use futures_util::future::Abortable;
use futures_util::StreamExt;
use sha2::{Digest, Sha256};
use tauri::{Emitter, Manager, State};
use tokio::io::AsyncWriteExt;

use crate::models::{hex_encode, load_installed, AssetState, ModelAsset, ModelStore};

/// Longest wait for a connection, for the answer, and between two pieces of
/// it. There is no limit on the whole download: 208 MB may take an hour.
const PATIENCE: Duration = Duration::from_secs(30);

#[derive(serde::Serialize, Clone)]
struct ModelProgress {
    asset: &'static str,
    received: u64,
    total: u64,
}

/// Payload of `model-done` and `model-cancelled`.
#[derive(serde::Serialize, Clone)]
struct ModelEvent {
    asset: &'static str,
}

#[derive(serde::Serialize, Clone)]
struct ModelError {
    asset: &'static str,
    message: String,
}

/// `https_only` covers redirects too: a host that points to plain http ends
/// the download.
fn client(patience: Duration) -> reqwest::ClientBuilder {
    reqwest::Client::builder()
        .https_only(true)
        .connect_timeout(patience)
        .read_timeout(patience)
}

/// Starts downloading a model by its id. `model-progress` events follow, then
/// exactly one of `model-done`, `model-cancelled` and `model-error`; all name
/// the asset. Off the main thread because the startup load may still run.
#[tauri::command(async)]
pub fn download_model(app: tauri::AppHandle, asset: String) -> Result<(), String> {
    let asset = ModelAsset::by_id(&asset)?;
    app.state::<ModelStore>().wait_for_startup();
    let client = client(PATIENCE).build().map_err(|e| e.to_string())?;
    start(&app, client, asset);
    Ok(())
}

/// Stops the asset's download, at once and whatever it is waiting for. Does
/// nothing when there is none: what the operator wanted already holds.
#[tauri::command]
pub fn cancel_model_download(store: State<'_, ModelStore>, asset: String) -> Result<(), String> {
    store.cancel_download(ModelAsset::by_id(&asset)?);
    Ok(())
}

/// Ends the download when dropped, including on unwind, so that a panic can
/// never leave the asset downloading until the app restarts.
struct DownloadGuard<R: tauri::Runtime>(tauri::AppHandle<R>, &'static ModelAsset);

impl<R: tauri::Runtime> Drop for DownloadGuard<R> {
    fn drop(&mut self) {
        self.0.state::<ModelStore>().end_download(self.1);
    }
}

fn start<R: tauri::Runtime>(
    app: &tauri::AppHandle<R>,
    client: reqwest::Client,
    asset: &'static ModelAsset,
) {
    let app = app.clone();
    if app.state::<ModelStore>().state(asset) == AssetState::Ready {
        let _ = app.emit("model-done", ModelEvent { asset: asset.id });
        return;
    }
    let Some(registration) = app.state::<ModelStore>().begin_download(asset) else {
        return; // already running; idempotent from the caller's view
    };
    tauri::async_runtime::spawn(async move {
        let guard = DownloadGuard(app.clone(), asset);
        let transfer = download(&app, &client, asset);
        let state = match Abortable::new(transfer, registration).await {
            Err(_aborted) => None,
            Ok(Err(reason)) => {
                let state = AssetState::Failed { reason };
                app.state::<ModelStore>().set_state(asset, state.clone());
                Some(state)
            }
            Ok(Ok(())) => {
                let app = app.clone();
                let loaded =
                    tauri::async_runtime::spawn_blocking(move || load_installed(&app, asset)).await;
                Some(loaded.unwrap_or_else(|e| AssetState::Failed {
                    reason: e.to_string(),
                }))
            }
        };
        // The terminal event brings the download button back, so the download
        // ends first: it would swallow a retry without any event at all.
        drop(guard);
        let id = asset.id;
        let _ = match state {
            None => app.emit("model-cancelled", ModelEvent { asset: id }),
            Some(AssetState::Ready) => app.emit("model-done", ModelEvent { asset: id }),
            Some(state) => {
                let message = state
                    .problem()
                    .unwrap_or("The file is gone. Download it again.")
                    .to_string();
                app.emit("model-error", ModelError { asset: id, message })
            }
        };
    });
}

/// Gets the file from the first host that has it and puts it in place.
async fn download<R: tauri::Runtime>(
    app: &tauri::AppHandle<R>,
    client: &reqwest::Client,
    asset: &'static ModelAsset,
) -> Result<(), String> {
    let store = app.state::<ModelStore>();
    let dir = store.dir()?;
    // Here and not only at launch: someone may clear the folder meanwhile.
    std::fs::create_dir_all(dir).map_err(disk_problem)?;
    let mut last_emit: Option<Instant> = None;
    let mut progress = |received: u64| {
        store.set_received(asset, received);
        if last_emit.is_some_and(|at| at.elapsed() < Duration::from_millis(250)) {
            return;
        }
        last_emit = Some(Instant::now());
        let progress = ModelProgress {
            asset: asset.id,
            received,
            total: asset.size,
        };
        let _ = app.emit("model-progress", progress);
    };
    let mut problems = Vec::new();
    for url in asset.urls {
        match fetch(client, asset, url, dir, &mut progress).await {
            Ok(()) => return Ok(()),
            Err(problem) => problems.push(problem),
        }
    }
    Err(format!(
        "The {} could not be downloaded. {} Try again later.",
        asset.purpose.name(),
        problems.join(" ")
    ))
}

fn disk_problem(e: std::io::Error) -> String {
    format!("The file could not be saved: {e}.")
}

/// Streams `url` into a temp file and gives it the asset's name if it turned
/// out to be the pinned content. The error is a sentence for the operator;
/// the terminal gets the technical one.
async fn fetch(
    client: &reqwest::Client,
    asset: &ModelAsset,
    url: &'static str,
    dir: &Path,
    progress: &mut (dyn FnMut(u64) + Send),
) -> Result<(), String> {
    let host = url.split('/').nth(2).unwrap_or(url);
    let network = |e: reqwest::Error| {
        crate::logfile::line(&format!("[models] {url}: {e:?}"));
        if e.is_timeout() {
            format!("{host} did not answer in time.")
        } else if e.is_connect() {
            format!("{host} could not be reached. Is this computer online?")
        } else {
            format!("The connection to {host} failed.")
        }
    };
    let unexpected = || format!("{host} sent another file than expected; it was discarded.");

    progress(0);
    let response = client.get(url).send().await.map_err(network)?;
    if !response.status().is_success() {
        return Err(format!(
            "{host} answered with error {}.",
            response.status().as_u16()
        ));
    }
    let temp = TempFile::in_dir(dir, asset);
    // Not tokio's version: a cancel would not stop it, and the file could then
    // appear after `temp` was dropped and stay behind.
    let file = std::fs::File::create_new(&temp.0).map_err(disk_problem)?;
    let mut file = tokio::fs::File::from_std(file);
    let mut stream = response.bytes_stream();
    let mut hasher = Sha256::new();
    let mut received = 0;
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(network)?;
        received += chunk.len() as u64;
        if received > asset.size {
            return Err(unexpected());
        }
        hasher.update(&chunk);
        file.write_all(&chunk).await.map_err(disk_problem)?;
        progress(received);
    }
    if received != asset.size || hex_encode(&hasher.finalize()) != asset.sha256 {
        return Err(unexpected());
    }
    file.flush().await.map_err(disk_problem)?;
    // Else a power cut could leave the final name on a file without content.
    file.sync_all().await.map_err(disk_problem)?;
    drop(file);
    std::fs::rename(&temp.0, dir.join(asset.file_name())).map_err(disk_problem)
}

/// A name of its own for every attempt, so neither a leftover nor another
/// instance of the app is ever written over. Whatever has the name goes when
/// this is dropped: on an error, on a cancel, and after the rename.
struct TempFile(PathBuf);

impl TempFile {
    fn in_dir(dir: &Path, asset: &ModelAsset) -> TempFile {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        TempFile(dir.join(format!(
            // The mark is what `cache::sweep_stale_temps` looks for.
            "{}.tmp-unduster-{}-{}",
            asset.file_name(),
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        )))
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detect::InpainterState;
    use crate::models::tests::{app_with_models_in, asset_with, fixture};
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::sync::mpsc;
    use tauri::test::MockRuntime;
    use tauri::Listener;

    fn respond(stream: &mut TcpStream, status: &str, headers: &str, body: &[u8]) {
        let head = format!(
            "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n{headers}\r\n",
            body.len()
        );
        let _ = stream.write_all(head.as_bytes());
        let _ = stream.write_all(body);
    }

    /// Keeps the connection open without a word until the client leaves.
    fn stall(stream: &mut TcpStream) {
        let _ = stream.read(&mut [0; 1]);
    }

    /// The server behind every test. The path picks its behaviour.
    fn answer(path: &str, stream: &mut TcpStream) {
        let model = fixture("tiny-inpaint.onnx");
        let half = model.len() / 2;
        match path {
            "/model" => respond(stream, "200 OK", "", &model),
            "/moved" => respond(stream, "302 Found", "Location: /model\r\n", b""),
            "/missing" => respond(stream, "404 Not Found", "", b"not here"),
            "/other" => {
                let mut other = model;
                other[half] ^= 1;
                respond(stream, "200 OK", "", &other);
            }
            "/short" => respond(stream, "200 OK", "", &model[..half]),
            "/endless" => {
                let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n");
                while stream.write_all(&model).is_ok() {}
            }
            "/silent" => stall(stream),
            "/stops-halfway" => {
                let head = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", model.len());
                let _ = stream.write_all(head.as_bytes());
                let _ = stream.write_all(&model[..half]);
                stall(stream);
            }
            _ => panic!("unexpected request for {path}"),
        }
    }

    /// Starts the server and returns its address and the paths it is asked for.
    fn serve() -> (String, mpsc::Receiver<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = format!("http://{}", listener.local_addr().unwrap());
        let (tx, requests) = mpsc::channel();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let (mut stream, tx) = (stream.unwrap(), tx.clone());
                std::thread::spawn(move || {
                    let mut request = Vec::new();
                    while !request.ends_with(b"\r\n\r\n") {
                        let mut byte = [0];
                        if !matches!(stream.read(&mut byte), Ok(1)) {
                            return;
                        }
                        request.push(byte[0]);
                    }
                    let request = String::from_utf8(request).unwrap();
                    let path = request.split(' ').nth(1).unwrap().to_string();
                    let _ = tx.send(path.clone());
                    answer(&path, &mut stream);
                });
            }
        });
        (address, requests)
    }

    struct Session {
        app: tauri::App<MockRuntime>,
        dir: tempfile::TempDir,
        server: String,
        requests: mpsc::Receiver<String>,
        events: mpsc::Receiver<(&'static str, serde_json::Value)>,
    }

    impl Session {
        fn new() -> Session {
            let dir = tempfile::tempdir().unwrap();
            let app = app_with_models_in(dir.path());
            let (tx, events) = mpsc::channel();
            for name in [
                "model-progress",
                "model-done",
                "model-cancelled",
                "model-error",
            ] {
                let tx = tx.clone();
                app.listen(name, move |e| {
                    let _ = tx.send((name, serde_json::from_str(e.payload()).unwrap()));
                });
            }
            let (server, requests) = serve();
            Session {
                app,
                dir,
                server,
                requests,
                events,
            }
        }

        /// The fixture inpainter, to be had from these paths of the server.
        fn asset(&self, paths: &[&str]) -> &'static ModelAsset {
            let urls = paths
                .iter()
                .map(|path| &*format!("{}{path}", self.server).leak());
            asset_with(&fixture("tiny-inpaint.onnx"), urls.collect())
        }

        /// The release client, apart from what a local server cannot do.
        fn start(&self, asset: &'static ModelAsset, patience: Duration) {
            let client = client(patience).https_only(false).no_proxy();
            start(self.app.handle(), client.build().unwrap(), asset);
        }

        /// Waits for the terminal event; returns it and the progress events.
        fn outcome(&self) -> (&'static str, serde_json::Value, Vec<serde_json::Value>) {
            let mut progress = Vec::new();
            loop {
                let (name, payload) = self.events.recv_timeout(Duration::from_secs(20)).unwrap();
                assert_eq!(payload["asset"], "test");
                if name != "model-progress" {
                    return (name, payload, progress);
                }
                progress.push(payload);
            }
        }

        fn state(&self, asset: &ModelAsset) -> AssetState {
            self.app.state::<ModelStore>().state(asset)
        }

        fn files(&self) -> Vec<String> {
            std::fs::read_dir(self.dir.path())
                .unwrap()
                .map(|entry| entry.unwrap().file_name().into_string().unwrap())
                .collect()
        }
    }

    const PATIENT: Duration = Duration::from_secs(10);

    #[test]
    fn a_download_ends_with_the_model_in_place_and_loaded() {
        for path in ["/model", "/moved"] {
            let session = Session::new();
            let asset = session.asset(&[path]);
            session.start(asset, PATIENT);
            let (name, _, progress) = session.outcome();
            assert_eq!(name, "model-done");
            assert_eq!(progress[0]["total"], asset.size);
            assert_eq!(session.state(asset), AssetState::Ready);
            assert!(session.app.state::<InpainterState>().is_loaded());
            assert_eq!(session.files(), [asset.file_name()]);
        }
    }

    #[test]
    fn the_next_host_is_tried_when_one_fails() {
        for path in ["/missing", "/other", "/short", "/endless", "/silent"] {
            let session = Session::new();
            let asset = session.asset(&[path, "/model"]);
            session.start(asset, Duration::from_millis(300));
            assert_eq!(session.outcome().0, "model-done", "{path}");
            let requests: Vec<String> = session.requests.try_iter().collect();
            assert_eq!(requests, [path, "/model"]);
            assert_eq!(session.files(), [asset.file_name()]);
        }
    }

    #[test]
    fn a_failure_is_explained_and_leaves_nothing_behind() {
        for (path, words) in [
            ("/missing", "error 404"),
            ("/other", "discarded"),
            ("/short", "discarded"),
            ("/endless", "discarded"),
            ("/silent", "in time"),
            ("/stops-halfway", "in time"),
        ] {
            let session = Session::new();
            let asset = session.asset(&[path]);
            session.start(asset, Duration::from_millis(300));
            let (name, payload, _) = session.outcome();
            assert_eq!(name, "model-error", "{path}");
            let reason = payload["message"].as_str().unwrap().to_string();
            assert!(reason.contains(words), "{path}: {reason}");
            assert!(reason.contains("cleaning model"), "{reason}");
            assert_eq!(session.state(asset), AssetState::Failed { reason });
            assert!(session.files().is_empty(), "{path}: {:?}", session.files());
        }
    }

    #[test]
    fn a_models_folder_that_is_gone_is_made_again() {
        let session = Session::new();
        std::fs::remove_dir(session.dir.path()).unwrap();
        let asset = session.asset(&["/model"]);
        session.start(asset, PATIENT);
        assert_eq!(session.outcome().0, "model-done");
        assert_eq!(session.files(), [asset.file_name()]);
    }

    #[test]
    fn a_download_that_hangs_can_be_cancelled_and_tried_again() {
        for path in ["/silent", "/stops-halfway"] {
            let session = Session::new();
            let asset = session.asset(&[path]);
            session.start(asset, PATIENT);
            session
                .requests
                .recv_timeout(Duration::from_secs(5))
                .unwrap();
            assert!(matches!(
                session.state(asset),
                AssetState::Downloading { .. }
            ));

            let asked = Instant::now();
            session.app.state::<ModelStore>().cancel_download(asset);
            assert_eq!(session.outcome().0, "model-cancelled");
            assert!(asked.elapsed() < Duration::from_secs(1));
            assert_eq!(session.state(asset), AssetState::Missing);
            assert!(session.files().is_empty(), "{:?}", session.files());

            session.start(session.asset(&["/model"]), PATIENT);
            assert_eq!(session.outcome().0, "model-done");
        }
    }

    #[test]
    fn an_asset_is_downloaded_once_at_a_time() {
        let session = Session::new();
        let asset = session.asset(&["/silent"]);
        session.start(asset, PATIENT);
        session
            .requests
            .recv_timeout(Duration::from_secs(5))
            .unwrap();
        session.start(asset, PATIENT);
        let second = session.requests.recv_timeout(Duration::from_millis(200));
        assert!(second.is_err());
        session.app.state::<ModelStore>().cancel_download(asset);
        assert_eq!(session.outcome().0, "model-cancelled");
    }

    #[test]
    fn an_installed_model_is_not_downloaded_again() {
        let session = Session::new();
        let asset = session.asset(&["/model"]);
        session.start(asset, PATIENT);
        assert_eq!(session.outcome().0, "model-done");
        session.start(asset, PATIENT);
        assert_eq!(session.outcome().0, "model-done");
        assert_eq!(session.requests.try_iter().count(), 1);
    }

    #[test]
    fn plain_http_is_refused_without_asking_the_host() {
        let (server, requests) = serve();
        let client = client(PATIENT).no_proxy().build().unwrap();
        let request = async { client.get(format!("{server}/model")).send().await };
        assert!(tauri::async_runtime::block_on(request).is_err());
        assert!(requests.try_recv().is_err());
    }
}
