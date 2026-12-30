//! ONNX Runtime setup shared by the detector and the inpainter.

use std::ffi::{c_char, CStr};
use std::ptr;

pub use ort::environment::Environment;
use ort::session::builder::{AutoDevicePolicy, SessionBuilder};
use ort::session::Session;
use ort::AsPointer;

/// Creates the ONNX Runtime environment that every model load needs.
///
/// Call it once at startup and pass clones around: a process gets one
/// environment, and a second call fails even after the first was dropped.
pub fn environment() -> Result<Environment, String> {
    ort::init()
        // The app promises no telemetry. The binaries ort downloads have it
        // compiled out; this keeps the promise with any other build.
        .with_telemetry(false)
        .build()
        .map_err(|e| e.to_string())
}

/// A session builder that runs on the CPU until a provider is added.
///
/// Always start from this and not from `Session::builder`: ort 2.0.0-rc.15
/// gives every session without a provider to CoreML on macOS, which is slower
/// and less exact for LaMa and hides which provider ran.
pub fn session_builder(env: &Environment) -> Result<SessionBuilder, String> {
    Session::builder(env)
        .map_err(|e| e.to_string())?
        .with_auto_device(AutoDevicePolicy::PreferCPU)
        .map_err(|e| e.to_string())
}

/// Session option that `coreml_share` needs, from ONNX Runtime's
/// onnxruntime_session_options_config_keys.h.
pub(crate) const RECORD_ASSIGNMENT: &str = "session.record_ep_graph_assignment_info";

/// How many of the model's nodes CoreML took, and how many there are.
///
/// Registering CoreML does not mean it runs anything: it declines every node
/// it cannot handle and ONNX Runtime quietly runs those on the CPU. ort has no
/// safe wrapper for this call. The session must have been built with
/// `RECORD_ASSIGNMENT` set to "1", or this returns an error.
pub(crate) fn coreml_share(session: &Session) -> Result<(usize, usize), String> {
    let api = ort::api();
    let check =
        |status| unsafe { ort::Error::result_from_status(status) }.map_err(|e| e.to_string());
    let (mut coreml, mut total) = (0, 0);
    // SAFETY: `session` is live for the whole block and owns every array and
    // string returned here. Each out pointer is read only after its call
    // succeeded, and the arrays hold as many entries as the call reported.
    unsafe {
        let mut parts = ptr::null();
        let mut n_parts = 0usize;
        check((api.Session_GetEpGraphAssignmentInfo)(
            session.ptr(),
            &mut parts,
            &mut n_parts,
        ))?;
        for i in 0..n_parts {
            let part = *parts.add(i);
            let mut name: *const c_char = ptr::null();
            check((api.EpAssignedSubgraph_GetEpName)(part, &mut name))?;
            let mut nodes = ptr::null();
            let mut n_nodes = 0usize;
            check((api.EpAssignedSubgraph_GetNodes)(
                part,
                &mut nodes,
                &mut n_nodes,
            ))?;
            total += n_nodes;
            if CStr::from_ptr(name).to_bytes() == b"CoreMLExecutionProvider" {
                coreml += n_nodes;
            }
        }
    }
    Ok((coreml, total))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ort::ep;

    fn fixture(name: &str) -> std::path::PathBuf {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures")
            .join(name)
    }

    fn recording_builder() -> SessionBuilder {
        session_builder(ort::test_util::test_env())
            .unwrap()
            .with_config_entry(RECORD_ASSIGNMENT, "1")
            .unwrap()
    }

    /// LaMa must stay on the CPU, and ort's own default would not keep it
    /// there.
    #[test]
    fn a_session_without_a_provider_runs_on_the_cpu() {
        let session = recording_builder()
            .commit_from_file(fixture("tiny-detector.onnx"))
            .unwrap();
        let (coreml, total) = coreml_share(&session).unwrap();
        assert_eq!(coreml, 0);
        assert!(total > 0);
    }

    /// CoreML registers here without an error and then declines the model's
    /// only node. That silent CPU session is what the share exists to catch.
    #[cfg(target_os = "macos")]
    #[test]
    fn the_share_exposes_a_coreml_session_that_runs_on_the_cpu() {
        let session = recording_builder()
            .with_execution_providers([ep::CoreML::default().build().error_on_failure()])
            .unwrap()
            .commit_from_file(fixture("cpu-only-detector.onnx"))
            .unwrap();
        assert_eq!(coreml_share(&session).unwrap(), (0, 1));
    }
}
