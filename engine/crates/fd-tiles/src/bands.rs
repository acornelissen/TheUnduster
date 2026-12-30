//! Fills an output buffer on several threads.

use std::sync::Mutex;

/// Rows per band. Bands are handed out one at a time, so a slow core holds
/// up one band at the end instead of an equal share of the picture.
const BAND_ROWS: usize = 64;

/// Splits `out` into bands of whole rows and calls `fill(first_row, band)`
/// for each, on as many threads as the machine has cores. Returns when all
/// are filled.
pub(crate) fn fill_rows(out: &mut [u8], row_bytes: usize, fill: impl Fn(usize, &mut [u8]) + Sync) {
    let band_count = out.len().div_ceil(row_bytes * BAND_ROWS);
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let bands = Mutex::new(out.chunks_mut(row_bytes * BAND_ROWS).enumerate());
    let work = || loop {
        // The lock is released at the end of this statement.
        let next = bands.lock().unwrap_or_else(|e| e.into_inner()).next();
        let Some((i, band)) = next else { break };
        fill(i * BAND_ROWS, band);
    };
    std::thread::scope(|s| {
        for _ in 1..cores.min(band_count) {
            s.spawn(work);
        }
        work();
    });
}
