//! Tiered defect healing with a bit-exactness guarantee outside masks.

mod components;
mod dilate;
mod grain;
mod heal;
mod inpaint;
mod source;
mod texture;
mod windows;

pub use components::{components, components_up_to, Bbox, Defect};
pub use dilate::dilate;
pub use heal::{heal, heal_with_progress, HealReport};
pub use inpaint::{Inpainter, OutputRange};

#[derive(Debug, thiserror::Error)]
pub enum HealError {
    #[error("inpaint model error: {0}")]
    Model(String),
    #[error("mask size {got} does not match image size {want}")]
    MaskSize { got: usize, want: usize },
    /// The progress callback returned `Break`: the caller asked for a
    /// cooperative abort. The image was not modified (write-back never ran).
    #[error("heal cancelled")]
    Cancelled,
}
