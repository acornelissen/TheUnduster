use ndarray::Array4;
use ort::ep;
use ort::session::builder::SessionBuilder;
use ort::session::Session;
use ort::value::{Outlet, TensorElementType, ValueType};

use crate::HealError;

/// The scale a model writes its colours in. Nothing in an ONNX file says so,
/// and a wrong guess heals to near black or to white, so whoever picks the
/// model has to state it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OutputRange {
    ZeroToOne,
    ZeroTo255,
}

pub struct Inpainter {
    session: Session,
    window: Option<usize>,
    output: OutputRange,
    calls: usize,
}

/// Checks that a model takes an "image" and a "mask" and returns an image,
/// and reads its window size: `None` for one that takes any size, or the side
/// of the only square it takes. LaMa is of the second kind, because its
/// Fourier layers cannot be exported for any size.
///
/// The model's own description decides, so that a wrong file is refused when
/// it loads and not in the middle of a heal.
fn check_contract(inputs: &[Outlet], outputs: &[Outlet]) -> Result<Option<usize>, String> {
    let named = |name: &str| inputs.iter().find(|input| input.name() == name);
    let (Some(image), Some(mask), 2) = (named("image"), named("mask"), inputs.len()) else {
        let names: Vec<&str> = inputs.iter().map(Outlet::name).collect();
        return Err(format!(
            "expected the inputs \"image\" and \"mask\", found {names:?}"
        ));
    };
    let output = outputs.first().ok_or("the model has no output")?;
    let size = planes_size(image, 3)?;
    let window = match size {
        [-1, -1] => None,
        [h, w] if h == w && h > 0 => Some(h as usize),
        [h, w] => return Err(format!("the window must be a square, not {w}x{h}")),
    };
    if planes_size(mask, 1)? != size {
        return Err("the mask and the image differ in size".to_string());
    }
    // LaMa leaves its output size open; `inpaint` checks what really comes out.
    let [h, w] = planes_size(output, 3)?;
    if ![-1, size[0]].contains(&h) || ![-1, size[1]].contains(&w) {
        return Err("the output and the image differ in size".to_string());
    }
    Ok(window)
}

/// Height and width of a batch of one f32 image with `channels` planes; -1
/// for a size the model leaves open.
fn planes_size(value: &Outlet, channels: i64) -> Result<[i64; 2], String> {
    let ValueType::Tensor { ty, shape, .. } = value.dtype() else {
        return Err(format!("\"{}\" is not a tensor", value.name()));
    };
    match shape[..] {
        [batch, c, h, w]
            if *ty == TensorElementType::Float32
                && [-1, 1].contains(&batch)
                && [-1, channels].contains(&c) =>
        {
            Ok([h, w])
        }
        _ => Err(format!(
            "\"{}\" must hold {channels} planes of f32, not {ty} {shape}",
            value.name()
        )),
    }
}

impl Inpainter {
    /// `model` is the content of an ONNX file. Taking bytes and not a path
    /// lets the caller check exactly what gets loaded.
    ///
    /// Always runs on the CPU: LaMa is slower and less exact on CoreML
    /// (measurements at the app's `InpainterState`).
    pub fn load(
        env: &fd_infer::Environment,
        model: &[u8],
        output: OutputRange,
    ) -> Result<Inpainter, HealError> {
        let mk_err = |e: ort::Error<SessionBuilder>| HealError::Model(e.to_string());
        // No arena, as in the detector's session. For LaMa it takes 60 MB off
        // the peak, which makes up for `model` being in memory twice while it
        // loads. Speed and output are the same.
        let session = fd_infer::session_builder(env)
            .map_err(HealError::Model)?
            .with_memory_pattern(false)
            .map_err(mk_err)?
            .with_execution_providers([ep::CPU::default().with_arena_allocator(false).build()])
            .map_err(mk_err)?
            .commit_from_memory(model)
            .map_err(|e| HealError::Model(e.to_string()))?;
        let window =
            check_contract(session.inputs(), session.outputs()).map_err(HealError::Model)?;
        Ok(Inpainter {
            session,
            window,
            output,
            calls: 0,
        })
    }

    /// Returns the fixed window size if the model uses a fixed-size contract,
    /// or None if it accepts arbitrary dimensions.
    pub fn window_size(&self) -> Option<usize> {
        self.window
    }

    /// Number of forward passes run so far. Test-facing: lets heal-window
    /// batching tests assert clustered defects share one window instead of
    /// paying for one inpainter call per defect.
    pub fn calls(&self) -> usize {
        self.calls
    }

    /// image: 3 planes HxW in [0,1]; mask: HxW (true = fill). Returns 3 planes.
    pub fn inpaint(
        &mut self,
        planes: &[Vec<f32>; 3],
        mask: &[bool],
        width: usize,
        height: usize,
    ) -> Result<[Vec<f32>; 3], HealError> {
        // Validate contract for fixed-size models.
        if let Some(n) = self.window {
            if width != n || height != n {
                return Err(HealError::Model(format!(
                    "model expects {n}x{n} crops, got {width}x{height}"
                )));
            }
        }
        self.calls += 1;

        let mut image = Array4::<f32>::zeros((1, 3, height, width));
        let mut m = Array4::<f32>::zeros((1, 1, height, width));
        for y in 0..height {
            for x in 0..width {
                for c in 0..3 {
                    image[[0, c, y, x]] = planes[c][y * width + x];
                }
                m[[0, 0, y, x]] = if mask[y * width + x] { 1.0 } else { 0.0 };
            }
        }
        let image_t = ort::value::TensorRef::from_array_view(image.view())
            .map_err(|e| HealError::Model(e.to_string()))?;
        let mask_t = ort::value::TensorRef::from_array_view(m.view())
            .map_err(|e| HealError::Model(e.to_string()))?;
        let outputs = self
            .session
            .run(ort::inputs!["image" => image_t, "mask" => mask_t])
            .map_err(|e| HealError::Model(e.to_string()))?;
        let out = outputs[0]
            .try_extract_array::<f32>()
            .map_err(|e| HealError::Model(e.to_string()))?;
        if out.shape() != [1, 3, height, width] {
            return Err(HealError::Model(format!(
                "the output of a {width}x{height} crop has the shape {:?}",
                out.shape()
            )));
        }
        // Converted to pixels, these would come out black.
        if out.iter().any(|v| !v.is_finite()) {
            return Err(HealError::Model(
                "the model returned a value that is not a number".to_string(),
            ));
        }
        let mut result = [
            vec![0f32; width * height],
            vec![0f32; width * height],
            vec![0f32; width * height],
        ];

        let divisor = match self.output {
            OutputRange::ZeroTo255 => 255.0,
            OutputRange::ZeroToOne => 1.0,
        };

        for (c, plane) in result.iter_mut().enumerate() {
            for y in 0..height {
                for x in 0..width {
                    plane[y * width + x] = out[[0, c, y, x]] / divisor;
                }
            }
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ort::value::{Shape, SymbolicDimensions};

    fn value(name: &str, ty: TensorElementType, dims: &[i64]) -> Outlet {
        let dtype = ValueType::Tensor {
            ty,
            shape: Shape::from(dims),
            dimension_symbols: SymbolicDimensions::empty(dims.len()),
        };
        Outlet::new(name, dtype)
    }

    fn check(image: &[i64], mask: &[i64], output: &[i64]) -> Result<Option<usize>, String> {
        let f32 = TensorElementType::Float32;
        check_contract(
            &[value("image", f32, image), value("mask", f32, mask)],
            &[value("output", f32, output)],
        )
    }

    #[test]
    fn the_window_comes_from_a_valid_contract() {
        // LaMa, as its file describes itself.
        assert_eq!(
            check(&[-1, 3, 512, 512], &[-1, 1, 512, 512], &[-1, 3, -1, -1]),
            Ok(Some(512))
        );
        assert_eq!(
            check(&[1, 3, -1, -1], &[1, 1, -1, -1], &[1, 3, -1, -1]),
            Ok(None)
        );
    }

    #[test]
    fn shapes_that_cannot_heal_are_refused() {
        for (image, mask, output) in [
            // Channels, rank, batch.
            ([1, 1, 64, 64], &[1, 1, 64, 64][..], &[1, 3, 64, 64][..]),
            ([1, 3, 64, 64], &[1, 3, 64, 64], &[1, 3, 64, 64]),
            ([1, 3, 64, 64], &[1, 1, 64, 64], &[1, 1, 64, 64]),
            ([1, 3, 64, 64], &[1, 1, 64, 64], &[1, 3, 64]),
            ([1, 3, 64, 64], &[1, 1, 64, 64], &[]),
            ([2, 3, 64, 64], &[2, 1, 64, 64], &[2, 3, 64, 64]),
            // Sizes that do not fit each other.
            ([1, 3, 64, 32], &[1, 1, 64, 32], &[1, 3, 64, 32]),
            ([1, 3, 64, -1], &[1, 1, 64, -1], &[1, 3, 64, -1]),
            ([1, 3, 0, 0], &[1, 1, 0, 0], &[1, 3, 0, 0]),
            ([1, 3, 64, 64], &[1, 1, 32, 32], &[1, 3, 64, 64]),
            ([1, 3, 64, 64], &[1, 1, 64, 64], &[1, 3, 32, 32]),
            ([1, 3, -1, -1], &[1, 1, -1, -1], &[1, 3, 64, 64]),
        ] {
            assert!(
                check(&image, mask, output).is_err(),
                "{image:?} {mask:?} {output:?}"
            );
        }
    }

    #[test]
    fn inputs_and_outputs_must_be_the_expected_ones() {
        let (f32, dims) = (TensorElementType::Float32, [1, 3, 64, 64]);
        let image = || value("image", f32, &dims);
        let mask = |name, ty| value(name, ty, &[1, 1, 64, 64]);
        let output = || value("output", f32, &dims);
        assert!(check_contract(&[mask("mask", f32), image()], &[output()]).is_ok());
        for inputs in [
            vec![],
            vec![image()],
            vec![image(), mask("hole", f32)],
            vec![image(), mask("mask", TensorElementType::Bool)],
            vec![image(), mask("mask", f32), mask("strength", f32)],
        ] {
            assert!(check_contract(&inputs, &[output()]).is_err());
        }
        assert!(check_contract(&[image(), mask("mask", f32)], &[]).is_err());
    }
}
