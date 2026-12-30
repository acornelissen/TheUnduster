//! Scores healing on synthetic film and draws a contact sheet to look at.
//!
//! cargo run --release -p fd-heal --example heal_bench -- <sheet.png> [lama.onnx]
//!
//! Without a model everything takes the no-model path. The sheet has one row
//! per scene and shape and one block per grain size, in the order of the
//! printed table; each block shows damaged, healed and truth at 200%.

#[path = "../tests/synthetic/mod.rs"]
mod synthetic;

use std::ops::ControlFlow;
use std::path::Path;
use std::time::Instant;

use fd_heal::{heal, heal_with_progress, Inpainter, OutputRange};
use fd_io::{ImageBuf, PixelData};
use synthetic::{film, pixels, Film, GRAINS, SCENES, SHAPES, SIZE};

const CROP: usize = 144;
const TILE: usize = CROP * 2 + 4; // with a gap

fn main() {
    let mut args = std::env::args().skip(1);
    let sheet_path = args.next().expect("usage: heal_bench <sheet.png> [model]");
    let env = fd_infer::environment().expect("ONNX Runtime starts");
    let mut inpainter = args.next().map(|model| {
        let model = std::fs::read(model).expect("the model can be read");
        Inpainter::load(&env, &model, OutputRange::ZeroTo255).expect("the model loads")
    });

    let (cols, rows) = (GRAINS.len() * 3, SCENES.len() * SHAPES.len());
    let mut sheet = Sheet::new(cols * TILE, rows * TILE);
    println!(
        "scene  shape   grain | tone err  step  sigma   lag1  chans | tiny model calls     ms"
    );
    for (row, (scene, shape)) in SCENES
        .iter()
        .flat_map(|scene| SHAPES.iter().map(move |shape| (*scene, *shape)))
        .enumerate()
    {
        for (block, grain) in GRAINS.into_iter().enumerate() {
            let film = film(scene, shape, grain);
            let damaged = film.damaged();
            let mut healed = damaged.clone();
            let calls_before = inpainter.as_ref().map_or(0, Inpainter::calls);
            let start = Instant::now();
            let report = heal(&mut healed, &film.mask, inpainter.as_mut()).unwrap();
            let ms = start.elapsed().as_secs_f64() * 1000.0;
            let calls = inpainter.as_ref().map_or(0, Inpainter::calls) - calls_before;

            let healed = pixels(&healed);
            let s = film.score(&healed);
            println!(
                "{:6} {:8} {grain}px  | {:8.4} {:5.2} {:6.2} {:+6.2} {:+6.2} | {:4} {:5} {calls:5} {ms:6.0}",
                format!("{scene:?}"),
                format!("{shape:?}"),
                s.tone_error,
                s.step,
                s.sigma,
                s.lag1,
                s.channels,
                report.tiny,
                report.inpainted,
            );
            for (i, img) in [&pixels(&damaged), &healed, &film.truth].iter().enumerate() {
                sheet.draw(&film, img, (block * 3 + i) * TILE, row * TILE);
            }
        }
    }
    fd_io::encode(Path::new(&sheet_path), &sheet.0).expect("the sheet can be written");
    time_large_frame(inpainter.as_mut());
}

/// Cost on a 24 MP frame: nothing to do, one long scratch, many
/// specks, one stroke of the widest brush.
fn time_large_frame(mut inpainter: Option<&mut Inpainter>) {
    const W: usize = 6000;
    const H: usize = 4000;
    let data: Vec<u16> = (0..W * H * 3)
        .map(|i| 30000 + (i.wrapping_mul(2654435761) >> 7) as u16 % 4000)
        .collect();
    let clean = ImageBuf::new(W as u32, H as u32, 3, PixelData::U16(data), None, None).unwrap();

    let empty = vec![false; W * H];
    let mut scratch = empty.clone();
    for y in 0..H {
        let x = y * W / H;
        scratch[y * W + x..y * W + (x + 6).min(W)].fill(true);
    }
    let mut specks = empty.clone();
    for i in 0..2000usize {
        let x = i.wrapping_mul(2654435761) % (W - 9);
        let y = i.wrapping_mul(1597334677) % (H - 9);
        for row in y..y + 9 {
            specks[row * W + x..row * W + x + 9].fill(true);
        }
    }

    let mut stroke = empty.clone();
    for y in 1000..1512 {
        stroke[y * W + 1000..y * W + 2500].fill(true);
    }

    println!("\n24 MP frame     model calls  progress calls  seconds");
    for (name, mask) in [
        ("empty mask", empty),
        ("diagonal scratch", scratch),
        ("2000 specks", specks),
        ("brush stroke", stroke),
    ] {
        let mut img = clean.clone();
        let calls_before = inpainter.as_ref().map_or(0, |i| i.calls());
        let mut progress = 0;
        let start = Instant::now();
        heal_with_progress(&mut img, &mask, inpainter.as_deref_mut(), &mut |_, _| {
            progress += 1;
            ControlFlow::Continue(())
        })
        .unwrap();
        let seconds = start.elapsed().as_secs_f64();
        let calls = inpainter.as_ref().map_or(0, |i| i.calls()) - calls_before;
        println!("{name:16} {calls:10} {progress:15} {seconds:8.2}");
    }
}

struct Sheet(ImageBuf);

impl Sheet {
    fn new(width: usize, height: usize) -> Sheet {
        let data = PixelData::U8(vec![0; width * height * 3]);
        Sheet(ImageBuf::new(width as u32, height as u32, 3, data, None, None).unwrap())
    }

    /// The film around its middle defect, doubled in size.
    fn draw(&mut self, film: &Film, img: &[[f32; 3]], left: usize, top: usize) {
        let width = self.0.width as usize;
        let PixelData::U8(out) = &mut self.0.data else {
            unreachable!("the sheet is 8-bit")
        };
        let start = |c: usize| c.saturating_sub(CROP / 2).min(SIZE - CROP);
        let (x0, y0) = (start(film.centre.0), start(film.centre.1));
        for y in 0..CROP * 2 {
            for x in 0..CROP * 2 {
                let px = img[(y0 + y / 2) * SIZE + x0 + x / 2];
                let at = ((top + y) * width + left + x) * 3;
                for c in 0..3 {
                    out[at + c] = (px[c] * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
}
