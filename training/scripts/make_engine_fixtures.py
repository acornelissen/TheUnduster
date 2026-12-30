"""Generate committed fixtures the Rust engine tests use.

Run from training/:  uv run python scripts/make_engine_fixtures.py
Deterministic: fixed seeds, no timestamps. Overwrites engine/fixtures/.
"""

import json
from pathlib import Path

import numpy as np
import onnx
import torch

from unduster_training.detectors import FilmDustDetector, OnnxDetector, quantize

OUT = Path(__file__).resolve().parents[2] / "engine" / "fixtures"
WIDTH, HEIGHT = 600, 540  # both > 512: forces 2x2 tile grid with overlaps
FILM_WIDTH, FILM_HEIGHT = 530, 300  # two tiles across, padded below


class TinyDetector(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(7)
        self.c1 = torch.nn.Conv2d(1, 8, 3, padding=1)
        self.c2 = torch.nn.Conv2d(8, 1, 3, padding=1)

    def forward(self, x):
        return self.c2(torch.relu(self.c1(x)))


class TinyInpaint(torch.nn.Module):
    def forward(self, image, mask):
        mean = image.mean(dim=(2, 3), keepdim=True)
        return image * (1.0 - mask) + mean * mask


def export_detector() -> None:
    model = TinyDetector().eval()
    torch.onnx.export(
        model,
        (torch.zeros(1, 1, 512, 512),),
        str(OUT / "tiny-detector.onnx"),
        input_names=["image"],
        output_names=["logits"],
        dynamic_shapes={"x": {2: "h", 3: "w"}},
        opset_version=17,
        dynamo=True,
    )


def export_inpaint(out_path: Path, *, size: int = 64, static: bool = False) -> None:
    """Build the mean-fill inpaint graph (TinyInpaint: same op graph either way).

    static=False reproduces the existing dynamic-height/width fixture.
    static=True fixes every dim (no symbolic axes), as the LaMa fixed-
    contract fixture requires.
    """
    model = TinyInpaint().eval()
    dynamic_shapes = (
        None
        if static
        else {"image": {2: "h", 3: "w"}, "mask": {2: "h", 3: "w"}}
    )
    torch.onnx.export(
        model,
        (torch.zeros(1, 3, size, size), torch.zeros(1, 1, size, size)),
        str(out_path),
        input_names=["image", "mask"],
        output_names=["output"],
        dynamic_shapes=dynamic_shapes,
        opset_version=17,
        dynamo=True,
    )


def append_output_scale(path: Path, scale: float) -> None:
    """Graph-level surgery: multiply the model's single output by `scale`.

    Kept separate from TinyInpaint/export_inpaint (rather than threading a
    scale flag through the traced module) because the dynamo exporter embeds
    each node's source file + line number as debug metadata; editing
    TinyInpaint.forward to add a conditional scale would shift its line
    numbers and change the *existing* tiny-inpaint.onnx fixture's bytes even
    though the op graph is unchanged. Operating on the exported ONNX graph
    instead leaves TinyInpaint, and therefore that fixture, untouched.
    """
    model = onnx.load(str(path))
    graph = model.graph
    (output,) = graph.output
    original_name = output.name
    scaled_name = f"{original_name}_scaled"

    graph.node.append(
        onnx.helper.make_node(
            "Mul",
            inputs=[original_name, "output_scale"],
            outputs=[scaled_name],
            name="node_output_scale",
        )
    )
    graph.initializer.append(
        onnx.helper.make_tensor("output_scale", onnx.TensorProto.FLOAT, [], [scale])
    )
    output.name = scaled_name
    onnx.save(model, str(path))


def make_fixed_inpaint_fixture(path: Path, size: int = 64) -> None:
    """LaMa-contract fixture: static dims, output scaled to 0-255."""
    export_inpaint(path, size=size, static=True)
    embed_weights(path)
    append_output_scale(path, 255.0)


def make_cpu_only_fixture(path: Path) -> None:
    """A detector made of one operator CoreML does not support.

    CoreML accepts the session and then declines the node, so this stands in
    for any model that would silently run on the CPU.
    """
    dims = [1, 1, "h", "w"]
    tensor = onnx.helper.make_tensor_value_info
    graph = onnx.helper.make_graph(
        [onnx.helper.make_node("Shrink", ["image"], ["logits"], lambd=0.0, bias=0.0)],
        "cpu_only_detector",
        [tensor("image", onnx.TensorProto.FLOAT, dims)],
        [tensor("logits", onnx.TensorProto.FLOAT, dims)],
    )
    model = onnx.helper.make_model(
        graph, ir_version=10, opset_imports=[onnx.helper.make_opsetid("", 17)]
    )
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def make_film_detector(path: Path) -> None:
    """A stand-in with film-dust's contract: film transmission in, probability out.

    It answers where the middle of a 9x9 window is darker than the rest, and
    weighs the channels differently so that swapped ones show.
    """
    window = np.full((9, 9), 1 / 81, np.float32)
    window[3:6, 3:6] -= 1 / 9
    weights = 150 * np.array([0.5, 0.3, 0.2], np.float32)[None, :, None, None] * window
    dims = ["n", 3, "h", "w"]
    h = onnx.helper
    graph = h.make_graph(
        [
            h.make_node("Conv", ["rgb", "weights", "bias"], ["darker"], pads=[4, 4, 4, 4]),
            h.make_node("Sigmoid", ["darker"], ["confidence"]),
        ],
        "film_detector",
        [h.make_tensor_value_info("rgb", onnx.TensorProto.FLOAT, dims)],
        [h.make_tensor_value_info("confidence", onnx.TensorProto.FLOAT, ["n", 1, "h", "w"])],
        initializer=[
            onnx.numpy_helper.from_array(weights, "weights"),
            onnx.numpy_helper.from_array(np.array([-4.8], np.float32), "bias"),
        ],
    )
    model = h.make_model(graph, ir_version=10, opset_imports=[h.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def make_film_parity() -> None:
    """A piece of an inverted colour negative: grain, bright dust, and patches
    the detector takes for dust although they hardly stand out of the grain."""
    rng = np.random.default_rng(5)
    h, w = FILM_HEIGHT, FILM_WIDTH
    img = np.array([130.0, 115.0, 100.0]) + np.linspace(-15, 15, w)[None, :, None]
    grain = rng.normal(0, 5, (h, w, 1)) + rng.normal(0, 1, (h, w, 3))
    lift = np.zeros((h, w, 1))
    for y in range(40, h - 20, 60):
        for i, x in enumerate(range(30, w - 20, 45)):
            if i % 2:
                lift[y : y + 5, x : x + 5] = 80
            else:
                lift[y : y + 5, x : x + 5] = 13
                grain[y : y + 5, x : x + 5] = 0
    for t in range(60):  # a diagonal hair, one pixel wide, across the engine's 256-row band
        lift[240 + t // 2, 300 + t] = 90
    img = np.clip(np.round(img + grain + lift), 0, 255).astype(np.uint8)
    (OUT / "film-parity-input.bin").write_bytes(img.tobytes())
    det = FilmDustDetector(OUT / "film-detector.onnx", dust="light", min_contrast=4.0)
    probs = det.probabilities(img.astype(np.float32) / 255)
    (OUT / "film-parity-expected.bin").write_bytes(quantize(probs).tobytes())


def make_bad_detectors(folder: Path) -> None:
    """Models fd-infer must refuse with a message: one per way to be wrong."""
    folder.mkdir(exist_ok=True)
    h = onnx.helper
    f32, i64 = onnx.TensorProto.FLOAT, onnx.TensorProto.INT64
    tile = [1, 1, "h", "w"]
    constant = h.make_tensor("c", f32, [], [0.25])
    # name: nodes, inputs, output
    models = {
        "two-inputs": ([h.make_node("Add", ["x", "z"], ["y"])],
                       [("x", f32, tile), ("z", f32, tile)], ("y", f32, tile)),
        "rank-3": ([h.make_node("Identity", ["x"], ["y"])],
                   [("x", f32, [1, "h", "w"])], ("y", f32, [1, "h", "w"])),
        "two-channels": ([h.make_node("ReduceMean", ["x"], ["y"], axes=[1])],
                         [("x", f32, [1, 2, "h", "w"])], ("y", f32, tile)),
        "tile-256": ([h.make_node("Identity", ["x"], ["y"])],
                     [("x", f32, [1, 1, 256, 256])], ("y", f32, [1, 1, 256, 256])),
        "integer-output": ([h.make_node("Cast", ["x"], ["y"], to=i64)],
                           [("x", f32, tile)], ("y", i64, tile)),
        "three-maps": ([h.make_node("Concat", ["x", "x", "x"], ["y"], axis=1)],
                       [("x", f32, tile)], ("y", f32, [1, 3, "h", "w"])),
        # wrong only once it runs: the declared output size is open
        "half-size-output": ([h.make_node("MaxPool", ["x"], ["y"], kernel_shape=[2, 2], strides=[2, 2])],
                             [("x", f32, tile)], ("y", f32, [1, 1, "a", "b"])),
        # loads, then gives NaN for every pixel darker than 0.25
        "nan-in-shadows": ([h.make_node("Sub", ["x", "c"], ["d"]), h.make_node("Sqrt", ["d"], ["y"])],
                           [("x", f32, tile)], ("y", f32, tile)),
    }
    for name, (nodes, inputs, output) in models.items():
        graph = h.make_graph(
            nodes, name.replace("-", "_"),
            [h.make_tensor_value_info(*i) for i in inputs],
            [h.make_tensor_value_info(*output)],
            initializer=[constant] if name == "nan-in-shadows" else [],
        )
        model = h.make_model(graph, ir_version=10, opset_imports=[h.make_opsetid("", 17)])
        onnx.checker.check_model(model)
        onnx.save(model, str(folder / f"{name}.onnx"))


def embed_weights(path: Path) -> None:
    """The dynamo exporter writes weights to a .data sidecar; fixtures must
    be single self-contained files, so re-save with embedded tensors."""
    model = onnx.load(str(path))
    onnx.save(model, str(path))
    path.with_suffix(".onnx.data").unlink(missing_ok=True)


def make_parity() -> None:
    rng = np.random.default_rng(11)
    img_u16 = (rng.random((HEIGHT, WIDTH)) * 65535.0).astype("<u2")
    (OUT / "parity-input.bin").write_bytes(img_u16.tobytes())
    img_f32 = img_u16.astype(np.float32) / 65535.0
    det = OnnxDetector(OUT / "tiny-detector.onnx")
    probs = det.probabilities(img_f32)
    probs_u16 = np.round(probs * 65535.0).astype("<u2")
    (OUT / "parity-expected.bin").write_bytes(probs_u16.tobytes())
    (OUT / "parity-meta.json").write_text(
        json.dumps({"width": WIDTH, "height": HEIGHT, "tolerance": 0.002}, indent=2)
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    export_detector()
    export_inpaint(OUT / "tiny-inpaint.onnx")
    embed_weights(OUT / "tiny-detector.onnx")
    embed_weights(OUT / "tiny-inpaint.onnx")
    make_fixed_inpaint_fixture(OUT / "tiny-inpaint-fixed.onnx")
    make_cpu_only_fixture(OUT / "cpu-only-detector.onnx")
    make_bad_detectors(OUT / "bad-detectors")
    make_parity()
    make_film_detector(OUT / "film-detector.onnx")
    make_film_parity()
    for f in sorted(OUT.rglob("*.*")):
        print(f"{f.name}: {f.stat().st_size} bytes")


if __name__ == "__main__":
    main()
