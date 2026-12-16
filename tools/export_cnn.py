"""Export a pretrained torchvision CNN to ONNX and record onnxruntime reference outputs.

    tools/.venv/bin/python -I tools/export_cnn.py resnet18|mobilenet_v2 [--out models/<name>]
                                                  [--seed 0] [--random-weights]

Writes, in the standard ONNX test-data layout:

    <out>/model.onnx                    the model, dynamic batch, weights inside the file
    <out>/test_data_set_0/              batch of 2 inputs {2, 3, 224, 224} + onnxruntime logits {2, 1000}
    <out>/test_data_set_1/              batch of 1, another input

The ImageNet weights are downloaded once (ResNet-18 about 45 MB, MobileNetV2
about 14 MB) into models/torch_cache/. The inputs are random images in the
normalized range the models expect; they need no dataset, and the comparison
only asks that the engine and onnxruntime agree on the same input.

The dynamo exporter folds BatchNormalization into the Conv weights and writes
global average pooling as ReduceMean, so these models need Conv, Relu or Clip,
MaxPool, Add, ReduceMean, Reshape and Gemm. Nothing here is committed: models/
is in .gitignore.
"""

import argparse
import collections
import os
import pathlib

import numpy as np

# Before importing torch: keep downloaded weights inside the (ignored) models/ directory.
os.environ.setdefault("TORCH_HOME", str(pathlib.Path("models/torch_cache").resolve()))

import onnx  # noqa: E402
import onnxruntime as ort  # noqa: E402
import torch  # noqa: E402
import torchvision  # noqa: E402
from onnx import numpy_helper  # noqa: E402

MODELS = {
    "resnet18": (torchvision.models.resnet18, torchvision.models.ResNet18_Weights.IMAGENET1K_V1),
    "mobilenet_v2": (torchvision.models.mobilenet_v2, torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1),
}
# (batch size, seed offset) of each test data set.
TEST_SETS = [(2, 0), (1, 1)]


def save_tensor(array: np.ndarray, name: str, path: pathlib.Path) -> None:
    path.write_bytes(numpy_helper.from_array(array, name).SerializeToString())


def top5(logits: np.ndarray) -> list[list[int]]:
    return np.argsort(-logits, axis=1)[:, :5].tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", choices=sorted(MODELS))
    parser.add_argument("--out", type=pathlib.Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--random-weights", action="store_true", help="skip the download, keep random weights")
    args = parser.parse_args()
    out = args.out or pathlib.Path("models") / args.model

    constructor, weights = MODELS[args.model]
    model = constructor(weights=None if args.random_weights else weights).eval()

    out.mkdir(parents=True, exist_ok=True)
    model_path = out / "model.onnx"
    example = torch.randn(TEST_SETS[0][0], 3, 224, 224)
    # external_data=False keeps the weights inside model.onnx; the engine's loader
    # does not read separate .onnx.data files.
    torch.onnx.export(
        model,
        (example,),
        str(model_path),
        input_names=["x"],
        output_names=["logits"],
        dynamo=True,
        external_data=False,
        dynamic_shapes={"x": {0: torch.export.Dim("batch")}},
    )
    proto = onnx.load(str(model_path))
    onnx.checker.check_model(proto)
    ops = collections.Counter(node.op_type for node in proto.graph.node)

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    print(f"model:      {model_path} ({model_path.stat().st_size / 1e6:.1f} MB), opset "
          f"{proto.opset_import[0].version}")
    print(f"operators:  {dict(ops)}")

    for index, (batch, seed_offset) in enumerate(TEST_SETS):
        generator = torch.Generator().manual_seed(args.seed + seed_offset)
        x = torch.randn(batch, 3, 224, 224, generator=generator)
        (logits,) = session.run(["logits"], {"x": x.numpy()})
        with torch.no_grad():
            torch_diff = float(np.max(np.abs(model(x).numpy() - logits)))

        data_dir = out / f"test_data_set_{index}"
        data_dir.mkdir(exist_ok=True)
        save_tensor(x.numpy(), "x", data_dir / "input_0.pb")
        save_tensor(logits, "logits", data_dir / "output_0.pb")
        print(f"{data_dir}: batch {batch}, top-5 {top5(logits)}, max |torch - onnxruntime| = {torch_diff:.3g}")


if __name__ == "__main__":
    main()
