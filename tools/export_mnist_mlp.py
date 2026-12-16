"""Train a small MNIST MLP, export it to ONNX and record onnxruntime reference outputs.

    tools/.venv/bin/python -I tools/export_mnist_mlp.py [--out models/mnist_mlp] [--batch 16]
                                                       [--epochs 1] [--seed 0] [--no-train]

Writes, in the standard ONNX test-data layout:

    <out>/model.onnx                      784 -> 128 -> 64 -> 10 MLP, dynamic batch
    <out>/test_data_set_0/input_0.pb      TensorProto, float32 {batch, 1, 28, 28}: MNIST test images
    <out>/test_data_set_0/output_0.pb     TensorProto, onnxruntime's logits {batch, 10}
    <out>/test_data_set_0/labels.txt      the true digit of each input image

MNIST is downloaded once (about 11 MB, from the mirror torchvision uses) into
models/mnist_data/ and parsed directly, so torchvision is not needed.
--no-train skips the download and keeps the random initial weights; the
reference outputs are still valid, but every image then tends to get the same class.

The reference is onnxruntime's output for this exact model.onnx, so model and
reference are always generated together. Nothing here is committed: models/
is in .gitignore.
"""

import argparse
import gzip
import pathlib
import urllib.request

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import numpy_helper

MNIST_MIRROR = "https://ossci-datasets.s3.amazonaws.com/mnist/"
MNIST_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}
# Mean and standard deviation of the MNIST training pixels (scaled to [0, 1]).
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


class MnistMlp(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.flatten = torch.nn.Flatten()
        self.fc1 = torch.nn.Linear(28 * 28, 128)
        self.fc2 = torch.nn.Linear(128, 64)
        self.fc3 = torch.nn.Linear(64, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.flatten(x)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)


def read_idx(path: pathlib.Path) -> np.ndarray:
    """IDX format: big-endian header (magic, then one uint32 per dim), then uint8 data."""
    with gzip.open(path, "rb") as f:
        data = f.read()
    ndim = data[3]
    dims = np.frombuffer(data, dtype=">u4", count=ndim, offset=4)
    return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


def load_mnist(cache: pathlib.Path) -> dict[str, np.ndarray]:
    cache.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for key, name in MNIST_FILES.items():
        path = cache / name
        if not path.exists():
            print(f"downloading {name}")
            urllib.request.urlretrieve(MNIST_MIRROR + name, path)
        arrays[key] = read_idx(path)
    return arrays


def to_input(images: np.ndarray) -> torch.Tensor:
    """uint8 {N, 28, 28} -> normalized float32 {N, 1, 28, 28}."""
    x = torch.from_numpy(images.astype(np.float32) / 255.0)
    return ((x - MNIST_MEAN) / MNIST_STD).unsqueeze(1)


def train(model: MnistMlp, mnist: dict[str, np.ndarray], epochs: int) -> None:
    x = to_input(mnist["train_images"])
    y = torch.from_numpy(mnist["train_labels"].astype(np.int64))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    model.train()
    for epoch in range(epochs):
        order = torch.randperm(len(x))
        for start in range(0, len(x), 128):
            batch = order[start:start + 128]
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(x[batch]), y[batch])
            loss.backward()
            optimizer.step()
        print(f"epoch {epoch + 1}: last batch loss {loss.item():.3f}")
    model.eval()


def accuracy(model: MnistMlp, images: np.ndarray, labels: np.ndarray) -> float:
    with torch.no_grad():
        predicted = model(to_input(images)).argmax(dim=1).numpy()
    return float((predicted == labels).mean())


def save_tensor(array: np.ndarray, name: str, path: pathlib.Path) -> None:
    path.write_bytes(numpy_helper.from_array(array, name).SerializeToString())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("models/mnist_mlp"))
    parser.add_argument("--data", type=pathlib.Path, default=pathlib.Path("models/mnist_data"))
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-train", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    model = MnistMlp().eval()

    if args.no_train:
        x = torch.randn(args.batch, 1, 28, 28)
        labels = None
    else:
        mnist = load_mnist(args.data)
        train(model, mnist, args.epochs)
        print(f"test accuracy (PyTorch, 10000 images): "
              f"{accuracy(model, mnist['test_images'], mnist['test_labels']):.2%}")
        x = to_input(mnist["test_images"][:args.batch])
        labels = mnist["test_labels"][:args.batch]

    data_dir = args.out / "test_data_set_0"
    data_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.out / "model.onnx"

    # external_data=False keeps the weights inside model.onnx; the engine's loader
    # does not read separate .onnx.data files.
    torch.onnx.export(
        model,
        (x,),
        str(model_path),
        input_names=["x"],
        output_names=["logits"],
        dynamo=True,
        external_data=False,
        dynamic_shapes={"x": {0: torch.export.Dim("batch")}},
    )
    onnx.checker.check_model(onnx.load(str(model_path)))

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    (logits,) = session.run(["logits"], {"x": x.numpy()})

    with torch.no_grad():
        torch_logits = model(x).numpy()
    torch_diff = float(np.max(np.abs(torch_logits - logits)))

    save_tensor(x.numpy(), "x", data_dir / "input_0.pb")
    save_tensor(logits, "logits", data_dir / "output_0.pb")
    if labels is not None:
        (data_dir / "labels.txt").write_text(" ".join(str(int(v)) for v in labels) + "\n")

    ops = [node.op_type for node in onnx.load(str(model_path)).graph.node]
    print(f"model:      {model_path} ({model_path.stat().st_size} bytes)")
    print(f"operators:  {' '.join(ops)}")
    print(f"test data:  {data_dir} (batch {args.batch})")
    print(f"classes:    {logits.argmax(axis=1).tolist()}")
    if labels is not None:
        print(f"labels:     {labels.tolist()}")
    print(f"max |torch - onnxruntime| = {torch_diff:.3g}")


if __name__ == "__main__":
    main()
