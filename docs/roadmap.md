# Roadmap

Each milestone ends with something that can be verified: a test against a reference, or a model that runs end to end.

## 1. Tensor, Storage and naive operators — *done*

- [x] `Storage`: 64-byte aligned, non-copyable owner of raw memory.
- [x] `DType`: `float32` and `int64`, with `dtype_size`, `dtype_name` and the compile-time `dtype_of<T>` mapping.
- [x] `Tensor` basics: shape, row-major strides, `numel`/`nbytes`, shared storage plus element offset.
- [x] `Tensor::data<T>()`: typed element access with a run-time dtype check.
- [x] `Tensor` factories (`empty`, `zeros`, `from_vector`).
- [x] Zero-copy views (`view`, `reshape`, `transpose`, `permute`, `slice`), `is_contiguous()` and `contiguous()`.
- Reference (unoptimized) operators in `ops/`, written for clarity rather than speed. They serve as the correctness baseline for every later optimization.
  - [x] `Op` interface (`infer` + `run`), `Attributes`, `OpRegistry`.
  - [x] NumPy broadcasting; Add, Sub, Mul, Div, Relu (float32 and int64).
  - [x] MatMul (batched, broadcasting) and Gemm (`transA`/`transB`, `alpha`, `beta`, broadcast `C`).
  - [x] Reshape (`-1`, `0`, `allowzero`), Flatten, Transpose.
  - [x] Softmax (opset 13 single-axis semantics, numerically stable: subtract the max).
- [x] Unit tests with GoogleTest for `Storage`, `DType`, `Tensor` and the operators.

## 2. ONNX loader — *done*

- [x] Generate the `onnx_proto` library from `proto/onnx.proto` (ONNX v1.23.2).
- [x] Own IR (`Model`, `Graph`, `Node`, `ValueInfo`) with no protobuf types in public headers.
- [x] Parse a `.onnx` file: graph inputs and outputs, nodes, attributes and initializers (weights).
- [x] Convert initializers into engine tensors, from `raw_data` or typed fields. Protobuf types stay inside `loader/`.
- [x] Read the opset and report unsupported operators clearly (`check_model`).
- [x] `engine_cli inspect <model.onnx>`.
- [x] Test models as text-format protobuf in `tests/data/`, encoded to `.onnx` at build time.
- [x] Python `tools/`: train and export a PyTorch MNIST MLP and store onnxruntime reference outputs.
- [x] `load_tensor` for ONNX test data (`input_N.pb`, `output_N.pb`).

## 3. Graph and executor — *done*

- [x] Topological ordering (Kahn's algorithm) with clear errors for undefined values, duplicate definitions and cycles.
- [x] A sequential executor: name → tensor value table, operators looked up once from the registry, intermediate values freed after their last use.
- [x] `Constant` operator.
- [x] `engine_cli run <model.onnx> <test_data_dir>`, comparing against reference outputs.
- [x] **Target:** an MNIST MLP (trained, exported from PyTorch with the dynamo exporter, opset 20) runs end to end; its logits match onnxruntime within 1e-4 and the predicted classes are the same. Suggested tag: `v0.1-mlp`.

## 4. CNN operators — *done*

- [x] Conv (2-D): a direct reference kernel and im2col + GEMM, tested against each other on random shapes; groups and depthwise, dilation, `pads`, `auto_pad`.
- [x] MaxPool, AveragePool (`ceil_mode`, `count_include_pad`, dilation), GlobalAveragePool, ReduceMean.
- [x] BatchNormalization (inference), Concat, Clip.
- [x] `engine_cli check <model_dir>`: every test data set, outputs within 1e-4 and the same top-5 classes.
- [x] `tools/export_cnn.py`: pretrained torchvision models with onnxruntime references.
- [x] **Target:** ResNet-18 and MobileNetV2 run end to end; the largest logit difference from onnxruntime is about 1e-5 and the top-5 classes match. Suggested tag: `v0.2-cnn`.

## 5. Optimization — *planned*

- Tiled GEMM.
- AVX2/FMA kernels.
- A custom thread pool.
- Operator fusion (for example Conv + BatchNorm + ReLU).
- A memory planner that reuses intermediate buffers.

Every optimized kernel is tested against the naive operator from milestone 1.

## 6. Benchmarks and report — *planned*

- Google Benchmark suite, run on release builds only.
- Side-by-side comparison with onnxruntime on the same machine and models.
- A written report of the results and the methodology.
