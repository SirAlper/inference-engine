# inference-engine

A neural network inference engine for running ONNX models on the **CPU**, written from scratch in C++20.

The goal is a small, readable engine that is accelerated with SIMD (AVX2/FMA) and multithreading, and whose correctness and speed are measured against [onnxruntime](https://onnxruntime.ai/). It sits in the same space as onnxruntime and llama.cpp, but is focused on learning and on showing how such an engine works from the ground up.

> **Status:** pretrained ResNet-18 and MobileNetV2 exported from torchvision, and a trained MNIST MLP, run end to end and match onnxruntime (largest output difference about 1e-5, same top-5 classes). In place: `Storage`, `DType` and a strided `Tensor` with zero-copy views; naive reference operators behind an `Op` interface with shape inference (element-wise with broadcasting, MatMul, Gemm, Conv via im2col + GEMM, pooling, ReduceMean, BatchNormalization, Concat, Clip, shape operators, Softmax); an ONNX loader into the engine's own graph representation; and a sequential executor. Everything is single-threaded and unoptimized for now: ResNet-18 takes about 147 ms per image on an Apple M4, about 8.5 times onnxruntime on one thread ([perf log](docs/perf-log.md)). Optimization is next. See [Roadmap](#roadmap).

## Goals

- Load ONNX models directly (protobuf), with no runtime dependency on onnxruntime.
- Run real models end to end: an MNIST MLP first, then CNNs such as ResNet-18 and MobileNet.
- Optimize the hot paths: tiled GEMM, AVX2/FMA kernels, a custom thread pool, operator fusion and a memory planner.
- Verify every output against onnxruntime and publish reproducible benchmarks.

## Building

Requires a C++20 compiler, CMake ≥ 3.25, Ninja and Protobuf. It builds on macOS (Homebrew, Apple clang) and on Windows with MSYS2 UCRT64 (GCC 15).

```sh
cmake --preset macos-debug        # windows-debug on Windows
cmake --build --preset macos-debug
ctest --preset macos-debug
```

Export the reference model and run it (the Python tools need [uv](https://docs.astral.sh/uv/); see [docs/building.md](docs/building.md#python-tools)):

```sh
uv venv --python 3.12 tools/.venv && uv pip install --python tools/.venv/bin/python -r tools/requirements.txt
tools/.venv/bin/python -I tools/export_mnist_mlp.py              # writes models/mnist_mlp/
tools/.venv/bin/python -I tools/export_cnn.py resnet18           # writes models/resnet18/ (also: mobilenet_v2)
build/macos-debug/cli/engine_cli inspect models/mnist_mlp/model.onnx
build/macos-debug/cli/engine_cli run models/mnist_mlp/model.onnx models/mnist_mlp/test_data_set_0
build/macos-release/cli/engine_cli check models/resnet18           # every test_data_set_*, top-5 check
```

Use a `-release` preset for anything performance-related. Benchmarks are only meaningful in release builds.

Full setup instructions, including Homebrew and MSYS2 packages and VS Code configuration, are in [docs/building.md](docs/building.md).

### Build options

| Option | Default | Description |
| --- | --- | --- |
| `ENGINE_BUILD_TESTS` | `ON` | Build the GoogleTest unit tests |
| `ENGINE_BUILD_BENCHMARKS` | `ON` (`OFF` in presets for now) | Build the Google Benchmark suite |
| `ENGINE_ENABLE_AVX2` | `ON` on x86-64, `OFF` elsewhere | Compile `engine_core` with `-mavx2 -mfma` and define `ENGINE_HAS_AVX2` |

## Project layout

```
inference-engine/
├── CMakeLists.txt       root build file
├── CMakePresets.json    macos-* / windows-* presets (Ninja)
├── proto/               onnx.proto (from ONNX v1.23.2) → onnx_proto library
├── src/                 engine_core static library
│   ├── tensor/          Storage, DType, Tensor
│   ├── loader/          ONNX loader, the only module that uses protobuf
│   ├── graph/           Model / Graph / Node representation, support check
│   ├── ops/             operator interface, registry and reference kernels
│   └── runtime/         sequential executor (thread pool, memory planner planned)
├── cli/                 engine_cli (inspect, run, check)
├── tools/               Python: export reference models (MNIST MLP, ResNet-18, MobileNetV2) and onnxruntime outputs
├── tests/               GoogleTest unit and correctness tests; data/ holds text-format test models
├── benchmarks/          Google Benchmark suite (planned)
└── docs/                design and build documentation
```

## Roadmap

1. [x] Tensor / Storage and naive reference operators
2. [x] ONNX loader (protobuf)
3. [x] Graph and executor: run an MNIST MLP end to end
4. [x] CNN operators (Conv, Pool, BatchNorm, ...): ResNet-18 / MobileNet
5. [ ] Optimization: GEMM tiling, AVX2/FMA, thread pool, operator fusion, memory planner
6. [ ] Benchmarks against onnxruntime and a written report of the results

Details for each milestone are in [docs/roadmap.md](docs/roadmap.md).

## Documentation

- [docs/architecture.md](docs/architecture.md): modules, design decisions and the tensor memory model
- [docs/building.md](docs/building.md): toolchain setup, presets, IDE configuration and troubleshooting
- [docs/roadmap.md](docs/roadmap.md): milestones, their deliverables and how each is verified
- [docs/perf-log.md](docs/perf-log.md): every performance measurement, with the machine and method
