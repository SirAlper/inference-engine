# Performance log

Every performance measurement goes here, newest last, with enough detail to repeat it. Numbers are only compared within the same machine and method.

## Method

- **Machine:** Apple M4 (MacBook), macOS 26, Apple clang, `macos-release` preset (`-O3`, no `-march` flags; NEON is the arm64 baseline).
- **Engine:** `build/macos-release/cli/engine_cli run models/<model>/model.onnx models/<model>/test_data_set_1` (batch 1), run 7 times; the median of the "Ran ... in X ms" times. It measures `Executor::run` only, not loading.
- **onnxruntime:** the same model and input, `intra_op_num_threads = 1` and `inter_op_num_threads = 1`, 3 warm-up runs, then the median of 20 runs.

## 2026-12-16: baseline after stage 6 (naive kernels, one thread)

| Model | Engine | onnxruntime 1.32 (1 thread) | Ratio |
| --- | --- | --- | --- |
| ResNet-18 | 146.6 ms | 17.2 ms | 8.5x |
| MobileNetV2 | 40.2 ms | 4.8 ms | 8.4x |

All of the engine's compute is the naive `i-k-j` GEMM (MatMul, Gemm, and Conv through im2col) plus the element-wise loops. There is no tiling, packing, hand-written SIMD or threading yet. ResNet-18 is about 1.8 billion multiply-adds per image, so 146.6 ms is roughly 25 GFLOP/s.
