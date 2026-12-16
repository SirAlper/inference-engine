# Architecture

This document describes how the engine is structured and why. Items marked *(planned)* are designed but not implemented yet.

## Overview

```
 .onnx file ──► loader ──► graph ──► runtime (executor) ──► output tensors
                  │                        │
              protobuf                    ops ──► tensor
```

Everything except the command-line tool lives in a single static library, `engine_core`. Tests, benchmarks and the CLI link against it.

| Module | Responsibility | Status |
| --- | --- | --- |
| `tensor/` | `Storage` (owned, aligned memory) and `Tensor` (typed, shaped view over a storage) | done |
| `loader/` | Parses `.onnx` files into the engine's graph representation | done |
| `graph/` | `Model` / `Graph` / `Node`, initializers (weights), support check, topological order | done |
| `ops/` | Operator interface, registry and reference implementations; all math lives here | done (naive kernels) |
| `runtime/` | Sequential executor; later the thread pool and memory planner | in progress |

## Build targets

| Target | Kind | Notes |
| --- | --- | --- |
| `engine_core` | static library | Exposes `src/` as a PUBLIC include directory, so headers are included as `"tensor/storage.hpp"` |
| `engine_warnings` | INTERFACE library | Carries `-Wall -Wextra -Wpedantic -Wshadow -Wnon-virtual-dtor`; linked PRIVATE so warnings apply only to our own sources |
| `onnx_proto` | static library | Generated from `proto/onnx.proto` with `protobuf_generate`; output stays in the build directory; linked PRIVATE to `engine_core` |
| `engine_tests` | executable | GoogleTest unit tests from `tests/`; built when `ENGINE_BUILD_TESTS` is on. Links `onnx_proto` directly to build test models in memory |
| `engine_cli` | executable | Command-line tool in `cli/`: `inspect` and `run` |

### Protobuf isolation

Protobuf is an implementation detail of the loader. `onnx_proto` is linked to `engine_core` as **PRIVATE**, and only `loader/onnx_loader.cpp` includes the generated `onnx.pb.h`. As a result:

- consumers of `engine_core` never see protobuf types or need its include paths;
- the rest of the engine works only with its own graph and tensor types;
- the protobuf dependency could later be replaced without touching other modules.

Protobuf is found with `find_package(Protobuf CONFIG REQUIRED)`. CONFIG mode is required because recent protobuf versions depend on abseil, which only the package's own CMake config resolves correctly.

### SIMD flags

When `ENGINE_ENABLE_AVX2` is on, `engine_core` is compiled with `-mavx2 -mfma` and `ENGINE_HAS_AVX2=1`. These are PRIVATE to `engine_core`. Intrinsics must therefore only appear in `.cpp` files: if an inline function in a header were compiled with different flags in different translation units, that would be an ODR violation.

## Model representation and loading

### IR (`graph/graph.hpp`)

The loader converts the protobuf messages into the engine's own types, so nothing after the loader depends on protobuf:

- `Model`: IR version, producer, opset imports (domain → version, with `""` for the default ONNX domain; `"ai.onnx"` is normalized to `""`) and the `Graph`.
- `Graph`: name, inputs, outputs, initializers (`std::map<std::string, Tensor>`) and nodes in file order.
- `Node`: name, `op_type`, domain, input and output value names (`""` marks an omitted optional input) and `Attributes`.
- `ValueInfo`: name, dtype and declared shape. Each `Dim` is either a fixed size or unknown (`value == -1`), optionally with a symbolic name such as `"batch"`. A missing shape is `std::nullopt` (rank unknown), which differs from an empty shape (a scalar).

Before IR version 4 every initializer also had to be listed as a graph input. The loader drops those, so `Graph::inputs` holds only the values the caller provides.

### Loader (`loader/onnx_loader.hpp`)

`load_onnx(path)` reads a file and `parse_onnx(bytes)` parses serialized `ModelProto` bytes. Every failure throws `OnnxLoadError` with the tensor, node or attribute involved in the message.

- **Tensors.** A `TensorProto` holds its data either in `raw_data` (packed little-endian bytes, what exporters usually write) or in a typed repeated field (`float_data`, `int64_data`). Both are read, and the size must match the shape exactly. `raw_data` is copied with `memcpy`, which is only correct on a little-endian host; a `static_assert` checks this. Supported element types are `FLOAT` and `INT64`; anything else, external data and segmented tensors throw.
- **Attributes.** `FLOAT`, `INT`, `STRING`, `INTS`, `FLOATS` and `TENSOR` (the value of a `Constant` node) become `Attributes` entries. Graph, sparse-tensor and type attributes throw.
- Files over 2 GiB are rejected: that is protobuf's message size limit, and such models keep their weights in external data.

### Loading vs. support

Loading only parses. Whether the engine can run the model is a separate question, answered by `check_model(model, registry)`, which returns a list of problems (empty means supported):

- the default-domain opset is missing or older than `kMinSupportedOpset` (13; Softmax and Reshape changed meaning before it);
- an operator is not in the registry, or comes from another domain such as `com.microsoft`. Each one is reported once with its node count.

Keeping the two apart lets `engine_cli inspect` show the structure of a model the engine cannot run yet.

### Test models

Test models are written by hand in protobuf text format (`tests/data/*.txtpb`) and encoded to `.onnx` at build time with `protoc --encode=onnx.ModelProto`, through a small CMake script (`tests/encode_textproto.cmake`) so that the redirection works the same on every platform. The fixtures stay readable and reviewable, and no binary model is committed (`*.onnx` is in `.gitignore`).

## Execution

### Topological order

`topological_order(graph)` (in `graph/`) uses Kahn's algorithm. A value is available from the start if it is a graph input or an initializer; every other input must be produced by exactly one node. Each node counts how many of its inputs are still waiting for their producer, and a node whose count reaches zero is ready. Ready nodes are taken from a min-heap, so the lowest file index runs first and a graph that is already sorted keeps its order. It throws `GraphError` for an input nobody defines, a value defined twice, or a cycle (naming the nodes involved).

### Executor (`runtime/executor.hpp`)

`Executor(model, registry)` does all planning once:

1. `check_model` must report no problems, otherwise `ExecutionError` lists them.
2. The topological order is computed, and every node's `Op` is looked up in the registry (the registry must outlive the executor).
3. Every graph output must be defined somewhere.
4. **Release plan:** for every value a node produces, the last step that reads it. After that step the value is dropped from the value table. Graph outputs are never dropped; graph inputs and initializers are owned elsewhere and are not tracked.

`run(inputs)` then only executes the plan:

- Inputs are checked against the declared graph inputs: none missing, none unknown, the declared dtype, and every known dim of the declared shape (a symbolic dim such as `batch` accepts any size).
- The value table maps names to tensors. It starts with the initializers and inputs; copying a `Tensor` only copies a `shared_ptr`, and erasing an entry frees the storage once nothing else refers to it. That is how the release plan turns into freed memory.
- Each node gathers its inputs from the table, runs its `Op`, and stores its outputs. Trailing omitted optional inputs (`""`) shorten the input list. An operator error is rethrown as `ExecutionError` prefixed with the node, e.g. `node 'fc2' (Gemm): ...`.

`run` is `const` and keeps no state between calls, so one executor can run any number of batches of any size.

### Command line

- `engine_cli inspect <model.onnx>` prints the structure of a model and the result of `check_model`.
- `engine_cli run <model.onnx> <test_data_dir>` reads the ONNX test-data layout: `input_N.pb` (serialized `TensorProto`s, fed to the graph inputs in order) and optional reference outputs `output_N.pb`. It prints the time of the run, and for each output with a reference the largest absolute difference (it must be at most `1e-4`) and, for 2-D outputs, the predicted classes. It exits with 1 on any mismatch.

- `engine_cli check <model_dir>` runs `<model_dir>/model.onnx` on every `test_data_set_*` in the directory, one line per set.

An output matches its reference when no value differs by more than `1e-4` and, for 2-D outputs (logits), the top-5 classes of every row are the same and in the same order.

### Reference models

`tools/export_mnist_mlp.py` trains a 784 → 128 → 64 → 10 MLP for one epoch on MNIST (about 95% test accuracy), exports it with PyTorch's dynamo exporter (opset 20: Reshape, Gemm, Relu) and writes onnxruntime's logits for the first 16 test images. It passes `external_data=False`, because the exporter otherwise puts the weights in a separate `.onnx.data` file, which the loader does not read. The model and its references are generated together into `models/` (not committed); the `MnistMlpMatchesOnnxRuntime` test is skipped when they are missing.

`tools/export_cnn.py resnet18|mobilenet_v2` exports a torchvision model with its pretrained ImageNet weights, with two test data sets (batch 2 and batch 1) of random normalized images. The dynamo exporter folds every BatchNormalization into the preceding Conv's weights and writes global average pooling as `ReduceMean` over the spatial axes, so ResNet-18 needs Conv, Relu, MaxPool, Add, ReduceMean, Reshape and Gemm, and MobileNetV2 replaces Relu and MaxPool with Clip (ReLU6). The `CnnModelTest` tests check the batch-1 set of each and are skipped when the models are missing.

## Tensor memory model

### Storage

`Storage` (`src/tensor/storage.hpp`) owns a single raw allocation.

- Members: `std::byte* data_` and `std::size_t nbytes_`.
- Memory is aligned to `Storage::kAlignment` (64 bytes) using aligned `::operator new` / `::operator delete`. 64 bytes is one cache line and covers the alignment needs of AVX2 (32 bytes) and AVX-512 (64 bytes) loads.
- A zero-byte `Storage` allocates nothing; its `data()` is `nullptr`.
- `data()` has a const and a non-const overload, so a `const Storage&` only gives read access to the bytes.
- Copying and moving are deleted: a `Storage` is a unique owner of its memory and never changes address. Sharing happens one level up, through `std::shared_ptr<Storage>`.

### DType

`DType` (`src/tensor/dtype.hpp`) is a one-byte `enum class` naming the element type of a tensor at run time.

- Values: `Float32` and `Int64`.
- `dtype_size(DType)` returns the element size in bytes, and `dtype_name(DType)` returns `"float32"` / `"int64"`. Both are `constexpr`.
- `dtype_of<T>` / `dtype_of_v<T>` map a C++ type to its `DType` at compile time: `float` → `Float32`, `std::int64_t` → `Int64`. The primary template has no definition, so an unsupported type such as `double` fails to compile instead of being accepted silently.

### Tensor

`Tensor` (`src/tensor/tensor.hpp`) is a non-templated class whose element type is chosen at run time.

- Describes data with a **shape**, **strides** and a **dtype**. The constructor rejects negative dimensions with `std::invalid_argument`, computes `numel`, sets row-major strides (in elements) and allocates a `Storage` of `numel * dtype_size(dtype)` bytes. The memory is not initialized.
- Holds its data as `std::shared_ptr<Storage>` plus an **offset**. The offset is counted in elements, like the strides, so the address of element `(i, j)` is `base + offset + i*stride[0] + j*stride[1]`.

#### Typed access: `data<T>()`

The dtype is only known at run time (it comes from the model file), but a C++ pointer type has to be known at compile time. `data<T>()` connects the two:

```cpp
engine::Tensor t({2, 3}, engine::DType::Float32);
float* p = t.data<float>();      // OK
t.data<std::int64_t>();          // throws std::invalid_argument
```

1. It compares `dtype_of_v<T>` with the tensor's dtype and throws `std::invalid_argument` if they differ.
2. It reinterprets the storage's `std::byte*` as `T*`.
3. It adds the element offset. The offset is added **after** the cast, so pointer arithmetic moves in units of `T`.

There are two overloads. On a `const Tensor`, `data<T>() const` returns `const T*`, so read-only code cannot write through the pointer. The const overload goes through a `const std::byte*`, because `shared_ptr::operator->` does not carry the tensor's constness over to the `Storage` it points to.

Since the storage base is 64-byte aligned and the offset is a whole number of elements, the pointer returned for a tensor with offset 0 is 64-byte aligned.

#### Factories

- `Tensor::empty(shape, dtype)` allocates without initializing the memory.
- `Tensor::zeros(shape, dtype)` allocates and fills the bytes with zero.
- `Tensor::from_vector(values, shape)` takes the dtype from the vector's element type (`dtype_of_v<V>`) and copies the values in row-major order. It throws `std::invalid_argument` if `values.size()` does not equal the shape's element count.

#### Views

Several tensors can point at the same `Storage` with different offsets, shapes and strides. The operations below build a new `Tensor` over the **same** storage, so they copy no data, and a write through one tensor is visible through the others. The `Storage` is freed when the last tensor referring to it goes away.

| Operation | What changes | Errors |
|---|---|---|
| `view(shape)` | shape, row-major strides for it | `invalid_argument` if the tensor is not contiguous or the element count differs |
| `reshape(shape)` | like `view`; one dimension may be `-1` and is inferred | `invalid_argument` for two `-1`s, other negative dims, or a count that does not fit |
| `transpose({a, b})` | swaps the shape and stride of dims `a` and `b` | `out_of_range` for a bad dim, `invalid_argument` unless exactly two dims are given |
| `permute(dims)` | reorders shape and strides: new dim `i` is old dim `dims[i]` | `invalid_argument` for a wrong length or a repeated dim, `out_of_range` for a bad dim |
| `slice(dim, start, end, step = 1)` | `shape[dim] = ceil((end - start) / step)`, `stride[dim] *= step`, `offset += start * stride[dim]` | `out_of_range` for a bad dim, `invalid_argument` for `step <= 0` |

`slice` follows Python indexing: negative `start`/`end` count from the end of the dimension and both are clamped to `[0, size]`, so an empty range gives a dimension of size 0 instead of an error.

`is_contiguous()` reports whether the strides are the row-major strides for the shape (dimensions of size 1 are ignored, and empty or scalar tensors are always contiguous). The offset does not matter: a row slice is still contiguous.

`contiguous()` returns `*this` (sharing storage) when the tensor is already contiguous. Otherwise it allocates a new tensor and copies the elements in logical order, walking an index vector like an odometer and copying `dtype_size` bytes per element.

`reshape` is `contiguous().view(shape)` after resolving `-1`: a contiguous input gives a view, and a strided input (for example after `transpose`) gives a copy. `view` never copies and throws instead.

`Tensor` holds no math. Arithmetic and every other operator live in `ops/`, which keeps the data container small and lets operators evolve (naive first, SIMD later) without changing the tensor API.

## Operators

All math lives in `src/ops/`. The first implementations are naive reference kernels, written for clarity. They are the correctness baseline that later SIMD and multithreaded kernels are tested against.

### The `Op` interface

`Op` (`ops/op.hpp`) is an abstract class with two methods:

```cpp
std::vector<TensorSpec> infer(std::span<const TensorSpec> inputs, const Attributes& attrs) const;
std::vector<Tensor>     run  (std::span<const Tensor>     inputs, const Attributes& attrs) const;
```

- `TensorSpec` is `{shape, dtype, optional value}`: what is known about a tensor before running the graph. `infer` computes output shapes and dtypes from it, so the graph can be checked and its memory planned without running anything. `run` calls `infer` itself, so both paths share the same validation.
- `value` is filled only for tensors whose contents are known in advance, such as initializers (`constant_spec(t)`; `spec_of(t)` leaves it empty). Most ops ignore it. It exists for ops whose output **shape** depends on an input's **values**: ONNX `Reshape` takes its target shape as a tensor input, so its `infer` throws unless that input is a known constant.
- Inputs may be non-contiguous views (transposed, sliced, broadcast); kernels read them through their strides and offset. Outputs are always contiguous. Most ops allocate a new tensor; the shape-only ops `Reshape` and `Flatten` return a view sharing the input's storage when the input is contiguous.
- An `Op` has no per-node state. Everything that differs between two nodes of the same type comes in through the inputs and `Attributes`, so one instance serves every node.
- Errors: a wrong input count, mismatched dtypes or incompatible shapes throw `std::invalid_argument` with the operator's name in the message.

`Attributes` (`ops/attributes.hpp`) is a name → `std::variant<int64, float, string, vector<int64>, vector<float>>` map, matching the ONNX attribute kinds the engine needs. `get<T>(name)` throws if the attribute is missing or has another type; `get_or<T>(name, fallback)` covers optional attributes.

### Registry

`OpRegistry` (`ops/registry.hpp`) maps an ONNX `op_type` such as `"Add"` to its `Op`. `get` on an unknown name throws `std::invalid_argument("unsupported operator: <name>")`, so an unsupported model fails with a clear message.

Operators are registered by an explicit call, `register_builtin_ops(registry)`, rather than by static objects that register themselves at start-up. `engine_core` is a static library, and the linker only pulls in object files that something references; a file containing nothing but a self-registering static object would be dropped, and its operators would silently be missing.

### Broadcasting

Binary element-wise operators follow NumPy broadcasting (`ops/broadcast.hpp`). Shapes are aligned from the right; two dimensions are compatible if they are equal or one of them is 1, and missing leading dimensions count as 1. `{4, 1, 3}` with `{2, 1}` gives `{4, 2, 3}`.

Broadcasting never copies. `broadcast_strides` gives each input a stride of **0** along every dimension it is stretched over, so stepping along that dimension keeps reading the same element.

### Element-wise kernels

Add, Sub, Mul and Div (binary, broadcasting) and Relu (unary) support `float32` and `int64`. Integer Div truncates toward zero and throws `std::domain_error` on division by zero (undefined behavior in C++); float division by zero gives `inf`/`nan` per IEEE 754.

The kernels walk the output in row-major order with an index vector, like an odometer, and update each input's offset incrementally: when dimension `d` steps forward the offset grows by `stride[d]`, and when it wraps back to 0 the offset drops by `stride[d] * shape[d]`. One loop therefore handles contiguous, strided and broadcast inputs alike.

### MatMul and Gemm

`MatMul` follows NumPy `matmul`. The last two dims are the matrix and every dim before them is a batch dim, broadcast like an element-wise op (`{2, 1, M, K} x {3, K, N}` gives `{2, 3, M, N}`). A 1-D operand is promoted, `{K}` to `{1, K}` on the left or `{K, 1}` on the right, and the added dim is dropped from the output. It supports `float32` and `int64`.

`Gemm` computes `alpha * A' * B' + beta * C` for 2-D `A` and `B` (`float32` only). `transA`/`transB` are applied with `Tensor::transpose`, a stride swap, so they cost no copy. The optional `C` must broadcast to `{M, N}` without growing it; a `{N}` bias is the common case (a Linear layer).

Both share one kernel. A matrix inside a tensor is described by a base pointer, an offset and a row and a column stride, so row-major, transposed and broadcast operands are read by the same code. The loops run in `i-k-j` order: the innermost loop walks one row of `B` and one row of the output, both contiguous in the usual layout, while the textbook `i-j-k` order walks down a column of `B` and misses the cache at each step. This is still the naive reference; tiling, packing and SIMD come in the optimization stage and are tested against it.

### Shape operators

- `Reshape(data, shape)`: `shape` is a 1-D `int64` tensor. `-1` (at most one) is inferred from the element count; `0` copies the input dim at the same index, unless `allowzero = 1`, in which case it is a real zero-sized dim. Implemented with `Tensor::reshape`.
- `Flatten` (attribute `axis`, default 1, range `[-rank, rank]`) gives `{prod(dims[:axis]), prod(dims[axis:])}`.
- `Transpose` (attribute `perm`, default: reversed dims) is `permute(perm)` followed by `contiguous()`: the permute is free, and the one real copy leaves row-major data for the next op.

### Softmax

`Softmax` normalizes along one axis (attribute `axis`, default -1), with the opset 13 semantics. Opsets 1–12 flattened every dim from `axis` onward instead, so the loader must check the model's opset. `float32` only.

It subtracts the maximum of each row before `exp`. Softmax does not change when a constant is subtracted from every input, and with the max subtracted every exponent is `<= 0`, so `exp` stays in `(0, 1]`. Without it, an input of 1000 gives `exp(1000) = inf` and the result `inf / inf = nan`.

### Convolution and pooling geometry

`make_window2d` (`ops/window.hpp`) reads the window attributes shared by Conv, MaxPool and AveragePool: `kernel_shape`, `strides`, `dilations`, `pads`, `auto_pad` and (pools only) `ceil_mode`. Output pixel `(oh, ow)` reads input rows `oh * stride - pad_top + k * dilation` for `k = 0 .. kernel - 1`, and the same for columns. Only 2-D windows (NCHW tensors) are supported.

- ONNX lists `pads` as every begin, then every end: `[top, left, bottom, right]`.
- `auto_pad = SAME_UPPER / SAME_LOWER` pads so that `out = ceil(in / stride)`; an odd total puts the extra pixel at the end for UPPER and at the start for LOWER.
- `ceil_mode` rounds the output size up, but drops a last window that would start past the input and the begin padding (as PyTorch and onnxruntime do).

### Conv

Conv takes `X {N, C, H, W}`, `W {M, C / group, kH, kW}` and an optional bias `{M}`. Each of the `group` groups convolves `C / group` input channels with `M / group` filters; depthwise convolution is `group = C`. Two kernels exist (`ops/conv.hpp`):

- `conv2d_direct` is the definition written out as six nested loops. It is slow and only used as the reference in tests.
- `conv2d_im2col`, the one the operator uses, copies every window of one image and group into a column of a matrix (`(C / group) * kH * kW` rows, one column per output pixel; padding becomes zeros). Then a single GEMM, `weights {M/group x K} * columns {K x pixels}`, computes all output pixels of that group. The copy costs memory, but it turns convolution into the one operation that tiling and SIMD will make fast in the optimization stage.

A test runs both kernels on 60 random combinations of shapes, strides, dilations, paddings and groups (including depthwise) and requires them to agree.

### Pooling, reduction, normalization

- **MaxPool** takes the largest real input pixel in each window; padding never wins. `storage_order = 1` and the optional `Indices` output are not supported.
- **AveragePool** divides by the number of real pixels in the window, or with `count_include_pad = 1` by the window positions inside the padded input. Positions that `ceil_mode` pushes past the end padding never count.
- **GlobalAveragePool** averages every spatial dim: `{N, C, ...} -> {N, C, 1, ...}`.
- **ReduceMean** reduces any set of axes, given as a constant input (opset 18+) or an attribute (before), with `keepdims` and `noop_with_empty_axes`. It accumulates through output strides that are 0 on reduced dims, which is broadcasting in reverse.
- **BatchNormalization** (inference only) turns `scale * (x - mean) / sqrt(var + eps) + bias` into one multiply-add per element, `a * x + b`, with `a` and `b` computed once per channel. Folding `a` and `b` into the preceding Conv removes the op; that is the Conv+BN fusion of the optimization stage, and the dynamo exporter already does it.
- **Concat** joins inputs along one axis, copying one contiguous block per input for each index of the outer dims.
- **Clip** takes optional scalar `min` / `max` inputs. A `min` omitted while `max` is given (`Clip(x, "", max)`) is not supported yet, because the executor does not pass omitted inputs in the middle of the list.

## Verification

- **Correctness:** outputs are compared against onnxruntime's outputs for the same model and inputs, in GoogleTest tests (`ExecutorTest.*MatchesOnnxRuntime`) and with `engine_cli run`.
- **Performance:** measured with Google Benchmark, always in release builds.
