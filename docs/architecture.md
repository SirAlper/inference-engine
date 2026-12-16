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
| `loader/` | Parses `.onnx` files into the engine's graph representation | planned |
| `graph/` | Nodes, edges, initializers (weights), topological order | planned |
| `ops/` | Operator interface, registry and reference implementations; all math lives here | done (naive kernels) |
| `runtime/` | Executor; later the thread pool and memory planner | planned |

## Build targets

| Target | Kind | Notes |
| --- | --- | --- |
| `engine_core` | static library | Exposes `src/` as a PUBLIC include directory, so headers are included as `"tensor/storage.hpp"` |
| `engine_warnings` | INTERFACE library | Carries `-Wall -Wextra -Wpedantic -Wshadow -Wnon-virtual-dtor`; linked PRIVATE so warnings apply only to our own sources |
| `onnx_proto` | static library *(planned)* | Generated from `proto/onnx.proto`; linked PRIVATE to `engine_core` |
| `engine_tests` | executable | GoogleTest unit tests from `tests/`; built when `ENGINE_BUILD_TESTS` is on |
| `engine_cli` | executable *(planned)* | Command-line tool for running a model |

### Protobuf isolation

Protobuf is an implementation detail of the loader. `onnx_proto` is linked to `engine_core` as **PRIVATE**, and no public header includes a generated `.pb.h` file. As a result:

- consumers of `engine_core` never see protobuf types or need its include paths;
- the rest of the engine works only with its own graph and tensor types;
- the protobuf dependency could later be replaced without touching other modules.

Protobuf is found with `find_package(Protobuf CONFIG REQUIRED)`. CONFIG mode is required because recent protobuf versions depend on abseil, which only the package's own CMake config resolves correctly.

### SIMD flags

When `ENGINE_ENABLE_AVX2` is on, `engine_core` is compiled with `-mavx2 -mfma` and `ENGINE_HAS_AVX2=1`. These are PRIVATE to `engine_core`. Intrinsics must therefore only appear in `.cpp` files: if an inline function in a header were compiled with different flags in different translation units, that would be an ODR violation.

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

## Verification

- **Correctness:** outputs are compared against onnxruntime's outputs for the same model and inputs, in GoogleTest tests.
- **Performance:** measured with Google Benchmark, always in release builds.
