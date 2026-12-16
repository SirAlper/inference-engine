#include "ops/matmul.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "ops/broadcast.hpp"
#include "ops/registry.hpp"

namespace engine
{
    namespace
    {
        using Shape = std::vector<std::int64_t>;

        // A 2-D matrix inside a tensor's storage: element (r, c) is at
        // data[offset + r * row_stride + c * col_stride]. Any layout (row-major,
        // transposed, broadcast with stride 0) is just a different pair of strides.
        // The offset is kept as an integer and only added at access time, so an
        // empty tensor's null data pointer is never offset.
        template <typename T>
        struct StridedMatrix
        {
            const T* data;
            std::int64_t offset;
            std::int64_t row_stride;
            std::int64_t col_stride;

            T at(std::int64_t r, std::int64_t c) const
            {
                return data[offset + r * row_stride + c * col_stride];
            }
        };

        // out (M x N, row-major, contiguous) = a (M x K) * b (K x N).
        // Loop order i-k-j: the inner loop walks one row of b and one row of out,
        // which are contiguous in the common case. The naive i-j-k order walks a
        // column of b instead and misses the cache on every step.
        template <typename T>
        void matmul_2d(const StridedMatrix<T>& a, const StridedMatrix<T>& b, T* out,
                       std::int64_t m, std::int64_t k, std::int64_t n)
        {
            for(std::int64_t i = 0; i < m; i++)
            {
                T* row = out + i * n;
                for(std::int64_t j = 0; j < n; j++)
                {
                    row[j] = T{0};
                }
                for(std::int64_t p = 0; p < k; p++)
                {
                    const T a_ip = a.at(i, p);
                    for(std::int64_t j = 0; j < n; j++)
                    {
                        row[j] += a_ip * b.at(p, j);
                    }
                }
            }
        }

        // How MatMul sees one operand: leading batch dims plus a matrix.
        // A 1-D operand is promoted as NumPy does: on the left {K} -> {1, K},
        // on the right {K} -> {K, 1}. The added dim is dropped from the output.
        struct MatmulOperand
        {
            Shape batch_shape;
            Shape batch_strides;
            std::int64_t rows;
            std::int64_t cols;
            std::int64_t row_stride;
            std::int64_t col_stride;
        };

        MatmulOperand as_operand(const Shape& shape, const Shape& strides, bool is_left)
        {
            const std::size_t rank = shape.size();
            if(rank == 1)
            {
                if(is_left)
                {
                    return {{}, {}, 1, shape[0], 0, strides[0]};
                }
                return {{}, {}, shape[0], 1, strides[0], 0};
            }

            return {Shape(shape.begin(), shape.end() - 2),
                    Shape(strides.begin(), strides.end() - 2),
                    shape[rank - 2], shape[rank - 1],
                    strides[rank - 2], strides[rank - 1]};
        }

        class MatMulOp final : public Op
        {
            public:
                std::vector<TensorSpec> infer(std::span<const TensorSpec> inputs,
                                              const Attributes&) const override
                {
                    expect_input_count("MatMul", inputs.size(), 2);
                    const TensorSpec& a = inputs[0];
                    const TensorSpec& b = inputs[1];
                    expect_dtype("MatMul", b.dtype, a.dtype);

                    if(a.shape.empty() || b.shape.empty())
                    {
                        throw std::invalid_argument("MatMul: inputs must have rank >= 1");
                    }

                    // Strides do not matter for shape inference; pass the shape as a stand-in.
                    const MatmulOperand oa = as_operand(a.shape, a.shape, true);
                    const MatmulOperand ob = as_operand(b.shape, b.shape, false);
                    if(oa.cols != ob.rows)
                    {
                        throw std::invalid_argument("MatMul: inner dimensions differ: " +
                                                    format_shape(a.shape) + " x " + format_shape(b.shape));
                    }

                    Shape out = broadcast_shapes(oa.batch_shape, ob.batch_shape);
                    if(a.shape.size() > 1)
                    {
                        out.push_back(oa.rows);
                    }
                    if(b.shape.size() > 1)
                    {
                        out.push_back(ob.cols);
                    }
                    return {TensorSpec(std::move(out), a.dtype)};
                }

                std::vector<Tensor> run(std::span<const Tensor> inputs,
                                        const Attributes& attrs) const override
                {
                    expect_input_count("MatMul", inputs.size(), 2);
                    const TensorSpec specs[] = {spec_of(inputs[0]), spec_of(inputs[1])};
                    const TensorSpec out_spec = infer(specs, attrs).front();

                    Tensor out = Tensor::empty(out_spec.shape, out_spec.dtype);
                    switch(out_spec.dtype)
                    {
                        case DType::Float32:
                            compute<float>(inputs[0], inputs[1], out);
                            break;
                        case DType::Int64:
                            compute<std::int64_t>(inputs[0], inputs[1], out);
                            break;
                    }
                    return {out};
                }

            private:
                template <typename T>
                static void compute(const Tensor& a, const Tensor& b, Tensor& out)
                {
                    const MatmulOperand oa = as_operand(a.shape(), a.strides(), true);
                    const MatmulOperand ob = as_operand(b.shape(), b.strides(), false);
                    const std::int64_t m = oa.rows;
                    const std::int64_t k = oa.cols;
                    const std::int64_t n = ob.cols;

                    // Walk the broadcast batch dims with the same odometer as the
                    // element-wise kernels; each step multiplies one pair of matrices.
                    const Shape batch = broadcast_shapes(oa.batch_shape, ob.batch_shape);
                    const Shape sa = broadcast_strides(oa.batch_shape, oa.batch_strides, batch);
                    const Shape sb = broadcast_strides(ob.batch_shape, ob.batch_strides, batch);
                    const std::int64_t batch_count = shape_numel(batch);

                    StridedMatrix<T> ma{a.data<T>(), 0, oa.row_stride, oa.col_stride};
                    StridedMatrix<T> mb{b.data<T>(), 0, ob.row_stride, ob.col_stride};
                    T* po = out.data<T>();

                    Shape index(batch.size(), 0);
                    for(std::int64_t bi = 0; bi < batch_count; bi++)
                    {
                        matmul_2d(ma, mb, po + bi * m * n, m, k, n);

                        for(std::size_t d = batch.size(); d-- > 0;)
                        {
                            index[d]++;
                            ma.offset += sa[d];
                            mb.offset += sb[d];
                            if(index[d] < batch[d])
                            {
                                break;
                            }
                            ma.offset -= sa[d] * batch[d];
                            mb.offset -= sb[d] * batch[d];
                            index[d] = 0;
                        }
                    }
                }
        };

        // Y = alpha * A' * B' + beta * C, where A' = transA ? A^T : A (same for B).
        // A and B are 2-D; the optional C broadcasts to {M, N}. float32 only.
        class GemmOp final : public Op
        {
            public:
                std::vector<TensorSpec> infer(std::span<const TensorSpec> inputs,
                                              const Attributes& attrs) const override
                {
                    if(inputs.size() != 2 && inputs.size() != 3)
                    {
                        throw std::invalid_argument("Gemm: expected 2 or 3 inputs, got " +
                                                    std::to_string(inputs.size()));
                    }
                    for(const TensorSpec& in : inputs)
                    {
                        expect_dtype("Gemm", in.dtype, DType::Float32);
                    }

                    const Shape& a = inputs[0].shape;
                    const Shape& b = inputs[1].shape;
                    if(a.size() != 2 || b.size() != 2)
                    {
                        throw std::invalid_argument("Gemm: A and B must be 2-D, got " +
                                                    format_shape(a) + " and " + format_shape(b));
                    }

                    const bool trans_a = attrs.get_or<std::int64_t>("transA", 0) != 0;
                    const bool trans_b = attrs.get_or<std::int64_t>("transB", 0) != 0;
                    const std::int64_t m = trans_a ? a[1] : a[0];
                    const std::int64_t k = trans_a ? a[0] : a[1];
                    const std::int64_t k_b = trans_b ? b[1] : b[0];
                    const std::int64_t n = trans_b ? b[0] : b[1];
                    if(k != k_b)
                    {
                        throw std::invalid_argument("Gemm: inner dimensions differ: " +
                                                    format_shape(a) + " x " + format_shape(b));
                    }

                    // C must broadcast to {M, N} without growing it (unidirectional).
                    const Shape out{m, n};
                    if(inputs.size() == 3 && broadcast_shapes(inputs[2].shape, out) != out)
                    {
                        throw std::invalid_argument("Gemm: C " + format_shape(inputs[2].shape) +
                                                    " cannot broadcast to " + format_shape(out));
                    }
                    return {TensorSpec(out, DType::Float32)};
                }

                std::vector<Tensor> run(std::span<const Tensor> inputs,
                                        const Attributes& attrs) const override
                {
                    std::vector<TensorSpec> specs;
                    for(const Tensor& in : inputs)
                    {
                        specs.push_back(spec_of(in));
                    }
                    const TensorSpec out_spec = infer(specs, attrs).front();
                    const std::int64_t m = out_spec.shape[0];
                    const std::int64_t n = out_spec.shape[1];

                    // A transpose is only a stride swap, so transA/transB cost no copy.
                    const bool trans_a = attrs.get_or<std::int64_t>("transA", 0) != 0;
                    const bool trans_b = attrs.get_or<std::int64_t>("transB", 0) != 0;
                    const Tensor a = trans_a ? inputs[0].transpose({0, 1}) : inputs[0];
                    const Tensor b = trans_b ? inputs[1].transpose({0, 1}) : inputs[1];
                    const std::int64_t k = a.shape()[1];

                    Tensor out = Tensor::empty(out_spec.shape, DType::Float32);
                    float* po = out.data<float>();
                    matmul_2d(StridedMatrix<float>{a.data<float>(), 0, a.strides()[0], a.strides()[1]},
                              StridedMatrix<float>{b.data<float>(), 0, b.strides()[0], b.strides()[1]},
                              po, m, k, n);

                    const float alpha = attrs.get_or<float>("alpha", 1.0f);
                    const float beta = attrs.get_or<float>("beta", 1.0f);

                    if(inputs.size() == 3)
                    {
                        const Tensor& c = inputs[2];
                        const Shape sc = broadcast_strides(c.shape(), c.strides(), out_spec.shape);
                        const StridedMatrix<float> mc{c.data<float>(), 0, sc[0], sc[1]};
                        for(std::int64_t i = 0; i < m; i++)
                        {
                            for(std::int64_t j = 0; j < n; j++)
                            {
                                po[i * n + j] = alpha * po[i * n + j] + beta * mc.at(i, j);
                            }
                        }
                    }
                    else if(alpha != 1.0f)
                    {
                        for(std::int64_t i = 0; i < m * n; i++)
                        {
                            po[i] *= alpha;
                        }
                    }
                    return {out};
                }
        };
    }

    void register_matmul_ops(OpRegistry& registry)
    {
        registry.add("MatMul", std::make_unique<MatMulOp>());
        registry.add("Gemm", std::make_unique<GemmOp>());
    }
}
