#include "ops/elementwise.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include "ops/broadcast.hpp"
#include "ops/registry.hpp"

namespace engine
{
    namespace
    {
        struct AddFn
        {
            template <typename T>
            T operator()(T a, T b) const { return a + b; }
        };

        struct SubFn
        {
            template <typename T>
            T operator()(T a, T b) const { return a - b; }
        };

        struct MulFn
        {
            template <typename T>
            T operator()(T a, T b) const { return a * b; }
        };

        struct DivFn
        {
            template <typename T>
            T operator()(T a, T b) const
            {
                // Float division by zero gives inf/nan by IEEE 754; integer division by zero is UB.
                if constexpr (std::is_integral_v<T>)
                {
                    if(b == 0)
                    {
                        throw std::domain_error("Div: integer division by zero");
                    }
                }
                return a / b;
            }
        };

        struct ReluFn
        {
            template <typename T>
            T operator()(T x) const { return x > T{0} ? x : T{0}; }
        };

        // Walks every index of `shape` in row-major order. The offsets into a and b
        // are updated incrementally, like an odometer: when dim d steps forward the
        // offset grows by stride[d]; when it wraps to 0 the offset drops by
        // stride[d] * shape[d]. A stride of 0 (broadcast dim) keeps rereading the same element.
        template <typename T, typename F>
        void binary_kernel(const Tensor& a, const Tensor& b, Tensor& out, F fn)
        {
            const std::vector<std::int64_t>& shape = out.shape();
            const std::vector<std::int64_t> sa = broadcast_strides(a.shape(), a.strides(), shape);
            const std::vector<std::int64_t> sb = broadcast_strides(b.shape(), b.strides(), shape);

            const T* pa = a.data<T>();
            const T* pb = b.data<T>();
            T* po = out.data<T>();

            std::vector<std::int64_t> index(shape.size(), 0);
            std::int64_t oa = 0;
            std::int64_t ob = 0;

            for(std::int64_t i = 0; i < out.numel(); i++)
            {
                po[i] = fn(pa[oa], pb[ob]);

                for(std::size_t d = shape.size(); d-- > 0;)
                {
                    index[d]++;
                    oa += sa[d];
                    ob += sb[d];
                    if(index[d] < shape[d])
                    {
                        break;
                    }
                    oa -= sa[d] * shape[d];
                    ob -= sb[d] * shape[d];
                    index[d] = 0;
                }
            }
        }

        template <typename T, typename F>
        void unary_kernel(const Tensor& x, Tensor& out, F fn)
        {
            const std::vector<std::int64_t>& shape = x.shape();
            const std::vector<std::int64_t>& sx = x.strides();

            const T* px = x.data<T>();
            T* po = out.data<T>();

            std::vector<std::int64_t> index(shape.size(), 0);
            std::int64_t ox = 0;

            for(std::int64_t i = 0; i < out.numel(); i++)
            {
                po[i] = fn(px[ox]);

                for(std::size_t d = shape.size(); d-- > 0;)
                {
                    index[d]++;
                    ox += sx[d];
                    if(index[d] < shape[d])
                    {
                        break;
                    }
                    ox -= sx[d] * shape[d];
                    index[d] = 0;
                }
            }
        }

        template <typename F>
        class BinaryOp final : public Op
        {
            public:
                explicit BinaryOp(std::string name) : name_(std::move(name)) {}

                std::vector<TensorSpec> infer(std::span<const TensorSpec> inputs,
                                              const Attributes&) const override
                {
                    expect_input_count(name_, inputs.size(), 2);
                    if(inputs[0].dtype != inputs[1].dtype)
                    {
                        throw std::invalid_argument(name_ + ": input dtypes differ (" +
                                                    std::string(dtype_name(inputs[0].dtype)) + " vs " +
                                                    std::string(dtype_name(inputs[1].dtype)) + ")");
                    }
                    return {TensorSpec{broadcast_shapes(inputs[0].shape, inputs[1].shape), inputs[0].dtype}};
                }

                std::vector<Tensor> run(std::span<const Tensor> inputs,
                                        const Attributes& attrs) const override
                {
                    expect_input_count(name_, inputs.size(), 2);
                    const TensorSpec specs[] = {spec_of(inputs[0]), spec_of(inputs[1])};
                    const TensorSpec out_spec = infer(specs, attrs).front();

                    Tensor out = Tensor::empty(out_spec.shape, out_spec.dtype);
                    switch(out_spec.dtype)
                    {
                        case DType::Float32:
                            binary_kernel<float>(inputs[0], inputs[1], out, F{});
                            break;
                        case DType::Int64:
                            binary_kernel<std::int64_t>(inputs[0], inputs[1], out, F{});
                            break;
                    }
                    return {out};
                }

            private:
                std::string name_;
        };

        template <typename F>
        class UnaryOp final : public Op
        {
            public:
                explicit UnaryOp(std::string name) : name_(std::move(name)) {}

                std::vector<TensorSpec> infer(std::span<const TensorSpec> inputs,
                                              const Attributes&) const override
                {
                    expect_input_count(name_, inputs.size(), 1);
                    return {inputs[0]};
                }

                std::vector<Tensor> run(std::span<const Tensor> inputs,
                                        const Attributes&) const override
                {
                    expect_input_count(name_, inputs.size(), 1);
                    const Tensor& x = inputs[0];

                    Tensor out = Tensor::empty(x.shape(), x.dtype());
                    switch(x.dtype())
                    {
                        case DType::Float32:
                            unary_kernel<float>(x, out, F{});
                            break;
                        case DType::Int64:
                            unary_kernel<std::int64_t>(x, out, F{});
                            break;
                    }
                    return {out};
                }

            private:
                std::string name_;
        };

        template <typename F>
        void add_binary(OpRegistry& registry, const char* name)
        {
            registry.add(name, std::make_unique<BinaryOp<F>>(name));
        }
    }

    void register_elementwise_ops(OpRegistry& registry)
    {
        add_binary<AddFn>(registry, "Add");
        add_binary<SubFn>(registry, "Sub");
        add_binary<MulFn>(registry, "Mul");
        add_binary<DivFn>(registry, "Div");
        registry.add("Relu", std::make_unique<UnaryOp<ReluFn>>("Relu"));
    }
}
