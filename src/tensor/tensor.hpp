#pragma once

#include <cstdint>
#include <cstddef>
#include <vector>
#include <memory>
#include <stdexcept>
#include <string>
#include <algorithm>
#include <utility>

#include "dtype.hpp"
#include "storage.hpp"

namespace engine
{
    class Tensor
    {
        public:
            explicit Tensor(std::vector<std::int64_t> shape, DType dtype);

            static Tensor empty(std::vector<std::int64_t> shape, DType dtype);
            static Tensor zeros(std::vector<std::int64_t> shape, DType dtype);
            Tensor view(std::vector<std::int64_t> new_shape) const;
            Tensor reshape(std::vector<std::int64_t> new_shape) const;
            Tensor transpose(std::vector<std::int64_t> indexes) const;
            Tensor permute(std::vector<std::int64_t> dims) const;
            Tensor slice(std::int64_t dim, std::int64_t start, std::int64_t end, std::int64_t step = 1) const;
            Tensor contiguous() const;

            const std::vector<std::int64_t>& shape()   const noexcept { return shape_; }
            const std::vector<std::int64_t>& strides() const noexcept { return strides_; }
            DType                            dtype()   const noexcept { return dtype_; }
            std::int64_t                     rank()    const noexcept { return static_cast<std::int64_t>(shape_.size()); }
            std::int64_t                     numel()   const noexcept { return numel_; }
            std::int64_t                     offset()  const noexcept { return offset_; }
            std::size_t                      nbytes()  const noexcept { return static_cast<std::size_t>(numel_) * dtype_size(dtype_); }
            bool                             is_contiguous() const noexcept;

            template <typename V>
            static Tensor from_vector(const std::vector<V>& values, std::vector<std::int64_t> shape)
            {
                Tensor t = empty(std::move(shape), dtype_of_v<V>);

                if(values.size() != static_cast<std::size_t>(t.numel()))
                {
                    throw std::invalid_argument("invalid argument of from_vector");
                }

                V* dst= t.data<V>();

                std::copy(values.begin(), values.end(), dst);

                return t;
            }

            template <typename U>
            U* data() 
            {
                if(dtype_of_v<U> != dtype_)
                {
                    throw std::invalid_argument("invalid argument of dtype");
                }

                std::byte* raw = storage_->data();
                U* typed = reinterpret_cast<U*>(raw);

                return typed + offset_;
                

            }

            template <typename U>
            const U* data() const 
            {
                if(dtype_of_v<U> != dtype_)
                {
                    throw std::invalid_argument("invalid argument of dtype");
                }
                const std::byte* raw = storage_ -> data();
                const U* typed = reinterpret_cast<const U*>(raw);

                return typed + offset_;

            }

        private:
            Tensor(std::shared_ptr<Storage> storage,
                   std::vector<std::int64_t> shape,
                   std::vector<std::int64_t> strides,
                   std::int64_t offset,
                   DType dtype);
            
            std::vector<std::int64_t> shape_;
            std::vector<std::int64_t> strides_;
            std::int64_t offset_ = 0;
            std::int64_t numel_ = 0;
            DType dtype_;
            std::shared_ptr<Storage> storage_;
    };
}