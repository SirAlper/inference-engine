#include "tensor/tensor.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>
#include <cstring>
#include <vector>

namespace engine
{
    namespace
    {
        std::vector<int64_t> strides_helper(const std::vector<int64_t>& shape)
        {
            std::vector<int64_t> strides;

            strides.resize(shape.size());

            std::int64_t running = 1;

            std::int64_t rank = static_cast<std::int64_t>(shape.size());

            for(std::int64_t i = rank - 1;  0 <= i; i--)
            {
                strides[i] = running;
                running *= std::max(shape[i], std::int64_t{1});
            }

            return strides;
        }

        std::int64_t numel_helper(const std::vector<std::int64_t>& shape)
        {
            std::int64_t numel = 1;
            
            
            for(auto dim : shape)
            {
                if(dim < 0)
                {
                    throw std::invalid_argument("shape cannot be negative");    
                }
                numel *= dim;
            } 
            
            return numel;
        }
        
    }

    Tensor::Tensor(std::vector<std::int64_t> shape, DType dtype) : shape_(std::move(shape)), dtype_(dtype)
    {

        

        numel_ = numel_helper(shape_);

        strides_ = strides_helper(shape_);

        storage_ = std::make_shared<Storage>(static_cast<std::size_t>(numel_) * dtype_size(dtype_));
        
         
    }

    Tensor::Tensor(std::shared_ptr<Storage> storage,
                   std::vector<std::int64_t> shape,
                   std::vector<std::int64_t> strides,
                   std::int64_t offset,
                   DType dtype) : shape_(std::move(shape)) ,strides_(std::move(strides)), offset_(offset), dtype_(dtype), storage_(std::move(storage)) 
                    {

                        numel_ = numel_helper(shape_);
                    }

    Tensor Tensor::empty(std::vector<std::int64_t> shape, DType dtype)
    {
        return Tensor(std::move(shape), dtype);       
    }

    Tensor Tensor::zeros(std::vector<std::int64_t> shape, DType dtype)
    {
        Tensor t = Tensor::empty(std::move(shape), dtype);

        if(t.nbytes() > 0)
        {
            std::memset(t.storage_ -> data(), 0, t.nbytes());
        }
        return t;
    }
    bool Tensor::is_contiguous() const noexcept
    {
        if(Tensor::numel_ == 0 || static_cast<std::int64_t>(shape_.size()) == 0)
        {
            return true;
        }
        std::vector<std::int64_t> expected_strides = strides_helper(Tensor::shape_);

        
        for(std::size_t d = 0; d < strides_.size(); d++)
        {
            if(shape_[d] == 1)
            {
                continue;
            }

            if(strides_[d] != expected_strides[d])
            {
                return false;
            }      

        }
        return true;
    }

    Tensor Tensor::view(std::vector<std::int64_t> new_shape) const
    {
        if(this -> is_contiguous() == false)
        {
            throw std::invalid_argument("tensor is not contiguous");
        }

        if(numel_helper(new_shape) != numel_)
        {
            throw std::invalid_argument("the numel of tensor is invalid");
        }

        std::vector<std::int64_t> new_strides = strides_helper(new_shape);

        return Tensor(storage_, std::move(new_shape), std::move(new_strides), offset_, dtype_);
    }

    Tensor Tensor::reshape(std::vector<std::int64_t> new_shape) const
    {
        std::int64_t negative_index = -1;
        std::int64_t multiple = 1;

        for(std::size_t i = 0; i < new_shape.size(); i++)
        {
            if(new_shape[i] < 0)
            {
                if(new_shape[i] != -1)
                {
                    throw std::invalid_argument("reshape: negative dimension other than -1");
                }
                if(negative_index != -1)
                {
                    throw std::invalid_argument("reshape: only one -1 dimension is allowed");
                }
                negative_index = static_cast<std::int64_t>(i);
            }
            else
            {
                multiple *= new_shape[i];
            }
        }

        if(negative_index != -1)
        {
            if(multiple == 0 || numel_ % multiple != 0)
            {
                throw std::invalid_argument("reshape: cannot infer -1 dimension");
            }
            new_shape[static_cast<std::size_t>(negative_index)] = numel_ / multiple;
        }

        // contiguous() returns *this (shared storage) when no copy is needed,
        // so a contiguous input gives a view and a strided one gives a copy.
        return contiguous().view(std::move(new_shape));
    }

    Tensor Tensor::permute(std::vector<std::int64_t> dims) const
    {
        if(static_cast<std::int64_t>(dims.size()) != rank())
        {
            throw std::invalid_argument("permute: number of dims must equal the tensor rank");
        }

        std::vector<std::int64_t> new_shape(dims.size());
        std::vector<std::int64_t> new_strides(dims.size());
        std::vector<bool> seen(dims.size(), false);

        for(std::size_t i = 0; i < dims.size(); i++)
        {
            const std::int64_t d = dims[i];
            if(d < 0 || d >= rank())
            {
                throw std::out_of_range("permute: dimension index out of range");
            }

            const auto ud = static_cast<std::size_t>(d);
            if(seen[ud])
            {
                throw std::invalid_argument("permute: repeated dimension");
            }
            seen[ud] = true;

            new_shape[i] = shape_[ud];
            new_strides[i] = strides_[ud];
        }

        return Tensor(storage_, std::move(new_shape), std::move(new_strides), offset_, dtype_);
    }

    Tensor Tensor::slice(std::int64_t dim, std::int64_t start, std::int64_t end, std::int64_t step) const
    {
        if(dim < 0 || dim >= rank())
        {
            throw std::out_of_range("slice: dimension index out of range");
        }
        if(step <= 0)
        {
            throw std::invalid_argument("slice: step must be positive");
        }

        const auto ud = static_cast<std::size_t>(dim);
        const std::int64_t size = shape_[ud];

        // Python-style: negative indexes count from the end, then clamp to [0, size].
        auto normalize = [size](std::int64_t index)
        {
            if(index < 0)
            {
                index += size;
            }
            return std::clamp(index, std::int64_t{0}, size);
        };
        start = normalize(start);
        end = normalize(end);

        const std::int64_t length = end > start ? (end - start + step - 1) / step : 0;

        std::vector<std::int64_t> new_shape = shape_;
        std::vector<std::int64_t> new_strides = strides_;
        new_shape[ud] = length;
        new_strides[ud] = strides_[ud] * step;
        const std::int64_t new_offset = offset_ + start * strides_[ud];

        return Tensor(storage_, std::move(new_shape), std::move(new_strides), new_offset, dtype_);
    }

    Tensor Tensor::transpose(std::vector<std::int64_t> indexes) const
    {
        if(indexes.size() != 2)
        {
            throw std::invalid_argument("transpose can take two index parameters");
        }

        std::int64_t idx1 = indexes[0];
        std::int64_t idx2 = indexes[1];

        std::vector<std::int64_t> new_shape = shape_;
        std::vector<std::int64_t> new_strides = strides_;

        if(idx1 < 0 || idx2 < 0)
        {
            throw std::out_of_range("indexes cannot be negative");
        }

        if(idx1 < rank() && idx2 < rank())
        {
            std::swap(new_shape[idx1], new_shape[idx2]);
            std::swap(new_strides[idx1], new_strides[idx2]);
        }
        else
        {
            throw std::out_of_range("transpose: dimension index out of range");
        }

        return Tensor(storage_, std::move(new_shape), std::move(new_strides), offset_, dtype_);
    }

    Tensor Tensor::contiguous() const
    {
        if(is_contiguous())
        {
            return *this;
        }

        Tensor t = Tensor::empty(shape_, dtype_);
        std::vector<std::int64_t> indexes(shape_.size(), 0);
        const std::size_t esize = dtype_size(dtype_);
        for(std::int64_t i = 0; i < numel_; i++)
        {
            std::int64_t src = offset_;
            for(std::int64_t k = 0; k < rank(); k++)
            {
                src += indexes[k] * strides_[k];
            }
            for(std::int64_t d = rank() - 1; d >= 0; d--)
            {
                indexes[d]++;

                if(indexes[d] < shape_[d])
                {
                    break;
                }
                indexes[d] = 0;
            }

            std::memcpy(t.storage_ -> data() + i * esize,
             storage_ -> data() + src * esize, 
             esize);
        }
        return t;
    }
}