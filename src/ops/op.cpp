#include "ops/op.hpp"

#include <stdexcept>

namespace engine
{
    std::string format_shape(const std::vector<std::int64_t>& shape)
    {
        std::string text = "{";
        for(std::size_t i = 0; i < shape.size(); i++)
        {
            if(i > 0)
            {
                text += ", ";
            }
            text += std::to_string(shape[i]);
        }
        text += "}";
        return text;
    }

    std::int64_t shape_numel(std::span<const std::int64_t> shape)
    {
        std::int64_t numel = 1;
        for(std::int64_t dim : shape)
        {
            numel *= dim;
        }
        return numel;
    }

    void expect_input_count(std::string_view op, std::size_t got, std::size_t expected)
    {
        if(got != expected)
        {
            throw std::invalid_argument(std::string(op) + ": expected " + std::to_string(expected) +
                                        " inputs, got " + std::to_string(got));
        }
    }

    void expect_dtype(std::string_view op, DType got, DType expected)
    {
        if(got != expected)
        {
            throw std::invalid_argument(std::string(op) + ": expected dtype " +
                                        std::string(dtype_name(expected)) + ", got " +
                                        std::string(dtype_name(got)));
        }
    }

    std::int64_t normalize_axis(std::string_view op, std::int64_t axis, std::int64_t rank)
    {
        if(axis < -rank || axis >= rank)
        {
            throw std::invalid_argument(std::string(op) + ": axis " + std::to_string(axis) +
                                        " is out of range for rank " + std::to_string(rank));
        }
        return axis < 0 ? axis + rank : axis;
    }
}
