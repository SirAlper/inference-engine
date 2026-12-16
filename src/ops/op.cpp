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

    void expect_input_count(std::string_view op, std::size_t got, std::size_t expected)
    {
        if(got != expected)
        {
            throw std::invalid_argument(std::string(op) + ": expected " + std::to_string(expected) +
                                        " inputs, got " + std::to_string(got));
        }
    }
}
