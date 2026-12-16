#include "ops/broadcast.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>

#include "ops/op.hpp"

namespace engine
{
    std::vector<std::int64_t> broadcast_shapes(const std::vector<std::int64_t>& a,
                                               const std::vector<std::int64_t>& b)
    {
        const std::size_t rank = std::max(a.size(), b.size());
        std::vector<std::int64_t> out(rank);

        // i counts from the right: i = 0 is the last dim of every shape.
        for(std::size_t i = 0; i < rank; i++)
        {
            const std::int64_t da = i < a.size() ? a[a.size() - 1 - i] : 1;
            const std::int64_t db = i < b.size() ? b[b.size() - 1 - i] : 1;

            if(da != db && da != 1 && db != 1)
            {
                throw std::invalid_argument("cannot broadcast shapes " + format_shape(a) +
                                            " and " + format_shape(b));
            }
            out[rank - 1 - i] = da == 1 ? db : da;
        }
        return out;
    }

    std::vector<std::int64_t> broadcast_strides(const std::vector<std::int64_t>& shape,
                                                const std::vector<std::int64_t>& strides,
                                                const std::vector<std::int64_t>& out_shape)
    {
        if(shape.size() > out_shape.size())
        {
            throw std::invalid_argument("cannot broadcast " + format_shape(shape) +
                                        " to lower-rank " + format_shape(out_shape));
        }

        // Leading dims that shape does not have stay at stride 0.
        std::vector<std::int64_t> out(out_shape.size(), 0);
        const std::size_t lead = out_shape.size() - shape.size();

        for(std::size_t i = 0; i < shape.size(); i++)
        {
            const std::int64_t target = out_shape[lead + i];
            if(shape[i] == target)
            {
                // A size-1 dim never moves, so its stride does not matter; 0 keeps it uniform.
                out[lead + i] = shape[i] == 1 ? 0 : strides[i];
            }
            else if(shape[i] == 1)
            {
                out[lead + i] = 0;
            }
            else
            {
                throw std::invalid_argument("cannot broadcast " + format_shape(shape) +
                                            " to " + format_shape(out_shape));
            }
        }
        return out;
    }
}
