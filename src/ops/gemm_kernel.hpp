#pragma once

// Internal to ops/: the naive matrix-multiply kernel shared by MatMul, Gemm and
// Conv (through im2col). Not part of the engine's public API.

#include <cstdint>

namespace engine::detail
{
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
}
