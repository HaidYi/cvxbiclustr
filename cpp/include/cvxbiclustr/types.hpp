#pragma once

#include <cstdint>
#include <stdexcept>

namespace cvxbiclustr {

/// Signed integer type used for all sizes, offsets and indices.
///
/// It is 64 bits wide so that the sparse operators of large problems, whose number of
/// non-zeros is 2 * (E_col * n_rows + E_row * n_cols), cannot overflow.
using index_t = std::int64_t;

namespace detail {

/// Throws std::invalid_argument(message) unless `condition` holds.
/// Used to validate arguments at the public API boundary.
inline void require(bool condition, const char* message) {
    if (!condition) {
        throw std::invalid_argument(message);
    }
}

}  // namespace detail
}  // namespace cvxbiclustr
