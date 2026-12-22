#pragma once

#include <vector>

#include "cvxbiclustr/types.hpp"

namespace cvxbiclustr {

/// Sparse matrix in compressed sparse row (CSR) format with value semantics.
///
/// All storage is owned by std::vector members, so copying, moving and destruction are
/// handled automatically (rule of zero) -- this replaces the manual malloc/free
/// management of `sp_matrix` in cvxclustr 0.3.
class CsrMatrix {
public:
    /// An empty 0 x 0 matrix.
    CsrMatrix() = default;

    /// Takes ownership of the CSR arrays after validating their consistency.
    CsrMatrix(index_t rows, index_t cols, std::vector<index_t> indptr, std::vector<index_t> indices,
              std::vector<double> values);

    [[nodiscard]] index_t rows() const noexcept { return rows_; }
    [[nodiscard]] index_t cols() const noexcept { return cols_; }
    [[nodiscard]] index_t nnz() const noexcept { return static_cast<index_t>(values_.size()); }

    [[nodiscard]] const std::vector<index_t>& indptr() const noexcept { return indptr_; }
    [[nodiscard]] const std::vector<index_t>& indices() const noexcept { return indices_; }
    [[nodiscard]] const std::vector<double>& values() const noexcept { return values_; }

    /// y <- alpha * A x + beta * y.
    ///
    /// Rows are processed in parallel, and each row is accumulated sequentially in storage
    /// order, so the result does not depend on the number of threads.
    void multiply(double alpha, const std::vector<double>& x, double beta, std::vector<double>& y,
                  int num_threads = 1) const;

    /// Returns A^T in CSR format; the column indices of every row of the result are sorted.
    [[nodiscard]] CsrMatrix transpose() const;

private:
    index_t rows_ = 0;
    index_t cols_ = 0;
    std::vector<index_t> indptr_{0};
    std::vector<index_t> indices_;
    std::vector<double> values_;
};

}  // namespace cvxbiclustr
