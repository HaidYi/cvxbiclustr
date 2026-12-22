#include "cvxbiclustr/sparse_matrix.hpp"

#include <cassert>
#include <numeric>
#include <utility>

namespace cvxbiclustr {

CsrMatrix::CsrMatrix(index_t rows, index_t cols, std::vector<index_t> indptr, std::vector<index_t> indices,
                     std::vector<double> values)
    : rows_(rows), cols_(cols), indptr_(std::move(indptr)), indices_(std::move(indices)), values_(std::move(values)) {
    detail::require(rows_ >= 0 && cols_ >= 0, "CsrMatrix: negative dimension");
    detail::require(static_cast<index_t>(indptr_.size()) == rows_ + 1, "CsrMatrix: indptr must have rows + 1 entries");
    detail::require(indices_.size() == values_.size(), "CsrMatrix: indices and values differ in length");
    detail::require(indptr_.front() == 0 && indptr_.back() == nnz(), "CsrMatrix: indptr must span [0, nnz]");
    for (index_t i = 0; i < rows_; ++i) {
        detail::require(indptr_[i] <= indptr_[i + 1], "CsrMatrix: indptr must be non-decreasing");
    }
    for (const index_t j : indices_) {
        detail::require(j >= 0 && j < cols_, "CsrMatrix: column index out of range");
    }
}

void CsrMatrix::multiply(double alpha, const std::vector<double>& x, double beta, std::vector<double>& y,
                         int num_threads) const {
    assert(static_cast<index_t>(x.size()) == cols_);
    assert(static_cast<index_t>(y.size()) == rows_);

    const index_t* const ptr = indptr_.data();
    const index_t* const idx = indices_.data();
    const double* const val = values_.data();
    const double* const xp = x.data();
    double* const yp = y.data();
    const index_t n = rows_;
    (void)num_threads;  // unused without OpenMP

#pragma omp parallel for num_threads(num_threads) schedule(static)
    for (index_t i = 0; i < n; ++i) {
        double acc = (beta == 0.0) ? 0.0 : (beta == 1.0 ? yp[i] : beta * yp[i]);
        if (alpha != 0.0) {
            for (index_t k = ptr[i]; k < ptr[i + 1]; ++k) {
                acc += alpha * val[k] * xp[idx[k]];
            }
        }
        yp[i] = acc;
    }
}

CsrMatrix CsrMatrix::transpose() const {
    // Counting sort of the entries by column. Rows are visited in increasing order, so the
    // column indices within each row of the transpose come out sorted.
    std::vector<index_t> t_indptr(static_cast<std::size_t>(cols_) + 1, 0);
    for (const index_t j : indices_) {
        ++t_indptr[j + 1];
    }
    std::partial_sum(t_indptr.begin(), t_indptr.end(), t_indptr.begin());

    std::vector<index_t> next(t_indptr.begin(), t_indptr.end() - 1);
    std::vector<index_t> t_indices(indices_.size());
    std::vector<double> t_values(values_.size());
    for (index_t i = 0; i < rows_; ++i) {
        for (index_t k = indptr_[i]; k < indptr_[i + 1]; ++k) {
            const index_t dst = next[indices_[k]]++;
            t_indices[dst] = i;
            t_values[dst] = values_[k];
        }
    }
    return CsrMatrix(cols_, rows_, std::move(t_indptr), std::move(t_indices), std::move(t_values));
}

}  // namespace cvxbiclustr
