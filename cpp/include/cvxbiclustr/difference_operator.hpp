#pragma once

#include <vector>

#include "cvxbiclustr/problem.hpp"
#include "cvxbiclustr/sparse_matrix.hpp"
#include "cvxbiclustr/types.hpp"

namespace cvxbiclustr {

/// The linear map A taking U to the stacked edge differences penalized by the problem.
///
/// The range (dual) space is split into one block per edge, laid out exactly as in
/// cvxclustr 0.3 (p = n_rows, n = n_cols):
///   * column edge k < E_col owns the contiguous block [k p, (k+1) p) holding U[:,from] - U[:,to];
///   * row edge k owns the n entries E_col p + k + j E_row (j < n) holding U[from,:] - U[to,:].
///
/// Both A and A^T are stored in CSR format so that both products are row-parallel.
class DifferenceOperator {
public:
    /// A strided view of one edge block of a range-space vector.
    struct Block {
        index_t offset;
        index_t length;
        index_t stride;
    };

    explicit DifferenceOperator(const BiclusterProblem& problem);

    /// Size of U (n_rows * n_cols).
    [[nodiscard]] index_t domain_size() const noexcept { return a_.cols(); }
    /// Size of the dual variable (E_col * n_rows + E_row * n_cols).
    [[nodiscard]] index_t range_size() const noexcept { return a_.rows(); }

    /// Number of edge blocks: the column edges come first, then the row edges.
    [[nodiscard]] index_t num_blocks() const noexcept { return n_col_edges_ + n_row_edges_; }
    [[nodiscard]] index_t num_col_blocks() const noexcept { return n_col_edges_; }
    [[nodiscard]] Block block(index_t k) const noexcept;

    /// out <- alpha * A u + beta * out
    void apply(double alpha, const std::vector<double>& u, double beta, std::vector<double>& out,
               int num_threads = 1) const;

    /// out <- alpha * A^T lambda + beta * out
    void apply_transpose(double alpha, const std::vector<double>& lambda, double beta, std::vector<double>& out,
                         int num_threads = 1) const;

private:
    index_t n_rows_;
    index_t n_cols_;
    index_t n_col_edges_;
    index_t n_row_edges_;
    CsrMatrix a_;
    CsrMatrix at_;
};

}  // namespace cvxbiclustr
