#include "cvxbiclustr/difference_operator.hpp"

#include <cstdint>
#include <limits>
#include <utility>

namespace cvxbiclustr {
namespace {

/// Builds A row by row: every row holds +1 at the `from` entry and -1 at the `to` entry.
CsrMatrix build_difference_matrix(const BiclusterProblem& problem) {
    const index_t p = problem.n_rows();
    const index_t n = problem.n_cols();
    const auto& col_edges = problem.col_graph().edges();
    const auto& row_edges = problem.row_graph().edges();
    const auto n_col_edges = static_cast<index_t>(col_edges.size());
    const auto n_row_edges = static_cast<index_t>(row_edges.size());

    // Block lengths and strides are handed to BLAS from inside OpenMP regions, where an
    // exception cannot propagate: make sure they fit in a 32-bit BLAS integer up front.
    constexpr auto int_max = static_cast<index_t>(std::numeric_limits<std::int32_t>::max());
    detail::require(p <= int_max && n <= int_max && n_row_edges <= int_max,
                    "DifferenceOperator: problem dimensions exceed the BLAS integer range");

    const index_t m = n_col_edges * p + n_row_edges * n;
    std::vector<index_t> indptr(static_cast<std::size_t>(m) + 1);
    std::vector<index_t> indices(static_cast<std::size_t>(2 * m));
    std::vector<double> values(static_cast<std::size_t>(2 * m));
    for (index_t r = 0; r <= m; ++r) {
        indptr[r] = 2 * r;
    }
    auto set_row = [&](index_t r, index_t plus, index_t minus) {
        indices[2 * r] = plus;
        values[2 * r] = 1.0;
        indices[2 * r + 1] = minus;
        values[2 * r + 1] = -1.0;
    };

    for (index_t k = 0; k < n_col_edges; ++k) {
        for (index_t i = 0; i < p; ++i) {
            set_row(k * p + i, col_edges[k].from * p + i, col_edges[k].to * p + i);
        }
    }
    const index_t offset = n_col_edges * p;
    for (index_t j = 0; j < n; ++j) {
        for (index_t k = 0; k < n_row_edges; ++k) {
            set_row(offset + j * n_row_edges + k, j * p + row_edges[k].from, j * p + row_edges[k].to);
        }
    }
    return CsrMatrix(m, p * n, std::move(indptr), std::move(indices), std::move(values));
}

}  // namespace

DifferenceOperator::DifferenceOperator(const BiclusterProblem& problem)
    : n_rows_(problem.n_rows()),
      n_cols_(problem.n_cols()),
      n_col_edges_(problem.col_graph().num_edges()),
      n_row_edges_(problem.row_graph().num_edges()),
      a_(build_difference_matrix(problem)),
      at_(a_.transpose()) {}

DifferenceOperator::Block DifferenceOperator::block(index_t k) const noexcept {
    if (k < n_col_edges_) {
        return Block{k * n_rows_, n_rows_, 1};
    }
    return Block{n_col_edges_ * n_rows_ + (k - n_col_edges_), n_cols_, n_row_edges_};
}

void DifferenceOperator::apply(double alpha, const std::vector<double>& u, double beta, std::vector<double>& out,
                               int num_threads) const {
    a_.multiply(alpha, u, beta, out, num_threads);
}

void DifferenceOperator::apply_transpose(double alpha, const std::vector<double>& lambda, double beta,
                                         std::vector<double>& out, int num_threads) const {
    at_.multiply(alpha, lambda, beta, out, num_threads);
}

}  // namespace cvxbiclustr
