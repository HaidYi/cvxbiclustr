#include "cvxbiclustr/problem.hpp"

#include <cmath>
#include <utility>

namespace cvxbiclustr {
namespace {

std::vector<double> unit_multiplicity(index_t n_rows, index_t n_cols) {
    detail::require(n_rows >= 1 && n_cols >= 1, "BiclusterProblem: the data matrix must not be empty");
    return std::vector<double>(static_cast<std::size_t>(n_rows * n_cols), 1.0);
}

}  // namespace

BiclusterProblem::BiclusterProblem(index_t n_rows, index_t n_cols, std::vector<double> data,
                                   WeightedGraph row_graph, WeightedGraph col_graph)
    : BiclusterProblem(n_rows, n_cols, std::move(data), unit_multiplicity(n_rows, n_cols), std::move(row_graph),
                       std::move(col_graph)) {}

BiclusterProblem::BiclusterProblem(index_t n_rows, index_t n_cols, std::vector<double> data,
                                   std::vector<double> multiplicity, WeightedGraph row_graph,
                                   WeightedGraph col_graph)
    : n_rows_(n_rows),
      n_cols_(n_cols),
      data_(std::move(data)),
      multiplicity_(std::move(multiplicity)),
      row_graph_(std::move(row_graph)),
      col_graph_(std::move(col_graph)) {
    detail::require(n_rows_ >= 1 && n_cols_ >= 1, "BiclusterProblem: the data matrix must not be empty");
    detail::require(static_cast<index_t>(data_.size()) == size(),
                    "BiclusterProblem: data must hold n_rows * n_cols values");
    detail::require(multiplicity_.size() == data_.size(),
                    "BiclusterProblem: one multiplicity per data entry is required");
    detail::require(row_graph_.num_vertices() == n_rows_, "BiclusterProblem: the row graph needs one vertex per row");
    detail::require(col_graph_.num_vertices() == n_cols_,
                    "BiclusterProblem: the column graph needs one vertex per column");
    for (const double v : data_) {
        detail::require(std::isfinite(v), "BiclusterProblem: data must be finite (missing values are not supported)");
    }
    for (const double w : multiplicity_) {
        detail::require(std::isfinite(w) && w > 0.0, "BiclusterProblem: multiplicities must be finite and positive");
    }
}

BiclusterProblem BiclusterProblem::compress(const Components& rows, const Components& cols) const {
    detail::require(static_cast<index_t>(rows.labels.size()) == n_rows_,
                    "BiclusterProblem::compress: one row label per row is required");
    detail::require(static_cast<index_t>(cols.labels.size()) == n_cols_,
                    "BiclusterProblem::compress: one column label per column is required");
    for (const index_t r : rows.labels) {
        detail::require(r >= 0 && r < rows.count, "BiclusterProblem::compress: row label out of range");
    }
    for (const index_t c : cols.labels) {
        detail::require(c >= 0 && c < cols.count, "BiclusterProblem::compress: column label out of range");
    }

    const index_t n_rows = rows.count;
    const index_t n_cols = cols.count;
    std::vector<double> data(static_cast<std::size_t>(n_rows * n_cols), 0.0);
    std::vector<double> multiplicity(data.size(), 0.0);

    // Multiplicity-weighted block means, accumulated in column-major order.
    for (index_t j = 0; j < n_cols_; ++j) {
        for (index_t i = 0; i < n_rows_; ++i) {
            const index_t src = j * n_rows_ + i;
            const index_t dst = cols.labels[j] * n_rows + rows.labels[i];
            data[dst] += data_[src] * multiplicity_[src];
            multiplicity[dst] += multiplicity_[src];
        }
    }
    for (std::size_t k = 0; k < data.size(); ++k) {
        data[k] /= multiplicity[k];
    }

    return BiclusterProblem(n_rows, n_cols, std::move(data), std::move(multiplicity),
                            row_graph_.contract(rows.labels, n_rows), col_graph_.contract(cols.labels, n_cols));
}

}  // namespace cvxbiclustr
