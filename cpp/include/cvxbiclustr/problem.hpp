#pragma once

#include <vector>

#include "cvxbiclustr/graph.hpp"
#include "cvxbiclustr/types.hpp"

namespace cvxbiclustr {

/// One instance of the (weighted) convex biclustering problem
///
///     minimize_U  1/2 sum_ij D_ij (X_ij - U_ij)^2
///               + gamma * sum_{(k,l) in E_col} w_kl ||U[:,k] - U[:,l]||_2
///               + gamma * sum_{(i,j) in E_row} w_ij ||U[i,:] - U[j,:]||_2
///
/// X is an n_rows x n_cols matrix stored in column-major order. The multiplicities D are 1
/// for the original problem; after compression an entry stands for a block of fused
/// entries and D counts them, which keeps the compressed problem equivalent to the full one.
class BiclusterProblem {
public:
    /// The uncompressed problem (all multiplicities equal to one).
    BiclusterProblem(index_t n_rows, index_t n_cols, std::vector<double> data, WeightedGraph row_graph,
                     WeightedGraph col_graph);

    /// A problem with explicit (positive) multiplicities.
    BiclusterProblem(index_t n_rows, index_t n_cols, std::vector<double> data, std::vector<double> multiplicity,
                     WeightedGraph row_graph, WeightedGraph col_graph);

    [[nodiscard]] index_t n_rows() const noexcept { return n_rows_; }
    [[nodiscard]] index_t n_cols() const noexcept { return n_cols_; }
    [[nodiscard]] index_t size() const noexcept { return n_rows_ * n_cols_; }

    [[nodiscard]] const std::vector<double>& data() const noexcept { return data_; }
    [[nodiscard]] const std::vector<double>& multiplicity() const noexcept { return multiplicity_; }
    [[nodiscard]] const WeightedGraph& row_graph() const noexcept { return row_graph_; }
    [[nodiscard]] const WeightedGraph& col_graph() const noexcept { return col_graph_; }

    /// Collapses fused rows and columns into single entries (COBRAC compression).
    ///
    /// Entry (r, c) of the result is the multiplicity-weighted mean of the entries whose
    /// row is in row cluster r and column in column cluster c; the graphs are contracted
    /// accordingly (see WeightedGraph::contract).
    [[nodiscard]] BiclusterProblem compress(const Components& rows, const Components& cols) const;

private:
    index_t n_rows_;
    index_t n_cols_;
    std::vector<double> data_;
    std::vector<double> multiplicity_;
    WeightedGraph row_graph_;
    WeightedGraph col_graph_;
};

}  // namespace cvxbiclustr
