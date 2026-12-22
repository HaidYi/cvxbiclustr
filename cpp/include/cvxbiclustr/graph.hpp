#pragma once

#include <cstdint>
#include <vector>

#include "cvxbiclustr/types.hpp"

namespace cvxbiclustr {

/// An ordered pair of vertices.
struct Edge {
    index_t from = 0;
    index_t to = 0;

    friend bool operator==(const Edge& a, const Edge& b) noexcept { return a.from == b.from && a.to == b.to; }
    friend bool operator!=(const Edge& a, const Edge& b) noexcept { return !(a == b); }
};

/// Weighted graph over the rows (or the columns) of the data matrix, stored as an edge list.
///
/// Every stored edge (i, j) adds the term  w_ij * ||u_i - u_j||_2  to the fusion penalty.
/// Edges are *not* de-duplicated: a symmetric weight matrix passed as a full edge list
/// contributes both (i, j) and (j, i), which is the convention of cvxclustr 0.3.
class WeightedGraph {
public:
    WeightedGraph() = default;

    /// A graph with `num_vertices` vertices and no edges (no fusion along this dimension).
    explicit WeightedGraph(index_t num_vertices);

    /// Validates that the endpoints are in range, that there are no self loops and that
    /// all weights are finite and non-negative.
    WeightedGraph(index_t num_vertices, std::vector<Edge> edges, std::vector<double> weights);

    [[nodiscard]] index_t num_vertices() const noexcept { return num_vertices_; }
    [[nodiscard]] index_t num_edges() const noexcept { return static_cast<index_t>(edges_.size()); }
    [[nodiscard]] const std::vector<Edge>& edges() const noexcept { return edges_; }
    [[nodiscard]] const std::vector<double>& weights() const noexcept { return weights_; }

    /// Merges vertices with equal `labels` (vertex -> cluster id in [0, num_clusters)).
    ///
    /// Parallel edges are merged by summing their weights (in edge order) and self loops are
    /// dropped. The edges of the result are sorted lexicographically by (from, to).
    [[nodiscard]] WeightedGraph contract(const std::vector<index_t>& labels, index_t num_clusters) const;

private:
    index_t num_vertices_ = 0;
    std::vector<Edge> edges_;
    std::vector<double> weights_;
};

/// A partition of vertices into connected components.
struct Components {
    std::vector<index_t> labels;  ///< labels[v] is the component of vertex v, in [0, count)
    index_t count = 0;
};

/// Connected components of the graph formed by the edges with `active[k] != 0`
/// (edge direction is ignored).
///
/// Components are numbered in order of their smallest vertex, i.e. in order of first
/// appearance in `labels` -- the same numbering as igraph_clusters() used by cvxclustr 0.3.
[[nodiscard]] Components connected_components(index_t num_vertices, const std::vector<Edge>& edges,
                                              const std::vector<std::uint8_t>& active);

}  // namespace cvxbiclustr
