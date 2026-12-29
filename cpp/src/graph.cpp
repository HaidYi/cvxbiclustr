#include "cvxbiclustr/graph.hpp"

#include <cmath>
#include <map>
#include <numeric>
#include <string>
#include <utility>

namespace cvxbiclustr {
namespace {

/// Union-find with union by size and path halving.
class DisjointSets {
public:
    explicit DisjointSets(index_t n) : parent_(static_cast<std::size_t>(n)), size_(static_cast<std::size_t>(n), 1) {
        std::iota(parent_.begin(), parent_.end(), index_t{0});
    }

    index_t find(index_t v) noexcept {
        while (parent_[v] != v) {
            parent_[v] = parent_[parent_[v]];
            v = parent_[v];
        }
        return v;
    }

    void unite(index_t a, index_t b) noexcept {
        a = find(a);
        b = find(b);
        if (a == b) {
            return;
        }
        if (size_[a] < size_[b]) {
            std::swap(a, b);
        }
        parent_[b] = a;
        size_[a] += size_[b];
    }

private:
    std::vector<index_t> parent_;
    std::vector<index_t> size_;
};

}  // namespace

WeightedGraph::WeightedGraph(index_t num_vertices) : num_vertices_(num_vertices) {
    detail::require(num_vertices >= 0, "WeightedGraph: negative number of vertices");
}

WeightedGraph::WeightedGraph(index_t num_vertices, std::vector<Edge> edges, std::vector<double> weights)
    : num_vertices_(num_vertices), edges_(std::move(edges)), weights_(std::move(weights)) {
    detail::require(num_vertices_ >= 0, "WeightedGraph: negative number of vertices");
    detail::require(edges_.size() == weights_.size(), "WeightedGraph: edges and weights differ in length");
    for (const Edge& e : edges_) {
        if (e.from < 0 || e.from >= num_vertices_ || e.to < 0 || e.to >= num_vertices_) {
            throw std::invalid_argument("WeightedGraph: edge (" + std::to_string(e.from) + ", " +
                                        std::to_string(e.to) + ") is out of range for a graph with " +
                                        std::to_string(num_vertices_) + " vertices");
        }
        if (e.from == e.to) {
            throw std::invalid_argument("WeightedGraph: self loop at vertex " + std::to_string(e.from));
        }
    }
    for (const double w : weights_) {
        detail::require(std::isfinite(w) && w >= 0.0, "WeightedGraph: weights must be finite and non-negative");
    }
}

WeightedGraph WeightedGraph::contract(const std::vector<index_t>& labels, index_t num_clusters) const {
    detail::require(static_cast<index_t>(labels.size()) == num_vertices_,
                    "WeightedGraph::contract: one label per vertex is required");

    // std::map keeps the merged edges ordered by (from, to); weights of parallel edges are
    // accumulated in edge order (as cvxclustr 0.3 did).
    std::map<std::pair<index_t, index_t>, double> merged;
    for (std::size_t k = 0; k < edges_.size(); ++k) {
        const index_t a = labels[edges_[k].from];
        const index_t b = labels[edges_[k].to];
        if (a != b) {
            merged[{a, b}] += weights_[k];
        }
    }

    std::vector<Edge> edges;
    std::vector<double> weights;
    edges.reserve(merged.size());
    weights.reserve(merged.size());
    for (const auto& [key, weight] : merged) {
        edges.push_back(Edge{key.first, key.second});
        weights.push_back(weight);
    }
    return WeightedGraph(num_clusters, std::move(edges), std::move(weights));
}

Components connected_components(index_t num_vertices, const std::vector<Edge>& edges,
                                const std::vector<std::uint8_t>& active) {
    detail::require(edges.size() == active.size(), "connected_components: one flag per edge is required");

    DisjointSets sets(num_vertices);
    for (std::size_t k = 0; k < edges.size(); ++k) {
        if (active[k] != 0) {
            sets.unite(edges[k].from, edges[k].to);
        }
    }

    // Number the components in order of first appearance.
    Components result;
    result.labels.resize(static_cast<std::size_t>(num_vertices));
    std::vector<index_t> label_of_root(static_cast<std::size_t>(num_vertices), -1);
    for (index_t v = 0; v < num_vertices; ++v) {
        index_t& label = label_of_root[sets.find(v)];
        if (label < 0) {
            label = result.count++;
        }
        result.labels[v] = label;
    }
    return result;
}

}  // namespace cvxbiclustr
