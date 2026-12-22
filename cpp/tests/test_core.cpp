// Unit tests of the cvxbiclustr C++ core (run through CTest).

#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <vector>

#include "cvxbiclustr/cvxbiclustr.hpp"

using namespace cvxbiclustr;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                       \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::cerr << __FILE__ << ":" << __LINE__ << ": CHECK failed: " #cond "\n";    \
            ++g_failures;                                                                 \
        }                                                                                 \
    } while (0)

#define CHECK_THROWS(expr)                                                                \
    do {                                                                                  \
        bool thrown_ = false;                                                             \
        try {                                                                             \
            (void)(expr);                                                                 \
        } catch (const std::exception&) {                                                 \
            thrown_ = true;                                                               \
        }                                                                                 \
        if (!thrown_) {                                                                   \
            std::cerr << __FILE__ << ":" << __LINE__ << ": expected exception: " #expr "\n"; \
            ++g_failures;                                                                 \
        }                                                                                 \
    } while (0)

double max_abs_diff(const std::vector<double>& a, const std::vector<double>& b) {
    double m = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::abs(a[i] - b[i]));
    }
    return m;
}

WeightedGraph complete_graph(index_t n) {
    std::vector<Edge> edges;
    for (index_t i = 0; i < n; ++i) {
        for (index_t j = 0; j < n; ++j) {
            if (i != j) {
                edges.push_back({i, j});
            }
        }
    }
    std::vector<double> weights(edges.size(), 1.0);
    return WeightedGraph(n, std::move(edges), std::move(weights));
}

BiclusterProblem random_problem(index_t p, index_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> normal;
    std::vector<double> data(static_cast<std::size_t>(p * n));
    for (auto& v : data) {
        v = normal(rng);
    }
    return BiclusterProblem(p, n, std::move(data), complete_graph(p), complete_graph(n));
}

void test_csr_matrix() {
    // A = [[1, 0, 2], [0, 3, 0]]
    const CsrMatrix a(2, 3, {0, 2, 3}, {0, 2, 1}, {1.0, 2.0, 3.0});
    const std::vector<double> x{1.0, 2.0, 3.0};
    std::vector<double> y(2, 10.0);
    a.multiply(1.0, x, 0.0, y);
    CHECK(y[0] == 7.0 && y[1] == 6.0);
    a.multiply(2.0, x, 1.0, y);
    CHECK(y[0] == 21.0 && y[1] == 18.0);

    const CsrMatrix at = a.transpose();
    CHECK(at.rows() == 3 && at.cols() == 2 && at.nnz() == 3);
    std::vector<double> w(3);
    at.multiply(1.0, {1.0, 1.0}, 0.0, w);
    CHECK(w[0] == 1.0 && w[1] == 3.0 && w[2] == 2.0);

    CHECK_THROWS(CsrMatrix(2, 2, {0, 1}, {0}, {1.0}));     // indptr too short
    CHECK_THROWS(CsrMatrix(1, 2, {0, 1}, {5}, {1.0}));     // column out of range
}

void test_connected_components() {
    const std::vector<Edge> edges{{0, 3}, {3, 1}, {2, 4}, {4, 5}};
    const Components c = connected_components(6, edges, {1, 1, 0, 1});
    CHECK(c.count == 3);
    // Numbered by first appearance: {0, 1, 3} -> 0, {2} -> 1, {4, 5} -> 2.
    CHECK((c.labels == std::vector<index_t>{0, 0, 1, 0, 2, 2}));
}

void test_weighted_graph() {
    const WeightedGraph g(4, {{0, 1}, {1, 0}, {2, 3}, {0, 2}, {1, 3}}, {1.0, 1.0, 2.0, 0.5, 0.25});
    const WeightedGraph c = g.contract({0, 0, 1, 1}, 2);
    CHECK(c.num_vertices() == 2 && c.num_edges() == 1);
    CHECK(c.edges()[0] == (Edge{0, 1}) && c.weights()[0] == 0.75);

    CHECK_THROWS(WeightedGraph(2, {{0, 0}}, {1.0}));   // self loop
    CHECK_THROWS(WeightedGraph(2, {{0, 2}}, {1.0}));   // vertex out of range
    CHECK_THROWS(WeightedGraph(2, {{0, 1}}, {-1.0}));  // negative weight
}

void test_difference_operator() {
    // U = [[1, 3, 5], [2, 4, 6]] (column-major), column edges (0,1), (1,2), row edge (0,1).
    const BiclusterProblem prob(2, 3, {1, 2, 3, 4, 5, 6}, WeightedGraph(2, {{0, 1}}, {1.0}),
                                WeightedGraph(3, {{0, 1}, {1, 2}}, {1.0, 1.0}));
    const DifferenceOperator op(prob);
    CHECK(op.domain_size() == 6 && op.range_size() == 2 * 2 + 1 * 3);
    CHECK(op.num_blocks() == 3 && op.num_col_blocks() == 2);

    std::vector<double> diff(7);
    op.apply(1.0, prob.data(), 0.0, diff);
    CHECK((diff == std::vector<double>{-2, -2, -2, -2, -1, -1, -1}));

    const auto b = op.block(2);
    CHECK(b.offset == 4 && b.length == 3 && b.stride == 1);

    // Adjoint consistency: <A u, l> == <u, A^T l>.
    const std::vector<double> l{0.5, -1, 2, 3, -0.25, 1, 4};
    std::vector<double> atl(6);
    op.apply_transpose(1.0, l, 0.0, atl);
    const double lhs = std::inner_product(diff.begin(), diff.end(), l.begin(), 0.0);
    const double rhs = std::inner_product(prob.data().begin(), prob.data().end(), atl.begin(), 0.0);
    CHECK(std::abs(lhs - rhs) < 1e-12);
}

void test_compress() {
    // Rows {0, 1} fused; data [[1, 3], [2, 4]] -> [[1.5, 3.5]] with multiplicity 2.
    const BiclusterProblem prob(2, 2, {1, 2, 3, 4}, WeightedGraph(2, {{0, 1}}, {1.0}),
                                WeightedGraph(2, {{0, 1}, {1, 0}}, {0.5, 0.5}));
    const BiclusterProblem small = prob.compress(Components{{0, 0}, 1}, Components{{0, 1}, 2});
    CHECK(small.n_rows() == 1 && small.n_cols() == 2);
    CHECK((small.data() == std::vector<double>{1.5, 3.5}));
    CHECK((small.multiplicity() == std::vector<double>{2.0, 2.0}));
    CHECK(small.row_graph().num_edges() == 0 && small.col_graph().num_edges() == 2);
}

void test_fasta_limits() {
    const BiclusterProblem prob = random_problem(5, 4, 7);
    FastaOptions options;
    options.max_iter = 5000;
    options.tol = 1e-9;
    const PathSolver path(std::make_shared<FastaSolver>(options));

    // gamma = 0: no shrinkage at all.
    const LevelResult none = path.solve_level(prob, 0.0);
    CHECK(max_abs_diff(none.u, prob.data()) < 1e-12);
    CHECK(none.row_clusters.count == 5 && none.col_clusters.count == 4);

    // Large gamma: everything fuses into the grand mean.
    const LevelResult all = path.solve_level(prob, 100.0);
    const double mean = std::accumulate(prob.data().begin(), prob.data().end(), 0.0) / 20.0;
    CHECK(all.row_clusters.count == 1 && all.col_clusters.count == 1);
    CHECK(max_abs_diff(all.u, std::vector<double>(20, mean)) < 1e-6);
}

void test_pgd_matches_fasta() {
    const BiclusterProblem prob = random_problem(5, 4, 11);
    FastaOptions fo;
    fo.max_iter = 20000;
    fo.tol = 1e-12;
    PgdOptions po;
    po.max_iter = 200000;
    po.tol = 1e-12;
    po.step_size = 0.05;
    const LevelResult a = PathSolver(std::make_shared<FastaSolver>(fo)).solve_level(prob, 0.3);
    const LevelResult b = PathSolver(std::make_shared<PgdSolver>(po)).solve_level(prob, 0.3);
    CHECK(max_abs_diff(a.u, b.u) < 1e-6);
}

void test_path() {
    const BiclusterProblem prob = random_problem(6, 5, 3);
    const PathSolver path(std::make_shared<FastaSolver>());
    const auto levels = path.solve(prob, {0.01, 0.1, 1.0, 50.0});
    CHECK(levels.size() == 4);
    for (std::size_t i = 1; i < levels.size(); ++i) {
        // Level i is solved on the clusters of level i - 1.
        CHECK(levels[i].n_rows == levels[i - 1].row_clusters.count);
        CHECK(levels[i].n_cols == levels[i - 1].col_clusters.count);
    }
    CHECK(levels.back().row_clusters.count == 1 && levels.back().col_clusters.count == 1);
    CHECK_THROWS(path.solve(prob, {1.0, 0.5}));   // gammas must not decrease
    CHECK_THROWS(path.solve(prob, {-1.0}));       // gammas must be non-negative
}

void test_thread_invariance() {
    // Large enough (dual size > 10^5) for a threaded BLAS to split its dot products.
    const BiclusterProblem prob = random_problem(60, 40, 5);
    const PathSolver path(std::make_shared<FastaSolver>());
    const LevelResult one = path.solve_level(prob, 0.2, RuntimeContext(1));
    const LevelResult four = path.solve_level(prob, 0.2, RuntimeContext(4));
    CHECK(one.u == four.u);
    CHECK(one.iterations == four.iterations);
}

}  // namespace

int main() {
    test_csr_matrix();
    test_connected_components();
    test_weighted_graph();
    test_difference_operator();
    test_compress();
    test_fasta_limits();
    test_pgd_matches_fasta();
    test_path();
    test_thread_invariance();

    const BuildInfo info = build_info();
    std::cout << "cvxbiclustr " << info.version << " (BLAS: " << info.blas_backend
              << ", OpenMP: " << (info.openmp ? "yes" : "no") << ")\n";
    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "all tests passed\n";
    return 0;
}
