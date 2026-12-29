#pragma once

#include <memory>
#include <vector>

#include "cvxbiclustr/graph.hpp"
#include "cvxbiclustr/problem.hpp"
#include "cvxbiclustr/runtime.hpp"
#include "cvxbiclustr/solver.hpp"

namespace cvxbiclustr {

/// Solution of one level (one value of gamma) of the solution path.
struct LevelResult {
    double gamma = 0.0;
    index_t n_rows = 0;            ///< rows of the (compressed) problem solved at this level
    index_t n_cols = 0;            ///< columns of the (compressed) problem solved at this level
    std::vector<double> u;         ///< solution U, column-major n_rows x n_cols
    Components row_clusters;       ///< fusion of the n_rows rows detected at this level
    Components col_clusters;       ///< fusion of the n_cols columns detected at this level
    int iterations = 0;            ///< solver iterations
    double step_size = 0.0;        ///< final solver step size
    std::vector<double> objective; ///< dual objective per iteration
    double seconds = 0.0;          ///< wall-clock time of this level
};

/// Computes the convex biclustering solution path with problem compression (COBRAC).
///
/// The gammas are processed in increasing order. After each level, the rows and columns
/// that the solution fused are merged (BiclusterProblem::compress), so later -- and
/// typically much harder -- levels are solved on a much smaller problem.
class PathSolver {
public:
    explicit PathSolver(std::shared_ptr<const DualSolver> solver);

    [[nodiscard]] const DualSolver& solver() const noexcept { return *solver_; }

    /// Solves the whole path. `gammas` must be finite, non-negative and non-decreasing.
    [[nodiscard]] std::vector<LevelResult> solve(BiclusterProblem problem, const std::vector<double>& gammas,
                                                 const RuntimeContext& ctx = RuntimeContext{}) const;

    /// Solves a single level (no compression).
    [[nodiscard]] LevelResult solve_level(const BiclusterProblem& problem, double gamma,
                                          const RuntimeContext& ctx = RuntimeContext{}) const;

private:
    std::shared_ptr<const DualSolver> solver_;
};

}  // namespace cvxbiclustr
