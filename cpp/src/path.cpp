#include "cvxbiclustr/path.hpp"

#include <chrono>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <utility>

#include "cvxbiclustr/blas.hpp"
#include "cvxbiclustr/difference_operator.hpp"
#include "kernels.hpp"

namespace cvxbiclustr {

PathSolver::PathSolver(std::shared_ptr<const DualSolver> solver) : solver_(std::move(solver)) {
    detail::require(solver_ != nullptr, "PathSolver: the solver must not be null");
}

LevelResult PathSolver::solve_level(const BiclusterProblem& problem, double gamma, const RuntimeContext& ctx) const {
    detail::require(std::isfinite(gamma) && gamma >= 0.0, "gamma must be finite and non-negative");
    const auto start = std::chrono::steady_clock::now();
    // Results must not depend on how many threads the BLAS library would use.
    const blas::SerialBlasGuard serial_blas;

    const DifferenceOperator op(problem);
    const std::vector<double> radii = detail::edge_radii(problem, gamma, gamma);
    DualSolution sol = solver_->solve(problem, op, radii, ctx);

    // Fused edges define the new row / column clusters.
    const std::vector<std::uint8_t> fused = detail::fused_blocks(op, radii, sol, ctx.num_threads());
    const auto split = fused.begin() + op.num_col_blocks();
    const std::vector<std::uint8_t> col_fused(fused.begin(), split);
    const std::vector<std::uint8_t> row_fused(split, fused.end());

    LevelResult level;
    level.gamma = gamma;
    level.n_rows = problem.n_rows();
    level.n_cols = problem.n_cols();
    level.row_clusters = connected_components(problem.n_rows(), problem.row_graph().edges(), row_fused);
    level.col_clusters = connected_components(problem.n_cols(), problem.col_graph().edges(), col_fused);
    level.u = std::move(sol.u);
    level.iterations = sol.iterations;
    level.step_size = sol.step_size;
    level.objective = std::move(sol.objective);
    level.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

    if (ctx.verbose()) {
        std::ostringstream msg;
        msg << "gamma = " << gamma << ": " << level.n_rows << " x " << level.n_cols << " problem, "
            << solver_->name() << " " << level.iterations << " iterations, " << std::fixed << std::setprecision(3)
            << level.seconds << " s -> " << level.row_clusters.count << " row / " << level.col_clusters.count
            << " column clusters";
        ctx.log(msg.str());
    }
    return level;
}

std::vector<LevelResult> PathSolver::solve(BiclusterProblem problem, const std::vector<double>& gammas,
                                           const RuntimeContext& ctx) const {
    for (std::size_t i = 0; i < gammas.size(); ++i) {
        detail::require(std::isfinite(gammas[i]) && gammas[i] >= 0.0, "gammas must be finite and non-negative");
        detail::require(i == 0 || gammas[i] >= gammas[i - 1],
                        "gammas must be sorted in non-decreasing order (compression is only valid along "
                        "increasing gamma)");
    }

    std::vector<LevelResult> path;
    path.reserve(gammas.size());
    for (std::size_t i = 0; i < gammas.size(); ++i) {
        path.push_back(solve_level(problem, gammas[i], ctx));
        if (i + 1 < gammas.size()) {
            const LevelResult& level = path.back();
            problem = problem.compress(level.row_clusters, level.col_clusters);
        }
    }
    return path;
}

}  // namespace cvxbiclustr
