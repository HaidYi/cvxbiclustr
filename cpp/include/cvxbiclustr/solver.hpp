#pragma once

#include <string>
#include <vector>

#include "cvxbiclustr/difference_operator.hpp"
#include "cvxbiclustr/problem.hpp"
#include "cvxbiclustr/runtime.hpp"

namespace cvxbiclustr {

/// Result of solving the dual problem for one value of gamma.
struct DualSolution {
    std::vector<double> u;          ///< primal solution U (column-major, n_rows x n_cols)
    std::vector<double> lambda;     ///< dual variable (range space of the DifferenceOperator)
    double step_size = 0.0;         ///< step size tau used to recover the edge differences
    int iterations = 0;             ///< number of iterations performed
    std::vector<double> objective;  ///< dual objective per iteration; entry 0 is the starting point
};

/// Strategy interface for algorithms solving the dual of the convex biclustering problem
///
///     minimize_lambda  1/2 sum_j D_j (x_j - (A^T lambda)_j / D_j)^2
///     subject to       ||lambda_k||_2 <= radius_k   for every edge block k,
///
/// whose primal solution is  U = X - D^{-1} A^T lambda.  `radius_k` is gamma * w_k.
class DualSolver {
public:
    DualSolver() = default;
    virtual ~DualSolver() = default;

    // Polymorphic base: copying through the base would slice, so it is disabled (C.67).
    DualSolver(const DualSolver&) = delete;
    DualSolver& operator=(const DualSolver&) = delete;
    DualSolver(DualSolver&&) = delete;
    DualSolver& operator=(DualSolver&&) = delete;

    [[nodiscard]] virtual DualSolution solve(const BiclusterProblem& problem, const DifferenceOperator& op,
                                             const std::vector<double>& radii, const RuntimeContext& ctx) const = 0;

    /// Short identifier of the algorithm ("fasta", "pgd").
    [[nodiscard]] virtual std::string name() const = 0;
};

}  // namespace cvxbiclustr
