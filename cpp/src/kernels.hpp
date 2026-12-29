#pragma once

// Numerical kernels shared by the dual solvers (private header).

#include <cstdint>
#include <vector>

#include "cvxbiclustr/difference_operator.hpp"
#include "cvxbiclustr/problem.hpp"
#include "cvxbiclustr/solver.hpp"

namespace cvxbiclustr::detail {

/// f = 1/2 sum_j D_j (x_j - a_j / D_j)^2 with a = A^T lambda.
/// Summed sequentially so that the value does not depend on the number of threads.
[[nodiscard]] double dual_objective(const std::vector<double>& x, const std::vector<double>& d,
                                    const std::vector<double>& at_lambda);

/// out_j = a_j / D_j - x_j, i.e. -U(lambda). `out` may alias `at_lambda`.
void dual_gradient(const std::vector<double>& x, const std::vector<double>& d, const std::vector<double>& at_lambda,
                   std::vector<double>& out, int num_threads);

/// Projects every edge block of `in` onto the l2 ball of radius radii[k] and stores the
/// result in `out`, which may be the same vector as `in`.
void project_onto_balls(const DifferenceOperator& op, const std::vector<double>& radii, const std::vector<double>& in,
                        std::vector<double>& out, int num_threads);

/// Ball radii gamma * w for every edge block (column edges first, then row edges).
[[nodiscard]] std::vector<double> edge_radii(const BiclusterProblem& problem, double gamma_row, double gamma_col);

/// Flags the edge blocks whose endpoints the solution fuses, i.e. those with
/// ||v_k||_2 <= radius_k / tau where v = -lambda / tau - A U.
[[nodiscard]] std::vector<std::uint8_t> fused_blocks(const DifferenceOperator& op, const std::vector<double>& radii,
                                                     const DualSolution& solution, int num_threads);

}  // namespace cvxbiclustr::detail
