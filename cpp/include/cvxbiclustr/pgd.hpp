#pragma once

#include "cvxbiclustr/solver.hpp"

namespace cvxbiclustr {

/// Options of the projected gradient solver (defaults are those of cvxclustr 0.3).
struct PgdOptions {
    int max_iter = 1000;     ///< maximum number of iterations
    double tol = 1e-3;       ///< stop when ||U_{k+1} - U_k||_2 < tol
    double step_size = 1e-3; ///< fixed step size (learning rate) eta

    /// Throws std::invalid_argument for out-of-range values.
    void validate() const;
};

/// Projected gradient ascent on the dual:
///     lambda <- P(lambda + eta A U),   U = X - D^{-1} A^T lambda.
class PgdSolver final : public DualSolver {
public:
    explicit PgdSolver(PgdOptions options = {});

    [[nodiscard]] const PgdOptions& options() const noexcept { return options_; }

    [[nodiscard]] DualSolution solve(const BiclusterProblem& problem, const DifferenceOperator& op,
                                     const std::vector<double>& radii, const RuntimeContext& ctx) const override;

    [[nodiscard]] std::string name() const override { return "pgd"; }

private:
    PgdOptions options_;
};

}  // namespace cvxbiclustr
