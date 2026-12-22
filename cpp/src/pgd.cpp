#include "cvxbiclustr/pgd.hpp"

#include <utility>

#include "cvxbiclustr/blas.hpp"
#include "kernels.hpp"

namespace cvxbiclustr {

void PgdOptions::validate() const {
    detail::require(max_iter >= 1, "PGD: max_iter must be at least 1");
    detail::require(tol > 0.0, "PGD: tol must be positive");
    detail::require(step_size > 0.0, "PGD: step_size must be positive");
}

PgdSolver::PgdSolver(PgdOptions options) : options_(options) {
    options_.validate();
}

DualSolution PgdSolver::solve(const BiclusterProblem& problem, const DifferenceOperator& op,
                              const std::vector<double>& radii, const RuntimeContext& ctx) const {
    detail::require(static_cast<index_t>(radii.size()) == op.num_blocks(),
                    "PGD: one radius per edge block is required");
    const PgdOptions& opt = options_;
    const auto& x = problem.data();
    const auto& d = problem.multiplicity();
    const index_t m = op.range_size();
    const index_t n = op.domain_size();
    const int nt = ctx.num_threads();

    std::vector<double> lambda0(static_cast<std::size_t>(m), 0.0);
    std::vector<double> lambda1(static_cast<std::size_t>(m), 0.0);
    std::vector<double> dlambda(static_cast<std::size_t>(m));
    std::vector<double> du(static_cast<std::size_t>(n));
    std::vector<double> at_lambda(static_cast<std::size_t>(n));

    auto objective = [&](const std::vector<double>& lambda) {
        op.apply_transpose(1.0, lambda, 0.0, at_lambda, nt);
        return detail::dual_objective(x, d, at_lambda);
    };

    DualSolution sol;
    sol.u = x;  // U(0) = X since lambda starts at 0
    sol.objective.push_back(objective(lambda1));

    int iterations = 0;
    while (iterations < opt.max_iter) {
        ctx.poll_interrupt();
        std::swap(lambda0, lambda1);

        // lambda1 = P(lambda0 + eta A U)
        op.apply(opt.step_size, sol.u, 0.0, lambda1, nt);
        blas::axpy(m, 1.0, lambda0.data(), lambda1.data());
        detail::project_onto_balls(op, radii, lambda1, lambda1, nt);

        // U <- U + D^{-1} A^T (lambda0 - lambda1), which keeps U = X - D^{-1} A^T lambda1.
        blas::copy(m, lambda0.data(), 1, dlambda.data(), 1);
        blas::axpy(m, -1.0, lambda1.data(), dlambda.data());
        op.apply_transpose(1.0, dlambda, 0.0, du, nt);
        for (index_t j = 0; j < n; ++j) {
            du[j] /= d[j];
        }
        blas::axpy(n, 1.0, du.data(), sol.u.data());

        const double change = blas::nrm2(n, du.data());
        sol.objective.push_back(objective(lambda1));
        ++iterations;
        if (change < opt.tol) {
            break;
        }
    }

    sol.iterations = iterations;
    sol.step_size = opt.step_size;
    sol.lambda = std::move(lambda1);
    return sol;
}

}  // namespace cvxbiclustr
