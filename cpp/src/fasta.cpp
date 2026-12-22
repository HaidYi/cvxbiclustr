#include "cvxbiclustr/fasta.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <random>
#include <utility>

#include "cvxbiclustr/blas.hpp"
#include "kernels.hpp"

namespace cvxbiclustr {
namespace {

#if defined(CVXBICLUSTR_LEGACY_RNG)
/// Uniform deviates in (0, 1] from the C library generator, exactly as cvxclustr 0.3.
/// Platform dependent and based on global state: for regression-test builds only.
class UniformDeviates {
public:
    explicit UniformDeviates(std::uint32_t seed) { std::srand(seed); }
    double operator()() { return (static_cast<double>(std::rand()) + 1.) / (static_cast<double>(RAND_MAX) + 1.); }
};
#else
/// Uniform deviates in (0, 1] from a local Mersenne Twister: identical on every platform
/// and free of global state.
class UniformDeviates {
public:
    explicit UniformDeviates(std::uint32_t seed) : engine_(seed) {}
    double operator()() {
        return (static_cast<double>(engine_()) + 1.) / (static_cast<double>(std::mt19937::max()) + 1.);
    }

private:
    std::mt19937 engine_;
};
#endif

/// Standard normal deviates by the polar method (Knuth, TAOCP vol. 2, 3rd ed., p. 122).
class GaussianDeviates {
public:
    explicit GaussianDeviates(std::uint32_t seed) : uniform_(seed) {}

    double operator()() {
        double x = 0.0;
        double y = 0.0;
        double r2 = 0.0;
        do {
            x = -1 + 2 * uniform_();
            y = -1 + 2 * uniform_();
            r2 = x * x + y * y;
        } while (r2 > 1.0 || r2 == 0);
        return y * std::sqrt(-2.0 * std::log(r2) / r2);
    }

private:
    UniformDeviates uniform_;
};

}  // namespace

void FastaOptions::validate() const {
    detail::require(max_iter >= 1, "FASTA: max_iter must be at least 1");
    detail::require(tol > 0.0, "FASTA: tol must be positive");
    detail::require(stepsize_shrink > 0.0 && stepsize_shrink < 1.0, "FASTA: stepsize_shrink must be in (0, 1)");
    detail::require(window >= 1, "FASTA: window must be at least 1");
    detail::require(max_backtracks >= 0, "FASTA: max_backtracks must be non-negative");
    detail::require(eps_r >= 0.0 && eps_n >= 0.0, "FASTA: eps_r and eps_n must be non-negative");
}

FastaSolver::FastaSolver(FastaOptions options) : options_(options) {
    options_.validate();
}

double FastaSolver::initial_step_size(const BiclusterProblem& problem, const DifferenceOperator& op,
                                      int num_threads) const {
    // Estimate the Lipschitz constant of grad f from two random probes:
    //   L ~ ||grad f(x2) - grad f(x1)|| / ||x2 - x1||.
    const index_t m = op.range_size();
    const index_t n = op.domain_size();
    const auto& x = problem.data();
    const auto& d = problem.multiplicity();

    std::vector<double> x1(static_cast<std::size_t>(m));
    std::vector<double> x2(static_cast<std::size_t>(m));
    GaussianDeviates gaussian(options_.seed);
    for (index_t j = 0; j < m; ++j) {
        x1[j] = gaussian();
        x2[j] = gaussian();
    }

    std::vector<double> tmp(static_cast<std::size_t>(n));
    std::vector<double> g1(static_cast<std::size_t>(m));
    std::vector<double> g2(static_cast<std::size_t>(m));
    auto gradient = [&](const std::vector<double>& lambda, std::vector<double>& grad) {
        op.apply_transpose(1.0, lambda, 0.0, tmp, num_threads);
        detail::dual_gradient(x, d, tmp, tmp, num_threads);
        op.apply(1.0, tmp, 0.0, grad, num_threads);
    };
    gradient(x1, g1);
    gradient(x2, g2);

    blas::axpy(m, -1.0, g1.data(), g2.data());
    blas::axpy(m, -1.0, x1.data(), x2.data());
    double lipschitz = blas::nrm2(m, g2.data()) / blas::nrm2(m, x2.data());
    lipschitz = lipschitz > 1e-6 ? lipschitz : 1e-6;  // also maps NaN (no edges) to 1e-6
    return 2 / (lipschitz * 10);
}

DualSolution FastaSolver::solve(const BiclusterProblem& problem, const DifferenceOperator& op,
                                const std::vector<double>& radii, const RuntimeContext& ctx) const {
    detail::require(static_cast<index_t>(radii.size()) == op.num_blocks(),
                    "FASTA: one radius per edge block is required");
    const FastaOptions& opt = options_;
    const auto& x = problem.data();
    const auto& d = problem.multiplicity();
    const index_t m = op.range_size();
    const index_t n = op.domain_size();
    const int nt = ctx.num_threads();
    const auto m_size = static_cast<std::size_t>(m);
    const auto n_size = static_cast<std::size_t>(n);

    // Dual-space iterates and work vectors.
    std::vector<double> x0(m_size, 0.0);
    std::vector<double> x1(m_size, 0.0);
    std::vector<double> x1hat(m_size);
    std::vector<double> gradf0(m_size);
    std::vector<double> gradf1(m_size);
    std::vector<double> dx(m_size);
    std::vector<double> dg(m_size);
    // Primal-space work vectors: at_x1 = A^T x1 and grad_u = A^T x1 / D - x.
    std::vector<double> at_x1(n_size);
    std::vector<double> grad_u(n_size);

    // f(x1); leaves A^T x1 in at_x1.
    auto evaluate = [&]() {
        op.apply_transpose(1.0, x1, 0.0, at_x1, nt);
        return detail::dual_objective(x, d, at_x1);
    };
    // grad f(x1) = A (A^T x1 / D - x), using at_x1 from the last evaluate().
    auto gradient = [&](std::vector<double>& grad) {
        detail::dual_gradient(x, d, at_x1, grad_u, nt);
        op.apply(1.0, grad_u, 0.0, grad, nt);
    };
    // Forward-backward step x1 = P(x0 - tau grad f(x0)); returns f(x1).
    auto forward_backward = [&](double tau) {
        for (index_t j = 0; j < m; ++j) {
            x1hat[j] = x0[j] - tau * gradf0[j];
        }
        detail::project_onto_balls(op, radii, x1hat, x1, nt);
        for (index_t j = 0; j < m; ++j) {
            dx[j] = x1[j] - x0[j];
        }
        return evaluate();
    };

    double tau1 = initial_step_size(problem, op, nt);

    DualSolution sol;
    sol.objective.reserve(static_cast<std::size_t>(opt.max_iter) + 1);
    // Objective history for the non-monotone line search.
    std::vector<double> fvals(static_cast<std::size_t>(opt.max_iter), 0.0);

    double f1 = evaluate();
    fvals[0] = f1;
    sol.objective.push_back(f1);
    gradient(gradf1);

    double max_residual = std::numeric_limits<double>::min();
    for (int itr = 0; itr < opt.max_iter; ++itr) {
        ctx.poll_interrupt();
        std::swap(x0, x1);
        std::swap(gradf0, gradf1);
        double tau0 = tau1;

        f1 = forward_backward(tau0);

        if (opt.backtrack) {
            // Non-monotone Armijo condition against the largest of the last `window` values.
            const auto first = fvals.begin() + std::max(itr - opt.window, 0);
            const auto last = fvals.begin() + std::max(itr - 1, 0) + 1;
            const double f_max = *std::max_element(first, last);
            int backtracks = 0;
            while (f1 - 1e-12 > f_max + blas::dot(m, dx.data(), gradf0.data()) +
                                    blas::dot(m, dx.data(), dx.data()) / (2 * tau0) &&
                   backtracks < opt.max_backtracks) {
                tau0 = tau0 * opt.stepsize_shrink;
                f1 = forward_backward(tau0);
                ++backtracks;
            }
        }

        // Residuals for the stopping rules.
        const double residual = blas::nrm2(m, dx.data()) / tau0;
        max_residual = max_residual > residual ? max_residual : residual;
        double step_sq = 0.0;
        for (index_t j = 0; j < m; ++j) {
            const double t = x1[j] - x1hat[j];
            step_sq += t * t;
        }
        const double grad_norm = blas::nrm2(m, gradf0.data());
        const double step_norm = std::sqrt(step_sq) / tau0;
        const double normalizer = (grad_norm > step_norm ? grad_norm : step_norm) + opt.eps_n;
        const double normalized_residual = residual / normalizer;

        fvals[itr] = f1;
        sol.objective.push_back(f1);

        if (residual / (max_residual + opt.eps_r) < opt.tol || normalized_residual < opt.tol ||
            itr >= opt.max_iter - 1) {
            sol.iterations = itr + 1;
            sol.step_size = tau1;
            break;
        }

        gradient(gradf1);
        if (opt.adaptive) {
            // Barzilai-Borwein step sizes (FASTA's adaptive rule).
            for (index_t j = 0; j < m; ++j) {
                dg[j] = gradf1[j] + (x1hat[j] - x0[j]) / tau0;
            }
            const double dotprod = blas::dot(m, dx.data(), dg.data());
            const double tau_s = blas::dot(m, dx.data(), dx.data()) / dotprod;
            double tau_m = dotprod / blas::dot(m, dg.data(), dg.data());
            tau_m = tau_m > 0 ? tau_m : 0;
            tau1 = (2 * tau_m > tau_s) ? tau_m : tau_s - .5 * tau_m;
            if (tau1 <= 0 || std::isinf(tau1) || std::isnan(tau1)) {
                tau1 = tau0 * 1.5;
            }
        }
    }

    // Primal solution U = X - D^{-1} A^T lambda.
    op.apply_transpose(-1.0, x1, 0.0, at_x1, nt);
    sol.u = x;
    for (index_t j = 0; j < n; ++j) {
        sol.u[j] += at_x1[j] / d[j];
    }
    sol.lambda = std::move(x1);
    return sol;
}

}  // namespace cvxbiclustr
