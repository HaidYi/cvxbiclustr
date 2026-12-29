#include "kernels.hpp"

#include <cassert>

#include "cvxbiclustr/blas.hpp"

namespace cvxbiclustr::detail {

double dual_objective(const std::vector<double>& x, const std::vector<double>& d,
                      const std::vector<double>& at_lambda) {
    assert(x.size() == d.size() && x.size() == at_lambda.size());
    double sum = 0.0;
    for (std::size_t j = 0; j < x.size(); ++j) {
        const double r = x[j] - (1. / d[j]) * at_lambda[j];
        sum += d[j] * (r * r);
    }
    return 0.5 * sum;
}

void dual_gradient(const std::vector<double>& x, const std::vector<double>& d, const std::vector<double>& at_lambda,
                   std::vector<double>& out, int num_threads) {
    assert(x.size() == d.size() && x.size() == at_lambda.size() && x.size() == out.size());
    const auto n = static_cast<index_t>(x.size());
    const double* const xp = x.data();
    const double* const dp = d.data();
    const double* const ap = at_lambda.data();
    double* const op = out.data();
    (void)num_threads;

#pragma omp parallel for num_threads(num_threads) schedule(static)
    for (index_t j = 0; j < n; ++j) {
        op[j] = (1. / dp[j]) * ap[j] - xp[j];
    }
}

void project_onto_balls(const DifferenceOperator& op, const std::vector<double>& radii, const std::vector<double>& in,
                        std::vector<double>& out, int num_threads) {
    assert(static_cast<index_t>(radii.size()) == op.num_blocks());
    assert(in.size() == out.size());
    const bool in_place = (&in == &out);
    const index_t n_blocks = op.num_blocks();
    const double* const src = in.data();
    double* const dst = out.data();
    (void)num_threads;

#pragma omp parallel for num_threads(num_threads) schedule(static)
    for (index_t k = 0; k < n_blocks; ++k) {
        const DifferenceOperator::Block b = op.block(k);
        if (!in_place) {
            blas::copy(b.length, src + b.offset, b.stride, dst + b.offset, b.stride);
        }
        const double factor = radii[k] / blas::nrm2(b.length, src + b.offset, b.stride);
        if (factor < 1.0) {
            blas::scal(b.length, factor, dst + b.offset, b.stride);
        }
    }
}

std::vector<double> edge_radii(const BiclusterProblem& problem, double gamma_row, double gamma_col) {
    const auto& col_weights = problem.col_graph().weights();
    const auto& row_weights = problem.row_graph().weights();
    std::vector<double> radii;
    radii.reserve(col_weights.size() + row_weights.size());
    for (const double w : col_weights) {
        radii.push_back(gamma_col * w);
    }
    for (const double w : row_weights) {
        radii.push_back(gamma_row * w);
    }
    return radii;
}

std::vector<std::uint8_t> fused_blocks(const DifferenceOperator& op, const std::vector<double>& radii,
                                       const DualSolution& solution, int num_threads) {
    const index_t m = op.range_size();
    const double tau = solution.step_size;

    // v = -lambda / tau - A U
    std::vector<double> v(solution.lambda);
    blas::scal(m, -1. / tau, v.data());
    op.apply(-1.0, solution.u, 1.0, v, num_threads);

    const index_t n_blocks = op.num_blocks();
    std::vector<std::uint8_t> fused(static_cast<std::size_t>(n_blocks));
    const double* const vp = v.data();
    (void)num_threads;

#pragma omp parallel for num_threads(num_threads) schedule(static)
    for (index_t k = 0; k < n_blocks; ++k) {
        const DifferenceOperator::Block b = op.block(k);
        const double threshold = radii[k] / tau;
        fused[k] = (threshold / blas::nrm2(b.length, vp + b.offset, b.stride) >= 1.0) ? 1 : 0;
    }
    return fused;
}

}  // namespace cvxbiclustr::detail
