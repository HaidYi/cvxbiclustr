#pragma once

#include <cstdint>

#include "cvxbiclustr/solver.hpp"

namespace cvxbiclustr {

/// Options of the FASTA solver (defaults are those of cvxclustr 0.3).
struct FastaOptions {
    int max_iter = 1000;           ///< maximum number of iterations
    double tol = 1e-3;             ///< tolerance on the (relative / normalized) residual
    bool adaptive = true;          ///< Barzilai-Borwein (spectral) step-size selection
    bool backtrack = true;         ///< non-monotone backtracking line search
    double stepsize_shrink = 0.2;  ///< step-size reduction factor during backtracking
    int window = 10;               ///< look-back window of the non-monotone line search
    int max_backtracks = 20;       ///< maximum number of backtracking steps per iteration
    double eps_r = 1e-8;           ///< regularizer of the relative residual
    double eps_n = 1e-8;           ///< regularizer of the normalized residual
    std::uint32_t seed = 111;      ///< seed of the random probes estimating the Lipschitz constant

    /// Throws std::invalid_argument for out-of-range values.
    void validate() const;
};

/// Fast Adaptive Shrinkage/Thresholding Algorithm (Goldstein, Studer & Baraniuk, 2014)
/// applied to the dual problem: forward-backward splitting with adaptive step sizes and
/// a non-monotone line search.
class FastaSolver final : public DualSolver {
public:
    explicit FastaSolver(FastaOptions options = {});

    [[nodiscard]] const FastaOptions& options() const noexcept { return options_; }

    [[nodiscard]] DualSolution solve(const BiclusterProblem& problem, const DifferenceOperator& op,
                                     const std::vector<double>& radii, const RuntimeContext& ctx) const override;

    [[nodiscard]] std::string name() const override { return "fasta"; }

private:
    /// Initial step size 2 / (10 L), with L estimated from two random probes.
    [[nodiscard]] double initial_step_size(const BiclusterProblem& problem, const DifferenceOperator& op,
                                           int num_threads) const;

    FastaOptions options_;
};

}  // namespace cvxbiclustr
