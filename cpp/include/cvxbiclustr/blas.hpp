#pragma once

#include "cvxbiclustr/types.hpp"

/// Thin wrappers around the CBLAS level-1 routines used by the solvers.
///
/// They keep <cblas.h> out of the public headers (so that users of the library do not need
/// the BLAS include paths) and guard against 64-bit sizes overflowing the BLAS integer type.
namespace cvxbiclustr::blas {

/// ||x||_2 for the n elements x[0], x[incx], ...
[[nodiscard]] double nrm2(index_t n, const double* x, index_t incx = 1);

/// x . y for contiguous vectors.
[[nodiscard]] double dot(index_t n, const double* x, const double* y);

/// x <- alpha * x for the n elements x[0], x[incx], ...
void scal(index_t n, double alpha, double* x, index_t incx = 1);

/// y <- alpha * x + y for contiguous vectors.
void axpy(index_t n, double alpha, const double* x, double* y);

/// y[k * incy] <- x[k * incx] for k < n.
void copy(index_t n, const double* x, index_t incx, double* y, index_t incy);

/// Name of the BLAS implementation the library was built against.
[[nodiscard]] const char* backend_name() noexcept;

/// Keeps BLAS calls made from the current thread single-threaded while alive (RAII).
///
/// The solvers parallelize their own loops with explicit OpenMP thread counts. OpenMP-based
/// BLAS libraries (e.g. OpenBLAS built with USE_OPENMP) would additionally split long dot
/// products over omp_get_max_threads() threads, which changes the rounding and makes the
/// results depend on the number of cores. The guard sets this thread's default OpenMP team
/// size to 1 and restores it on destruction; it only affects the calling thread.
class SerialBlasGuard {
public:
    SerialBlasGuard() noexcept;
    ~SerialBlasGuard();
    SerialBlasGuard(const SerialBlasGuard&) = delete;
    SerialBlasGuard& operator=(const SerialBlasGuard&) = delete;

private:
    [[maybe_unused]] int saved_threads_ = 1;  // unused in builds without OpenMP
};

}  // namespace cvxbiclustr::blas
