#include "cvxbiclustr/blas.hpp"

#include <limits>
#include <stdexcept>

#if defined(CVXBICLUSTR_BLAS_ACCELERATE)
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif

#if defined(CVXBICLUSTR_HAVE_OPENMP)
#include <omp.h>
#endif

#ifndef CVXBICLUSTR_BLAS_BACKEND_NAME
#define CVXBICLUSTR_BLAS_BACKEND_NAME "unknown"
#endif

namespace cvxbiclustr::blas {
namespace {

#if defined(OPENBLAS_VERSION)
using blas_int = blasint;  // 64-bit for ILP64 builds of OpenBLAS
#else
using blas_int = int;
#endif

blas_int to_blas_int(index_t n) {
    if (n < 0 || n > static_cast<index_t>(std::numeric_limits<blas_int>::max())) {
        throw std::overflow_error("cvxbiclustr: vector length exceeds the range of the BLAS integer type");
    }
    return static_cast<blas_int>(n);
}

}  // namespace

double nrm2(index_t n, const double* x, index_t incx) {
    return cblas_dnrm2(to_blas_int(n), x, to_blas_int(incx));
}

double dot(index_t n, const double* x, const double* y) {
    return cblas_ddot(to_blas_int(n), x, 1, y, 1);
}

void scal(index_t n, double alpha, double* x, index_t incx) {
    cblas_dscal(to_blas_int(n), alpha, x, to_blas_int(incx));
}

void axpy(index_t n, double alpha, const double* x, double* y) {
    cblas_daxpy(to_blas_int(n), alpha, x, 1, y, 1);
}

void copy(index_t n, const double* x, index_t incx, double* y, index_t incy) {
    cblas_dcopy(to_blas_int(n), x, to_blas_int(incx), y, to_blas_int(incy));
}

const char* backend_name() noexcept {
    return CVXBICLUSTR_BLAS_BACKEND_NAME;
}

SerialBlasGuard::SerialBlasGuard() noexcept {
#if defined(CVXBICLUSTR_HAVE_OPENMP)
    saved_threads_ = omp_get_max_threads();
    omp_set_num_threads(1);
#endif
}

SerialBlasGuard::~SerialBlasGuard() {
#if defined(CVXBICLUSTR_HAVE_OPENMP)
    omp_set_num_threads(saved_threads_);
#endif
}

}  // namespace cvxbiclustr::blas
