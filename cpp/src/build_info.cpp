#include "cvxbiclustr/build_info.hpp"

#include "cvxbiclustr/blas.hpp"

#if defined(CVXBICLUSTR_HAVE_OPENMP)
#include <omp.h>
#endif

#ifndef CVXBICLUSTR_VERSION
#define CVXBICLUSTR_VERSION "unknown"
#endif

namespace cvxbiclustr {

BuildInfo build_info() {
    BuildInfo info;
    info.version = CVXBICLUSTR_VERSION;
    info.blas_backend = blas::backend_name();
#if defined(CVXBICLUSTR_HAVE_OPENMP)
    info.openmp = true;
    info.max_threads = omp_get_max_threads();
#endif
#if defined(CVXBICLUSTR_LEGACY_RNG)
    info.legacy_rng = true;
#endif
#if defined(__clang__)
    info.compiler = std::string("clang ") + __clang_version__;
#elif defined(__GNUC__)
    info.compiler = std::string("gcc ") + __VERSION__;
#elif defined(_MSC_VER)
    info.compiler = "msvc " + std::to_string(_MSC_VER);
#else
    info.compiler = "unknown";
#endif
    return info;
}

}  // namespace cvxbiclustr
