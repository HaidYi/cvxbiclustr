#pragma once

#include <string>

namespace cvxbiclustr {

/// Compile-time configuration of the library.
struct BuildInfo {
    std::string version;       ///< library version
    std::string blas_backend;  ///< BLAS implementation linked in (OpenBLAS, Accelerate, ...)
    bool openmp = false;       ///< built with OpenMP support
    int max_threads = 1;       ///< threads OpenMP would use by default (1 without OpenMP)
    bool legacy_rng = false;   ///< FASTA probes drawn with C rand() (regression-test builds)
    std::string compiler;      ///< compiler identification
};

[[nodiscard]] BuildInfo build_info();

}  // namespace cvxbiclustr
