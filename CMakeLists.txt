cmake_minimum_required(VERSION 3.18...3.31)

# When built through scikit-build-core the version comes from pyproject.toml.
if(DEFINED SKBUILD_PROJECT_VERSION)
  set(_cvxbiclustr_version "${SKBUILD_PROJECT_VERSION}")
else()
  set(_cvxbiclustr_version "0.4.0")
endif()

project(cvxbiclustr
  VERSION ${_cvxbiclustr_version}
  DESCRIPTION "Convex biclustering with problem compression (COBRAC)"
  LANGUAGES CXX)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

if(SKBUILD)
  set(_cvx_default_python ON)
else()
  set(_cvx_default_python OFF)
endif()

option(CVXBICLUSTR_USE_OPENMP "Parallelize the numerical kernels with OpenMP" ON)
option(CVXBICLUSTR_BUILD_PYTHON "Build the pybind11 extension module" ${_cvx_default_python})
option(CVXBICLUSTR_BUILD_TESTS "Build the C++ unit tests" OFF)
option(CVXBICLUSTR_LEGACY_RNG
  "Draw the FASTA step-size probe vectors with the C library rand(), exactly as cvxclustr 0.3 did. \
Only useful for bit-level regression tests against the legacy implementation." OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

include(CvxbiclustrDependencies)

add_subdirectory(cpp)

if(CVXBICLUSTR_BUILD_TESTS)
  enable_testing()
  add_subdirectory(cpp/tests)
endif()

# ------------------------------------------------------------------ Python module
if(CVXBICLUSTR_BUILD_PYTHON)
  set(PYBIND11_FINDPYTHON ON)
  find_package(Python 3.9 REQUIRED COMPONENTS Interpreter Development.Module)
  find_package(pybind11 2.12 CONFIG REQUIRED)

  pybind11_add_module(_core MODULE cpp/bindings/python_module.cpp)
  target_link_libraries(_core PRIVATE cvxbiclustr::core)
  target_compile_definitions(_core PRIVATE CVXBICLUSTR_VERSION_INFO="${PROJECT_VERSION}")

  # Keep the run-time search path to the BLAS / OpenMP libraries we linked against
  # (conda / Homebrew prefixes are not on the default loader path).
  set_target_properties(_core PROPERTIES INSTALL_RPATH_USE_LINK_PATH ON)

  install(TARGETS _core LIBRARY DESTINATION cvxbiclustr)
  # Example data sets shipped with the package (see cvxbiclustr.datasets).
  install(FILES data/president.csv data/lung100.csv data/lung500.csv
          DESTINATION cvxbiclustr/datasets)
endif()
