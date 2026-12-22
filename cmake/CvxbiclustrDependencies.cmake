# Locates the third-party dependencies of the cvxbiclustr C++ core.
#
# Provides
#   cvxbiclustr::blas            INTERFACE target carrying the CBLAS headers / libraries
#   CVXBICLUSTR_BLAS_BACKEND     name of the BLAS implementation that was selected
#   CVXBICLUSTR_HAVE_OPENMP      TRUE when OpenMP::OpenMP_CXX is available
#
# Inputs
#   CVXBICLUSTR_BLAS             auto (default) | OpenBLAS | Accelerate | Generic
#   CVXBICLUSTR_USE_OPENMP       ON/OFF

include_guard(GLOBAL)

# Package managers that keep libraries outside of the default search paths.
if(DEFINED ENV{CONDA_PREFIX})
  list(APPEND CMAKE_PREFIX_PATH "$ENV{CONDA_PREFIX}")
endif()
if(APPLE)
  # Homebrew installs openblas and libomp as keg-only formulae.
  foreach(_brew_root IN ITEMS /opt/homebrew/opt /usr/local/opt)
    foreach(_formula IN ITEMS openblas libomp)
      if(EXISTS "${_brew_root}/${_formula}")
        list(APPEND CMAKE_PREFIX_PATH "${_brew_root}/${_formula}")
      endif()
    endforeach()
  endforeach()
endif()

# --------------------------------------------------------------------------- BLAS
set(CVXBICLUSTR_BLAS "auto" CACHE STRING "BLAS backend: auto, OpenBLAS, Accelerate or Generic")
set_property(CACHE CVXBICLUSTR_BLAS PROPERTY STRINGS auto OpenBLAS Accelerate Generic)
string(TOLOWER "${CVXBICLUSTR_BLAS}" _cvx_blas_request)

set(CVXBICLUSTR_BLAS_BACKEND "")
add_library(cvxbiclustr_blas INTERFACE)
add_library(cvxbiclustr::blas ALIAS cvxbiclustr_blas)

if(_cvx_blas_request STREQUAL "auto" OR _cvx_blas_request STREQUAL "openblas")
  find_package(OpenBLAS CONFIG QUIET)
  set(_cvx_openblas_hints "")
  if(OpenBLAS_FOUND)
    foreach(_lib IN LISTS OpenBLAS_LIBRARIES)
      get_filename_component(_dir "${_lib}" DIRECTORY)
      list(APPEND _cvx_openblas_hints "${_dir}")
    endforeach()
  endif()
  find_library(CVXBICLUSTR_OPENBLAS_LIBRARY NAMES openblas openblasp openblas64_
               HINTS ${_cvx_openblas_hints})
  if(CVXBICLUSTR_OPENBLAS_LIBRARY)
    # Take cblas.h from the same installation as the library first: on macOS the default
    # search would otherwise pick Accelerate's cblas.h from vecLib.framework.
    get_filename_component(_cvx_openblas_prefix "${CVXBICLUSTR_OPENBLAS_LIBRARY}" DIRECTORY)
    get_filename_component(_cvx_openblas_prefix "${_cvx_openblas_prefix}" DIRECTORY)
    find_path(CVXBICLUSTR_OPENBLAS_INCLUDE_DIR NAMES cblas.h
              HINTS ${OpenBLAS_INCLUDE_DIRS} "${_cvx_openblas_prefix}/include"
              PATH_SUFFIXES openblas openblas-pthread openblas-openmp
              NO_DEFAULT_PATH)
    set(_cvx_saved_find_framework "${CMAKE_FIND_FRAMEWORK}")
    set(CMAKE_FIND_FRAMEWORK NEVER)
    find_path(CVXBICLUSTR_OPENBLAS_INCLUDE_DIR NAMES cblas.h
              PATH_SUFFIXES openblas openblas-pthread openblas-openmp)
    set(CMAKE_FIND_FRAMEWORK "${_cvx_saved_find_framework}")
  endif()
  if(CVXBICLUSTR_OPENBLAS_LIBRARY AND CVXBICLUSTR_OPENBLAS_INCLUDE_DIR)
    target_include_directories(cvxbiclustr_blas INTERFACE "${CVXBICLUSTR_OPENBLAS_INCLUDE_DIR}")
    target_link_libraries(cvxbiclustr_blas INTERFACE "${CVXBICLUSTR_OPENBLAS_LIBRARY}")
    set(CVXBICLUSTR_BLAS_BACKEND "OpenBLAS")
  elseif(_cvx_blas_request STREQUAL "openblas")
    message(FATAL_ERROR "OpenBLAS was requested but not found. Install it (e.g. `conda install openblas`, "
                        "`brew install openblas` or `apt install libopenblas-dev`) or set CMAKE_PREFIX_PATH.")
  endif()
endif()

if(NOT CVXBICLUSTR_BLAS_BACKEND AND APPLE
   AND (_cvx_blas_request STREQUAL "auto" OR _cvx_blas_request STREQUAL "accelerate"))
  find_library(CVXBICLUSTR_ACCELERATE_FRAMEWORK Accelerate)
  if(CVXBICLUSTR_ACCELERATE_FRAMEWORK)
    target_link_libraries(cvxbiclustr_blas INTERFACE "${CVXBICLUSTR_ACCELERATE_FRAMEWORK}")
    target_compile_definitions(cvxbiclustr_blas INTERFACE CVXBICLUSTR_BLAS_ACCELERATE ACCELERATE_NEW_LAPACK)
    set(CVXBICLUSTR_BLAS_BACKEND "Accelerate")
  endif()
endif()

if(NOT CVXBICLUSTR_BLAS_BACKEND
   AND (_cvx_blas_request STREQUAL "auto" OR _cvx_blas_request STREQUAL "generic"))
  find_package(BLAS)
  find_library(CVXBICLUSTR_CBLAS_LIBRARY NAMES cblas)
  find_path(CVXBICLUSTR_CBLAS_INCLUDE_DIR NAMES cblas.h)
  if(BLAS_FOUND AND CVXBICLUSTR_CBLAS_INCLUDE_DIR)
    target_include_directories(cvxbiclustr_blas INTERFACE "${CVXBICLUSTR_CBLAS_INCLUDE_DIR}")
    if(CVXBICLUSTR_CBLAS_LIBRARY)
      target_link_libraries(cvxbiclustr_blas INTERFACE "${CVXBICLUSTR_CBLAS_LIBRARY}")
    endif()
    target_link_libraries(cvxbiclustr_blas INTERFACE ${BLAS_LIBRARIES})
    set(CVXBICLUSTR_BLAS_BACKEND "Generic")
  endif()
endif()

if(NOT CVXBICLUSTR_BLAS_BACKEND)
  message(FATAL_ERROR
    "No CBLAS implementation found (CVXBICLUSTR_BLAS=${CVXBICLUSTR_BLAS}).\n"
    "Install OpenBLAS: `conda install -c conda-forge openblas`, `brew install openblas` "
    "or `apt install libopenblas-dev`.")
endif()
message(STATUS "cvxbiclustr: BLAS backend = ${CVXBICLUSTR_BLAS_BACKEND}")

# ------------------------------------------------------------------------- OpenMP
set(CVXBICLUSTR_HAVE_OPENMP FALSE)
if(CVXBICLUSTR_USE_OPENMP)
  find_package(OpenMP COMPONENTS CXX QUIET)
  if(NOT OpenMP_CXX_FOUND AND CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang")
    # AppleClang understands OpenMP pragmas but ships without the runtime: point it at an
    # llvm-openmp installation (conda-forge `llvm-openmp` or Homebrew `libomp`).
    find_path(CVXBICLUSTR_OMP_INCLUDE_DIR NAMES omp.h)
    find_library(CVXBICLUSTR_OMP_LIBRARY NAMES omp)
    if(CVXBICLUSTR_OMP_INCLUDE_DIR AND CVXBICLUSTR_OMP_LIBRARY)
      set(OpenMP_CXX_FLAGS "-Xclang -fopenmp -I${CVXBICLUSTR_OMP_INCLUDE_DIR}" CACHE STRING "" FORCE)
      set(OpenMP_CXX_LIB_NAMES "omp" CACHE STRING "" FORCE)
      set(OpenMP_omp_LIBRARY "${CVXBICLUSTR_OMP_LIBRARY}" CACHE FILEPATH "" FORCE)
      find_package(OpenMP COMPONENTS CXX QUIET)
    endif()
  endif()
  if(OpenMP_CXX_FOUND)
    set(CVXBICLUSTR_HAVE_OPENMP TRUE)
    message(STATUS "cvxbiclustr: OpenMP ${OpenMP_CXX_VERSION} enabled")
  else()
    message(WARNING
      "OpenMP was not found; building a single-threaded version. On macOS install the runtime with "
      "`conda install -c conda-forge llvm-openmp` or `brew install libomp`.")
  endif()
else()
  message(STATUS "cvxbiclustr: OpenMP disabled (CVXBICLUSTR_USE_OPENMP=OFF)")
endif()
