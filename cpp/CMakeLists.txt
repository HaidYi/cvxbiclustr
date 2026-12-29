include(GNUInstallDirs)

add_library(cvxbiclustr_core
  src/blas.cpp
  src/build_info.cpp
  src/difference_operator.cpp
  src/fasta.cpp
  src/graph.cpp
  src/kernels.cpp
  src/path.cpp
  src/pgd.cpp
  src/problem.cpp
  src/runtime.cpp
  src/sparse_matrix.cpp)
add_library(cvxbiclustr::core ALIAS cvxbiclustr_core)

target_compile_features(cvxbiclustr_core PUBLIC cxx_std_17)
set_target_properties(cvxbiclustr_core PROPERTIES
  CXX_EXTENSIONS OFF
  POSITION_INDEPENDENT_CODE ON
  OUTPUT_NAME cvxbiclustr
  EXPORT_NAME core)
target_include_directories(cvxbiclustr_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_link_libraries(cvxbiclustr_core PRIVATE cvxbiclustr::blas)
target_compile_definitions(cvxbiclustr_core PRIVATE
  CVXBICLUSTR_VERSION="${PROJECT_VERSION}"
  CVXBICLUSTR_BLAS_BACKEND_NAME="${CVXBICLUSTR_BLAS_BACKEND}")
target_compile_options(cvxbiclustr_core PRIVATE
  $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic>
  $<$<CXX_COMPILER_ID:MSVC>:/W4>)

if(CVXBICLUSTR_HAVE_OPENMP)
  target_link_libraries(cvxbiclustr_core PRIVATE OpenMP::OpenMP_CXX)
  target_compile_definitions(cvxbiclustr_core PRIVATE CVXBICLUSTR_HAVE_OPENMP=1)
else()
  target_compile_options(cvxbiclustr_core PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wno-unknown-pragmas>)
endif()

if(CVXBICLUSTR_LEGACY_RNG)
  target_compile_definitions(cvxbiclustr_core PRIVATE CVXBICLUSTR_LEGACY_RNG=1)
  message(STATUS "cvxbiclustr: legacy C rand() step-size probe enabled (regression-test build)")
endif()

# ----------------------------------------------------------------------- install
# The Python wheel only needs the extension module; the C++ library, headers and CMake
# package files are installed for standalone C++ builds (replaces `make install` of 0.3).
if(NOT SKBUILD)
  include(CMakePackageConfigHelpers)
  set_target_properties(cvxbiclustr_blas PROPERTIES EXPORT_NAME blas)
  set(_cvx_cmake_dir "${CMAKE_INSTALL_LIBDIR}/cmake/cvxbiclustr")

  install(TARGETS cvxbiclustr_core cvxbiclustr_blas
          EXPORT cvxbiclustrTargets
          ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
          LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
          RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
  install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
  install(EXPORT cvxbiclustrTargets NAMESPACE cvxbiclustr:: DESTINATION ${_cvx_cmake_dir})

  configure_package_config_file(
    "${PROJECT_SOURCE_DIR}/cmake/cvxbiclustrConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/cvxbiclustrConfig.cmake"
    INSTALL_DESTINATION ${_cvx_cmake_dir})
  write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/cvxbiclustrConfigVersion.cmake"
    COMPATIBILITY SameMinorVersion)
  install(FILES "${CMAKE_CURRENT_BINARY_DIR}/cvxbiclustrConfig.cmake"
                "${CMAKE_CURRENT_BINARY_DIR}/cvxbiclustrConfigVersion.cmake"
          DESTINATION ${_cvx_cmake_dir})
endif()
