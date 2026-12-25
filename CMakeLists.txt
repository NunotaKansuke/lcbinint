cmake_minimum_required(VERSION 3.16)
project(lcbinint LANGUAGES CXX)
find_package(Threads REQUIRED)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

include(CTest)

option(LCBININT_BUILD_PYTHON "Build pybind11 Python extension" ON)
option(LCBININT_ENABLE_OPENMP "Parallelize independent parameter rows" ON)
option(LCBININT_ENABLE_JAX_FFI "Build the experimental JAX CPU FFI handler" ON)
option(LCBININT_BUILD_TESTS "Build lcbinint standalone tests" ${BUILD_TESTING})

if(LCBININT_ENABLE_OPENMP)
    find_package(OpenMP QUIET)
endif()

find_package(GSL QUIET)
if(NOT GSL_FOUND)
    set(LCBININT_GSL_HINTS)
    if(DEFINED ENV{GSL_ROOT})
        list(APPEND LCBININT_GSL_HINTS "$ENV{GSL_ROOT}")
    endif()
    list(APPEND LCBININT_GSL_HINTS
        "$ENV{HOME}/local/gsl")
    find_path(GSL_INCLUDE_DIR gsl/gsl_poly.h
        HINTS
            ${LCBININT_GSL_HINTS}
        PATH_SUFFIXES include
        PATHS
            "/usr/include"
            "/usr/local/include")
    find_library(GSL_LIBRARY gsl
        HINTS
            ${LCBININT_GSL_HINTS}
        PATH_SUFFIXES lib lib64
        PATHS
            "/usr/lib64"
            "/usr/lib"
            "/usr/local/lib")
    find_library(GSLCBLAS_LIBRARY gslcblas
        HINTS
            ${LCBININT_GSL_HINTS}
        PATH_SUFFIXES lib lib64
        PATHS
            "/usr/lib64"
            "/usr/lib"
            "/usr/local/lib")
    if(NOT GSL_INCLUDE_DIR OR NOT GSL_LIBRARY OR NOT GSLCBLAS_LIBRARY)
        message(FATAL_ERROR "GSL was not found. Set GSL_ROOT or install GSL development headers/libraries.")
    endif()
    add_library(GSL::gsl UNKNOWN IMPORTED)
    set_target_properties(GSL::gsl PROPERTIES
        IMPORTED_LOCATION "${GSL_LIBRARY}"
        INTERFACE_INCLUDE_DIRECTORIES "${GSL_INCLUDE_DIR}")
    add_library(GSL::gslcblas UNKNOWN IMPORTED)
    set_target_properties(GSL::gslcblas PROPERTIES IMPORTED_LOCATION "${GSLCBLAS_LIBRARY}")
endif()

# Leaf layer: finite/point-source magnification kernels + root solvers.
# No dependency on model/, lc/, or obs/ (see .note/session-2026-07-18-final-review.md, A5).
add_library(lcbinint_magnification
    src/lcbinint/magnification/algebraic_boundary/triple/polar_contact.cpp
    src/lcbinint/magnification/algebraic_boundary/triple/angular_uniform.cpp
    src/lcbinint/magnification/algebraic_boundary_autodiff.cpp
    src/lcbinint/magnification/component_certificate.cpp
    src/lcbinint/magnification/finite_source_magnifier.cpp
    src/lcbinint/magnification/point_source_magnifier.cpp
    src/lcbinint/magnification/probe_diagnostics.cpp
    src/lcbinint/math/polynomial_roots.cpp
    src/lcbinint/magnification/astrometry.cpp
    src/lcbinint/magnification/astrometry_triple.cpp
    src/lcbinint/magnification/astrometry_binary.cpp
    third_party/skowron_gould/SkowronGould.cpp)
target_include_directories(lcbinint_magnification
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/skowron_gould")
# Explicit high-precision arithmetic used by boundary root/contact refinement.
target_link_libraries(lcbinint_magnification PUBLIC GSL::gsl GSL::gslcblas m quadmath Threads::Threads)

# Lens/trajectory model + light-curve/likelihood API; depends on lcbinint_magnification.
add_library(lcbinint_lightcurve
    src/lcbinint/lcbinint.cpp
    src/lcbinint/model/lens_model.cpp
    src/lcbinint/model/lens_parameters.cpp
    src/lcbinint/model/lens_system.cpp
    src/lcbinint/model/orbital_motion.cpp
    src/lcbinint/model/triple_lens_geometry.cpp
    src/lcbinint/model/trajectory.cpp
    src/lcbinint/lc/light_curve.cpp
    src/lcbinint/obs/coordinates.cpp)
target_include_directories(lcbinint_lightcurve
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_definitions(lcbinint_lightcurve PRIVATE
    LCBININT_EARTH_EPHEMERIS_PATH="${CMAKE_CURRENT_SOURCE_DIR}/data/earth_orbital_parallax_table.txt")
target_link_libraries(lcbinint_lightcurve PUBLIC lcbinint_magnification)
if(OpenMP_CXX_FOUND)
    target_link_libraries(lcbinint_lightcurve PUBLIC OpenMP::OpenMP_CXX)
    target_compile_definitions(lcbinint_lightcurve PUBLIC LCBININT_HAS_OPENMP=1)
endif()

if(LCBININT_BUILD_TESTS)
    add_executable(test_core tests/unit/test_core.cpp)
    target_include_directories(test_core PRIVATE third_party/skowron_gould)
    target_link_libraries(test_core PRIVATE lcbinint_lightcurve)
    add_test(NAME unit_core COMMAND test_core)
    add_executable(test_point_images tests/unit/test_point_images.cpp)
    target_link_libraries(test_point_images PRIVATE lcbinint_lightcurve)
    add_test(NAME point_images COMMAND test_point_images)
    add_subdirectory(tests/triple_algebraic)
endif()

add_executable(benchmark_point_hex EXCLUDE_FROM_ALL tests/diagnostics/benchmark_point_hex.cpp)
target_link_libraries(benchmark_point_hex PRIVATE lcbinint_lightcurve)

add_executable(benchmark_binary_host EXCLUDE_FROM_ALL benchmarks/binary_angular_audit/host.cpp)
target_link_libraries(benchmark_binary_host PRIVATE lcbinint_magnification lcbinint_lightcurve)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    add_executable(benchmark_binary_libm EXCLUDE_FROM_ALL
        benchmarks/binary_angular_audit/host.cpp benchmarks/binary_angular_audit/host_math.cpp)
    target_compile_definitions(benchmark_binary_libm PRIVATE LCBININT_TRACE_LIBM)
    target_link_options(benchmark_binary_libm PRIVATE
        -Wl,--wrap=sin -Wl,--wrap=cos -Wl,--wrap=sincos -Wl,--wrap=sincosl -Wl,--wrap=hypot)
    target_link_libraries(benchmark_binary_libm PRIVATE lcbinint_magnification lcbinint_lightcurve)
endif()

# The same optional tangent kernel is used by native C++ and Python.
add_library(lcbinint_fused_gradient STATIC
    src/lcbinint/magnification/algebraic_boundary/fused_gradient.cpp)
target_include_directories(lcbinint_fused_gradient PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/skowron_gould")
target_link_libraries(lcbinint_fused_gradient PUBLIC GSL::gsl GSL::gslcblas m quadmath Threads::Threads)
target_link_libraries(lcbinint_magnification PUBLIC lcbinint_fused_gradient)
target_compile_options(lcbinint_fused_gradient PRIVATE
    $<$<CXX_COMPILER_ID:GNU>:-fext-numeric-literals>)


if(LCBININT_BUILD_PYTHON)
    find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
    execute_process(
        COMMAND ${Python3_EXECUTABLE} -m pybind11 --cmakedir
        RESULT_VARIABLE LCBININT_PYBIND11_RESULT
        OUTPUT_VARIABLE LCBININT_PYBIND11_CMAKE_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET)
    if(LCBININT_PYBIND11_RESULT EQUAL 0)
        list(PREPEND CMAKE_PREFIX_PATH "${LCBININT_PYBIND11_CMAKE_DIR}")
        set(pybind11_DIR "${LCBININT_PYBIND11_CMAKE_DIR}" CACHE PATH
            "pybind11 CMake package directory" FORCE)
    endif()
    find_package(pybind11 CONFIG REQUIRED)

    pybind11_add_module(lcbinint_python
        python/lcbinint_pybind.cpp
        python/bind_lc.cpp
        python/bind_triple_algebraic.cpp
        python/bind_obs.cpp
        python/bind_jax_ir.cpp
        python/bind_astrometry.cpp)
    target_link_libraries(lcbinint_python PRIVATE lcbinint_lightcurve)
    if(LCBININT_BUILD_TESTS)
        add_test(NAME triple_public_api COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/triple_algebraic/test_public.py
            --build ${CMAKE_CURRENT_BINARY_DIR})
        set_tests_properties(triple_public_api PROPERTIES
            ENVIRONMENT "OPENBLAS_NUM_THREADS=1;PYTHONDONTWRITEBYTECODE=1")
    endif()
    if(LCBININT_ENABLE_JAX_FFI)
        execute_process(
            COMMAND ${Python3_EXECUTABLE} -c
                "import jax.ffi; print(jax.ffi.include_dir())"
            RESULT_VARIABLE LCBININT_JAX_INCLUDE_RESULT
            OUTPUT_VARIABLE LCBININT_JAX_INCLUDE_DIR
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET)
        if(LCBININT_JAX_INCLUDE_RESULT EQUAL 0
                AND EXISTS "${LCBININT_JAX_INCLUDE_DIR}/xla/ffi/api/ffi.h")
            target_include_directories(
                lcbinint_python PRIVATE "${LCBININT_JAX_INCLUDE_DIR}")
            target_compile_definitions(
                lcbinint_python PRIVATE LCBININT_HAS_JAX_FFI=1)
            message(STATUS "Building JAX CPU FFI handler")
        else()
            message(FATAL_ERROR
                "JAX headers were not found while LCBININT_ENABLE_JAX_FFI is ON. "
                "Install jax in the build environment or configure "
                "-DLCBININT_ENABLE_JAX_FFI=OFF explicitly.")
        endif()
    endif()
    set_target_properties(lcbinint_python PROPERTIES OUTPUT_NAME _lcbinint)
    # Copy Python package files to build dir so `import lcbinint` works from build/
    add_custom_command(TARGET lcbinint_python POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_directory
            ${CMAKE_CURRENT_SOURCE_DIR}/python/lcbinint
            ${CMAKE_CURRENT_BINARY_DIR}/lcbinint
        COMMAND ${CMAKE_COMMAND} -E copy_directory
            ${CMAKE_CURRENT_SOURCE_DIR}/python/lcbinint_jax
            ${CMAKE_CURRENT_BINARY_DIR}/lcbinint_jax
        COMMAND ${CMAKE_COMMAND} -E make_directory
            ${CMAKE_CURRENT_BINARY_DIR}/lcbinint_jax/data
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${CMAKE_CURRENT_SOURCE_DIR}/data/earth_orbital_parallax_table.txt
            ${CMAKE_CURRENT_BINARY_DIR}/lcbinint_jax/data/earth_orbital_parallax_table.txt
        COMMAND ${CMAKE_COMMAND} -E copy
            $<TARGET_FILE:lcbinint_python>
            ${CMAKE_CURRENT_BINARY_DIR}/lcbinint/$<TARGET_FILE_NAME:lcbinint_python>
        COMMENT "Copying lcbinint Python packages to build dir")
    get_filename_component(LCBININT_GSL_LIBRARY_DIR "${GSL_LIBRARY}" DIRECTORY)
    if(LCBININT_GSL_LIBRARY_DIR)
        set_target_properties(lcbinint_python PROPERTIES
            BUILD_RPATH "${LCBININT_GSL_LIBRARY_DIR}"
            INSTALL_RPATH "${LCBININT_GSL_LIBRARY_DIR}")
    endif()
    install(TARGETS lcbinint_python LIBRARY DESTINATION lcbinint)
else()
    message(STATUS "Python extension disabled")
endif()

install(TARGETS lcbinint_magnification lcbinint_lightcurve lcbinint_fused_gradient)
install(DIRECTORY include/lcbinint DESTINATION include)
install(FILES data/earth_orbital_parallax_table.txt DESTINATION share/lcbinint/data)
# Install data beside the package too: importlib.resources then works from a
# wheel without relying on a source-checkout-relative path.
install(FILES data/earth_orbital_parallax_table.txt DESTINATION lcbinint_jax/data)
install(FILES data/earth_orbital_parallax_table.txt DESTINATION lcbinint/data)
