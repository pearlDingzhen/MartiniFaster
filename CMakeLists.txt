cmake_minimum_required(VERSION 3.18)
project(MartiniFaster LANGUAGES CXX)

option(MF_ENABLE_CUDA "Build the single-GPU simulation engine" ON)
option(MF_ENABLE_XTC "Enable XTC output in mf_gpu using libxdrfile" OFF)
include(CTest)
include(GNUInstallDirs)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(mf_core STATIC
    src/core/io.cpp
    src/core/force.cpp
    src/core/fast.cpp
    src/core/integrator.cpp
    src/core/ensemble.cpp)
target_include_directories(mf_core PUBLIC src/core)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(mf_core PRIVATE -Wall -Wextra -Wpedantic)
    # Keep accumulation consistent between force-only and virial evaluations.
    set_source_files_properties(src/core/fast.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()

add_executable(martinifaster src/core/main.cpp)
target_link_libraries(martinifaster PRIVATE mf_core)
install(TARGETS martinifaster RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

if(MF_ENABLE_CUDA)
    set(CMAKE_CUDA_ARCHITECTURES 89 CACHE STRING "CUDA architectures to target")
    enable_language(CUDA)
    add_executable(mf_gpu
        src/cuda/gpu_main.cpp
        src/cuda/small/resident.cu
        src/cuda/cell/resident.cu
        src/cuda/standard/resident.cu
        src/cuda/overlap/resident.cu
        src/cuda/short/resident.cu
        src/cuda/spark/resident.cu
        src/cuda/clone/resident.cu
        src/core/xtc.cpp)
    set_target_properties(mf_gpu PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    target_include_directories(mf_gpu PRIVATE src/cuda)
    target_link_libraries(mf_gpu PRIVATE mf_core)
    target_compile_options(mf_gpu PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>
        $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
    if(MF_ENABLE_XTC)
        find_path(XDRFILE_INCLUDE_DIR xdrfile_xtc.h PATH_SUFFIXES xdrfile REQUIRED)
        find_library(XDRFILE_LIBRARY xdrfile REQUIRED)
        target_compile_definitions(mf_gpu PRIVATE MF_HAVE_XTC)
        target_include_directories(mf_gpu SYSTEM PRIVATE ${XDRFILE_INCLUDE_DIR})
        target_link_libraries(mf_gpu PRIVATE ${XDRFILE_LIBRARY})
    endif()
    install(TARGETS mf_gpu RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
elseif(MF_ENABLE_XTC)
    message(FATAL_ERROR "XTC output requires MF_ENABLE_CUDA=ON")
endif()

if(BUILD_TESTING)
    add_test(NAME cpu_help COMMAND martinifaster --help)
    if(MF_ENABLE_CUDA)
        # This test exits before creating a CUDA context.
        add_test(NAME gpu_help COMMAND mf_gpu --help)
    endif()
    find_package(Python3 3.8 COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME toy_physics COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/smoke.py $<TARGET_FILE:martinifaster>)
        add_test(NAME cpu_continuation COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/continuation.py $<TARGET_FILE:martinifaster>)
    else()
        message(WARNING "Python 3.8+ was not found. Physics and continuation tests will be skipped.")
    endif()
endif()
