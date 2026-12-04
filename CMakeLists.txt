cmake_minimum_required(VERSION 3.24)
project(captain-rainbow-recomp VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(CR_BUILD_TESTS "Build unit tests" ON)
set(CR_RECOMP_GENERATED_DIR "" CACHE PATH "Path to directory containing cr-recomp generated sources")

if(MSVC)
    add_compile_definitions(NOMINMAX _CRT_SECURE_NO_WARNINGS)
    add_compile_options(/utf-8)
endif()

add_subdirectory(runtime/cr-runtime)
add_subdirectory(tools/cr-recomp)
add_subdirectory(tools/cr-builder)

if(CR_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests/ppc_tests)
endif()

if(CR_RECOMP_GENERATED_DIR AND EXISTS "${CR_RECOMP_GENERATED_DIR}/CMakeLists.txt")
    add_subdirectory("${CR_RECOMP_GENERATED_DIR}" "${CMAKE_BINARY_DIR}/generated")
    add_subdirectory(tools/cr-player)
endif()
