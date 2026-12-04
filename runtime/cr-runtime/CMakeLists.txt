find_package(Threads REQUIRED)
find_package(SDL3 QUIET)

if(NOT SDL3_FOUND)
    include(FetchContent)
    message(STATUS "[cr-runtime] System SDL3 not found; fetching SDL3 via FetchContent...")
    set(SDL_TEST_LIBRARY OFF CACHE BOOL "" FORCE)
    set(SDL_TESTS OFF CACHE BOOL "" FORCE)
    set(SDL_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(SDL_STATIC ON CACHE BOOL "" FORCE)
    set(SDL_SHARED OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
        SDL3
        GIT_REPOSITORY https://github.com/libsdl-org/SDL.git
        GIT_TAG release-3.2.8
        GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(SDL3)
endif()

add_library(cr-runtime STATIC
    src/memory.cpp
    src/dispatch.cpp
    src/wii_loader.cpp
    src/gx_texture.cpp
    src/gx_fifo.cpp
    src/gpu_metal.cpp
    src/renderer.cpp
    src/audio.cpp
    src/os_threads.cpp
    src/hle_nand.cpp
    src/hle_boot.cpp
)

target_include_directories(cr-runtime
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

if(TARGET SDL3::SDL3)
    set(CR_SDL3_TARGET SDL3::SDL3)
elseif(TARGET SDL3::SDL3-static)
    set(CR_SDL3_TARGET SDL3::SDL3-static)
else()
    set(CR_SDL3_TARGET SDL3-static)
endif()

target_link_libraries(cr-runtime
    PUBLIC
        ${CR_SDL3_TARGET}
        Threads::Threads
)

if(WIN32)
    target_compile_definitions(cr-runtime PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
endif()
if(MSVC)
    target_compile_options(cr-runtime PUBLIC /utf-8)
endif()

target_compile_features(cr-runtime PUBLIC cxx_std_20)
