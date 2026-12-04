if(CR_PLATFORM_PS3)
    add_library(cr-runtime STATIC
        src/memory.cpp
        src/dispatch.cpp
        src/wii_loader.cpp
        src/gx_texture.cpp
        src/gx_fifo.cpp
        src/gpu_rsx.cpp
        src/input_ps3.cpp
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
    target_compile_definitions(cr-runtime PUBLIC CR_PLATFORM_PS3=1)

    # Compile specialized RSX Cg shaders (.vcg / .fcg -> .vpo / .fpo -> cr_gx_rsx_shaders.hpp)
    find_program(CR_CGCOMP_EXECUTABLE NAMES cgcomp
        HINTS "${PS3DEV}/bin" "$ENV{PS3DEV}/bin")
    if(CR_CGCOMP_EXECUTABLE)
        set(CR_RSX_SHADER_OUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated_rsx_shaders")
        file(MAKE_DIRECTORY "${CR_RSX_SHADER_OUT_DIR}")
        set(CR_RSX_SHADER_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/shaders/ps3")
        set(CR_RSX_VERT_VPO     "${CR_RSX_SHADER_OUT_DIR}/gx_rsx.vpo")
        set(CR_RSX_PASS_FPO     "${CR_RSX_SHADER_OUT_DIR}/gx_pass_color.fpo")
        set(CR_RSX_MOD_TEX0_FPO "${CR_RSX_SHADER_OUT_DIR}/gx_mod_tex0.fpo")
        set(CR_RSX_NW4R_2S_FPO  "${CR_RSX_SHADER_OUT_DIR}/gx_nw4r_2stage.fpo")
        set(CR_RSX_MULTI_FPO    "${CR_RSX_SHADER_OUT_DIR}/gx_tev_multi.fpo")
        set(CR_RSX_HPP          "${CR_RSX_SHADER_OUT_DIR}/cr_gx_rsx_shaders.hpp")

        set(_cr_cgcomp_env "")
        if(EXISTS "${PS3DEV}/lib/libCg.so")
            set(_cr_cgcomp_env "${CMAKE_COMMAND}" -E env "LD_LIBRARY_PATH=${PS3DEV}/lib:$ENV{LD_LIBRARY_PATH}")
        endif()

        add_custom_command(
            OUTPUT "${CR_RSX_VERT_VPO}" "${CR_RSX_PASS_FPO}" "${CR_RSX_MOD_TEX0_FPO}"
                   "${CR_RSX_NW4R_2S_FPO}" "${CR_RSX_MULTI_FPO}" "${CR_RSX_HPP}"
            COMMAND ${_cr_cgcomp_env} "${CR_CGCOMP_EXECUTABLE}" -v "${CR_RSX_SHADER_SRC_DIR}/gx_rsx.vcg"        "${CR_RSX_VERT_VPO}"
            COMMAND ${_cr_cgcomp_env} "${CR_CGCOMP_EXECUTABLE}" -f "${CR_RSX_SHADER_SRC_DIR}/gx_pass_color.fcg" "${CR_RSX_PASS_FPO}"
            COMMAND ${_cr_cgcomp_env} "${CR_CGCOMP_EXECUTABLE}" -f "${CR_RSX_SHADER_SRC_DIR}/gx_mod_tex0.fcg"   "${CR_RSX_MOD_TEX0_FPO}"
            COMMAND ${_cr_cgcomp_env} "${CR_CGCOMP_EXECUTABLE}" -f "${CR_RSX_SHADER_SRC_DIR}/gx_nw4r_2stage.fcg" "${CR_RSX_NW4R_2S_FPO}"
            COMMAND ${_cr_cgcomp_env} "${CR_CGCOMP_EXECUTABLE}" -f "${CR_RSX_SHADER_SRC_DIR}/gx_tev_multi.fcg"  "${CR_RSX_MULTI_FPO}"
            COMMAND "${CMAKE_COMMAND}"
                "-DOUT_HPP=${CR_RSX_HPP}"
                "-DVERT_VPO=${CR_RSX_VERT_VPO}"
                "-DPASS_FPO=${CR_RSX_PASS_FPO}"
                "-DMOD_TEX0_FPO=${CR_RSX_MOD_TEX0_FPO}"
                "-DNW4R_2S_FPO=${CR_RSX_NW4R_2S_FPO}"
                "-DMULTI_FPO=${CR_RSX_MULTI_FPO}"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/ps3_bin2hpp.cmake"
            DEPENDS
                "${CR_RSX_SHADER_SRC_DIR}/gx_rsx.vcg"
                "${CR_RSX_SHADER_SRC_DIR}/gx_pass_color.fcg"
                "${CR_RSX_SHADER_SRC_DIR}/gx_mod_tex0.fcg"
                "${CR_RSX_SHADER_SRC_DIR}/gx_nw4r_2stage.fcg"
                "${CR_RSX_SHADER_SRC_DIR}/gx_tev_multi.fcg"
                "${CMAKE_CURRENT_SOURCE_DIR}/cmake/ps3_bin2hpp.cmake"
            COMMENT "[cr-runtime] Compiling Wii GX TEV shaders to PS3 RSX Cg microcode"
            VERBATIM
        )
        add_custom_target(cr-gx-rsx-shaders DEPENDS "${CR_RSX_HPP}")
        add_dependencies(cr-runtime cr-gx-rsx-shaders)
        target_include_directories(cr-runtime PRIVATE "${CR_RSX_SHADER_OUT_DIR}")
        target_compile_definitions(cr-runtime PRIVATE CR_HAS_RSX_SHADERS=1)
    else()
        message(WARNING
            "[cr-runtime] PSL1GHT cgcomp was not found; RSX Cg shaders are disabled. "
            "Ensure PS3DEV/bin/cgcomp is installed.")
    endif()

    target_link_libraries(cr-runtime
        PUBLIC
            rsx
            gcm_sys
            audio
            io
            sysutil
            sysmodule
            rt
            lv2
            m
    )
    target_compile_features(cr-runtime PUBLIC cxx_std_20)
    return()
endif()

find_package(Threads REQUIRED)
find_package(SDL3 QUIET)

set(CR_SDL3_TARGET "")
if(SDL3_FOUND)
    if(TARGET SDL3::SDL3)
        set(CR_SDL3_TARGET SDL3::SDL3)
    elseif(TARGET SDL3::SDL3-static)
        set(CR_SDL3_TARGET SDL3::SDL3-static)
    endif()
endif()

if(NOT CR_SDL3_TARGET AND UNIX AND NOT APPLE)
    find_package(PkgConfig QUIET)
    if(PkgConfig_FOUND)
        pkg_check_modules(SDL3_PC QUIET IMPORTED_TARGET sdl3)
        if(SDL3_PC_FOUND)
            message(STATUS "[cr-runtime] Found system SDL3 via pkg-config (${SDL3_PC_VERSION})")
            set(CR_SDL3_TARGET PkgConfig::SDL3_PC)
        endif()
    endif()
endif()

if(NOT CR_SDL3_TARGET)
    include(FetchContent)
    if(NOT FETCHCONTENT_SOURCE_DIR_SDL3 AND EXISTS "${CMAKE_SOURCE_DIR}/build/_deps/sdl3-src/CMakeLists.txt")
        set(FETCHCONTENT_SOURCE_DIR_SDL3 "${CMAKE_SOURCE_DIR}/build/_deps/sdl3-src" CACHE PATH "Cached SDL3 source directory")
        message(STATUS "[cr-runtime] Reusing cached SDL3 source at ${FETCHCONTENT_SOURCE_DIR_SDL3}")
    else()
        message(STATUS "[cr-runtime] System SDL3 not found; fetching SDL3 via FetchContent...")
    endif()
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

    if(UNIX AND NOT APPLE AND NOT SDL_X11 AND NOT SDL_WAYLAND)
        message(WARNING
            "[cr-runtime] SDL3 was built without X11 or Wayland support (missing Linux dev headers). "
            "Windowed mode will fail at runtime. Install libx11-dev, libxext-dev, libxrandr-dev, "
            "libxfixes-dev, libxi-dev, libxcursor-dev, libxkbcommon-dev, and/or libwayland-dev, "
            "or install system libsdl3-dev.")
    endif()

    if(TARGET SDL3::SDL3)
        set(CR_SDL3_TARGET SDL3::SDL3)
    elseif(TARGET SDL3::SDL3-static)
        set(CR_SDL3_TARGET SDL3::SDL3-static)
    else()
        set(CR_SDL3_TARGET SDL3-static)
    endif()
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

# Vulkan SPIR-V shaders (enables hardware Vulkan GPU backend on Linux & Windows).
# Compiles GLSL -> Vulkan 1.0 SPIR-V at build time when glslc or glslangValidator is available.
find_program(CR_GLSLC_EXECUTABLE NAMES glslc
    HINTS "${CMAKE_SOURCE_DIR}/build/_deps/shader-tools/root/usr/bin")
find_program(CR_GLSLANG_EXECUTABLE NAMES glslangValidator
    HINTS "${CMAKE_SOURCE_DIR}/build/_deps/shader-tools/root/usr/bin")
if(CR_GLSLC_EXECUTABLE OR CR_GLSLANG_EXECUTABLE)
    set(CR_SHADER_OUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated_shaders")
    file(MAKE_DIRECTORY "${CR_SHADER_OUT_DIR}")
    set(CR_VERT_SRC "${CMAKE_CURRENT_SOURCE_DIR}/shaders/gx_tev.vert")
    set(CR_FRAG_SRC "${CMAKE_CURRENT_SOURCE_DIR}/shaders/gx_tev.frag")
    set(CR_VERT_SPV "${CR_SHADER_OUT_DIR}/gx_tev.vert.spv")
    set(CR_FRAG_SPV "${CR_SHADER_OUT_DIR}/gx_tev.frag.spv")
    set(CR_SPIRV_HPP "${CR_SHADER_OUT_DIR}/cr_gx_spirv_shaders.hpp")

    if(CR_GLSLC_EXECUTABLE)
        set(CR_VERT_CMD "${CR_GLSLC_EXECUTABLE}" --target-env=vulkan1.0 -O -fshader-stage=vertex "${CR_VERT_SRC}" -o "${CR_VERT_SPV}")
        set(CR_FRAG_CMD "${CR_GLSLC_EXECUTABLE}" --target-env=vulkan1.0 -O -fshader-stage=fragment "${CR_FRAG_SRC}" -o "${CR_FRAG_SPV}")
    else()
        set(CR_VERT_CMD "${CR_GLSLANG_EXECUTABLE}" -V --target-env vulkan1.0 -S vert "${CR_VERT_SRC}" -o "${CR_VERT_SPV}")
        set(CR_FRAG_CMD "${CR_GLSLANG_EXECUTABLE}" -V --target-env vulkan1.0 -S frag "${CR_FRAG_SRC}" -o "${CR_FRAG_SPV}")
    endif()

    add_custom_command(
        OUTPUT "${CR_VERT_SPV}" "${CR_FRAG_SPV}" "${CR_SPIRV_HPP}"
        COMMAND ${CR_VERT_CMD}
        COMMAND ${CR_FRAG_CMD}
        COMMAND "${CMAKE_COMMAND}"
            "-DVERT_SPV=${CR_VERT_SPV}"
            "-DFRAG_SPV=${CR_FRAG_SPV}"
            "-DOUT_HPP=${CR_SPIRV_HPP}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/bin2hpp.cmake"
        DEPENDS "${CR_VERT_SRC}" "${CR_FRAG_SRC}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/bin2hpp.cmake"
        COMMENT "[cr-runtime] Compiling Wii GX TEV shaders to Vulkan SPIR-V"
        VERBATIM
    )
    add_custom_target(cr-gx-spirv-shaders DEPENDS "${CR_SPIRV_HPP}")
    add_dependencies(cr-runtime cr-gx-spirv-shaders)
    target_include_directories(cr-runtime PRIVATE "${CR_SHADER_OUT_DIR}")
    target_compile_definitions(cr-runtime PRIVATE CR_HAS_SPIRV_SHADERS=1)
elseif(UNIX AND NOT APPLE)
    message(WARNING
        "[cr-runtime] Neither glslc nor glslangValidator was found; Vulkan SPIR-V shaders are disabled "
        "(cr-player will fall back to the software rasterizer). Install 'glslang-tools' or 'shaderc'/'glslc' "
        "to enable hardware Vulkan GPU acceleration.")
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
