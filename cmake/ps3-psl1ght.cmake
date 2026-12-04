# CMake toolchain file for cross-compiling captain-rainbow-recomp to PlayStation 3
# using ps3dev/ps3toolchain + github.com/ps3dev/psl1ght (Cell PPU + RSX + libaudio + ioPad).
#
# Usage (after generating lifted C++ sources on the host with cr-recomp):
#   cmake -S . -B build-ps3 \
#         -DCMAKE_TOOLCHAIN_FILE=cmake/ps3-psl1ght.cmake \
#         -DCMAKE_BUILD_TYPE=Release \
#         -DCR_RECOMP_GENERATED_DIR=/path/to/generated
#   cmake --build build-ps3 -j
#
# Prerequisites:
#   PS3DEV  (default: /usr/local/ps3dev)
#   PSL1GHT (default: ${PS3DEV}/psl1ght)

set(CMAKE_SYSTEM_NAME Generic)
set(CMAKE_SYSTEM_PROCESSOR powerpc64)
set(CMAKE_CROSSCOMPILING TRUE)

if(DEFINED ENV{PS3DEV} AND NOT "$ENV{PS3DEV}" STREQUAL "")
    set(PS3DEV "$ENV{PS3DEV}" CACHE PATH "Root directory of ps3dev toolchain")
elseif(EXISTS "$ENV{HOME}/ps3dev/ppu/bin/powerpc64-ps3-elf-gcc")
    set(PS3DEV "$ENV{HOME}/ps3dev" CACHE PATH "Root directory of ps3dev toolchain")
else()
    set(PS3DEV "/usr/local/ps3dev" CACHE PATH "Root directory of ps3dev toolchain")
endif()

if(DEFINED ENV{PSL1GHT} AND NOT "$ENV{PSL1GHT}" STREQUAL "")
    set(PSL1GHT "$ENV{PSL1GHT}" CACHE PATH "Root directory of PSL1GHT SDK")
elseif(EXISTS "${PS3DEV}/psl1ght/ppu/include/rsx/rsx.h")
    set(PSL1GHT "${PS3DEV}/psl1ght" CACHE PATH "Root directory of PSL1GHT SDK")
else()
    set(PSL1GHT "${PS3DEV}" CACHE PATH "Root directory of PSL1GHT SDK")
endif()

set(CR_PS3_PPU_BIN "${PS3DEV}/ppu/bin")
set(CR_PS3_HOST_BIN "${PS3DEV}/bin")

set(CMAKE_C_COMPILER   "${CR_PS3_PPU_BIN}/powerpc64-ps3-elf-gcc")
set(CMAKE_CXX_COMPILER "${CR_PS3_PPU_BIN}/powerpc64-ps3-elf-g++")
set(CMAKE_AR           "${CR_PS3_PPU_BIN}/powerpc64-ps3-elf-ar" CACHE FILEPATH "PS3 PPU ar")
set(CMAKE_RANLIB       "${CR_PS3_PPU_BIN}/powerpc64-ps3-elf-ranlib" CACHE FILEPATH "PS3 PPU ranlib")
set(CMAKE_OBJCOPY      "${CR_PS3_PPU_BIN}/powerpc64-ps3-elf-objcopy" CACHE FILEPATH "PS3 PPU objcopy")
set(CMAKE_STRIP        "${CR_PS3_PPU_BIN}/powerpc64-ps3-elf-strip" CACHE FILEPATH "PS3 PPU strip")

if(EXISTS "${CR_PS3_HOST_BIN}/cgcomp")
    set(CR_CGCOMP_EXECUTABLE "${CR_PS3_HOST_BIN}/cgcomp" CACHE FILEPATH "PSL1GHT RSX Cg shader compiler")
endif()
if(EXISTS "${CR_PS3_HOST_BIN}/sprxlinker")
    set(CR_SPRXLINKER_EXECUTABLE "${CR_PS3_HOST_BIN}/sprxlinker" CACHE FILEPATH "PSL1GHT SPRX linker")
endif()
if(EXISTS "${CR_PS3_HOST_BIN}/make_self")
    set(CR_MAKE_SELF_EXECUTABLE "${CR_PS3_HOST_BIN}/make_self" CACHE FILEPATH "PSL1GHT SELF packager")
endif()

set(CMAKE_FIND_ROOT_PATH
    "${PS3DEV}/ppu"
    "${PSL1GHT}/ppu"
    "${PS3DEV}/portlibs/ppu"
)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)

# Cell Broadband Engine PPU flags: Big-Endian PowerPC 64-bit, AltiVec/VMX, size-conscious defaults
set(_cr_ps3_common_flags "-mcpu=cell -maltivec -mabi=altivec -D__lv2ppu__ -DCR_PLATFORM_PS3=1 -ffunction-sections -fdata-sections")
set(CMAKE_C_FLAGS_INIT   "${_cr_ps3_common_flags} -I${PSL1GHT}/ppu/include -I${PS3DEV}/portlibs/ppu/include")
set(CMAKE_CXX_FLAGS_INIT "${_cr_ps3_common_flags} -I${PSL1GHT}/ppu/include -I${PS3DEV}/portlibs/ppu/include")
set(CMAKE_EXE_LINKER_FLAGS_INIT
    "-L${PSL1GHT}/ppu/lib -L${PS3DEV}/portlibs/ppu/lib -Wl,--gc-sections -Wl,-Bstatic"
)

# Enable PS3 target mode, compact (-Os) codegen for the ~213 MB XDR RAM budget, and disable host tools/tests
set(CR_PLATFORM_PS3 ON CACHE BOOL "Build for PlayStation 3 (PSL1GHT)" FORCE)
set(CR_COMPACT_CODEGEN ON CACHE BOOL "Optimize lifted PowerPC units for size (-Os)" FORCE)
set(CR_BUILD_TESTS OFF CACHE BOOL "Disable host unit tests when cross-compiling for PS3" FORCE)
