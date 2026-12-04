"""Synthetic end-to-end recompilation pipeline validator.

Constructs a legally clean, self-contained synthetic Wii DATA/ fixture with real
PowerPC 750CL machine code (arithmetic, loop/branch, bl/blr call, memory I/O,
and Paired-Singles), runs cr-recomp and cr-builder --recomp-only, compiles and
links the emitted C++20 code against cr-runtime, executes the lifted functions
natively, and verifies exact runtime results.
"""

from __future__ import annotations

import shutil
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


# PowerPC 750CL big-endian instruction encoders
def _addi(rd: int, ra: int, simm: int) -> int:
    return (14 << 26) | (rd << 21) | (ra << 16) | (simm & 0xFFFF)


def _mulli(rd: int, ra: int, simm: int) -> int:
    return (7 << 26) | (rd << 21) | (ra << 16) | (simm & 0xFFFF)


def _add(rd: int, ra: int, rb: int) -> int:
    return (31 << 26) | (rd << 21) | (ra << 16) | (rb << 11) | (266 << 1)


def _lwz(rd: int, ra: int, disp: int) -> int:
    return (32 << 26) | (rd << 21) | (ra << 16) | (disp & 0xFFFF)


def _stw(rs: int, ra: int, disp: int) -> int:
    return (36 << 26) | (rs << 21) | (ra << 16) | (disp & 0xFFFF)


def _cmpwi(ra: int, simm: int) -> int:
    return (11 << 26) | (ra << 16) | (simm & 0xFFFF)


def _ble(rel_bytes: int) -> int:
    # BO=4 (branch if CR bit false), BI=1 (CR0 GT) => !GT => LE
    return (16 << 26) | (4 << 21) | (1 << 16) | (rel_bytes & 0xFFFC)


def _bl(rel_bytes: int) -> int:
    return (18 << 26) | (rel_bytes & 0x03FFFFFC) | 1


def _mflr(rd: int) -> int:
    return 0x7C0802A6 | (rd << 21)


def _mtlr(rs: int) -> int:
    return 0x7C0803A6 | (rs << 21)


def _blr() -> int:
    return 0x4E800020


def _psq_l(frd: int, ra: int, disp: int, w: int = 0, gqr: int = 0) -> int:
    return (56 << 26) | (frd << 21) | (ra << 16) | ((w & 1) << 15) | ((gqr & 7) << 12) | (disp & 0xFFF)


def _psq_st(frs: int, ra: int, disp: int, w: int = 0, gqr: int = 0) -> int:
    return (60 << 26) | (frs << 21) | (ra << 16) | ((w & 1) << 15) | ((gqr & 7) << 12) | (disp & 0xFFF)


def _ps_add(frd: int, fra: int, frb: int) -> int:
    return (4 << 26) | (frd << 21) | (fra << 16) | (frb << 11) | (21 << 1)


def _neg(rd: int, ra: int, oe: int = 0) -> int:
    return (31 << 26) | (rd << 21) | (ra << 16) | ((oe & 1) << 10) | (104 << 1)


def _mullw(rd: int, ra: int, rb: int) -> int:
    return (31 << 26) | (rd << 21) | (ra << 16) | (rb << 11) | (235 << 1)


def _lwarx(rd: int, ra: int, rb: int) -> int:
    return (31 << 26) | (rd << 21) | (ra << 16) | (rb << 11) | (20 << 1)


def _stwcx(rs: int, ra: int, rb: int) -> int:
    return (31 << 26) | (rs << 21) | (ra << 16) | (rb << 11) | (150 << 1) | 1


def _mftb(rd: int) -> int:
    return (31 << 26) | (rd << 21) | (12 << 16) | (8 << 11) | (371 << 1)


def build_synthetic_dol() -> bytes:
    """Build a valid DOL with two functions at 0x80004000 and 0x80004040.

    Function 1 (entry = 0x80004000):
      Inputs: r3 = n, r4 = guest buffer addr (holds two float pairs at +0 and +8)
      1. Saves LR in r10, calls helper(r3) at 0x80004040 -> computes sum(1..n) * 3
      2. Stores integer result to [r4 + 16]
      3. Loads two float pairs via psq_l from [r4+0] and [r4+8], computes ps_add,
         stores result pair via psq_st to [r4+24]
      4. Restores LR and returns integer result in r3.

    Function 2 (helper = 0x80004040):
      Inputs: r3 = n
      Computes sum = 1 + 2 + ... + n via cmpwi/ble loop, multiplies by 3 (mulli),
      returns in r3.
    """
    # Function 1 at 0x80004000 (16 words max -> ends before 0x80004040)
    # Word offsets:
    # 0x00: mflr r10
    # 0x04: bl +0x3C  (0x80004004 + 0x3C = 0x80004040)
    # 0x08: stw r3, 16(r4)
    # 0x0C: psq_l f1, 0(r4), 0, 0
    # 0x10: psq_l f2, 8(r4), 0, 0
    # 0x14: ps_add f3, f1, f2
    # 0x18: psq_st f3, 24(r4), 0, 0
    # 0x1C: lwz r3, 16(r4)
    # 0x20: mtlr r10
    # 0x24: blr
    fn1 = [
        _mflr(10),
        _bl(0x3C),
        _stw(3, 4, 16),
        _psq_l(1, 4, 0, 0, 0),
        _psq_l(2, 4, 8, 0, 0),
        _ps_add(3, 1, 2),
        _psq_st(3, 4, 24, 0, 0),
        # Exercise UB-free neg(INT32_MIN), overflowing mullw, atomic lwarx/stwcx., and monotonic mftb:
        _lwarx(7, 0, 4),        # reserve [r4+0]
        _neg(8, 8, 1),          # r8 = 0 - 0x80000000 = 0x80000000 (sets XER OV+SO, zero UB)
        _mullw(9, 9, 9),        # r9 = 0x10000 * 0x10000 = 0 (unsigned wrap, zero UB)
        _stwcx(3, 0, 4),        # store to reserved [r4+0] -> succeeds, CR0[EQ]=1
        _mftb(11),              # monotonic timebase > 0
        _lwz(3, 4, 16),
        _mtlr(10),
        _blr(),
    ]
    # Pad fn1 up to 16 words (0x40 bytes) with 0 (padding)
    fn1.extend([0] * (16 - len(fn1)))

    # Function 2 at 0x80004040:
    # 0x40: addi r5, r0, 0      # sum = 0 (rA=0 means literal 0)
    # 0x44: addi r6, r0, 1      # i = 1
    # loop (0x48):
    # 0x48: add  r5, r5, r6     # sum += i
    # 0x4C: addi r6, r6, 1      # i++
    # 0x50: cmpwi r6, 10        # compare i <= 10 (wait: compare against n? use cmpw or fixed 10)
    # Let's use cmpw cr0, r6, r3 (op=31, xo=0) so it dynamically uses r3 = n!
    def _cmpw(ra: int, rb: int) -> int:
        return (31 << 26) | (ra << 16) | (rb << 11) | (0 << 1)

    fn2 = [
        _addi(5, 0, 0),       # 0x40: sum = 0
        _addi(6, 0, 1),       # 0x44: i = 1
        _add(5, 5, 6),        # 0x48: sum += i
        _addi(6, 6, 1),       # 0x4C: i += 1
        _cmpw(6, 3),          # 0x50: cmpw r6, r3
        _ble(-12),            # 0x54: if i <= n goto 0x48 (0x54 - 12 = 0x48)
        _mulli(3, 5, 3),      # 0x58: r3 = sum * 3
        _blr(),               # 0x5C: return
    ]

    text_words = fn1 + fn2
    text_bytes = b"".join(struct.pack(">I", w) for w in text_words)

    hdr = bytearray(0x100)
    struct.pack_into(">I", hdr, 0x00, 0x100)        # text0 file offset
    struct.pack_into(">I", hdr, 0x48, 0x80004000)   # text0 load addr
    struct.pack_into(">I", hdr, 0x90, len(text_bytes))  # text0 size
    struct.pack_into(">I", hdr, 0xE0, 0x80004000)   # entry point
    return bytes(hdr) + text_bytes


def write_synthetic_data_dir(data_dir: Path) -> Path:
    """Create a mixed-case synthetic Wii DATA/ directory to test Linux case-insensitivity."""
    sys_dir = data_dir / "SYS"
    audio_dir = data_dir / "FILES" / "Audio"
    sys_dir.mkdir(parents=True, exist_ok=True)
    audio_dir.mkdir(parents=True, exist_ok=True)

    dol_path = sys_dir / "MAIN.DOL"
    dol_path.write_bytes(build_synthetic_dol())

    boot = bytearray(0x440)
    boot[0:6] = b"R7CJ01"
    title = b"Synthetic Captain Rainbow Validation Fixture"
    boot[0x20 : 0x20 + len(title)] = title
    (sys_dir / "BOOT.BIN").write_bytes(bytes(boot))
    (sys_dir / "BI2.BIN").write_bytes(bytes(0x2000))

    strtab = b"audio\x00test.brstm\x00"
    fst = bytearray(3 * 12 + len(strtab))
    struct.pack_into(">III", fst, 0, 0x01000000, 0, 3)
    struct.pack_into(">III", fst, 12, 0x01000000, 0, 3)
    struct.pack_into(">III", fst, 24, 6, 0x100, 5)
    fst[36:] = strtab
    (sys_dir / "FST.BIN").write_bytes(bytes(fst))
    (audio_dir / "Test.BRSTM").write_bytes(b"HELLO")
    return dol_path


_DRIVER_CPP = r"""#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "cr/dispatch.hpp"
#include "cr/memory.hpp"
#include "cr/ppc_context.hpp"
#include "cr/wii_loader.hpp"
#include "recomp_decls.hpp"

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <synthetic_DATA_dir>\n", argv[0]);
        return 2;
    }

    cr::Memory mem;
    cr::WiiBootImage boot;
    std::string err;
    if (!cr::load_wii_data_dir(argv[1], mem, boot, err)) {
        std::fprintf(stderr, "load_wii_data_dir failed: %s\n", err.c_str());
        return 1;
    }

    auto& dispatch = cr::DispatchTable::global();
    cr::recompiled::register_all_functions(dispatch);

    if (!dispatch.lookup(0x80004000u) || !dispatch.lookup(0x80004040u)) {
        std::fprintf(stderr, "Expected lifted functions 0x80004000 and 0x80004040 not registered!\n");
        return 1;
    }

    const uint32_t buf = 0x80100000u;
    mem.write_f32(buf + 0u,  1.5f);
    mem.write_f32(buf + 4u, -2.25f);
    mem.write_f32(buf + 8u,  4.25f);
    mem.write_f32(buf + 12u, 6.75f);

    cr::PpcContext ctx;
    ctx.r[1] = 0x80500000u;
    ctx.r[3] = 10u; // sum(1..10) = 55; 55 * 3 = 165
    ctx.r[4] = buf;
    ctx.r[8] = 0x80000000u; // INT32_MIN for neg OE=1 wraparound test
    ctx.r[9] = 0x00010000u; // 0x10000^2 overflowing mullw wraparound test
    ctx.gqr[0] = 0u; // float32 paired-singles

    dispatch.call(ctx, mem, 0x80004000u);

    const uint32_t ret = ctx.r[3];
    const uint32_t stored = mem.read32(buf + 16u);
    const float ps0 = mem.read_f32(buf + 24u);
    const float ps1 = mem.read_f32(buf + 28u);

    if (ret != 165u || stored != 165u) {
        std::fprintf(stderr, "Integer mismatch: ret=%u stored=%u expected=165\n", ret, stored);
        return 1;
    }
    if (std::fabs(ps0 - 5.75f) > 1e-5f || std::fabs(ps1 - 4.50f) > 1e-5f) {
        std::fprintf(stderr, "Paired-Single mismatch: ps0=%.4f ps1=%.4f expected=(5.75, 4.50)\n", ps0, ps1);
        return 1;
    }
    if (ctx.r[8] != 0x80000000u || (ctx.xer & cr::PpcContext::kXerOv) == 0u) {
        std::fprintf(stderr, "neg(INT32_MIN) OE=1 mismatch: r8=0x%08X xer=0x%08X\n", ctx.r[8], ctx.xer);
        return 1;
    }
    if (ctx.r[9] != 0u) {
        std::fprintf(stderr, "mullw wraparound mismatch: r9=0x%08X expected=0\n", ctx.r[9]);
        return 1;
    }
    if ((ctx.cr_field(0u) & 2u) == 0u || ctx.r[11] == 0u) {
        std::fprintf(stderr, "stwcx./mftb mismatch: cr0=0x%X r11=%u\n", ctx.cr_field(0u), ctx.r[11]);
        return 1;
    }

    std::printf("[synthetic_e2e_driver] PASS: sum(1..10)*3=%u, ps_add=(%.2f, %.2f), neg_ov=1, stwcx=1, mftb=%u\n",
                ret, ps0, ps1, ctx.r[11]);
    return 0;
}
"""


@dataclass
class SyntheticE2EResult:
    passed: bool
    summary: str
    details: Dict[str, object]


def _run(cmd: List[str], cwd: Optional[Path] = None, timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout,
    )


def run_synthetic_e2e(
    repo_root: Path,
    build_dir: Path,
    work_dir: Path,
    cr_recomp: Path,
    cr_builder: Path,
) -> SyntheticE2EResult:
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    data_dir = work_dir / "DATA"
    recomp_out = work_dir / "recomp_out"
    builder_out = work_dir / "builder_out"
    driver_src = work_dir / "driver_src"
    driver_build = work_dir / "driver_build"

    dol_path = write_synthetic_data_dir(data_dir)
    details: Dict[str, object] = {}

    # 1. Direct cr-recomp invocation
    r1 = _run([str(cr_recomp), "--dol", str(dol_path), "--out", str(recomp_out)])
    details["cr_recomp_rc"] = r1.returncode
    details["cr_recomp_output"] = r1.stdout.strip()
    if r1.returncode != 0 or "0 unhandled" not in r1.stdout:
        return SyntheticE2EResult(False, "cr-recomp failed or reported unhandled instructions", details)

    # 2. cr-builder --recomp-only on mixed-case DATA/
    r2 = _run(
        [
            str(cr_builder),
            "--data",
            str(data_dir),
            "--out",
            str(builder_out),
            "--recomp",
            str(cr_recomp),
            "--source",
            str(repo_root),
            "--recomp-only",
        ]
    )
    details["cr_builder_rc"] = r2.returncode
    details["cr_builder_output"] = r2.stdout.strip()
    if r2.returncode != 0:
        return SyntheticE2EResult(False, "cr-builder --recomp-only failed on mixed-case DATA/", details)

    # 3. Compile, link, and execute a native C++20 driver using emitted cr-game-recompiled + minimal cr-runtime
    driver_src.mkdir(parents=True, exist_ok=True)
    (driver_src / "driver.cpp").write_text(_DRIVER_CPP, encoding="utf-8")
    cmakelists = """cmake_minimum_required(VERSION 3.24)
project(cr_synthetic_e2e_driver LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(cr-runtime STATIC
    "${CR_RUNTIME_SRC_DIR}/memory.cpp"
    "${CR_RUNTIME_SRC_DIR}/dispatch.cpp"
    "${CR_RUNTIME_SRC_DIR}/wii_loader.cpp"
)
target_include_directories(cr-runtime PUBLIC "${CR_RUNTIME_INCLUDE_DIR}")

add_subdirectory("${CR_GEN_DIR}" "${CMAKE_BINARY_DIR}/gen")

add_executable(synthetic_e2e_driver driver.cpp)
target_link_libraries(synthetic_e2e_driver PRIVATE cr-game-recompiled cr-runtime)
if(UNIX AND (CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang"))
    target_compile_options(cr-game-recompiled PRIVATE -fsanitize=undefined -fno-sanitize-recover=all)
    target_compile_options(synthetic_e2e_driver PRIVATE -fsanitize=undefined -fno-sanitize-recover=all)
    target_link_options(synthetic_e2e_driver PRIVATE -fsanitize=undefined)
endif()
"""
    (driver_src / "CMakeLists.txt").write_text(cmakelists, encoding="utf-8")

    r3 = _run(
        [
            "cmake",
            "-S",
            str(driver_src),
            "-B",
            str(driver_build),
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DCR_RUNTIME_INCLUDE_DIR={repo_root / 'runtime' / 'cr-runtime' / 'include'}",
            f"-DCR_RUNTIME_SRC_DIR={repo_root / 'runtime' / 'cr-runtime' / 'src'}",
            f"-DCR_GEN_DIR={builder_out / 'generated'}",
        ]
    )
    details["driver_cmake_rc"] = r3.returncode
    if r3.returncode != 0:
        details["driver_cmake_output"] = r3.stdout.strip()
        return SyntheticE2EResult(False, "CMake configure of lifted synthetic project failed", details)

    r4 = _run(["cmake", "--build", str(driver_build), "--parallel"])
    details["driver_build_rc"] = r4.returncode
    if r4.returncode != 0:
        details["driver_build_output"] = r4.stdout.strip()
        return SyntheticE2EResult(False, "Build of lifted synthetic project failed", details)

    exe_candidates = [
        driver_build / "synthetic_e2e_driver",
        driver_build / "synthetic_e2e_driver.exe",
        driver_build / "Release" / "synthetic_e2e_driver.exe",
    ]
    driver_exe = next((p for p in exe_candidates if p.exists()), None)
    if not driver_exe:
        return SyntheticE2EResult(False, "Compiled synthetic_e2e_driver executable not found", details)

    r5 = _run([str(driver_exe), str(data_dir)])
    details["driver_run_rc"] = r5.returncode
    details["driver_run_output"] = r5.stdout.strip()
    if r5.returncode != 0:
        return SyntheticE2EResult(False, "Executed lifted PowerPC binary failed assertion", details)

    return SyntheticE2EResult(
        True,
        "cr-recomp + cr-builder + native lifted PPC execution (ALU, loop, bl/blr, memory, PS) passed",
        details,
    )
