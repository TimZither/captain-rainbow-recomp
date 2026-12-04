# Captain Rainbow Static Recompilation (`captain-rainbow-recomp`)

A cross-platform (**macOS, Windows, and Linux**) static recompilation toolchain and native runtime for the Nintendo Wii game **Captain Rainbow** (`R7CJ01`, Skip Ltd., 2008).

It takes a **legally acquired, user-extracted decrypted Wii `DATA/` dump** (vanilla Japanese or English fan-translated `R7CJ01`), statically lifts the PowerPC 750CL (Broadway) `sys/main.dol` into portable C++20, and compiles a native PC executable backed by **SDL3** video, **SDL3 Audio** (Wii AX/AI mixer), **SDL3 Gamepad / Keyboard / Mouse** input, and host-filesystem **NAND save persistence**.

> **Legal Notice:** This project contains **no copyrighted game code, no game assets, and no Nintendo encryption keys**. Users must provide their own legally dumped and extracted `DATA/` directory.

---

## Features

- **Static PowerPC 750CL (Broadway) -> C++20 Recompiler (`cr-recomp`)**
  - Lifts all 9,402 functions (~921k instructions) including Broadway Paired-Singles (`ps_*`, `psq_l`/`psq_st`), switch jump tables (260 recovered), and exception tables with zero unhandled PPC instructions.
- **Native Wii Runtime & HLE (`cr-runtime`)**
  - **Memory & FST:** Full Wii MEM1 (24 MB) + MEM2 (64 MB) + Locked Cache + DVD FST host-file streaming.
  - **OS Threads:** Cooperative Wii `OSThread` / `OSThreadQueue` scheduler running THP video & NW4R audio worker threads natively.
  - **GX Graphics Pipeline:** Full GX FIFO/Display-List parser, 16-stage GX TEV color/alpha combiner, hardware GX fog, `GXCopyTex` EFB-to-texture passes, 8 hardware lights, frustum & backface culling, state-based draw batching, all Wii tiled texture formats (`I4/I8/IA4/IA8/RGB565/RGB5A3/RGBA8/CI4/CI8/CMPR`), cross-platform **SDL3 GPU** backend (**Metal** on macOS, **D3D12** on Windows, **Vulkan SPIR-V** on Linux/Windows) with automatic multi-threaded software fallback, aspect-ratio preserving presentation (4:3 / `--widescreen` 16:9), and HD resolution scaling (`--scale 1..4`).
  - **AX/AI Audio Engine:** Software Wii `AXPB` voice mixer (4-bit DSP-ADPCM, PCM16, PCM8, pitch resampling, looping, volume envelopes) + `.brstm` streaming over SDL3 Audio (32 kHz stereo).
  - **NAND Saves:** Host-filesystem persistence for `CR_SKIP(0..2)` and `banner.bin` in `--save-dir`.
  - **Input:** Native Wii Remote + Nunchuk (`WPAD` / `KPAD`) mapped to **Mouse + Keyboard** and **SDL3 Gamepads** (Xbox, PlayStation, Switch Pro, etc.).
- **One-Command Cross-Platform Importer (`cr-builder`)**
  - Validates your extracted `DATA/` folder, runs `cr-recomp`, compiles `cr-player` with CMake, and packages a ready-to-run `dist/` folder with `play.sh` (macOS/Linux) or `play.bat` (Windows).

---

## Prerequisites

### 1. Extract Your Legally Acquired Disc (`DATA/` folder)
Using Dolphin Emulator (GUI or `DolphinTool` CLI):
- **Dolphin GUI:**
  1. Right-click **Captain Rainbow** (`R7CJ01`) in Dolphin → **Properties** → **Filesystem** tab.
  2. Right-click **Disc** (or Partition 1 / `DATA`) → **Extract Entire Disc...**
- **DolphinTool CLI (fast one-liner):**
  ```powershell
  DolphinTool.exe extract -i "Captain Rainbow.iso" -o .\extracted -g
  ```
- Ensure the extracted `DATA/` folder contains:
  ```
  DATA/
    sys/boot.bin
    sys/bi2.bin
    sys/fst.bin
    sys/main.dol
    files/...
  ```

### 2. Build Tools
- **CMake 3.24+**, **Ninja** (recommended), and a **C++20 compiler**:
  - **macOS:** `xcode-select --install && brew install cmake ninja sdl3`
  - **Linux (Ubuntu/Debian):** `sudo apt install build-essential cmake git glslang-tools libsdl3-dev` *(add `ninja-build` for the `linux-ninja` / `default` presets; installing `glslang-tools` enables hardware Vulkan SPIR-V shaders. If `libsdl3-dev` is unavailable on your distro, CMake automatically fetches SDL3 via `FetchContent` — in that case install SDL3's Linux dev headers: `libx11-dev libxext-dev libxrandr-dev libxfixes-dev libxi-dev libxcursor-dev libxkbcommon-dev libwayland-dev libasound2-dev libpulse-dev libdbus-1-dev libudev-dev libgl-dev libdrm-dev libgbm-dev`)*
  - **Windows (Option A — WinLibs Clang/MinGW, no admin required):**
    ```powershell
    winget install BrechtSanders.WinLibs.POSIX.UCRT.LLVM
    ```
    Includes Clang/LLD, GCC, CMake, and Ninja in one portable install; produces a standalone `cr-player.exe` with statically linked runtimes. Use `cmake --preset windows-clang` (or `default`).
  - **Windows (Option B — Visual Studio):** Visual Studio 2022+ (Desktop development with C++) + CMake + Ninja (`winget install Kitware.CMake Ninja-build.Ninja`) from a Developer PowerShell / Command Prompt. SDL3 is fetched automatically via `FetchContent` if not installed.

---

## Quick Start (macOS, Linux, Windows)

### Step 1: Build the Toolchain (`cr-recomp` & `cr-builder`)
```bash
# macOS / Linux (Ninja) / Windows (Developer Prompt or MinGW shell)
cmake --preset default
cmake --build --preset default
ctest --preset default

# Linux (standard Make — no Ninja required; use `linux-ninja` if Ninja is installed)
cmake --preset linux
cmake --build --preset linux
ctest --preset linux

# Windows with WinLibs Clang/MinGW
cmake --preset windows-clang
cmake --build --preset windows-clang
ctest --preset windows-clang
```

### Step 2: Import Your `DATA/` Dump & Compile the Native Game
```bash
# macOS / Linux
./build/default/tools/cr-builder/cr-builder \
  --data /path/to/extracted/DATA \
  --out ./out/captain-rainbow
```
```powershell
# Windows (PowerShell)
.\build\windows-clang\tools\cr-builder\cr-builder.exe `
  --data .\extracted\DATA `
  --out .\out\captain-rainbow
```

### Step 3: Play!
```bash
# macOS / Linux
./out/captain-rainbow/dist/play.sh

# Windows
.\out\captain-rainbow\dist\play.bat
```

---

## Controls

| Action | Keyboard + Mouse | Gamepad (SDL3) |
|---|---|---|
| Wii Remote Pointer (IR) | Mouse Cursor | Right Stick |
| Move (Nunchuk Stick) | `W` `A` `S` `D` | Left Stick |
| Wii `A` | Left Click / `Space` / `Enter` | South (`A` / Cross) |
| Wii `B` | Right Click / `Left Shift` / `B` | East (`B` / Circle) / `RB` / `RT` |
| Nunchuk `Z` | `Q` | `LB` / `LT` |
| Nunchuk `C` | `E` | West (`X` / Square) |
| Shake Wii Remote | `F` | North (`Y` / Triangle) |
| Wii `1` / `2` | `1` / `2` | — |
| `PLUS` / `MINUS` | `Tab` / `Backspace` | Start / Back |
| D-Pad | Arrow Keys | D-Pad |
| Quit | `Esc` | — |

---

## `cr-player` CLI Options

```
cr-player --data <extracted/DATA> [options]
  --save-dir <dir>    Directory for NAND save files (default: saves/R7CJ01)
  --scale <1..4>      Internal render resolution multiplier (1=640x480, 2=1280x960, ...)
  --widescreen        Enable 16:9 widescreen mode (default: 4:3 letterboxed/pillarboxed)
  --software          Force multi-threaded software rasterizer instead of hardware GPU
  --headless          Run without opening an SDL window (for automated testing)
  --bench             Render every frame in --headless mode (for throughput benchmarking)
  --bench-from <N>    Render every frame starting at frame N in --headless mode
  --max-frames <N>    Stop automatically after N frames (0 = unlimited)
  --dump-frame <N>    Save frame N as a PPM screenshot (requires --dump-path)
  --dump-path <file>  Output path for --dump-frame
  --trace             Trace PowerPC function calls
  --trace-mmio        Log hardware MMIO reads/writes
```

---

## Autonomous Testing & Validation

Run the zero-dependency autonomous validation orchestrator to verify the full toolchain, Vulkan SPIR-V shaders, strict compiler warnings (`-Wall -Wextra -Werror`), PowerPC/runtime unit tests, **GPU vs. Software differential rendering** (PSNR/MAE across 8 Wii GX scenes), and a **synthetic end-to-end recompilation + native execution** pipeline:

```bash
# Run all core validation stages (outputs report.md & report.json)
python3 scripts/validate.py --dump-diffs

# Reuse an existing build directory and require a hardware GPU backend
python3 scripts/validate.py --build-dir build/linux --skip-configure --require-gpu --dump-diffs

# Continuous autonomous watch mode (re-validates automatically on source edits)
python3 scripts/validate.py --build-dir build/linux --skip-configure --watch

# Optional: validate real-game headless boot, GPU/SW frame parity, and golden baselines
python3 scripts/validate.py --build-dir build/linux --data /path/to/extracted/DATA \
  --player ./out/captain-rainbow/dist/cr-player --game-frames 30,120 --baselines ./my-baselines
```

---

## Architecture Overview

- `tools/cr-recomp/` — DOL loader, control-flow/vtable/jump-table analyzer, and PowerPC 750CL -> C++20 static lifter.
- `tools/cr-builder/` — Cross-platform end-user importer, recompiler driver, CMake build orchestrator, and `dist/` packager.
- `tools/cr-player/` — Native game entry point that loads `DATA/`, registers lifted functions, installs HLE hooks, and boots `OSInit` -> `__init_cpp` -> `main()`.
- `runtime/cr-runtime/` — PowerPC context, Wii memory map, indirect dispatch table, cooperative `OSThread` scheduler, GX FIFO/TEV/texture/lighting/rasterizer engine, AX/AI software audio mixer, NAND save HLE, and RVL SDK hooks.
- `tests/ppc_tests/` — Unit test suite verifying PowerPC ALU, branch, floating-point, Paired-Single, GX, audio, NAND, case-insensitive loader, and Vulkan GPU TEV semantics.
- `tests/gx_diff_tests/` — Deterministic GPU vs. Software differential visual validation harness (PSNR/MAE metrics & amplified diff PPMs).
- `scripts/validate.py` — Autonomous validation orchestrator CLI (toolchain, SPIR-V, strict warnings, unit tests, GPU-vs-SW visual diff, synthetic E2E recompilation, and optional real-game headless regression).
