#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "cr/dispatch.hpp"
#include "cr/hle.hpp"
#include "cr/memory.hpp"
#include "cr/ppc_context.hpp"
#include "cr/wii_loader.hpp"
#include "recomp_decls.hpp"

#if defined(CR_PLATFORM_PS3) || defined(__lv2ppu__)
#include <sysmodule/sysmodule.h>
#endif

int main(int argc, char** argv) {
    std::string data_dir;
    std::vector<uint32_t> dump_frame_list;
    std::string dump_dir;
    std::string dump_suffix = ".ppm";
    cr::hle::RuntimeConfig cfg;
    cfg.max_frames = 0; // Run interactively until window close / Escape unless --max-frames is specified
    cfg.trace_mmio = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--data" && i + 1 < argc) {
            data_dir = argv[++i];
        } else if (arg == "--trace") {
            cfg.trace_calls = true;
        } else if (arg == "--trace-mmio") {
            cfg.trace_mmio = true;
        } else if (arg == "--no-mmio-log") {
            cfg.trace_mmio = false;
        } else if (arg == "--max-frames" && i + 1 < argc) {
            cfg.max_frames = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--headless") {
            cfg.renderer.headless = true;
        } else if (arg == "--bench") {
            cfg.renderer.force_render = true;
        } else if (arg == "--bench-from" && i + 1 < argc) {
            cfg.renderer.force_render = true;
            cfg.renderer.force_render_from = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--software") {
            cfg.renderer.use_gpu = false;
        } else if (arg == "--widescreen") {
            cfg.renderer.widescreen = true;
            cfg.renderer.window_width = 1280;
            cfg.renderer.window_height = 720;
        } else if (arg == "--auto-press-a") {
            cfg.auto_press_a = true;
        } else if (arg == "--dump-frame" && i + 1 < argc) {
            cfg.renderer.dump_frame = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--dump-path" && i + 1 < argc) {
            cfg.renderer.dump_path = argv[++i];
        } else if (arg == "--dump-frames" && i + 1 < argc) {
            std::stringstream ss(argv[++i]);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                if (tok.empty()) continue;
                const uint32_t f = static_cast<uint32_t>(std::strtoul(tok.c_str(), nullptr, 10));
                if (f > 0u) {
                    dump_frame_list.push_back(f);
                }
            }
        } else if (arg == "--dump-dir" && i + 1 < argc) {
            dump_dir = argv[++i];
        } else if (arg == "--dump-suffix" && i + 1 < argc) {
            dump_suffix = argv[++i];
        } else if (arg == "--save-dir" && i + 1 < argc) {
            cfg.nand_dir = argv[++i];
        } else if (arg == "--scale" && i + 1 < argc) {
            cfg.renderer.render_scale = std::clamp(static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10)), 1u, 4u);
        } else if (arg == "-h" || arg == "--help") {
            std::cerr << "Usage: " << argv[0]
                      << " --data <extracted/DATA> [--save-dir <dir>] [--scale 1..4] [--widescreen] [--software] [--headless] [--bench] [--bench-from N] [--max-frames N] [--dump-frame N --dump-path out.ppm] [--dump-frames N1,N2,... --dump-dir <dir> [--dump-suffix .ppm]] [--trace]\n";
            return 0;
        } else {
            std::cerr << "Error: unknown or incomplete argument: " << arg << "\n";
            return 1;
        }
    }

    if (!dump_frame_list.empty()) {
        if (dump_dir.empty()) {
            std::cerr << "Error: --dump-dir <dir> is required when using --dump-frames\n";
            return 1;
        }
        std::error_code ec;
        std::filesystem::create_directories(dump_dir, ec);
        for (uint32_t f : dump_frame_list) {
            std::ostringstream fname;
            fname << "frame_" << std::setw(5) << std::setfill('0') << f << dump_suffix;
            const auto out_path = std::filesystem::path(dump_dir) / fname.str();
            cfg.renderer.dump_frames[f] = out_path.string();
        }
    }

    if (data_dir.empty()) {
#if defined(CR_PLATFORM_PS3) || defined(__lv2ppu__)
        data_dir = "/dev_hdd0/game/R7CJ01/USRDIR/DATA";
        if (cfg.nand_dir.empty()) {
            cfg.nand_dir = "/dev_hdd0/game/R7CJ01/USRDIR/saves";
        }
        cfg.renderer.widescreen = true;
        cfg.renderer.render_scale = 1; // 640x480 -> RSX scales to 720p/1080p display
#else
        std::cerr << "Error: --data <extracted/DATA> is required\n";
        return 1;
#endif
    }

#if defined(CR_PLATFORM_PS3) || defined(__lv2ppu__)
    sysModuleLoad(SYSMODULE_FS);
#endif

    cr::Memory mem;
    cr::WiiBootImage boot;
    std::string err;
    if (!cr::load_wii_data_dir(data_dir, mem, boot, err)) {
        std::cerr << "[cr-player] Load error: " << err << "\n";
        return 1;
    }

    std::printf("[cr-player] Loaded R7CJ01 from %s\n", data_dir.c_str());
    std::printf("[cr-player] Entry=0x%08X, FST=0x%08X (%zu entries), MEM1=[0x%08X..0x%08X]\n",
                boot.entry_point, boot.fst_addr, boot.fst_entries.size(),
                boot.mem1_arena_lo, boot.mem1_arena_hi);

    auto& dispatch = cr::DispatchTable::global();
    cr::recompiled::register_all_functions(dispatch);
    cr::hle::install_r7cj01_hooks(dispatch, mem, boot, cfg);

    // Verify expected R7CJ01 DOL entry points exist before booting (guards against mismatched DOL revisions)
    constexpr uint32_t kAddrOsInit = 0x8024DD60u;
    constexpr uint32_t kAddrInitCpp = 0x8025C120u;
    constexpr uint32_t kAddrMain = 0x8001CE60u;
    if (!dispatch.lookup(kAddrOsInit) || !dispatch.lookup(kAddrInitCpp) || !dispatch.lookup(kAddrMain)) {
        std::cerr << "[cr-player] Error: Expected R7CJ01 functions (OSInit=0x8024DD60, __init_cpp=0x8025C120, main=0x8001CE60) "
                  << "were not found in the lifted dispatch table (boot entry=0x" << std::hex << boot.entry_point << std::dec << ").\n";
        return 1;
    }

    // Initialize PowerPC registers exactly as __init_registers does in R7CJ01
    cr::PpcContext ctx;
    ctx.r[1] = 0x80639858u;  // Stack pointer
    ctx.r[2] = 0x8062D240u;  // _SDA2_BASE_
    ctx.r[13] = 0x8062AE60u; // _SDA_BASE_
    ctx.r[3] = 0u;           // argc
    ctx.r[4] = 0u;           // argv

    std::printf("[cr-player] Running OSInit (0x%08X)...\n", kAddrOsInit);
    dispatch.call(ctx, mem, kAddrOsInit);

    std::printf("[cr-player] Running __init_cpp (0x%08X)...\n", kAddrInitCpp);
    dispatch.call(ctx, mem, kAddrInitCpp);

    std::printf("[cr-player] Entering Captain Rainbow main() (0x%08X)...\n", kAddrMain);
    dispatch.call(ctx, mem, kAddrMain);

    std::printf("[cr-player] main() returned r3=0x%08X\n", ctx.r[3]);
    return 0;
}
