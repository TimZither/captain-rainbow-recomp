#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>

#include "cr/dispatch.hpp"
#include "cr/hle.hpp"
#include "cr/memory.hpp"
#include "cr/ppc_context.hpp"
#include "cr/wii_loader.hpp"
#include "recomp_decls.hpp"

int main(int argc, char** argv) {
    std::string data_dir;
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
        } else if (arg == "--auto-press-a") {
            cfg.auto_press_a = true;
        } else if (arg == "--dump-frame" && i + 1 < argc) {
            cfg.renderer.dump_frame = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--dump-path" && i + 1 < argc) {
            cfg.renderer.dump_path = argv[++i];
        } else if (arg == "--save-dir" && i + 1 < argc) {
            cfg.nand_dir = argv[++i];
        } else if (arg == "--scale" && i + 1 < argc) {
            cfg.renderer.render_scale = std::clamp(static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10)), 1u, 4u);
        } else if (arg == "-h" || arg == "--help") {
            std::cerr << "Usage: " << argv[0]
                      << " --data <extracted/DATA> [--save-dir <dir>] [--scale 1..4] [--software] [--headless] [--bench] [--bench-from N] [--max-frames N] [--dump-frame N --dump-path out.ppm] [--trace]\n";
            return 0;
        } else {
            std::cerr << "Error: unknown or incomplete argument: " << arg << "\n";
            return 1;
        }
    }

    if (data_dir.empty()) {
        std::cerr << "Error: --data <extracted/DATA> is required\n";
        return 1;
    }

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

    // Initialize PowerPC registers exactly as __init_registers does in R7CJ01
    cr::PpcContext ctx;
    ctx.r[1] = 0x80639858u;  // Stack pointer
    ctx.r[2] = 0x8062D240u;  // _SDA2_BASE_
    ctx.r[13] = 0x8062AE60u; // _SDA_BASE_
    ctx.r[3] = 0u;           // argc
    ctx.r[4] = 0u;           // argv

    std::printf("[cr-player] Running OSInit (0x8024DD60)...\n");
    dispatch.call(ctx, mem, 0x8024DD60u);

    std::printf("[cr-player] Running __init_cpp (0x8025C120)...\n");
    dispatch.call(ctx, mem, 0x8025C120u);

    std::printf("[cr-player] Entering Captain Rainbow main() (0x8001CE60)...\n");
    dispatch.call(ctx, mem, 0x8001CE60u);

    std::printf("[cr-player] main() returned r3=0x%08X\n", ctx.r[3]);
    return 0;
}
