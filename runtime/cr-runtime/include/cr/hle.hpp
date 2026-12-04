#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "cr/audio.hpp"
#include "cr/dispatch.hpp"
#include "cr/gx.hpp"
#include "cr/memory.hpp"
#include "cr/os_threads.hpp"
#include "cr/ppc_context.hpp"
#include "cr/renderer.hpp"
#include "cr/wii_loader.hpp"

namespace cr::hle {

struct RuntimeConfig {
    bool trace_calls = false;
    bool trace_mmio = false;
    bool auto_press_a = false;
    uint32_t max_frames = 0;
    std::string nand_dir;
    RendererConfig renderer;
};

struct RuntimeState {
    WiiBootImage boot;
    RuntimeConfig config;
    uint32_t frame_count = 0;
    uint32_t retrace_count = 0;
    bool interrupts_enabled = true;
    bool stop_requested = false;
    uint64_t boot_time_ns = 0;
    std::unique_ptr<gx::GxFifoProcessor> gx;
    std::unique_ptr<GxRenderer> renderer;
    std::unique_ptr<AudioEngine> audio;
    std::unique_ptr<OsThreadScheduler> threads;

    void shutdown();

    static RuntimeState& instance() noexcept;
};

// Installs RVL SDK HLE hooks + MMIO/WGPIPE monitors into DispatchTable and Memory.
void install_r7cj01_hooks(DispatchTable& table, Memory& mem, const WiiBootImage& boot, const RuntimeConfig& cfg);

// Read a NUL-terminated ASCII string from guest memory.
std::string read_guest_cstring(const Memory& mem, uint32_t addr, size_t max_len = 512);

} // namespace cr::hle
