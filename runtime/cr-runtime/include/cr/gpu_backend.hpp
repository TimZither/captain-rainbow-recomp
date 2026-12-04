#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "cr/gx.hpp"

struct SDL_Window;

namespace cr {

class GpuBackend {
public:
    virtual ~GpuBackend() = default;

    // Initialize GPU device (window may be nullptr for headless offscreen GPU rendering/benchmarking).
    virtual bool init(SDL_Window* window, uint32_t fb_w, uint32_t fb_h, uint32_t scale,
                      bool widescreen, std::string& error_out) = 0;
    virtual void shutdown() = 0;

    // Render frame on GPU; if readback_rgba is non-null, download RGBA8 pixels into it (for --dump-frame).
    virtual bool render_frame(const gx::FramePacket& frame,
                              const gx::GxFifoProcessor& gx,
                              std::vector<uint8_t>* readback_rgba) = 0;

    [[nodiscard]] virtual const char* backend_name() const noexcept = 0;
};

// Creates a cross-platform SDL3 GPU backend (Metal MSL on macOS, D3D12 DXBC on Windows, Vulkan SPIR-V on Linux/Windows;
// returns nullptr if unavailable so caller falls back to the multi-threaded software rasterizer).
#if defined(CR_PLATFORM_PS3) || defined(__lv2ppu__)
inline std::unique_ptr<GpuBackend> create_sdl_gpu_backend() { return nullptr; }
#else
std::unique_ptr<GpuBackend> create_sdl_gpu_backend();
#endif

// Creates the PlayStation 3 RSX (PSL1GHT libgcm/rsx + Cg microcode) hardware GPU backend.
// Returns nullptr on non-PS3 targets.
#if defined(CR_PLATFORM_PS3) || defined(__lv2ppu__)
std::unique_ptr<GpuBackend> create_rsx_gpu_backend();
#else
inline std::unique_ptr<GpuBackend> create_rsx_gpu_backend() { return nullptr; }
#endif

} // namespace cr
