#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#if !defined(CR_PLATFORM_PS3) && !defined(__lv2ppu__)
#include <condition_variable>
#include <mutex>
#include <thread>
#endif

#include "cr/gx.hpp"

struct SDL_Window;
struct SDL_Renderer;
struct SDL_Texture;
struct SDL_Gamepad;

namespace cr {

class GpuBackend;
#if defined(CR_PLATFORM_PS3) || defined(__lv2ppu__)
class Ps3Input;
#endif

struct RendererConfig {
    bool headless = false;
    bool force_render = false;      // Rasterize every frame even in headless mode (for --bench)
    uint32_t force_render_from = 0; // Start forced rendering at this frame index
    bool readback_rgba = false;     // Populate color_buffer() even when headless/GPU (for validation tests)
    bool use_gpu = true;            // Use SDL3 GPU (Metal/D3D12/Vulkan) when available
    bool widescreen = false;        // 16:9 widescreen mode (default: 4:3)
    int window_width = 1280;
    int window_height = 960;
    uint32_t render_scale = 1; // 1 = 640x480, 2 = 1280x960, etc.
    uint32_t dump_frame = 0;   // 0 = disabled
    std::string dump_path;
    std::unordered_map<uint32_t, std::string> dump_frames; // Optional multi-frame dump map (frame -> path)
};

struct InputState {
    uint32_t buttons = 0;    // WPAD button mask
    float stick_x = 0.0f;    // Nunchuk stick [-1, 1]
    float stick_y = 0.0f;
    float ir_x = 0.0f;       // Wii Remote IR pointer [-1, 1]
    float ir_y = 0.0f;
    bool ir_valid = true;
    bool shake = false;
};

class GxRenderer {
public:
    GxRenderer();
    ~GxRenderer();

    GxRenderer(const GxRenderer&) = delete;
    GxRenderer& operator=(const GxRenderer&) = delete;

    bool init(const RendererConfig& cfg, std::string& error_out);
    void shutdown();

    // Rasterize a FramePacket and present via SDL3 GPU or multi-threaded software fallback.
    // Returns false if the user closed the window or pressed Escape.
    bool render_and_present(const gx::FramePacket& frame, const gx::GxFifoProcessor& gx);

    [[nodiscard]] bool save_ppm(const std::string& path) const;
    [[nodiscard]] InputState poll_input() const noexcept { return input_; }
    [[nodiscard]] uint32_t width() const noexcept { return fb_w_; }
    [[nodiscard]] uint32_t height() const noexcept { return fb_h_; }
    [[nodiscard]] double last_render_ms() const noexcept { return last_render_ms_; }
    [[nodiscard]] bool using_gpu() const noexcept { return gpu_ != nullptr; }
    [[nodiscard]] const char* backend_name() const noexcept;
    [[nodiscard]] const std::vector<uint8_t>& color_buffer() const noexcept { return color_buf_; }

private:
    void start_worker_pool(uint32_t num_threads);
    void stop_worker_pool();
    void clear_software_targets(const float clear_col[4]);
    void run_software_pass(size_t draw_begin, size_t draw_end);
    void capture_software_efb(const gx::EfbCopyOp& op);
    void render_software_band(int band_y0, int band_y1);
    void rasterize_draw(const gx::DrawVertex* verts,
                        const gx::DrawCall& dc,
                        const gx::DecodedTexture* const texs[8],
                        int band_y0,
                        int band_y1);
    bool poll_sdl_events();
    void update_input_from_sdl();

    RendererConfig cfg_;
    uint32_t fb_w_ = 640;
    uint32_t fb_h_ = 480;
    uint32_t efb_w_ = 640;
    uint32_t efb_h_ = 528;
    std::vector<uint8_t> color_buf_;    // Output/readback RGBA8 (fb_w_ x fb_h_)
    std::vector<uint8_t> sw_color_buf_; // Software EFB RGBA8 (efb_w_ x efb_h_)
    std::vector<float> depth_buf_;      // Software EFB Z24 [0..1] (efb_w_ x efb_h_)
    InputState input_;

#if !defined(CR_PLATFORM_PS3) && !defined(__lv2ppu__)
    // Persistent worker thread pool for zero-overhead parallel band rasterization
    std::vector<std::thread> pool_threads_;
    std::mutex pool_mtx_;
    std::condition_variable pool_cv_;
    std::condition_variable pool_done_cv_;
    uint64_t pool_gen_ = 0;
    uint32_t pool_active_ = 0;
    bool pool_stop_ = false;
#endif
    const gx::FramePacket* cur_frame_ = nullptr;
    size_t cur_draw_begin_ = 0;
    size_t cur_draw_end_ = 0;
    std::vector<std::array<const gx::DecodedTexture*, 8>> cur_draw_texs_;
    std::unordered_map<uint32_t, gx::DecodedTexture> sw_efb_texs_;

#if defined(CR_PLATFORM_PS3) || defined(__lv2ppu__)
    std::unique_ptr<Ps3Input> ps3_input_;
#else
    SDL_Window* window_ = nullptr;
    SDL_Renderer* sdl_renderer_ = nullptr;
    SDL_Texture* sdl_texture_ = nullptr;
    SDL_Gamepad* gamepad_ = nullptr;
#endif
    std::unique_ptr<GpuBackend> gpu_;
    float gp_ir_x_ = 0.0f;
    float gp_ir_y_ = 0.0f;
    float last_mouse_x_ = -1.0f;
    float last_mouse_y_ = -1.0f;
    bool use_gp_ir_ = false;
    double last_render_ms_ = 0.0;
    bool sdl_video_inited_ = false;
    bool initialized_ = false;
};

} // namespace cr
