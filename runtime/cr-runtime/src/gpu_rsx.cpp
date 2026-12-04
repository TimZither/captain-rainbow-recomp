#include "cr/gpu_backend.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>

#if defined(CR_PLATFORM_PS3) || defined(__lv2ppu__)
#include <malloc.h>
#include <unistd.h>
#include <rsx/rsx.h>
#include <sysutil/video.h>
#if defined(CR_HAS_RSX_SHADERS)
#include "cr_gx_rsx_shaders.hpp"
#endif
#endif

namespace cr {

#if defined(CR_PLATFORM_PS3) || defined(__lv2ppu__)

namespace {

constexpr size_t kRsxCmdBufSize = 1024u * 1024u;       // 1 MB command buffer
constexpr size_t kRsxHostIoSize = 4u * 1024u * 1024u;  // 4 MB RSX host IO aperture
constexpr size_t kMaxRsxVramTexBytes = 64u * 1024u * 1024u; // 64 MB VRAM texture LRU budget
constexpr uint32_t kUcodeRingSlots = 64u;              // Ring slots for per-draw inline fragment uniforms

struct RsxVertex {
    float pos[4];
    float col[4];
    float uv01[4];
};
static_assert(sizeof(RsxVertex) == 48u);

enum class RsxProgKind : uint8_t {
    PassColor = 0,
    ModTex0,
    Nw4r2Stage,
    Multi
};

struct RsxFragProgram {
    rsxFragmentProgram* prog = nullptr;
    const void* ucode_src = nullptr;
    u32 ucode_size = 0;
    u32 ucode_stride = 0;
    void* ucode_vram = nullptr;
    u32 ucode_offset = 0;
    uint32_t ring_cursor = 0;
    uint32_t ring_used_in_frame = 0;

    rsxProgramConst* u_alpha_cmp = nullptr;
    rsxProgramConst* u_alpha_aux = nullptr;
    rsxProgramConst* u_fog_params = nullptr;
    rsxProgramConst* u_fog_color = nullptr;
    rsxProgramConst* u_fog_ctrl = nullptr;
    rsxProgramConst* u_konst = nullptr;
    rsxProgramConst* u_tev_c0 = nullptr;
    rsxProgramConst* u_tev_c1 = nullptr;
    rsxProgramConst* u_mix_ctrl = nullptr;
    rsxProgramAttrib* tex0 = nullptr;
    rsxProgramAttrib* tex1 = nullptr;
};

struct CachedRsxTex {
    void* vram_ptr = nullptr;
    u32 vram_offset = 0;
    uint16_t width = 0;
    uint16_t height = 0;
    uint32_t pitch = 0;
    uint64_t data_hash = 0;
    size_t bytes = 0;
    uint64_t last_used = 0;
};

struct RsxEfbTex {
    void* vram_ptr = nullptr;
    u32 vram_offset = 0;
    uint16_t width = 0;
    uint16_t height = 0;
    uint32_t pitch = 0;
};

inline u32 map_gx_cmp_to_rsx(uint8_t func) noexcept {
    switch (func & 7u) {
        case 0u: return GCM_NEVER;
        case 1u: return GCM_LESS;
        case 2u: return GCM_EQUAL;
        case 3u: return GCM_LEQUAL;
        case 4u: return GCM_GREATER;
        case 5u: return GCM_NOTEQUAL;
        case 6u: return GCM_GEQUAL;
        default: return GCM_ALWAYS;
    }
}

inline u16 map_gx_blend_factor(uint8_t f, bool is_src) noexcept {
    switch (f & 7u) {
        case 0u: return GCM_ZERO;
        case 1u: return GCM_ONE;
        case 2u: return is_src ? GCM_DST_COLOR : GCM_SRC_COLOR;
        case 3u: return is_src ? GCM_ONE_MINUS_DST_COLOR : GCM_ONE_MINUS_SRC_COLOR;
        case 4u: return GCM_SRC_ALPHA;
        case 5u: return GCM_ONE_MINUS_SRC_ALPHA;
        case 6u: return GCM_DST_ALPHA;
        case 7u: return GCM_ONE_MINUS_DST_ALPHA;
        default: return GCM_ONE;
    }
}

inline u8 map_gx_wrap_to_rsx(uint8_t w) noexcept {
    switch (w & 3u) {
        case 0u: return GCM_TEXTURE_CLAMP_TO_EDGE;
        case 1u: return GCM_TEXTURE_REPEAT;
        case 2u: return GCM_TEXTURE_MIRRORED_REPEAT;
        default: return GCM_TEXTURE_CLAMP_TO_EDGE;
    }
}

inline void extract_konst_rgb(uint8_t sel, const float konst[4][4], float out[4]) noexcept {
    if (sel <= 7u) {
        const float v = static_cast<float>(8u - sel) * 0.125f;
        out[0] = out[1] = out[2] = v;
        out[3] = 1.0f;
    } else if (sel >= 12u && sel <= 15u) {
        const uint8_t idx = static_cast<uint8_t>(sel - 12u);
        out[0] = konst[idx][0];
        out[1] = konst[idx][1];
        out[2] = konst[idx][2];
        out[3] = 1.0f;
    } else if (sel >= 16u && sel <= 31u) {
        const uint8_t comp = static_cast<uint8_t>((sel - 16u) >> 2u);
        const uint8_t idx = static_cast<uint8_t>((sel - 16u) & 3u);
        const float v = konst[idx][comp];
        out[0] = out[1] = out[2] = v;
        out[3] = 1.0f;
    } else {
        out[0] = out[1] = out[2] = out[3] = 1.0f;
    }
}

inline RsxProgKind classify_draw_rsx(const gx::DrawCall& dc) noexcept {
    const uint8_t n = dc.num_tev_stages;
    const auto& s0 = dc.tev_stages[0];
    if (n == 1u && !s0.tex_enable && s0.color_env == 0x08FFFAu && s0.alpha_env == 0x08FFD0u &&
        dc.swap_tables[0] == 0xE4u && s0.ras_chan != 7u) {
        return RsxProgKind::PassColor;
    }
    if (n == 1u && s0.color_env == 0x08F8AFu && s0.alpha_env == 0x08F2F0u &&
        dc.swap_tables[0] == 0xE4u && s0.ras_chan != 7u && (!s0.tex_enable || s0.tex_map == 0u)) {
        return (s0.tex_enable && dc.tex_bound[0]) ? RsxProgKind::ModTex0 : RsxProgKind::PassColor;
    }
    if (n == 2u && s0.color_env == 0x08F8AFu && s0.alpha_env == 0x08F2F0u &&
        dc.swap_tables[0] == 0xE4u && s0.ras_chan != 7u && (!s0.tex_enable || s0.tex_map == 0u) &&
        !dc.tev_stages[1].tex_enable && dc.tev_stages[1].color_env == 0x08F40Eu &&
        dc.tev_stages[1].alpha_env == 0x08FF80u) {
        return RsxProgKind::Nw4r2Stage;
    }
    return RsxProgKind::Multi;
}

// Convert RGBA8 bytes into big-endian ARGB8 (RSX GCM_TEXTURE_FORMAT_A8R8G8B8)
inline void rgba8_to_rsx_argb8(const uint8_t* src, uint8_t* dst, size_t pixel_count) noexcept {
    for (size_t i = 0; i < pixel_count; ++i) {
        const size_t o = i * 4u;
        dst[o + 0u] = src[o + 3u]; // A
        dst[o + 1u] = src[o + 0u]; // R
        dst[o + 2u] = src[o + 1u]; // G
        dst[o + 3u] = src[o + 2u]; // B
    }
}

class RsxGpuBackend final : public GpuBackend {
public:
    ~RsxGpuBackend() override { shutdown(); }

    bool init(SDL_Window* /*window*/, uint32_t fb_w, uint32_t fb_h, uint32_t scale,
              bool widescreen, std::string& error_out) override {
        shutdown();
        scale_ = std::clamp(scale, 1u, 2u);
        widescreen_ = widescreen;
        fb_w_ = fb_w;
        fb_h_ = fb_h;
        efb_w_ = 640u * scale_;
        efb_h_ = 528u * scale_;

        host_io_mem_ = memalign(1024u * 1024u, kRsxHostIoSize);
        if (!host_io_mem_) {
            error_out = "memalign(RSX host IO) failed";
            return false;
        }
        if (rsxInit(&ctx_, kRsxCmdBufSize, kRsxHostIoSize, host_io_mem_) != 0 || !ctx_) {
            error_out = "rsxInit failed";
            shutdown();
            return false;
        }

        videoState vstate{};
        if (videoGetState(0, 0, &vstate) != 0) {
            error_out = "videoGetState failed";
            shutdown();
            return false;
        }
        videoResolution vres{};
        if (videoGetResolution(vstate.displayMode.resolution, &vres) != 0) {
            error_out = "videoGetResolution failed";
            shutdown();
            return false;
        }
        disp_w_ = vres.width;
        disp_h_ = vres.height;
        disp_pitch_ = disp_w_ * 4u;

        videoConfiguration vcfg{};
        vcfg.resolution = vstate.displayMode.resolution;
        vcfg.format = VIDEO_BUFFER_FORMAT_XRGB;
        vcfg.aspect = widescreen_ ? VIDEO_ASPECT_16_9 : VIDEO_ASPECT_4_3;
        vcfg.pitch = disp_pitch_;
        videoConfigure(0, &vcfg, nullptr, 0);
        gcmSetFlipMode(GCM_FLIP_VSYNC);

        // Allocate double-buffered display surfaces in RSX GDDR3 VRAM (clear to black for letterbox bars)
        for (int i = 0; i < 2; ++i) {
            const size_t disp_bytes = static_cast<size_t>(disp_pitch_) * disp_h_;
            disp_buf_[i] = rsxMemalign(64, disp_bytes);
            if (!disp_buf_[i]) {
                error_out = "rsxMemalign(display buffer) failed";
                shutdown();
                return false;
            }
            std::memset(disp_buf_[i], 0, disp_bytes);
            rsxAddressToOffset(disp_buf_[i], &disp_offset_[i]);
            gcmSetDisplayBuffer(i, disp_offset_[i], disp_pitch_, disp_w_, disp_h_);
        }

        // Allocate offscreen Wii EFB color + Z24S8 depth buffers in RSX VRAM
        efb_pitch_ = efb_w_ * 4u;
        efb_color_ = rsxMemalign(64, static_cast<size_t>(efb_pitch_) * efb_h_);
        efb_depth_ = rsxMemalign(64, static_cast<size_t>(efb_pitch_) * efb_h_);
        if (!efb_color_ || !efb_depth_) {
            error_out = "rsxMemalign(EFB color/depth) failed";
            shutdown();
            return false;
        }
        rsxAddressToOffset(efb_color_, &efb_color_offset_);
        rsxAddressToOffset(efb_depth_, &efb_depth_offset_);

        // 1x1 white fallback texture for unbound samplers
        white_tex_ = rsxMemalign(128, 16u);
        if (!white_tex_) {
            error_out = "rsxMemalign(white tex) failed";
            shutdown();
            return false;
        }
        std::memset(white_tex_, 0xFF, 16u);
        rsxAddressToOffset(white_tex_, &white_tex_offset_);

        if (!init_shaders(error_out)) {
            shutdown();
            return false;
        }

        // Initial dynamic vertex buffer (1 MB = ~21k vertices, grows on demand)
        if (!ensure_vertex_buffer(1024u * 1024u)) {
            error_out = "rsxMemalign(vertex buffer) failed";
            shutdown();
            return false;
        }

        gcmResetFlipStatus();
        cur_disp_buf_ = 0;
        std::printf("[GpuBackend] PS3 RSX backend initialized (display=%ux%u, EFB=%ux%u, scale=%ux)\n",
                    disp_w_, disp_h_, efb_w_, efb_h_, scale_);
        return true;
    }

    void shutdown() override {
        if (ctx_) {
            rsxFinish(ctx_, 0xCAFEu);
        }
        for (auto& [k, t] : tex_cache_) {
            if (t.vram_ptr) rsxFree(t.vram_ptr);
        }
        tex_cache_.clear();
        vram_tex_bytes_ = 0;

        for (auto& [va, t] : efb_texs_) {
            if (t.vram_ptr) rsxFree(t.vram_ptr);
        }
        efb_texs_.clear();

        for (auto& fp : frag_progs_) {
            if (fp.ucode_vram) {
                rsxFree(fp.ucode_vram);
                fp.ucode_vram = nullptr;
            }
        }
        if (vbuf_) { rsxFree(vbuf_); vbuf_ = nullptr; vbuf_cap_ = 0; }
        if (white_tex_) { rsxFree(white_tex_); white_tex_ = nullptr; }
        if (efb_color_) { rsxFree(efb_color_); efb_color_ = nullptr; }
        if (efb_depth_) { rsxFree(efb_depth_); efb_depth_ = nullptr; }
        for (int i = 0; i < 2; ++i) {
            if (disp_buf_[i]) { rsxFree(disp_buf_[i]); disp_buf_[i] = nullptr; }
        }
        ctx_ = nullptr;
        if (host_io_mem_) {
            std::free(host_io_mem_);
            host_io_mem_ = nullptr;
        }
    }

    bool render_frame(const gx::FramePacket& frame,
                      const gx::GxFifoProcessor& gx,
                      std::vector<uint8_t>* readback_rgba) override {
        if (!ctx_ || !vert_prog_) {
            return false;
        }
        ++frame_counter_;

        // Wait for previous flip before reusing back buffer & fragment ucode rings
        if (first_flip_done_) {
            while (gcmGetFlipStatus() != 0) {
                usleep(200);
            }
            gcmResetFlipStatus();
        }
        for (auto& fp : frag_progs_) {
            fp.ring_used_in_frame = 0;
        }

        // Pack all draw vertices for this frame into RSX VRAM vertex buffer
        const size_t total_verts = frame.vertices.size();
        const size_t needed_vb = std::max<size_t>(total_verts * sizeof(RsxVertex), 4096u);
        if (!ensure_vertex_buffer(needed_vb)) {
            return false;
        }
        auto* vdst = static_cast<RsxVertex*>(vbuf_);
        for (const auto& dc : frame.draws) {
            const uint8_t tc0 = dc.tev_stages[0].tex_coord & 7u;
            const uint8_t tc1 = (dc.num_tev_stages > 1u ? dc.tev_stages[1].tex_coord : dc.tev_stages[0].tex_coord) & 7u;
            const size_t v_end = std::min<size_t>(dc.first_vertex + dc.vertex_count, total_verts);
            for (size_t i = dc.first_vertex; i < v_end; ++i) {
                const auto& sv = frame.vertices[i];
                auto& dv = vdst[i];
                dv.pos[0] = sv.x; dv.pos[1] = sv.y; dv.pos[2] = sv.z; dv.pos[3] = sv.w;
                dv.col[0] = sv.r; dv.col[1] = sv.g; dv.col[2] = sv.b; dv.col[3] = sv.a;
                dv.uv01[0] = sv.u[tc0];
                dv.uv01[1] = sv.v[tc0];
                dv.uv01[2] = sv.u[tc1];
                dv.uv01[3] = sv.v[tc1];
            }
        }
        rsxInvalidateVertexCache(ctx_);

        bind_efb_surface();
        clear_efb(frame.clear_color);
        bind_vertex_stream();

        size_t draw_cursor = 0u;
        for (const auto& op : frame.efb_copies) {
            const size_t seg_end = std::min<size_t>(op.draw_end, frame.draws.size());
            draw_range(frame, gx, draw_cursor, seg_end);
            capture_efb_copy(op);
            draw_cursor = seg_end;
            if (op.clear_after) {
                clear_efb(op.clear_color);
            }
        }
        if (draw_cursor < frame.draws.size()) {
            draw_range(frame, gx, draw_cursor, frame.draws.size());
        }

        // Blit EFB display region to back display buffer with aspect-ratio letterboxing
        present_efb_to_display(frame);

        // Optional readback (resamples active frame.disp_src_* rect into fb_w_ x fb_h_)
        if (readback_rgba) {
            rsxFinish(ctx_, static_cast<u32>(frame_counter_));
            readback_rgba->resize(static_cast<size_t>(fb_w_) * fb_h_ * 4u);
            const auto* src = static_cast<const uint8_t*>(efb_color_);
            const uint32_t sx0 = std::min<uint32_t>(frame.disp_src_x * scale_, efb_w_ - 1u);
            const uint32_t sy0 = std::min<uint32_t>(frame.disp_src_y * scale_, efb_h_ - 1u);
            const uint32_t sw = std::min<uint32_t>(std::max<uint32_t>(1u, frame.disp_src_w * scale_), efb_w_ - sx0);
            const uint32_t sh = std::min<uint32_t>(std::max<uint32_t>(1u, frame.disp_src_h * scale_), efb_h_ - sy0);
            for (uint32_t y = 0; y < fb_h_; ++y) {
                const uint32_t sy = std::min<uint32_t>(efb_h_ - 1u, sy0 + static_cast<uint32_t>((static_cast<uint64_t>(y) * sh) / fb_h_));
                for (uint32_t x = 0; x < fb_w_; ++x) {
                    const uint32_t sx = std::min<uint32_t>(efb_w_ - 1u, sx0 + static_cast<uint32_t>((static_cast<uint64_t>(x) * sw) / fb_w_));
                    const size_t so = (static_cast<size_t>(sy) * efb_w_ + sx) * 4u;
                    const size_t doff = (static_cast<size_t>(y) * fb_w_ + x) * 4u;
                    (*readback_rgba)[doff + 0u] = src[so + 1u]; // R
                    (*readback_rgba)[doff + 1u] = src[so + 2u]; // G
                    (*readback_rgba)[doff + 2u] = src[so + 3u]; // B
                    (*readback_rgba)[doff + 3u] = src[so + 0u]; // A
                }
            }
        }

        gcmSetFlip(ctx_, cur_disp_buf_);
        rsxFlushBuffer(ctx_);
        gcmSetWaitFlip(ctx_);
        cur_disp_buf_ ^= 1;
        first_flip_done_ = true;
        return true;
    }

    const char* backend_name() const noexcept override { return "rsx"; }

private:
    bool load_frag_prog(RsxProgKind kind, const uint8_t* bin, std::string& error_out) {
        auto& dst = frag_progs_[static_cast<size_t>(kind)];
        dst.prog = reinterpret_cast<rsxFragmentProgram*>(const_cast<uint8_t*>(bin));
        void* ucode = nullptr;
        u32 ucode_size = 0;
        rsxFragmentProgramGetUCode(dst.prog, &ucode, &ucode_size);
        if (!ucode || ucode_size == 0u) {
            error_out = "rsxFragmentProgramGetUCode failed";
            return false;
        }
        dst.ucode_src = ucode;
        dst.ucode_size = ucode_size;
        dst.ucode_stride = (ucode_size + 63u) & ~63u;
        dst.ucode_vram = rsxMemalign(64, static_cast<size_t>(dst.ucode_stride) * kUcodeRingSlots);
        if (!dst.ucode_vram) {
            error_out = "rsxMemalign(fragment ucode ring) failed";
            return false;
        }
        for (uint32_t s = 0; s < kUcodeRingSlots; ++s) {
            std::memcpy(static_cast<uint8_t*>(dst.ucode_vram) + static_cast<size_t>(s) * dst.ucode_stride, ucode, ucode_size);
        }
        rsxAddressToOffset(dst.ucode_vram, &dst.ucode_offset);
        dst.ring_cursor = 0;
        dst.ring_used_in_frame = 0;

        dst.u_alpha_cmp  = rsxFragmentProgramGetConst(dst.prog, "u_alpha_cmp");
        dst.u_alpha_aux  = rsxFragmentProgramGetConst(dst.prog, "u_alpha_aux");
        dst.u_fog_params = rsxFragmentProgramGetConst(dst.prog, "u_fog_params");
        dst.u_fog_color  = rsxFragmentProgramGetConst(dst.prog, "u_fog_color");
        dst.u_fog_ctrl   = rsxFragmentProgramGetConst(dst.prog, "u_fog_ctrl");
        dst.u_konst      = rsxFragmentProgramGetConst(dst.prog, "u_konst");
        dst.u_tev_c0     = rsxFragmentProgramGetConst(dst.prog, "u_tev_c0");
        dst.u_tev_c1     = rsxFragmentProgramGetConst(dst.prog, "u_tev_c1");
        dst.u_mix_ctrl   = rsxFragmentProgramGetConst(dst.prog, "u_mix_ctrl");
        dst.tex0         = rsxFragmentProgramGetAttrib(dst.prog, "tex0");
        dst.tex1         = rsxFragmentProgramGetAttrib(dst.prog, "tex1");
        return true;
    }

    bool init_shaders(std::string& error_out) {
#if defined(CR_HAS_RSX_SHADERS)
        vert_prog_ = reinterpret_cast<rsxVertexProgram*>(const_cast<uint8_t*>(cr::shaders::rsx::kGxRsxVert));
        u32 vp_size = 0;
        rsxVertexProgramGetUCode(vert_prog_, &vert_ucode_, &vp_size);
        if (!vert_ucode_ || vp_size == 0u) {
            error_out = "rsxVertexProgramGetUCode failed";
            return false;
        }
        if (!load_frag_prog(RsxProgKind::PassColor,  cr::shaders::rsx::kGxRsxFragPassColor, error_out)) return false;
        if (!load_frag_prog(RsxProgKind::ModTex0,    cr::shaders::rsx::kGxRsxFragModTex0,   error_out)) return false;
        if (!load_frag_prog(RsxProgKind::Nw4r2Stage, cr::shaders::rsx::kGxRsxFragNw4r2Stage, error_out)) return false;
        if (!load_frag_prog(RsxProgKind::Multi,      cr::shaders::rsx::kGxRsxFragTevMulti,  error_out)) return false;
        return true;
#else
        error_out = "CR_HAS_RSX_SHADERS not enabled (cgcomp missing at build time)";
        return false;
#endif
    }

    bool ensure_vertex_buffer(size_t needed_bytes) {
        if (vbuf_ && vbuf_cap_ >= needed_bytes) {
            return true;
        }
        if (vbuf_) {
            rsxFinish(ctx_, static_cast<u32>(frame_counter_));
            rsxFree(vbuf_);
            vbuf_ = nullptr;
            vbuf_cap_ = 0;
        }
        const size_t alloc_bytes = std::max(needed_bytes, needed_bytes + (needed_bytes >> 1u));
        vbuf_ = rsxMemalign(64, alloc_bytes);
        if (!vbuf_) {
            return false;
        }
        rsxAddressToOffset(vbuf_, &vbuf_offset_);
        vbuf_cap_ = alloc_bytes;
        return true;
    }

    void bind_efb_surface() {
        gcmSurface sf{};
        sf.colorFormat = GCM_SURFACE_A8R8G8B8;
        sf.colorTarget = GCM_SURFACE_TARGET_0;
        sf.colorLocation[0] = GCM_LOCATION_RSX;
        sf.colorOffset[0] = efb_color_offset_;
        sf.colorPitch[0] = efb_pitch_;
        for (int i = 1; i < 4; ++i) {
            sf.colorLocation[i] = GCM_LOCATION_RSX;
            sf.colorOffset[i] = 0;
            sf.colorPitch[i] = 64;
        }
        sf.depthFormat = GCM_SURFACE_ZETA_Z24S8;
        sf.depthLocation = GCM_LOCATION_RSX;
        sf.depthOffset = efb_depth_offset_;
        sf.depthPitch = efb_pitch_;
        sf.type = GCM_SURFACE_TYPE_LINEAR;
        sf.antiAlias = GCM_SURFACE_CENTER_1;
        sf.width = static_cast<u16>(efb_w_);
        sf.height = static_cast<u16>(efb_h_);
        sf.x = 0;
        sf.y = 0;
        rsxSetSurface(ctx_, &sf);
        rsxSetZMinMaxControl(ctx_, GCM_TRUE, GCM_FALSE, GCM_FALSE);
    }

    void clear_efb(const float cc[4]) {
        const u32 r = static_cast<u32>(std::clamp(cc[0], 0.0f, 1.0f) * 255.0f + 0.5f);
        const u32 g = static_cast<u32>(std::clamp(cc[1], 0.0f, 1.0f) * 255.0f + 0.5f);
        const u32 b = static_cast<u32>(std::clamp(cc[2], 0.0f, 1.0f) * 255.0f + 0.5f);
        const u32 a = static_cast<u32>(std::clamp(cc[3], 0.0f, 1.0f) * 255.0f + 0.5f);
        rsxSetColorMask(ctx_, GCM_COLOR_MASK_R | GCM_COLOR_MASK_G | GCM_COLOR_MASK_B | GCM_COLOR_MASK_A);
        rsxSetDepthWriteEnable(ctx_, GCM_TRUE);
        rsxSetScissor(ctx_, 0, 0, static_cast<u16>(efb_w_), static_cast<u16>(efb_h_));
        rsxSetClearColor(ctx_, (a << 24u) | (r << 16u) | (g << 8u) | b);
        rsxSetClearDepthStencil(ctx_, 0xFFFFFF00u);
        rsxClearSurface(ctx_, GCM_CLEAR_R | GCM_CLEAR_G | GCM_CLEAR_B | GCM_CLEAR_A | GCM_CLEAR_Z | GCM_CLEAR_S);
    }

    void bind_vertex_stream() {
        rsxLoadVertexProgram(ctx_, vert_prog_, vert_ucode_);
        rsxBindVertexArrayAttrib(ctx_, GCM_VERTEX_ATTRIB_POS, 0, vbuf_offset_ + offsetof(RsxVertex, pos),
                                 sizeof(RsxVertex), 4, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_RSX);
        rsxBindVertexArrayAttrib(ctx_, GCM_VERTEX_ATTRIB_COLOR0, 0, vbuf_offset_ + offsetof(RsxVertex, col),
                                 sizeof(RsxVertex), 4, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_RSX);
        rsxBindVertexArrayAttrib(ctx_, GCM_VERTEX_ATTRIB_TEX0, 0, vbuf_offset_ + offsetof(RsxVertex, uv01),
                                 sizeof(RsxVertex), 4, GCM_VERTEX_DATA_TYPE_F32, GCM_LOCATION_RSX);
    }

    void evict_vram_textures_if_needed(bool force = false) {
        if (!force && vram_tex_bytes_ <= kMaxRsxVramTexBytes) {
            return;
        }
        rsxFinish(ctx_, static_cast<u32>(frame_counter_));
        const size_t target = force ? (vram_tex_bytes_ / 2u) : ((kMaxRsxVramTexBytes * 3u) / 4u);
        while (vram_tex_bytes_ > target && !tex_cache_.empty()) {
            auto oldest = tex_cache_.end();
            for (auto it = tex_cache_.begin(); it != tex_cache_.end(); ++it) {
                if (it->second.last_used == frame_counter_) continue;
                if (oldest == tex_cache_.end() || it->second.last_used < oldest->second.last_used) {
                    oldest = it;
                }
            }
            if (oldest == tex_cache_.end()) break;
            if (oldest->second.vram_ptr) {
                rsxFree(oldest->second.vram_ptr);
            }
            vram_tex_bytes_ -= oldest->second.bytes;
            tex_cache_.erase(oldest);
        }
    }

    bool resolve_texture(const gx::GxFifoProcessor& gx,
                         const gx::TextureKey& key,
                         uint64_t data_hash,
                         u32& offset_out,
                         uint16_t& w_out,
                         uint16_t& h_out,
                         uint32_t& pitch_out) {
        // Check live GXCopyTex EFB texture first
        if (auto eit = efb_texs_.find(key.addr);
            eit != efb_texs_.end() && eit->second.vram_ptr &&
            eit->second.width == key.width && eit->second.height == key.height) {
            offset_out = eit->second.vram_offset;
            w_out = eit->second.width;
            h_out = eit->second.height;
            pitch_out = eit->second.pitch;
            return true;
        }

        auto it = tex_cache_.find(key);
        if (it != tex_cache_.end() && it->second.data_hash == data_hash && it->second.vram_ptr) {
            it->second.last_used = frame_counter_;
            offset_out = it->second.vram_offset;
            w_out = it->second.width;
            h_out = it->second.height;
            pitch_out = it->second.pitch;
            return true;
        }

        const auto* dec = gx.get_or_decode_texture(key, data_hash);
        if (!dec || dec->width == 0u || dec->height == 0u || dec->rgba8.empty()) {
            return false;
        }
        const uint32_t pitch = static_cast<uint32_t>(dec->width) * 4u;
        const size_t bytes = static_cast<size_t>(pitch) * dec->height;
        void* vram = rsxMemalign(128, bytes);
        if (!vram) {
            evict_vram_textures_if_needed(true);
            vram = rsxMemalign(128, bytes);
            if (!vram) return false;
        }
        rgba8_to_rsx_argb8(dec->rgba8.data(), static_cast<uint8_t*>(vram), static_cast<size_t>(dec->width) * dec->height);
        // Immediately drop duplicate CPU RGBA8 copy once staged in GDDR3 VRAM
        gx.release_cpu_texture_pixels(key);

        u32 off = 0;
        rsxAddressToOffset(vram, &off);
        if (it != tex_cache_.end()) {
            if (it->second.vram_ptr) {
                rsxFinish(ctx_, static_cast<u32>(frame_counter_));
                rsxFree(it->second.vram_ptr);
                vram_tex_bytes_ -= it->second.bytes;
            }
            it->second = CachedRsxTex{vram, off, dec->width, dec->height, pitch, data_hash, bytes, frame_counter_};
        } else {
            tex_cache_.emplace(key, CachedRsxTex{vram, off, dec->width, dec->height, pitch, data_hash, bytes, frame_counter_});
        }
        vram_tex_bytes_ += bytes;
        rsxInvalidateTextureCache(ctx_, GCM_INVALIDATE_TEXTURE);
        evict_vram_textures_if_needed(false);

        offset_out = off;
        w_out = dec->width;
        h_out = dec->height;
        pitch_out = pitch;
        return true;
    }

    void bind_sampler(const rsxProgramAttrib* attrib,
                      u32 vram_offset,
                      uint16_t w,
                      uint16_t h,
                      uint32_t pitch,
                      uint8_t wrap_s,
                      uint8_t wrap_t) {
        if (!attrib) return;
        const u8 unit = attrib->index;
        gcmTexture tex{};
        tex.format = static_cast<u8>(GCM_TEXTURE_FORMAT_A8R8G8B8 | GCM_TEXTURE_FORMAT_LIN);
        tex.mipmap = 1;
        tex.dimension = GCM_TEXTURE_DIMS_2D;
        tex.cubemap = GCM_FALSE;
        tex.remap = ((GCM_TEXTURE_REMAP_TYPE_REMAP << GCM_TEXTURE_REMAP_TYPE_B_SHIFT) |
                     (GCM_TEXTURE_REMAP_TYPE_REMAP << GCM_TEXTURE_REMAP_TYPE_G_SHIFT) |
                     (GCM_TEXTURE_REMAP_TYPE_REMAP << GCM_TEXTURE_REMAP_TYPE_R_SHIFT) |
                     (GCM_TEXTURE_REMAP_TYPE_REMAP << GCM_TEXTURE_REMAP_TYPE_A_SHIFT) |
                     (GCM_TEXTURE_REMAP_COLOR_B << GCM_TEXTURE_REMAP_COLOR_B_SHIFT) |
                     (GCM_TEXTURE_REMAP_COLOR_G << GCM_TEXTURE_REMAP_COLOR_G_SHIFT) |
                     (GCM_TEXTURE_REMAP_COLOR_R << GCM_TEXTURE_REMAP_COLOR_R_SHIFT) |
                     (GCM_TEXTURE_REMAP_COLOR_A << GCM_TEXTURE_REMAP_COLOR_A_SHIFT));
        tex.width = w;
        tex.height = h;
        tex.depth = 1;
        tex.location = GCM_LOCATION_RSX;
        tex.pitch = pitch;
        tex.offset = vram_offset;

        rsxLoadTexture(ctx_, unit, &tex);
        rsxTextureControl(ctx_, unit, GCM_TRUE, 0 << 8, 12 << 8, GCM_TEXTURE_MAX_ANISO_1);
        rsxTextureFilter(ctx_, unit, 0, GCM_TEXTURE_LINEAR, GCM_TEXTURE_LINEAR, GCM_TEXTURE_CONVOLUTION_QUINCUNX);
        rsxTextureWrapMode(ctx_, unit, map_gx_wrap_to_rsx(wrap_s), map_gx_wrap_to_rsx(wrap_t),
                           GCM_TEXTURE_CLAMP_TO_EDGE, 0, GCM_TEXTURE_ZFUNC_LESS, 0);
    }

    void draw_range(const gx::FramePacket& frame, const gx::GxFifoProcessor& gx, size_t begin_i, size_t end_i) {
        const float sc = static_cast<float>(scale_);
        for (size_t i = begin_i; i < end_i; ++i) {
            const auto& dc = frame.draws[i];
            if (dc.cull_mode == 3u || dc.vertex_count < 3u || dc.vp_w <= 0.0f || dc.vp_h <= 0.0f) {
                continue;
            }

            // Viewport (Y-flipped to match Wii GX screen space; OpenGL Z [-1..+1] -> [vp_min_z..vp_max_z])
            const float fvx = dc.vp_x * sc;
            const float fvy = dc.vp_y * sc;
            const float fvw = std::max(1.0f, dc.vp_w * sc);
            const float fvh = std::max(1.0f, dc.vp_h * sc);
            const u16 vx = static_cast<u16>(std::clamp(fvx, 0.0f, static_cast<float>(efb_w_ - 1u)));
            const u16 vy = static_cast<u16>(std::clamp(fvy, 0.0f, static_cast<float>(efb_h_ - 1u)));
            const u16 vw = static_cast<u16>(std::clamp(fvw, 1.0f, static_cast<float>(efb_w_ - vx)));
            const u16 vh = static_cast<u16>(std::clamp(fvh, 1.0f, static_cast<float>(efb_h_ - vy)));
            f32 vp_scale[4] = {fvw * 0.5f, -fvh * 0.5f, 0.5f * (dc.vp_max_z - dc.vp_min_z), 0.0f};
            f32 vp_off[4] = {fvx + fvw * 0.5f, fvy + fvh * 0.5f, 0.5f * (dc.vp_max_z + dc.vp_min_z), 0.0f};
            rsxSetViewport(ctx_, vx, vy, vw, vh, dc.vp_min_z, dc.vp_max_z, vp_scale, vp_off);

            const u16 sx = static_cast<u16>(std::min<uint32_t>(dc.scissor_x * scale_, efb_w_));
            const u16 sy = static_cast<u16>(std::min<uint32_t>(dc.scissor_y * scale_, efb_h_));
            const u16 sw = static_cast<u16>(std::min<uint32_t>(dc.scissor_w * scale_, efb_w_ - sx));
            const u16 sh = static_cast<u16>(std::min<uint32_t>(dc.scissor_h * scale_, efb_h_ - sy));
            if (sw == 0u || sh == 0u) continue;
            rsxSetScissor(ctx_, sx, sy, sw, sh);

            // Depth / Cull / Color mask / Blend state
            rsxSetDepthTestEnable(ctx_, dc.depth_enable ? GCM_TRUE : GCM_FALSE);
            rsxSetDepthWriteEnable(ctx_, (dc.depth_enable && dc.depth_write) ? GCM_TRUE : GCM_FALSE);
            rsxSetDepthFunc(ctx_, map_gx_cmp_to_rsx(dc.depth_func));

            u32 cmask = 0;
            if (dc.color_update) cmask |= (GCM_COLOR_MASK_R | GCM_COLOR_MASK_G | GCM_COLOR_MASK_B);
            if (dc.alpha_update) cmask |= GCM_COLOR_MASK_A;
            rsxSetColorMask(ctx_, cmask);

            if (dc.cull_mode == 0u) {
                rsxSetCullFaceEnable(ctx_, GCM_FALSE);
            } else {
                rsxSetCullFaceEnable(ctx_, GCM_TRUE);
                rsxSetFrontFace(ctx_, GCM_FRONTFACE_CW);
                // Matches gpu_metal.cpp / renderer.cpp: cull_mode 1 = BACK, cull_mode 2 = FRONT
                rsxSetCullFace(ctx_, (dc.cull_mode == 1u) ? GCM_CULL_BACK : GCM_CULL_FRONT);
            }

            if (dc.blend_enable) {
                rsxSetBlendEnable(ctx_, GCM_TRUE);
                if (dc.blend_subtract) {
                    // Wii GX BM_SUBTRACT ignores src/dst factors: dst - src; alpha is not blended
                    rsxSetBlendFunc(ctx_, GCM_ONE, GCM_ONE, GCM_ONE, GCM_ZERO);
                    rsxSetBlendEquation(ctx_, GCM_FUNC_REVERSE_SUBTRACT, GCM_FUNC_ADD);
                } else {
                    const u16 sf = map_gx_blend_factor(dc.src_factor, true);
                    const u16 df = map_gx_blend_factor(dc.dst_factor, false);
                    rsxSetBlendFunc(ctx_, sf, df, GCM_ONE, GCM_ZERO);
                    rsxSetBlendEquation(ctx_, GCM_FUNC_ADD, GCM_FUNC_ADD);
                }
            } else {
                rsxSetBlendEnable(ctx_, GCM_FALSE);
            }

            // Select specialized NV47 fragment program and allocate a ring-buffered ucode slot
            const RsxProgKind kind = classify_draw_rsx(dc);
            auto& fp = frag_progs_[static_cast<size_t>(kind)];
            if (fp.ring_used_in_frame >= kUcodeRingSlots) {
                rsxFinish(ctx_, static_cast<u32>(frame_counter_));
                fp.ring_used_in_frame = 0;
            }
            const uint32_t slot = fp.ring_cursor;
            fp.ring_cursor = (fp.ring_cursor + 1u) % kUcodeRingSlots;
            ++fp.ring_used_in_frame;
            const size_t slot_byte_off = static_cast<size_t>(slot) * fp.ucode_stride;
            std::memcpy(static_cast<uint8_t*>(fp.ucode_vram) + slot_byte_off, fp.ucode_src, fp.ucode_size);
            const u32 slot_ucode_off = fp.ucode_offset + static_cast<u32>(slot_byte_off);

            // Bind textures as needed
            const uint8_t m0 = dc.tev_stages[0].tex_map & 7u;
            u32 t0_off = white_tex_offset_;
            uint16_t t0_w = 1, t0_h = 1;
            uint32_t t0_pitch = 4;
            bool has_t0 = false;
            if (dc.tev_stages[0].tex_enable && dc.tex_bound[m0]) {
                has_t0 = resolve_texture(gx, dc.tex_keys[m0], dc.tex_data_hash[m0], t0_off, t0_w, t0_h, t0_pitch);
            }
            if (fp.tex0) {
                bind_sampler(fp.tex0, t0_off, t0_w, t0_h, t0_pitch, dc.tex_wrap_s[m0], dc.tex_wrap_t[m0]);
            }

            u32 t1_off = white_tex_offset_;
            uint16_t t1_w = 1, t1_h = 1;
            uint32_t t1_pitch = 4;
            bool has_t1 = false;
            if (fp.tex1) {
                const uint8_t m1 = (dc.num_tev_stages > 1u ? dc.tev_stages[1].tex_map : 1u) & 7u;
                if (dc.num_tev_stages > 1u && dc.tev_stages[1].tex_enable && dc.tex_bound[m1]) {
                    has_t1 = resolve_texture(gx, dc.tex_keys[m1], dc.tex_data_hash[m1], t1_off, t1_w, t1_h, t1_pitch);
                }
                bind_sampler(fp.tex1, t1_off, t1_w, t1_h, t1_pitch, dc.tex_wrap_s[m1], dc.tex_wrap_t[m1]);
            }

            // Patch fragment uniforms into this draw's dedicated ucode ring slot
            const uint32_t ac = dc.alpha_cmp;
            const uint8_t comp0 = static_cast<uint8_t>((ac >> 16u) & 7u);
            const uint8_t comp1 = static_cast<uint8_t>((ac >> 19u) & 7u);
            const uint8_t logic = static_cast<uint8_t>((ac >> 22u) & 3u);
            const bool alpha_en = !(comp0 == 7u && comp1 == 7u && logic == 0u);
            float u_alpha_cmp[4] = {
                static_cast<float>(ac & 0xFFu),
                static_cast<float>((ac >> 8u) & 0xFFu),
                static_cast<float>(comp0),
                static_cast<float>(comp1),
            };
            float u_alpha_aux[4] = {static_cast<float>(logic), alpha_en ? 1.0f : 0.0f, 0.0f, 0.0f};
            float u_fog_params[4] = {dc.fog_a, dc.fog_b_mag, dc.fog_b_scale, dc.fog_c};
            float u_fog_color[4] = {dc.fog_color[0], dc.fog_color[1], dc.fog_color[2], 1.0f};
            float u_fog_ctrl[4] = {static_cast<float>(dc.fog_type), dc.fog_ortho ? 1.0f : 0.0f, dc.vp_min_z, dc.vp_max_z};

            if (fp.u_alpha_cmp)  rsxSetFragmentProgramParameter(ctx_, fp.prog, fp.u_alpha_cmp,  u_alpha_cmp,  slot_ucode_off, GCM_LOCATION_RSX);
            if (fp.u_alpha_aux)  rsxSetFragmentProgramParameter(ctx_, fp.prog, fp.u_alpha_aux,  u_alpha_aux,  slot_ucode_off, GCM_LOCATION_RSX);
            if (fp.u_fog_params) rsxSetFragmentProgramParameter(ctx_, fp.prog, fp.u_fog_params, u_fog_params, slot_ucode_off, GCM_LOCATION_RSX);
            if (fp.u_fog_color)  rsxSetFragmentProgramParameter(ctx_, fp.prog, fp.u_fog_color,  u_fog_color,  slot_ucode_off, GCM_LOCATION_RSX);
            if (fp.u_fog_ctrl)   rsxSetFragmentProgramParameter(ctx_, fp.prog, fp.u_fog_ctrl,   u_fog_ctrl,   slot_ucode_off, GCM_LOCATION_RSX);

            if (fp.u_konst) {
                float kc[4] = {0.0f, 0.0f, 0.0f, 1.0f};
                if (kind == RsxProgKind::Nw4r2Stage && dc.num_tev_stages > 1u) {
                    extract_konst_rgb(dc.tev_stages[1].kcolor_sel, dc.konst_reg, kc);
                }
                rsxSetFragmentProgramParameter(ctx_, fp.prog, fp.u_konst, kc, slot_ucode_off, GCM_LOCATION_RSX);
            }
            if (fp.u_tev_c0) {
                const bool null_ras = (dc.tev_stages[0].ras_chan == 7u);
                float c0[4] = {null_ras ? 0.0f : 1.0f, null_ras ? 0.0f : 1.0f, null_ras ? 0.0f : 1.0f, null_ras ? 0.0f : 1.0f};
                rsxSetFragmentProgramParameter(ctx_, fp.prog, fp.u_tev_c0, c0, slot_ucode_off, GCM_LOCATION_RSX);
            }
            if (fp.u_tev_c1) {
                float c1[4] = {1.0f, 1.0f, 1.0f, 1.0f};
                if (kind == RsxProgKind::Nw4r2Stage) {
                    c1[0] = dc.tev_reg[2][0];
                    c1[1] = dc.tev_reg[2][1];
                    c1[2] = dc.tev_reg[2][2];
                    c1[3] = dc.tev_reg[2][3];
                }
                rsxSetFragmentProgramParameter(ctx_, fp.prog, fp.u_tev_c1, c1, slot_ucode_off, GCM_LOCATION_RSX);
            }
            if (fp.u_mix_ctrl) {
                float mc[4] = {has_t0 ? 1.0f : 0.0f, has_t1 ? 1.0f : 0.0f, 0.0f, 1.0f};
                rsxSetFragmentProgramParameter(ctx_, fp.prog, fp.u_mix_ctrl, mc, slot_ucode_off, GCM_LOCATION_RSX);
            }

            rsxLoadFragmentProgramLocation(ctx_, fp.prog, slot_ucode_off, GCM_LOCATION_RSX);
            rsxDrawVertexArray(ctx_, GCM_TYPE_TRIANGLES, dc.first_vertex, dc.vertex_count);
        }
    }

    void capture_efb_copy(const gx::EfbCopyOp& op) {
        if (op.dst_w == 0u || op.dst_h == 0u) {
            return;
        }
        if (efb_texs_.size() > 64u && efb_texs_.find(op.dst_va) == efb_texs_.end()) {
            rsxFinish(ctx_, static_cast<u32>(frame_counter_));
            for (auto& [va, t] : efb_texs_) {
                if (t.vram_ptr) rsxFree(t.vram_ptr);
            }
            efb_texs_.clear();
        }
        // RSX gcmTransferSurface requires 64-byte aligned pitch
        const uint32_t aligned_pitch = (static_cast<uint32_t>(op.dst_w) * 4u + 63u) & ~63u;
        const size_t alloc_bytes = static_cast<size_t>(aligned_pitch) * op.dst_h;
        auto& entry = efb_texs_[op.dst_va];
        if (!entry.vram_ptr || entry.width != op.dst_w || entry.height != op.dst_h || entry.pitch != aligned_pitch) {
            if (entry.vram_ptr) {
                rsxFinish(ctx_, static_cast<u32>(frame_counter_));
                rsxFree(entry.vram_ptr);
                entry.vram_ptr = nullptr;
            }
            entry.vram_ptr = rsxMemalign(128, alloc_bytes);
            if (!entry.vram_ptr) return;
            rsxAddressToOffset(entry.vram_ptr, &entry.vram_offset);
            entry.width = op.dst_w;
            entry.height = op.dst_h;
            entry.pitch = aligned_pitch;
        }
        if (op.is_depth_copy) {
            // Clear target to 0 so stale color captures are never sampled after a Z-buffer copy
            rsxFinish(ctx_, static_cast<u32>(frame_counter_));
            std::memset(entry.vram_ptr, 0, alloc_bytes);
            rsxInvalidateTextureCache(ctx_, GCM_INVALIDATE_TEXTURE);
            return;
        }

        const u32 sx = std::min<u32>(op.src_x * scale_, efb_w_ - 1u);
        const u32 sy = std::min<u32>(op.src_y * scale_, efb_h_ - 1u);
        const u32 sw = std::min<u32>(std::max<u32>(1u, op.src_w * scale_), efb_w_ - sx);
        const u32 sh = std::min<u32>(std::max<u32>(1u, op.src_h * scale_), efb_h_ - sy);

        gcmTransferScale scale{};
        scale.conversion = GCM_TRANSFER_CONVERSION_TRUNCATE;
        scale.format = GCM_TRANSFER_SCALE_FORMAT_A8R8G8B8;
        scale.operation = GCM_TRANSFER_OPERATION_SRCCOPY;
        scale.clipX = 0;
        scale.clipY = 0;
        scale.clipW = op.dst_w;
        scale.clipH = op.dst_h;
        scale.outX = 0;
        scale.outY = 0;
        scale.outW = op.dst_w;
        scale.outH = op.dst_h;
        scale.ratioX = rsxGetFixedSint32(static_cast<float>(sw) / static_cast<float>(op.dst_w));
        scale.ratioY = rsxGetFixedSint32(static_cast<float>(sh) / static_cast<float>(op.dst_h));
        scale.inW = static_cast<u16>(efb_w_);
        scale.inH = static_cast<u16>(efb_h_);
        scale.pitch = static_cast<u16>(efb_pitch_);
        scale.origin = GCM_TRANSFER_ORIGIN_CORNER;
        scale.interp = GCM_TRANSFER_INTERPOLATOR_LINEAR;
        scale.offset = efb_color_offset_;
        scale.inX = rsxGetFixedUint16(static_cast<float>(sx));
        scale.inY = rsxGetFixedUint16(static_cast<float>(sy));

        gcmTransferSurface surf{};
        surf.format = GCM_TRANSFER_SURFACE_FORMAT_A8R8G8B8;
        surf.pitch = static_cast<u16>(aligned_pitch);
        surf.offset = entry.vram_offset;

        rsxSetTransferScaleMode(ctx_, GCM_TRANSFER_LOCAL_TO_LOCAL, GCM_TRANSFER_SURFACE);
        rsxSetTransferScaleSurface(ctx_, &scale, &surf);
        rsxInvalidateTextureCache(ctx_, GCM_INVALIDATE_TEXTURE);
    }

    void present_efb_to_display(const gx::FramePacket& frame) {
        const float target_aspect = widescreen_ ? (16.0f / 9.0f) : (4.0f / 3.0f);
        const float disp_aspect = static_cast<float>(disp_w_) / std::max(1.0f, static_cast<float>(disp_h_));
        u16 out_x = 0, out_y = 0, out_w = static_cast<u16>(disp_w_), out_h = static_cast<u16>(disp_h_);
        if (disp_aspect > target_aspect + 0.01f) {
            out_w = static_cast<u16>(static_cast<float>(disp_h_) * target_aspect);
            out_x = static_cast<u16>((disp_w_ - out_w) / 2u);
        } else if (disp_aspect < target_aspect - 0.01f) {
            out_h = static_cast<u16>(static_cast<float>(disp_w_) / target_aspect);
            out_y = static_cast<u16>((disp_h_ - out_h) / 2u);
        }

        const u32 sx = std::min<u32>(frame.disp_src_x * scale_, efb_w_ - 1u);
        const u32 sy = std::min<u32>(frame.disp_src_y * scale_, efb_h_ - 1u);
        const u32 sw = std::min<u32>(std::max<u32>(1u, frame.disp_src_w * scale_), efb_w_ - sx);
        const u32 sh = std::min<u32>(std::max<u32>(1u, frame.disp_src_h * scale_), efb_h_ - sy);

        gcmTransferScale scale{};
        scale.conversion = GCM_TRANSFER_CONVERSION_TRUNCATE;
        scale.format = GCM_TRANSFER_SCALE_FORMAT_A8R8G8B8;
        scale.operation = GCM_TRANSFER_OPERATION_SRCCOPY;
        scale.clipX = out_x;
        scale.clipY = out_y;
        scale.clipW = out_w;
        scale.clipH = out_h;
        scale.outX = out_x;
        scale.outY = out_y;
        scale.outW = out_w;
        scale.outH = out_h;
        scale.ratioX = rsxGetFixedSint32(static_cast<float>(sw) / static_cast<float>(std::max<u16>(1u, out_w)));
        scale.ratioY = rsxGetFixedSint32(static_cast<float>(sh) / static_cast<float>(std::max<u16>(1u, out_h)));
        scale.inW = static_cast<u16>(efb_w_);
        scale.inH = static_cast<u16>(efb_h_);
        scale.pitch = static_cast<u16>(efb_pitch_);
        scale.origin = GCM_TRANSFER_ORIGIN_CORNER;
        scale.interp = GCM_TRANSFER_INTERPOLATOR_LINEAR;
        scale.offset = efb_color_offset_;
        scale.inX = rsxGetFixedUint16(static_cast<float>(sx));
        scale.inY = rsxGetFixedUint16(static_cast<float>(sy));

        gcmTransferSurface surf{};
        surf.format = GCM_TRANSFER_SURFACE_FORMAT_A8R8G8B8;
        surf.pitch = static_cast<u16>(disp_pitch_);
        surf.offset = disp_offset_[cur_disp_buf_];

        rsxSetTransferScaleMode(ctx_, GCM_TRANSFER_LOCAL_TO_LOCAL, GCM_TRANSFER_SURFACE);
        rsxSetTransferScaleSurface(ctx_, &scale, &surf);
    }

    gcmContextData* ctx_ = nullptr;
    void* host_io_mem_ = nullptr;

    uint32_t scale_ = 1;
    bool widescreen_ = false;
    uint32_t fb_w_ = 640;
    uint32_t fb_h_ = 480;
    uint32_t efb_w_ = 640;
    uint32_t efb_h_ = 528;
    uint32_t efb_pitch_ = 0;

    u32 disp_w_ = 1280;
    u32 disp_h_ = 720;
    u32 disp_pitch_ = 0;
    void* disp_buf_[2] = {nullptr, nullptr};
    u32 disp_offset_[2] = {0, 0};
    u32 cur_disp_buf_ = 0;
    bool first_flip_done_ = false;

    void* efb_color_ = nullptr;
    void* efb_depth_ = nullptr;
    u32 efb_color_offset_ = 0;
    u32 efb_depth_offset_ = 0;

    void* white_tex_ = nullptr;
    u32 white_tex_offset_ = 0;

    void* vbuf_ = nullptr;
    u32 vbuf_offset_ = 0;
    size_t vbuf_cap_ = 0;

    rsxVertexProgram* vert_prog_ = nullptr;
    void* vert_ucode_ = nullptr;
    std::array<RsxFragProgram, 4> frag_progs_{};

    std::unordered_map<gx::TextureKey, CachedRsxTex, gx::TextureKeyHash> tex_cache_;
    std::unordered_map<uint32_t, RsxEfbTex> efb_texs_;
    size_t vram_tex_bytes_ = 0;
    uint64_t frame_counter_ = 0;
};

} // namespace

std::unique_ptr<GpuBackend> create_rsx_gpu_backend() {
    return std::make_unique<RsxGpuBackend>();
}

#else

std::unique_ptr<GpuBackend> create_rsx_gpu_backend() {
    return nullptr;
}

#endif

} // namespace cr
