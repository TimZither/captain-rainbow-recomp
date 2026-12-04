#include "cr/gpu_backend.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <vector>

#include <SDL3/SDL.h>
#include <SDL3/SDL_gpu.h>

namespace cr {

namespace {

// Matches DrawVertex memory layout (64 bytes, 16-byte aligned):
//   float4 pos (x,y,z,w)   @ offset 0
//   float4 col (r,g,b,a)   @ offset 16
//   float4 uv_u (u0..u3)   @ offset 32
//   float4 uv_v (v0..v3)   @ offset 48
static_assert(sizeof(gx::DrawVertex) == 64u, "DrawVertex layout mismatch with GPU vertex shader");

struct alignas(16) GpuTevStageUbo {
    uint32_t color_env;
    uint32_t alpha_env;
    uint32_t tex_map;
    uint32_t tex_coord;
    uint32_t tex_enable;
    uint32_t ras_chan;
    uint32_t kcolor_sel;
    uint32_t kalpha_sel;
};

struct alignas(16) GpuTevUniforms {
    uint32_t num_stages;
    uint32_t alpha_cmp;
    uint32_t tex_bound_mask;
    uint32_t pad0;
    float tev_reg[4][4];
    float konst_reg[4][4];
    GpuTevStageUbo stages[16];
};

// Metal Shading Language (MSL) Vertex + Full 16-stage Wii GX TEV Fragment Ubershader
static const char kGxMetalShaderSource[] = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct VertexIn {
    float4 pos  [[attribute(0)]];
    float4 col  [[attribute(1)]];
    float4 uv_u [[attribute(2)]];
    float4 uv_v [[attribute(3)]];
};

struct VertexOut {
    float4 pos  [[position]];
    float4 col;
    float4 uv_u;
    float4 uv_v;
};

vertex VertexOut vs_main(VertexIn in [[stage_in]]) {
    VertexOut out;
    // Map Wii GX NDC Z [-1 near .. 0 far] -> Metal NDC Z [0 near .. 1 far] via (w + z) / w
    out.pos = float4(in.pos.x, in.pos.y, in.pos.w + in.pos.z, in.pos.w);
    out.col = in.col;
    out.uv_u = in.uv_u;
    out.uv_v = in.uv_v;
    return out;
}

struct TevStage {
    uint color_env;
    uint alpha_env;
    uint tex_map;
    uint tex_coord;
    uint tex_enable;
    uint ras_chan;
    uint kcolor_sel;
    uint kalpha_sel;
};

struct TevUniforms {
    uint num_stages;
    uint alpha_cmp;
    uint tex_bound_mask;
    uint pad0;
    float4 tev_reg[4];
    float4 konst_reg[4];
    TevStage stages[16];
};

inline float3 get_konst_color(uint sel, constant float4 k[4]) {
    if (sel <= 7u) {
        float v = float(8u - sel) * 0.125f;
        return float3(v);
    } else if (sel >= 12u && sel <= 15u) {
        return k[sel - 12u].rgb;
    } else if (sel >= 16u && sel <= 31u) {
        uint comp = (sel - 16u) >> 2u;
        uint idx = (sel - 16u) & 3u;
        float4 kv = k[idx];
        float v = (comp == 0u) ? kv.r : ((comp == 1u) ? kv.g : ((comp == 2u) ? kv.b : kv.a));
        return float3(v);
    }
    return float3(1.0f);
}

inline float get_konst_alpha(uint sel, constant float4 k[4]) {
    if (sel <= 7u) {
        return float(8u - sel) * 0.125f;
    } else if (sel >= 16u && sel <= 31u) {
        uint comp = (sel - 16u) >> 2u;
        uint idx = (sel - 16u) & 3u;
        float4 kv = k[idx];
        return (comp == 0u) ? kv.r : ((comp == 1u) ? kv.g : ((comp == 2u) ? kv.b : kv.a));
    }
    return 1.0f;
}

inline float3 get_tev_color_in(uint sel, thread float4 reg[4], float4 texc, float4 rasc, float3 kc) {
    switch (sel & 15u) {
        case 0u:  return reg[0].rgb;
        case 1u:  return float3(reg[0].a);
        case 2u:  return reg[1].rgb;
        case 3u:  return float3(reg[1].a);
        case 4u:  return reg[2].rgb;
        case 5u:  return float3(reg[2].a);
        case 6u:  return reg[3].rgb;
        case 7u:  return float3(reg[3].a);
        case 8u:  return texc.rgb;
        case 9u:  return float3(texc.a);
        case 10u: return rasc.rgb;
        case 11u: return float3(rasc.a);
        case 12u: return float3(1.0f);
        case 13u: return float3(0.5f);
        case 14u: return kc;
        default:  return float3(0.0f);
    }
}

inline float get_tev_alpha_in(uint sel, thread float4 reg[4], float4 texc, float4 rasc, float ka) {
    switch (sel & 7u) {
        case 0u: return reg[0].a;
        case 1u: return reg[1].a;
        case 2u: return reg[2].a;
        case 3u: return reg[3].a;
        case 4u: return texc.a;
        case 5u: return rasc.a;
        case 6u: return ka;
        default: return 0.0f;
    }
}

inline bool alpha_cmp_op(uint op, uint a, uint ref) {
    switch (op & 7u) {
        case 0u: return false;
        case 1u: return a < ref;
        case 2u: return a == ref;
        case 3u: return a <= ref;
        case 4u: return a > ref;
        case 5u: return a != ref;
        case 6u: return a >= ref;
        default: return true;
    }
}

inline float4 sample_slot(uint slot, float2 uv,
                          texture2d<float> t0, sampler s0,
                          texture2d<float> t1, sampler s1,
                          texture2d<float> t2, sampler s2,
                          texture2d<float> t3, sampler s3,
                          texture2d<float> t4, sampler s4,
                          texture2d<float> t5, sampler s5,
                          texture2d<float> t6, sampler s6,
                          texture2d<float> t7, sampler s7) {
    switch (slot & 7u) {
        case 0u: return t0.sample(s0, uv);
        case 1u: return t1.sample(s1, uv);
        case 2u: return t2.sample(s2, uv);
        case 3u: return t3.sample(s3, uv);
        case 4u: return t4.sample(s4, uv);
        case 5u: return t5.sample(s5, uv);
        case 6u: return t6.sample(s6, uv);
        default: return t7.sample(s7, uv);
    }
}

fragment float4 fs_main(VertexOut in [[stage_in]],
                        constant TevUniforms& u [[buffer(0)]],
                        texture2d<float> tex0 [[texture(0)]], sampler samp0 [[sampler(0)]],
                        texture2d<float> tex1 [[texture(1)]], sampler samp1 [[sampler(1)]],
                        texture2d<float> tex2 [[texture(2)]], sampler samp2 [[sampler(2)]],
                        texture2d<float> tex3 [[texture(3)]], sampler samp3 [[sampler(3)]],
                        texture2d<float> tex4 [[texture(4)]], sampler samp4 [[sampler(4)]],
                        texture2d<float> tex5 [[texture(5)]], sampler samp5 [[sampler(5)]],
                        texture2d<float> tex6 [[texture(6)]], sampler samp6 [[sampler(6)]],
                        texture2d<float> tex7 [[texture(7)]], sampler samp7 [[sampler(7)]]) {
    float4 out_col;
    uint stages = min(u.num_stages, 16u);
    TevStage s0 = u.stages[0];

    // Fast path 1: 1-stage modulate (TEX0 * RASC) — avoids 8-way sampler switch & register spills
    if (stages == 1u && s0.color_env == 0x08F8AFu && s0.alpha_env == 0x08F2F0u &&
        s0.ras_chan != 7u && (s0.tex_enable == 0u || s0.tex_map == 0u)) {
        uint tc = (s0.tex_coord < 4u) ? s0.tex_coord : 0u;
        float4 texc = (s0.tex_enable != 0u && ((u.tex_bound_mask & 1u) != 0u))
                          ? tex0.sample(samp0, float2(in.uv_u[tc], in.uv_v[tc]))
                          : float4(1.0f);
        out_col = clamp(texc * in.col, 0.0f, 1.0f);
    }
    // Fast path 2: 2-stage NW4R::g3d (s0=TEX0*RASC, s1=KONST + CPREV*C1) — #1 3D shader in Captain Rainbow!
    else if (stages == 2u && s0.color_env == 0x08F8AFu && s0.alpha_env == 0x08F2F0u &&
             s0.ras_chan != 7u && (s0.tex_enable == 0u || s0.tex_map == 0u) &&
             u.stages[1].tex_enable == 0u && u.stages[1].color_env == 0x08F40Eu && u.stages[1].alpha_env == 0x08FF80u) {
        uint tc = (s0.tex_coord < 4u) ? s0.tex_coord : 0u;
        float4 texc = (s0.tex_enable != 0u && ((u.tex_bound_mask & 1u) != 0u))
                          ? tex0.sample(samp0, float2(in.uv_u[tc], in.uv_v[tc]))
                          : float4(1.0f);
        float4 p = clamp(texc * in.col, 0.0f, 1.0f);
        float3 kc = get_konst_color(u.stages[1].kcolor_sel, u.konst_reg);
        out_col = float4(clamp(kc + p.rgb * u.tev_reg[2].rgb, 0.0f, 1.0f), p.a);
    }
    // Fast path 3: 1-stage pass color (RASC)
    else if (stages == 1u && s0.tex_enable == 0u && s0.color_env == 0x08FFFAu && s0.alpha_env == 0x08FFD0u && s0.ras_chan != 7u) {
        out_col = clamp(in.col, 0.0f, 1.0f);
    }
    // General full 16-stage Wii GX TEV evaluator
    else {
        float4 reg[4];
        reg[0] = u.tev_reg[0];
        reg[1] = u.tev_reg[1];
        reg[2] = u.tev_reg[2];
        reg[3] = u.tev_reg[3];

        const float kBias[4]  = {0.0f, 0.5f, -0.5f, 0.0f};
        const float kScale[4] = {1.0f, 2.0f, 4.0f, 0.5f};

        for (uint s = 0u; s < stages; ++s) {
            TevStage stg = u.stages[s];
            float4 texc = float4(1.0f);
            if (stg.tex_enable != 0u && ((u.tex_bound_mask & (1u << stg.tex_map)) != 0u)) {
                uint tc = (stg.tex_coord < 4u) ? stg.tex_coord : 0u;
                float2 uv = float2(in.uv_u[tc], in.uv_v[tc]);
                texc = sample_slot(stg.tex_map, uv,
                                   tex0, samp0, tex1, samp1, tex2, samp2, tex3, samp3,
                                   tex4, samp4, tex5, samp5, tex6, samp6, tex7, samp7);
            }
            float4 rasc = (stg.ras_chan == 7u) ? float4(0.0f) : in.col;
            float3 kc = get_konst_color(stg.kcolor_sel, u.konst_reg);
            float ka = get_konst_alpha(stg.kalpha_sel, u.konst_reg);

            uint ce = stg.color_env;
            float3 ca = get_tev_color_in((ce >> 12u) & 15u, reg, texc, rasc, kc);
            float3 cb = get_tev_color_in((ce >> 8u)  & 15u, reg, texc, rasc, kc);
            float3 cc = get_tev_color_in((ce >> 4u)  & 15u, reg, texc, rasc, kc);
            float3 cd = get_tev_color_in((ce >> 0u)  & 15u, reg, texc, rasc, kc);
            uint cbias = (ce >> 16u) & 3u;
            bool csub = ((ce >> 18u) & 1u) != 0u;
            bool cclamp = ((ce >> 19u) & 1u) != 0u;
            uint cscale_bits = (ce >> 20u) & 3u;
            uint cdest = (ce >> 22u) & 3u;

            float3 out_rgb;
            if (cbias == 3u) {
                // GX TEV color compare mode (cscale_bits: 0=R8, 1=GR16, 2=BGR24, 3=RGB8; csub: 0=>, 1===)
                uint3 ia = uint3(clamp(ca, 0.0f, 1.0f) * 255.0f + 0.5f);
                uint3 ib = uint3(clamp(cb, 0.0f, 1.0f) * 255.0f + 0.5f);
                if (cscale_bits == 3u) {
                    bool3 cmp = csub ? (ia == ib) : (ia > ib);
                    out_rgb = cd + select(float3(0.0f), cc, cmp);
                } else {
                    uint va = ia.r, vb = ib.r;
                    if (cscale_bits == 1u) { va |= (ia.g << 8u); vb |= (ib.g << 8u); }
                    else if (cscale_bits == 2u) { va |= (ia.g << 8u) | (ia.b << 16u); vb |= (ib.g << 8u) | (ib.b << 16u); }
                    bool cmp = csub ? (va == vb) : (va > vb);
                    out_rgb = cd + (cmp ? cc : float3(0.0f));
                }
            } else {
                float3 mixv = mix(ca, cb, cc);
                out_rgb = (cd + (csub ? -mixv : mixv) + kBias[cbias]) * kScale[cscale_bits];
            }
            if (cclamp) out_rgb = clamp(out_rgb, 0.0f, 1.0f);

            uint ae = stg.alpha_env;
            float aa = get_tev_alpha_in((ae >> 13u) & 7u, reg, texc, rasc, ka);
            float ab = get_tev_alpha_in((ae >> 10u) & 7u, reg, texc, rasc, ka);
            float ac = get_tev_alpha_in((ae >> 7u)  & 7u, reg, texc, rasc, ka);
            float ad = get_tev_alpha_in((ae >> 4u)  & 7u, reg, texc, rasc, ka);
            uint abias = (ae >> 16u) & 3u;
            bool asub = ((ae >> 18u) & 1u) != 0u;
            bool aclamp = ((ae >> 19u) & 1u) != 0u;
            uint ascale_bits = (ae >> 20u) & 3u;
            uint adest = (ae >> 22u) & 3u;

            float out_a;
            if (abias == 3u) {
                uint3 ia = uint3(clamp(ca, 0.0f, 1.0f) * 255.0f + 0.5f);
                uint3 ib = uint3(clamp(cb, 0.0f, 1.0f) * 255.0f + 0.5f);
                uint va, vb;
                if (ascale_bits == 3u) {
                    va = uint(clamp(aa, 0.0f, 1.0f) * 255.0f + 0.5f);
                    vb = uint(clamp(ab, 0.0f, 1.0f) * 255.0f + 0.5f);
                } else if (ascale_bits == 0u) {
                    va = ia.r; vb = ib.r;
                } else if (ascale_bits == 1u) {
                    va = ia.r | (ia.g << 8u); vb = ib.r | (ib.g << 8u);
                } else {
                    va = ia.r | (ia.g << 8u) | (ia.b << 16u); vb = ib.r | (ib.g << 8u) | (ib.b << 16u);
                }
                bool cmp = asub ? (va == vb) : (va > vb);
                out_a = ad + (cmp ? ac : 0.0f);
            } else {
                float amix = mix(aa, ab, ac);
                out_a = (ad + (asub ? -amix : amix) + kBias[abias]) * kScale[ascale_bits];
            }
            if (aclamp) out_a = clamp(out_a, 0.0f, 1.0f);

            reg[cdest].rgb = out_rgb;
            reg[adest].a = out_a;
        }
        out_col = clamp(reg[0], 0.0f, 1.0f);
    }

    uint comp0 = (u.alpha_cmp >> 16u) & 7u;
    uint comp1 = (u.alpha_cmp >> 19u) & 7u;
    uint logic = (u.alpha_cmp >> 22u) & 3u;
    if (!(comp0 == 7u && comp1 == 7u && logic == 0u)) {
        uint a8 = uint(clamp(out_col.a, 0.0f, 1.0f) * 255.0f + 0.5f);
        uint ref0 = u.alpha_cmp & 255u;
        uint ref1 = (u.alpha_cmp >> 8u) & 255u;
        bool r0 = alpha_cmp_op(comp0, a8, ref0);
        bool r1 = alpha_cmp_op(comp1, a8, ref1);
        bool pass = (logic == 0u) ? (r0 && r1) : ((logic == 1u) ? (r0 || r1) : ((logic == 2u) ? (r0 != r1) : (r0 == r1)));
        if (!pass) {
            discard_fragment();
        }
    }

    return out_col;
}
)MSL";

SDL_GPUCompareOp map_gx_compare(uint8_t func) noexcept {
    switch (func & 7u) {
        case 0u: return SDL_GPU_COMPAREOP_NEVER;
        case 1u: return SDL_GPU_COMPAREOP_LESS;
        case 2u: return SDL_GPU_COMPAREOP_EQUAL;
        case 3u: return SDL_GPU_COMPAREOP_LESS_OR_EQUAL;
        case 4u: return SDL_GPU_COMPAREOP_GREATER;
        case 5u: return SDL_GPU_COMPAREOP_NOT_EQUAL;
        case 6u: return SDL_GPU_COMPAREOP_GREATER_OR_EQUAL;
        default: return SDL_GPU_COMPAREOP_ALWAYS;
    }
}

SDL_GPUBlendFactor map_gx_blend(uint8_t f, bool is_src) noexcept {
    switch (f & 7u) {
        case 0u: return SDL_GPU_BLENDFACTOR_ZERO;
        case 1u: return SDL_GPU_BLENDFACTOR_ONE;
        case 2u: return is_src ? SDL_GPU_BLENDFACTOR_DST_COLOR : SDL_GPU_BLENDFACTOR_SRC_COLOR;
        case 3u: return is_src ? SDL_GPU_BLENDFACTOR_ONE_MINUS_DST_COLOR : SDL_GPU_BLENDFACTOR_ONE_MINUS_SRC_COLOR;
        case 4u: return SDL_GPU_BLENDFACTOR_SRC_ALPHA;
        case 5u: return SDL_GPU_BLENDFACTOR_ONE_MINUS_SRC_ALPHA;
        case 6u: return SDL_GPU_BLENDFACTOR_DST_ALPHA;
        case 7u: return SDL_GPU_BLENDFACTOR_ONE_MINUS_DST_ALPHA;
        default: return SDL_GPU_BLENDFACTOR_ONE;
    }
}

SDL_GPUSamplerAddressMode map_gx_wrap(uint8_t mode) noexcept {
    switch (mode & 3u) {
        case 1u: return SDL_GPU_SAMPLERADDRESSMODE_REPEAT;
        case 2u: return SDL_GPU_SAMPLERADDRESSMODE_MIRRORED_REPEAT;
        default: return SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    }
}

class SdlMetalGpuBackend final : public GpuBackend {
public:
    ~SdlMetalGpuBackend() override { shutdown(); }

    const char* backend_name() const noexcept override {
        return device_ ? SDL_GetGPUDeviceDriver(device_) : "none";
    }

    bool init(SDL_Window* window, uint32_t fb_w, uint32_t fb_h, uint32_t scale, std::string& error_out) override {
        window_ = window;
        fb_w_ = fb_w;
        fb_h_ = fb_h;
        scale_ = scale;

        if (!SDL_WasInit(SDL_INIT_VIDEO)) {
            SDL_InitSubSystem(SDL_INIT_VIDEO);
        }
        device_ = SDL_CreateGPUDevice(SDL_GPU_SHADERFORMAT_MSL, false, nullptr);
        if (!device_) {
            error_out = std::string("SDL_CreateGPUDevice(MSL) failed: ") + SDL_GetError();
            return false;
        }

        if (window_) {
            if (!SDL_ClaimWindowForGPUDevice(device_, window_)) {
                error_out = std::string("SDL_ClaimWindowForGPUDevice failed: ") + SDL_GetError();
                shutdown();
                return false;
            }
            window_claimed_ = true;
            SDL_SetGPUSwapchainParameters(device_, window_,
                                          SDL_GPU_SWAPCHAINCOMPOSITION_SDR,
                                          SDL_GPU_PRESENTMODE_VSYNC);
        }

        // Compile MSL vertex and fragment shaders
        SDL_GPUShaderCreateInfo vs_ci{};
        vs_ci.code = reinterpret_cast<const Uint8*>(kGxMetalShaderSource);
        vs_ci.code_size = std::strlen(kGxMetalShaderSource);
        vs_ci.entrypoint = "vs_main";
        vs_ci.format = SDL_GPU_SHADERFORMAT_MSL;
        vs_ci.stage = SDL_GPU_SHADERSTAGE_VERTEX;
        vs_ = SDL_CreateGPUShader(device_, &vs_ci);
        if (!vs_) {
            error_out = std::string("SDL_CreateGPUShader(VS) failed: ") + SDL_GetError();
            shutdown();
            return false;
        }

        SDL_GPUShaderCreateInfo fs_ci{};
        fs_ci.code = reinterpret_cast<const Uint8*>(kGxMetalShaderSource);
        fs_ci.code_size = std::strlen(kGxMetalShaderSource);
        fs_ci.entrypoint = "fs_main";
        fs_ci.format = SDL_GPU_SHADERFORMAT_MSL;
        fs_ci.stage = SDL_GPU_SHADERSTAGE_FRAGMENT;
        fs_ci.num_samplers = 8;
        fs_ci.num_uniform_buffers = 1;
        fs_ = SDL_CreateGPUShader(device_, &fs_ci);
        if (!fs_) {
            error_out = std::string("SDL_CreateGPUShader(FS) failed: ") + SDL_GetError();
            shutdown();
            return false;
        }

        // Create offscreen HD color & depth render targets
        SDL_GPUTextureCreateInfo col_ci{};
        col_ci.type = SDL_GPU_TEXTURETYPE_2D;
        col_ci.format = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;
        col_ci.usage = SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER;
        col_ci.width = fb_w_;
        col_ci.height = fb_h_;
        col_ci.layer_count_or_depth = 1;
        col_ci.num_levels = 1;
        col_ci.sample_count = SDL_GPU_SAMPLECOUNT_1;
        color_rt_ = SDL_CreateGPUTexture(device_, &col_ci);

        SDL_GPUTextureCreateInfo dep_ci{};
        dep_ci.type = SDL_GPU_TEXTURETYPE_2D;
        dep_ci.format = SDL_GPU_TEXTUREFORMAT_D32_FLOAT;
        dep_ci.usage = SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET;
        dep_ci.width = fb_w_;
        dep_ci.height = fb_h_;
        dep_ci.layer_count_or_depth = 1;
        dep_ci.num_levels = 1;
        dep_ci.sample_count = SDL_GPU_SAMPLECOUNT_1;
        depth_rt_ = SDL_CreateGPUTexture(device_, &dep_ci);

        if (!color_rt_ || !depth_rt_) {
            error_out = std::string("Failed to create GPU render targets: ") + SDL_GetError();
            shutdown();
            return false;
        }

        // Create 3x3 wrap-mode samplers (CLAMP/REPEAT/MIRROR x CLAMP/REPEAT/MIRROR)
        for (int ws = 0; ws < 3; ++ws) {
            for (int wt = 0; wt < 3; ++wt) {
                SDL_GPUSamplerCreateInfo sci{};
                sci.min_filter = SDL_GPU_FILTER_LINEAR;
                sci.mag_filter = SDL_GPU_FILTER_LINEAR;
                sci.mipmap_mode = SDL_GPU_SAMPLERMIPMAPMODE_NEAREST;
                sci.address_mode_u = map_gx_wrap(static_cast<uint8_t>(ws));
                sci.address_mode_v = map_gx_wrap(static_cast<uint8_t>(wt));
                sci.address_mode_w = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
                samplers_[ws][wt] = SDL_CreateGPUSampler(device_, &sci);
                if (!samplers_[ws][wt]) {
                    error_out = std::string("SDL_CreateGPUSampler failed: ") + SDL_GetError();
                    shutdown();
                    return false;
                }
            }
        }

        // Create 1x1 white dummy texture for unbound slots
        const uint8_t white_px[4] = {255, 255, 255, 255};
        dummy_tex_ = upload_texture_sync(1, 1, white_px);
        if (!dummy_tex_) {
            error_out = "Failed to create dummy GPU texture";
            shutdown();
            return false;
        }

        // Initial vertex buffer (8 MB = 131,072 vertices)
        if (!ensure_vertex_buffer(8u * 1024u * 1024u)) {
            error_out = "Failed to allocate GPU vertex buffer";
            shutdown();
            return false;
        }

        std::printf("[GpuBackend] Hardware GPU initialized (driver=%s, %ux%u, scale=%ux)\n",
                    SDL_GetGPUDeviceDriver(device_), fb_w_, fb_h_, scale_);
        return true;
    }

    void shutdown() override {
        if (!device_) return;
        if (prev_fence_) {
            SDL_WaitForGPUFences(device_, true, &prev_fence_, 1);
            SDL_ReleaseGPUFence(device_, prev_fence_);
            prev_fence_ = nullptr;
        }
        SDL_WaitForGPUIdle(device_);
        for (auto& [k, p] : pipelines_) {
            if (p) SDL_ReleaseGPUGraphicsPipeline(device_, p);
        }
        pipelines_.clear();
        for (auto& [k, t] : tex_cache_) {
            if (t) SDL_ReleaseGPUTexture(device_, t);
        }
        tex_cache_.clear();
        for (int ws = 0; ws < 3; ++ws) {
            for (int wt = 0; wt < 3; ++wt) {
                if (samplers_[ws][wt]) {
                    SDL_ReleaseGPUSampler(device_, samplers_[ws][wt]);
                    samplers_[ws][wt] = nullptr;
                }
            }
        }
        if (dummy_tex_) { SDL_ReleaseGPUTexture(device_, dummy_tex_); dummy_tex_ = nullptr; }
        if (vtx_buf_) { SDL_ReleaseGPUBuffer(device_, vtx_buf_); vtx_buf_ = nullptr; }
        if (vtx_xfer_) { SDL_ReleaseGPUTransferBuffer(device_, vtx_xfer_); vtx_xfer_ = nullptr; }
        if (tex_xfer_) { SDL_ReleaseGPUTransferBuffer(device_, tex_xfer_); tex_xfer_ = nullptr; }
        if (readback_xfer_) { SDL_ReleaseGPUTransferBuffer(device_, readback_xfer_); readback_xfer_ = nullptr; }
        if (color_rt_) { SDL_ReleaseGPUTexture(device_, color_rt_); color_rt_ = nullptr; }
        if (depth_rt_) { SDL_ReleaseGPUTexture(device_, depth_rt_); depth_rt_ = nullptr; }
        if (vs_) { SDL_ReleaseGPUShader(device_, vs_); vs_ = nullptr; }
        if (fs_) { SDL_ReleaseGPUShader(device_, fs_); fs_ = nullptr; }
        if (window_ && window_claimed_) {
            SDL_ReleaseWindowFromGPUDevice(device_, window_);
        }
        window_claimed_ = false;
        SDL_DestroyGPUDevice(device_);
        device_ = nullptr;
        window_ = nullptr;
        vtx_cap_ = 0;
        tex_xfer_cap_ = 0;
    }

    bool render_frame(const gx::FramePacket& frame,
                      const gx::GxFifoProcessor& gx,
                      std::vector<uint8_t>* readback_rgba) override {
        if (!device_) return false;

        const size_t vtx_bytes = frame.vertices.size() * sizeof(gx::DrawVertex);
        if (vtx_bytes > 0u && !ensure_vertex_buffer(vtx_bytes)) {
            return false;
        }

        const size_t total_tex_bytes = prepare_frame_textures(frame, gx);

        SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(device_);
        if (!cmd) return false;

        if (!upload_frame_resources(cmd, frame, vtx_bytes, total_tex_bytes)) {
            SDL_CancelGPUCommandBuffer(cmd);
            return false;
        }

        record_render_pass(cmd, frame, vtx_bytes);
        present_or_readback(cmd, readback_rgba);
        return true;
    }

private:
    size_t prepare_frame_textures(const gx::FramePacket& frame, const gx::GxFifoProcessor& gx) {
        // Evict GPU texture cache BEFORE populating this frame's bindings so the frame still renders cleanly
        if (tex_cache_.size() > 4096u) {
            SDL_WaitForGPUIdle(device_);
            for (auto& [k, t] : tex_cache_) {
                if (t) SDL_ReleaseGPUTexture(device_, t);
            }
            tex_cache_.clear();
        }

        uploads_.clear();
        size_t total_tex_bytes = 0;

        draw_gpu_texs_.resize(frame.draws.size());
        for (size_t di = 0; di < frame.draws.size(); ++di) {
            const auto& dc = frame.draws[di];
            draw_gpu_texs_[di].fill(dummy_tex_);
            for (int t = 0; t < 8; ++t) {
                if (!dc.tex_bound[t]) continue;
                const auto& key = dc.tex_keys[t];
                auto it = tex_cache_.find(key);
                if (it != tex_cache_.end()) {
                    draw_gpu_texs_[di][t] = it->second;
                } else if (const auto* cpu_tex = gx.get_or_decode_texture(key)) {
                    SDL_GPUTextureCreateInfo tci{};
                    tci.type = SDL_GPU_TEXTURETYPE_2D;
                    tci.format = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;
                    tci.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER;
                    tci.width = cpu_tex->width;
                    tci.height = cpu_tex->height;
                    tci.layer_count_or_depth = 1;
                    tci.num_levels = 1;
                    tci.sample_count = SDL_GPU_SAMPLECOUNT_1;
                    if (SDL_GPUTexture* gt = SDL_CreateGPUTexture(device_, &tci)) {
                        tex_cache_.emplace(key, gt);
                        draw_gpu_texs_[di][t] = gt;
                        uploads_.push_back({gt, cpu_tex});
                        total_tex_bytes += cpu_tex->rgba8.size();
                    }
                }
            }
        }
        return total_tex_bytes;
    }

    bool upload_frame_resources(SDL_GPUCommandBuffer* cmd,
                                const gx::FramePacket& frame,
                                size_t vtx_bytes,
                                size_t total_tex_bytes) {
        if (vtx_bytes == 0u && uploads_.empty()) {
            return true;
        }
        if (vtx_bytes > 0u) {
            void* mapped = SDL_MapGPUTransferBuffer(device_, vtx_xfer_, true);
            if (!mapped) return false;
            std::memcpy(mapped, frame.vertices.data(), vtx_bytes);
            SDL_UnmapGPUTransferBuffer(device_, vtx_xfer_);
        }
        if (!uploads_.empty()) {
            if (!ensure_tex_transfer(total_tex_bytes)) return false;
            uint8_t* mapped = static_cast<uint8_t*>(SDL_MapGPUTransferBuffer(device_, tex_xfer_, true));
            if (!mapped) return false;
            size_t off = 0;
            for (const auto& up : uploads_) {
                std::memcpy(mapped + off, up.cpu_tex->rgba8.data(), up.cpu_tex->rgba8.size());
                off += up.cpu_tex->rgba8.size();
            }
            SDL_UnmapGPUTransferBuffer(device_, tex_xfer_);
        }

        SDL_GPUCopyPass* copy = SDL_BeginGPUCopyPass(cmd);
        if (!copy) return false;
        if (vtx_bytes > 0u) {
            SDL_GPUTransferBufferLocation src{vtx_xfer_, 0};
            SDL_GPUBufferRegion dst{vtx_buf_, 0, static_cast<Uint32>(vtx_bytes)};
            SDL_UploadToGPUBuffer(copy, &src, &dst, true);
        }
        if (!uploads_.empty()) {
            Uint32 off = 0;
            for (const auto& up : uploads_) {
                SDL_GPUTextureTransferInfo src{};
                src.transfer_buffer = tex_xfer_;
                src.offset = off;
                src.pixels_per_row = up.cpu_tex->width;
                src.rows_per_layer = up.cpu_tex->height;
                SDL_GPUTextureRegion dst{};
                dst.texture = up.gpu_tex;
                dst.w = up.cpu_tex->width;
                dst.h = up.cpu_tex->height;
                dst.d = 1;
                SDL_UploadToGPUTexture(copy, &src, &dst, false);
                off += static_cast<Uint32>(up.cpu_tex->rgba8.size());
            }
        }
        SDL_EndGPUCopyPass(copy);
        return true;
    }

    void record_render_pass(SDL_GPUCommandBuffer* cmd, const gx::FramePacket& frame, size_t vtx_bytes) {
        SDL_GPUColorTargetInfo col_target{};
        col_target.texture = color_rt_;
        col_target.clear_color = {
            std::clamp(frame.clear_color[0], 0.0f, 1.0f),
            std::clamp(frame.clear_color[1], 0.0f, 1.0f),
            std::clamp(frame.clear_color[2], 0.0f, 1.0f),
            std::clamp(frame.clear_color[3], 0.0f, 1.0f),
        };
        col_target.load_op = SDL_GPU_LOADOP_CLEAR;
        col_target.store_op = SDL_GPU_STOREOP_STORE;

        SDL_GPUDepthStencilTargetInfo dep_target{};
        dep_target.texture = depth_rt_;
        dep_target.clear_depth = 1.0f;
        dep_target.load_op = SDL_GPU_LOADOP_CLEAR;
        dep_target.store_op = SDL_GPU_STOREOP_DONT_CARE;
        dep_target.stencil_load_op = SDL_GPU_LOADOP_DONT_CARE;
        dep_target.stencil_store_op = SDL_GPU_STOREOP_DONT_CARE;

        SDL_GPURenderPass* rp = SDL_BeginGPURenderPass(cmd, &col_target, 1, &dep_target);
        if (!rp) return;

        if (vtx_bytes > 0u) {
            SDL_GPUBufferBinding vb{vtx_buf_, 0};
            SDL_BindGPUVertexBuffers(rp, 0, &vb, 1);

            SDL_GPUGraphicsPipeline* cur_pipe = nullptr;
            SDL_GPUViewport last_vp{};
            SDL_Rect last_sc{};
            bool has_vp = false;
            bool has_sc = false;
            const float sc = static_cast<float>(scale_);

            for (size_t di = 0; di < frame.draws.size(); ++di) {
                const auto& dc = frame.draws[di];
                if (dc.vertex_count < 3u || dc.cull_mode == 3u) continue;
                if (dc.vp_w <= 0.0f || dc.vp_h <= 0.0f) continue;

                SDL_Rect sc_rect{};
                sc_rect.x = std::clamp(static_cast<int>(dc.scissor_x * scale_), 0, static_cast<int>(fb_w_));
                sc_rect.y = std::clamp(static_cast<int>(dc.scissor_y * scale_), 0, static_cast<int>(fb_h_));
                const int sx1 = std::clamp(static_cast<int>((dc.scissor_x + dc.scissor_w) * scale_), 0, static_cast<int>(fb_w_));
                const int sy1 = std::clamp(static_cast<int>((dc.scissor_y + dc.scissor_h) * scale_), 0, static_cast<int>(fb_h_));
                sc_rect.w = std::max(0, sx1 - sc_rect.x);
                sc_rect.h = std::max(0, sy1 - sc_rect.y);
                if (sc_rect.w == 0 || sc_rect.h == 0) continue;

                SDL_GPUGraphicsPipeline* pipe = get_or_create_pipeline(dc);
                if (!pipe) continue;
                if (pipe != cur_pipe) {
                    SDL_BindGPUGraphicsPipeline(rp, pipe);
                    cur_pipe = pipe;
                }

                SDL_GPUViewport vp{};
                vp.x = dc.vp_x * sc;
                vp.y = dc.vp_y * sc;
                vp.w = dc.vp_w * sc;
                vp.h = dc.vp_h * sc;
                vp.min_depth = dc.vp_min_z;
                vp.max_depth = dc.vp_max_z;
                if (!has_vp || std::memcmp(&vp, &last_vp, sizeof(vp)) != 0) {
                    SDL_SetGPUViewport(rp, &vp);
                    last_vp = vp;
                    has_vp = true;
                }

                if (!has_sc || std::memcmp(&sc_rect, &last_sc, sizeof(sc_rect)) != 0) {
                    SDL_SetGPUScissor(rp, &sc_rect);
                    last_sc = sc_rect;
                    has_sc = true;
                }

                // Bind 8 texture/sampler slots
                SDL_GPUTextureSamplerBinding binds[8];
                uint32_t bound_mask = 0u;
                for (int t = 0; t < 8; ++t) {
                    binds[t].texture = draw_gpu_texs_[di][t];
                    const int ws = std::min<int>(dc.tex_wrap_s[t] & 3u, 2);
                    const int wt = std::min<int>(dc.tex_wrap_t[t] & 3u, 2);
                    binds[t].sampler = samplers_[ws][wt];
                    if (dc.tex_bound[t] && draw_gpu_texs_[di][t] != dummy_tex_) {
                        bound_mask |= (1u << t);
                    }
                }
                SDL_BindGPUFragmentSamplers(rp, 0, binds, 8);

                // Push full TEV uniform buffer
                GpuTevUniforms ubo{};
                ubo.num_stages = dc.num_tev_stages;
                ubo.alpha_cmp = dc.alpha_cmp;
                ubo.tex_bound_mask = bound_mask;
                std::memcpy(ubo.tev_reg, dc.tev_reg, sizeof(ubo.tev_reg));
                std::memcpy(ubo.konst_reg, dc.konst_reg, sizeof(ubo.konst_reg));
                for (uint32_t s = 0; s < dc.num_tev_stages && s < 16u; ++s) {
                    const auto& stg = dc.tev_stages[s];
                    ubo.stages[s] = {
                        stg.color_env,
                        stg.alpha_env,
                        stg.tex_map,
                        stg.tex_coord,
                        stg.tex_enable ? 1u : 0u,
                        stg.ras_chan,
                        stg.kcolor_sel,
                        stg.kalpha_sel,
                    };
                }
                SDL_PushGPUFragmentUniformData(cmd, 0, &ubo, sizeof(ubo));

                SDL_DrawGPUPrimitives(rp, dc.vertex_count, 1, dc.first_vertex, 0);
            }
        }
        SDL_EndGPURenderPass(rp);
    }

    void present_or_readback(SDL_GPUCommandBuffer* cmd, std::vector<uint8_t>* readback_rgba) {
        if (window_) {
            SDL_GPUTexture* swap_tex = nullptr;
            Uint32 swap_w = 0, swap_h = 0;
            if (SDL_WaitAndAcquireGPUSwapchainTexture(cmd, window_, &swap_tex, &swap_w, &swap_h) &&
                swap_tex && swap_w > 0u && swap_h > 0u) {
                SDL_GPUBlitInfo blit{};
                blit.source.texture = color_rt_;
                blit.source.w = fb_w_;
                blit.source.h = fb_h_;
                blit.destination.texture = swap_tex;
                blit.destination.w = swap_w;
                blit.destination.h = swap_h;
                blit.load_op = SDL_GPU_LOADOP_DONT_CARE;
                blit.filter = SDL_GPU_FILTER_LINEAR;
                SDL_BlitGPUTexture(cmd, &blit);
            }
        }

        if (readback_rgba) {
            const size_t fb_bytes = static_cast<size_t>(fb_w_) * fb_h_ * 4u;
            if (!readback_xfer_) {
                SDL_GPUTransferBufferCreateInfo rb_ci{};
                rb_ci.usage = SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD;
                rb_ci.size = static_cast<Uint32>(fb_bytes);
                readback_xfer_ = SDL_CreateGPUTransferBuffer(device_, &rb_ci);
            }
            if (readback_xfer_) {
                if (SDL_GPUCopyPass* dl = SDL_BeginGPUCopyPass(cmd)) {
                    SDL_GPUTextureRegion src{};
                    src.texture = color_rt_;
                    src.w = fb_w_;
                    src.h = fb_h_;
                    src.d = 1;
                    SDL_GPUTextureTransferInfo dst{};
                    dst.transfer_buffer = readback_xfer_;
                    dst.pixels_per_row = fb_w_;
                    dst.rows_per_layer = fb_h_;
                    SDL_DownloadFromGPUTexture(dl, &src, &dst);
                    SDL_EndGPUCopyPass(dl);
                }
            }
            SDL_GPUFence* fence = SDL_SubmitGPUCommandBufferAndAcquireFence(cmd);
            if (fence) {
                SDL_WaitForGPUFences(device_, true, &fence, 1);
                SDL_ReleaseGPUFence(device_, fence);
            }
            if (readback_xfer_) {
                if (void* p = SDL_MapGPUTransferBuffer(device_, readback_xfer_, false)) {
                    readback_rgba->resize(fb_bytes);
                    std::memcpy(readback_rgba->data(), p, fb_bytes);
                    SDL_UnmapGPUTransferBuffer(device_, readback_xfer_);
                }
            }
        } else if (!window_) {
            // Pipelined headless GPU fence: submit frame N, then wait on frame N-1 so
            // GPU work executes in full while overlapping with CPU work (matching windowed mode).
            SDL_GPUFence* fence = SDL_SubmitGPUCommandBufferAndAcquireFence(cmd);
            if (prev_fence_) {
                SDL_WaitForGPUFences(device_, true, &prev_fence_, 1);
                SDL_ReleaseGPUFence(device_, prev_fence_);
            }
            prev_fence_ = fence;
        } else {
            SDL_SubmitGPUCommandBuffer(cmd);
        }
    }

    bool ensure_vertex_buffer(size_t bytes) {
        if (vtx_buf_ && vtx_xfer_ && vtx_cap_ >= bytes) return true;
        if (vtx_buf_) { SDL_ReleaseGPUBuffer(device_, vtx_buf_); vtx_buf_ = nullptr; }
        if (vtx_xfer_) { SDL_ReleaseGPUTransferBuffer(device_, vtx_xfer_); vtx_xfer_ = nullptr; }
        const size_t new_cap = std::max(bytes, vtx_cap_ * 2u);
        SDL_GPUBufferCreateInfo bci{};
        bci.usage = SDL_GPU_BUFFERUSAGE_VERTEX;
        bci.size = static_cast<Uint32>(new_cap);
        vtx_buf_ = SDL_CreateGPUBuffer(device_, &bci);
        SDL_GPUTransferBufferCreateInfo tci{};
        tci.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
        tci.size = static_cast<Uint32>(new_cap);
        vtx_xfer_ = SDL_CreateGPUTransferBuffer(device_, &tci);
        if (!vtx_buf_ || !vtx_xfer_) {
            vtx_cap_ = 0;
            return false;
        }
        vtx_cap_ = new_cap;
        return true;
    }

    bool ensure_tex_transfer(size_t bytes) {
        if (tex_xfer_ && tex_xfer_cap_ >= bytes) return true;
        if (tex_xfer_) { SDL_ReleaseGPUTransferBuffer(device_, tex_xfer_); tex_xfer_ = nullptr; }
        const size_t new_cap = std::max<size_t>(bytes, std::max<size_t>(4u * 1024u * 1024u, tex_xfer_cap_ * 2u));
        SDL_GPUTransferBufferCreateInfo tci{};
        tci.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
        tci.size = static_cast<Uint32>(new_cap);
        tex_xfer_ = SDL_CreateGPUTransferBuffer(device_, &tci);
        if (!tex_xfer_) {
            tex_xfer_cap_ = 0;
            return false;
        }
        tex_xfer_cap_ = new_cap;
        return true;
    }

    SDL_GPUTexture* upload_texture_sync(uint32_t w, uint32_t h, const uint8_t* rgba) {
        SDL_GPUTextureCreateInfo tci{};
        tci.type = SDL_GPU_TEXTURETYPE_2D;
        tci.format = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;
        tci.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER;
        tci.width = w;
        tci.height = h;
        tci.layer_count_or_depth = 1;
        tci.num_levels = 1;
        tci.sample_count = SDL_GPU_SAMPLECOUNT_1;
        SDL_GPUTexture* tex = SDL_CreateGPUTexture(device_, &tci);
        if (!tex) return nullptr;
        const size_t sz = static_cast<size_t>(w) * h * 4u;
        if (!ensure_tex_transfer(sz)) {
            SDL_ReleaseGPUTexture(device_, tex);
            return nullptr;
        }
        void* p = SDL_MapGPUTransferBuffer(device_, tex_xfer_, true);
        if (!p) {
            SDL_ReleaseGPUTexture(device_, tex);
            return nullptr;
        }
        std::memcpy(p, rgba, sz);
        SDL_UnmapGPUTransferBuffer(device_, tex_xfer_);
        SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(device_);
        if (!cmd) {
            SDL_ReleaseGPUTexture(device_, tex);
            return nullptr;
        }
        SDL_GPUCopyPass* cp = SDL_BeginGPUCopyPass(cmd);
        if (!cp) {
            SDL_CancelGPUCommandBuffer(cmd);
            SDL_ReleaseGPUTexture(device_, tex);
            return nullptr;
        }
        SDL_GPUTextureTransferInfo src{};
        src.transfer_buffer = tex_xfer_;
        src.pixels_per_row = w;
        src.rows_per_layer = h;
        SDL_GPUTextureRegion dst{};
        dst.texture = tex;
        dst.w = w;
        dst.h = h;
        dst.d = 1;
        SDL_UploadToGPUTexture(cp, &src, &dst, false);
        SDL_EndGPUCopyPass(cp);
        SDL_SubmitGPUCommandBuffer(cmd);
        return tex;
    }

    SDL_GPUGraphicsPipeline* get_or_create_pipeline(const gx::DrawCall& dc) {
        const uint64_t key =
            (static_cast<uint64_t>(dc.depth_enable ? 1u : 0u) << 0u) |
            (static_cast<uint64_t>(dc.depth_write ? 1u : 0u) << 1u) |
            (static_cast<uint64_t>(dc.depth_func & 7u) << 2u) |
            (static_cast<uint64_t>(dc.blend_enable ? 1u : 0u) << 5u) |
            (static_cast<uint64_t>(dc.src_factor & 7u) << 6u) |
            (static_cast<uint64_t>(dc.dst_factor & 7u) << 9u) |
            (static_cast<uint64_t>(dc.blend_subtract ? 1u : 0u) << 12u) |
            (static_cast<uint64_t>(dc.cull_mode & 3u) << 13u) |
            (static_cast<uint64_t>(dc.color_update ? 1u : 0u) << 15u) |
            (static_cast<uint64_t>(dc.alpha_update ? 1u : 0u) << 16u);

        if (auto it = pipelines_.find(key); it != pipelines_.end()) {
            return it->second;
        }

        SDL_GPUVertexBufferDescription vbd{};
        vbd.slot = 0;
        vbd.pitch = sizeof(gx::DrawVertex);
        vbd.input_rate = SDL_GPU_VERTEXINPUTRATE_VERTEX;

        SDL_GPUVertexAttribute attrs[4] = {};
        attrs[0] = {0, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT4, 0};
        attrs[1] = {1, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT4, 16};
        attrs[2] = {2, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT4, 32};
        attrs[3] = {3, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT4, 48};

        SDL_GPUColorTargetDescription ctd{};
        ctd.format = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;
        ctd.blend_state.enable_blend = dc.blend_enable || dc.blend_subtract;
        if (dc.blend_subtract) {
            // GX_BM_SUBTRACT computes dst - src ignoring src/dst factors
            ctd.blend_state.src_color_blendfactor = SDL_GPU_BLENDFACTOR_ONE;
            ctd.blend_state.dst_color_blendfactor = SDL_GPU_BLENDFACTOR_ONE;
            ctd.blend_state.color_blend_op = SDL_GPU_BLENDOP_REVERSE_SUBTRACT;
        } else {
            ctd.blend_state.src_color_blendfactor = map_gx_blend(dc.src_factor, true);
            ctd.blend_state.dst_color_blendfactor = map_gx_blend(dc.dst_factor, false);
            ctd.blend_state.color_blend_op = SDL_GPU_BLENDOP_ADD;
        }
        ctd.blend_state.src_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ONE;
        ctd.blend_state.dst_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ZERO;
        ctd.blend_state.alpha_blend_op = SDL_GPU_BLENDOP_ADD;
        ctd.blend_state.enable_color_write_mask = true;
        SDL_GPUColorComponentFlags mask = 0;
        if (dc.color_update) {
            mask |= SDL_GPU_COLORCOMPONENT_R | SDL_GPU_COLORCOMPONENT_G | SDL_GPU_COLORCOMPONENT_B;
        }
        if (dc.alpha_update) {
            mask |= SDL_GPU_COLORCOMPONENT_A;
        }
        ctd.blend_state.color_write_mask = mask;

        SDL_GPUGraphicsPipelineCreateInfo pci{};
        pci.vertex_shader = vs_;
        pci.fragment_shader = fs_;
        pci.vertex_input_state.vertex_buffer_descriptions = &vbd;
        pci.vertex_input_state.num_vertex_buffers = 1;
        pci.vertex_input_state.vertex_attributes = attrs;
        pci.vertex_input_state.num_vertex_attributes = 4;
        pci.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;
        pci.rasterizer_state.fill_mode = SDL_GPU_FILLMODE_FILL;
        pci.rasterizer_state.front_face = SDL_GPU_FRONTFACE_CLOCKWISE;
        // Hardware BP 0x00 cull_mode: 0=NONE, 1=BACK, 2=FRONT
        if (dc.cull_mode == 1u) pci.rasterizer_state.cull_mode = SDL_GPU_CULLMODE_BACK;
        else if (dc.cull_mode == 2u) pci.rasterizer_state.cull_mode = SDL_GPU_CULLMODE_FRONT;
        else pci.rasterizer_state.cull_mode = SDL_GPU_CULLMODE_NONE;

        pci.depth_stencil_state.enable_depth_test = dc.depth_enable;
        pci.depth_stencil_state.enable_depth_write = dc.depth_enable && dc.depth_write;
        pci.depth_stencil_state.compare_op = map_gx_compare(dc.depth_func);

        pci.target_info.color_target_descriptions = &ctd;
        pci.target_info.num_color_targets = 1;
        pci.target_info.depth_stencil_format = SDL_GPU_TEXTUREFORMAT_D32_FLOAT;
        pci.target_info.has_depth_stencil_target = true;

        SDL_GPUGraphicsPipeline* pipe = SDL_CreateGPUGraphicsPipeline(device_, &pci);
        if (!pipe) {
            std::fprintf(stderr, "[GpuBackend] Pipeline creation failed: %s\n", SDL_GetError());
            return nullptr;
        }
        pipelines_.emplace(key, pipe);
        return pipe;
    }

    SDL_GPUDevice* device_ = nullptr;
    SDL_Window* window_ = nullptr;
    bool window_claimed_ = false;
    uint32_t fb_w_ = 640;
    uint32_t fb_h_ = 480;
    uint32_t scale_ = 1;

    SDL_GPUShader* vs_ = nullptr;
    SDL_GPUShader* fs_ = nullptr;
    SDL_GPUTexture* color_rt_ = nullptr;
    SDL_GPUTexture* depth_rt_ = nullptr;
    SDL_GPUTexture* dummy_tex_ = nullptr;
    SDL_GPUSampler* samplers_[3][3] = {};

    SDL_GPUBuffer* vtx_buf_ = nullptr;
    SDL_GPUTransferBuffer* vtx_xfer_ = nullptr;
    size_t vtx_cap_ = 0;

    SDL_GPUTransferBuffer* tex_xfer_ = nullptr;
    size_t tex_xfer_cap_ = 0;
    SDL_GPUTransferBuffer* readback_xfer_ = nullptr;
    SDL_GPUFence* prev_fence_ = nullptr;

    struct PendingTex {
        SDL_GPUTexture* gpu_tex;
        const gx::DecodedTexture* cpu_tex;
    };
    std::vector<PendingTex> uploads_;
    std::vector<std::array<SDL_GPUTexture*, 8>> draw_gpu_texs_;

    std::unordered_map<uint64_t, SDL_GPUGraphicsPipeline*> pipelines_;
    std::unordered_map<gx::TextureKey, SDL_GPUTexture*, gx::TextureKeyHash> tex_cache_;
};

} // namespace

std::unique_ptr<GpuBackend> create_sdl_gpu_backend() {
#if defined(__APPLE__)
    return std::make_unique<SdlMetalGpuBackend>();
#else
    return nullptr;
#endif
}

} // namespace cr
