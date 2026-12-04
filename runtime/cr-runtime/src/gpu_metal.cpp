#include "cr/gpu_backend.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <vector>

#include <SDL3/SDL.h>
#include <SDL3/SDL_gpu.h>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#if defined(CR_HAS_SPIRV_SHADERS)
#include "cr_gx_spirv_shaders.hpp"
#endif

namespace cr {

namespace {

// Matches DrawVertex memory layout (96 bytes, 16-byte aligned):
//   float4 pos   (x,y,z,w) @ offset 0
//   float4 col   (r,g,b,a) @ offset 16
//   float4 uv_u0 (u0..u3)  @ offset 32
//   float4 uv_u1 (u4..u7)  @ offset 48
//   float4 uv_v0 (v0..v3)  @ offset 64
//   float4 uv_v1 (v4..v7)  @ offset 80
static_assert(sizeof(gx::DrawVertex) == 96u, "DrawVertex layout mismatch with GPU vertex shader");

struct alignas(16) GpuTevStageUbo {
    uint32_t a[4]; // color_env, alpha_env, tex_map, tex_coord
    uint32_t b[4]; // tex_enable, ras_chan, kcolor_sel, kalpha_sel
};

struct alignas(16) GpuTevUniforms {
    uint32_t header[4];      // num_stages, alpha_cmp, tex_bound_mask, fog_mode
    uint32_t swap_tables[4]; // packed 8-bit swap tables [0..3]
    float fog_params[4];     // fog_a, fog_b_mag, fog_b_scale, fog_c
    float fog_color[4];      // r, g, b, 0
    float tev_reg[4][4];
    float konst_reg[4][4];
    GpuTevStageUbo stages[16];
};
static_assert(sizeof(GpuTevUniforms) == 704u, "GpuTevUniforms std140/cbuffer/MSL layout mismatch");

#if defined(__APPLE__)
// Metal Shading Language (MSL) Vertex + Full 16-stage Wii GX TEV + Fog Fragment Ubershader
static const char kGxMetalShaderSource[] = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct VertexIn {
    float4 pos   [[attribute(0)]];
    float4 col   [[attribute(1)]];
    float4 uv_u0 [[attribute(2)]];
    float4 uv_u1 [[attribute(3)]];
    float4 uv_v0 [[attribute(4)]];
    float4 uv_v1 [[attribute(5)]];
};

struct VertexOut {
    float4 pos   [[position]];
    float4 col;
    float4 uv_u0;
    float4 uv_u1;
    float4 uv_v0;
    float4 uv_v1;
};

vertex VertexOut vs_main(VertexIn in [[stage_in]]) {
    VertexOut out;
    // Map Wii GX NDC Z [-1 near .. 0 far] -> Metal NDC Z [0 near .. 1 far] via (w + z) / w
    out.pos = float4(in.pos.x, in.pos.y, in.pos.w + in.pos.z, in.pos.w);
    out.col = in.col;
    out.uv_u0 = in.uv_u0;
    out.uv_u1 = in.uv_u1;
    out.uv_v0 = in.uv_v0;
    out.uv_v1 = in.uv_v1;
    return out;
}

struct TevStage {
    uint4 a; // x=color_env, y=alpha_env, z=tex_map, w=tex_coord
    uint4 b; // x=tex_enable, y=ras_chan, z=kcolor_sel, w=kalpha_sel
};

struct TevUniforms {
    uint4 header;      // x=num_stages, y=alpha_cmp, z=tex_bound_mask, w=fog_mode
    uint4 swap_tables; // packed 8-bit swap tables [0..3]
    float4 fog_params; // x=fog_a, y=fog_b_mag, z=fog_b_scale, w=fog_c
    float4 fog_color;
    float4 tev_reg[4];
    float4 konst_reg[4];
    TevStage stages[16];
};

inline float2 get_uv(uint tc, VertexOut in) {
    uint i = tc & 7u;
    return (i < 4u) ? float2(in.uv_u0[i], in.uv_v0[i]) : float2(in.uv_u1[i - 4u], in.uv_v1[i - 4u]);
}

inline float4 apply_swap(float4 c, uint tbl_idx, uint4 swap_tables) {
    uint sw = swap_tables[tbl_idx & 3u];
    if (sw == 0xE4u) return c;
    return float4(c[sw & 3u], c[(sw >> 2u) & 3u], c[(sw >> 4u) & 3u], c[(sw >> 6u) & 3u]);
}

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
    uint stages = min(u.header.x, 16u);
    uint alpha_cmp = u.header.y;
    uint tex_bound_mask = u.header.z;
    uint fog_mode = u.header.w;

    float4 out_col;
    TevStage s0 = u.stages[0];

    // Fast path 1: 1-stage modulate (TEX0 * RASC)
    if (stages == 1u && s0.a.x == 0x08F8AFu && s0.a.y == 0x08F2F0u && u.swap_tables.x == 0xE4u &&
        s0.b.y != 7u && (s0.b.x == 0u || s0.a.z == 0u)) {
        float4 texc = (s0.b.x != 0u && ((tex_bound_mask & 1u) != 0u))
                          ? tex0.sample(samp0, get_uv(s0.a.w, in))
                          : float4(1.0f);
        out_col = clamp(texc * in.col, 0.0f, 1.0f);
    }
    // Fast path 2: 2-stage NW4R::g3d (s0=TEX0*RASC, s1=KONST + CPREV*C1)
    else if (stages == 2u && s0.a.x == 0x08F8AFu && s0.a.y == 0x08F2F0u && u.swap_tables.x == 0xE4u &&
             s0.b.y != 7u && (s0.b.x == 0u || s0.a.z == 0u) &&
             u.stages[1].b.x == 0u && u.stages[1].a.x == 0x08F40Eu && u.stages[1].a.y == 0x08FF80u) {
        float4 texc = (s0.b.x != 0u && ((tex_bound_mask & 1u) != 0u))
                          ? tex0.sample(samp0, get_uv(s0.a.w, in))
                          : float4(1.0f);
        float4 p = clamp(texc * in.col, 0.0f, 1.0f);
        float3 kc = get_konst_color(u.stages[1].b.z, u.konst_reg);
        out_col = float4(clamp(kc + p.rgb * u.tev_reg[2].rgb, 0.0f, 1.0f), p.a);
    }
    // Fast path 3: 1-stage pass color (RASC)
    else if (stages == 1u && s0.b.x == 0u && s0.a.x == 0x08FFFAu && s0.a.y == 0x08FFD0u &&
             u.swap_tables.x == 0xE4u && s0.b.y != 7u) {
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
            uint ae = stg.a.y;
            float4 texc = float4(1.0f);
            if (stg.b.x != 0u && ((tex_bound_mask & (1u << stg.a.z)) != 0u)) {
                float2 uv = get_uv(stg.a.w, in);
                texc = apply_swap(sample_slot(stg.a.z, uv,
                                              tex0, samp0, tex1, samp1, tex2, samp2, tex3, samp3,
                                              tex4, samp4, tex5, samp5, tex6, samp6, tex7, samp7),
                                  (ae >> 2u) & 3u, u.swap_tables);
            }
            float4 rasc = (stg.b.y == 7u) ? float4(0.0f) : apply_swap(in.col, ae & 3u, u.swap_tables);
            float3 kc = get_konst_color(stg.b.z, u.konst_reg);
            float ka = get_konst_alpha(stg.b.w, u.konst_reg);

            uint ce = stg.a.x;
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

    uint comp0 = (alpha_cmp >> 16u) & 7u;
    uint comp1 = (alpha_cmp >> 19u) & 7u;
    uint logic = (alpha_cmp >> 22u) & 3u;
    if (!(comp0 == 7u && comp1 == 7u && logic == 0u)) {
        uint a8 = uint(clamp(out_col.a, 0.0f, 1.0f) * 255.0f + 0.5f);
        uint ref0 = alpha_cmp & 255u;
        uint ref1 = (alpha_cmp >> 8u) & 255u;
        bool r0 = alpha_cmp_op(comp0, a8, ref0);
        bool r1 = alpha_cmp_op(comp1, a8, ref1);
        bool pass = (logic == 0u) ? (r0 && r1) : ((logic == 1u) ? (r0 || r1) : ((logic == 2u) ? (r0 != r1) : (r0 == r1)));
        if (!pass) {
            discard_fragment();
        }
    }

    // GX Fog
    uint fog_type = fog_mode & 7u;
    if (fog_type != 0u) {
        bool fog_ortho = (fog_mode & 8u) != 0u;
        float z_hw = clamp(in.pos.z, 0.0f, 1.0f);
        float ze;
        if (fog_ortho) {
            ze = u.fog_params.x * z_hw;
        } else {
            float denom = u.fog_params.y - z_hw * u.fog_params.z;
            ze = (abs(denom) > 1e-6f) ? (u.fog_params.x / denom) : 1.0f;
        }
        float t = clamp(ze - u.fog_params.w, 0.0f, 1.0f);
        float f = 0.0f;
        if (fog_type == 2u) {
            f = t;
        } else if (fog_type == 4u) {
            f = 1.0f - exp2(-8.0f * t);
        } else if (fog_type == 5u) {
            f = 1.0f - exp2(-8.0f * t * t);
        } else if (fog_type == 6u) {
            float it = 1.0f - t;
            f = exp2(-8.0f * it);
        } else if (fog_type == 7u) {
            float it = 1.0f - t;
            f = exp2(-8.0f * it * it);
        }
        out_col.rgb = mix(out_col.rgb, u.fog_color.rgb, clamp(f, 0.0f, 1.0f));
    }

    return out_col;
}
)MSL";
#endif

#if defined(_WIN32)
// HLSL SM 5.1 Vertex + Full 16-stage Wii GX TEV + Fog Pixel Shader for Windows D3D12 (compiled via d3dcompiler_47.dll)
static const char kGxHlslShaderSource[] = R"HLSL(
struct VertexIn {
    float4 pos   : TEXCOORD0;
    float4 col   : TEXCOORD1;
    float4 uv_u0 : TEXCOORD2;
    float4 uv_u1 : TEXCOORD3;
    float4 uv_v0 : TEXCOORD4;
    float4 uv_v1 : TEXCOORD5;
};

struct VertexOut {
    float4 pos   : SV_Position;
    float4 col   : TEXCOORD0;
    float4 uv_u0 : TEXCOORD1;
    float4 uv_u1 : TEXCOORD2;
    float4 uv_v0 : TEXCOORD3;
    float4 uv_v1 : TEXCOORD4;
};

VertexOut vs_main(VertexIn input) {
    VertexOut output;
    output.pos = float4(input.pos.x, input.pos.y, input.pos.w + input.pos.z, input.pos.w);
    output.col = input.col;
    output.uv_u0 = input.uv_u0;
    output.uv_u1 = input.uv_u1;
    output.uv_v0 = input.uv_v0;
    output.uv_v1 = input.uv_v1;
    return output;
}

Texture2D tex0 : register(t0, space2); SamplerState samp0 : register(s0, space2);
Texture2D tex1 : register(t1, space2); SamplerState samp1 : register(s1, space2);
Texture2D tex2 : register(t2, space2); SamplerState samp2 : register(s2, space2);
Texture2D tex3 : register(t3, space2); SamplerState samp3 : register(s3, space2);
Texture2D tex4 : register(t4, space2); SamplerState samp4 : register(s4, space2);
Texture2D tex5 : register(t5, space2); SamplerState samp5 : register(s5, space2);
Texture2D tex6 : register(t6, space2); SamplerState samp6 : register(s6, space2);
Texture2D tex7 : register(t7, space2); SamplerState samp7 : register(s7, space2);

struct TevStage {
    uint4 a; // x=color_env, y=alpha_env, z=tex_map, w=tex_coord
    uint4 b; // x=tex_enable, y=ras_chan, z=kcolor_sel, w=kalpha_sel
};

cbuffer TevUniforms : register(b0, space3) {
    uint4 u_header;      // x=num_stages, y=alpha_cmp, z=tex_bound_mask, w=fog_mode
    uint4 u_swap_tables; // packed 8-bit swap tables [0..3]
    float4 u_fog_params;
    float4 u_fog_color;
    float4 u_tev_reg[4];
    float4 u_konst_reg[4];
    TevStage u_stages[16];
};

float get_vec_comp(float4 v, uint idx) {
    if (idx == 0u) return v.x;
    if (idx == 1u) return v.y;
    if (idx == 2u) return v.z;
    return v.w;
}

uint get_uvec_comp(uint4 v, uint idx) {
    if (idx == 0u) return v.x;
    if (idx == 1u) return v.y;
    if (idx == 2u) return v.z;
    return v.w;
}

float2 get_uv(uint tc, VertexOut input) {
    uint i = tc & 7u;
    if (i < 4u) return float2(get_vec_comp(input.uv_u0, i), get_vec_comp(input.uv_v0, i));
    return float2(get_vec_comp(input.uv_u1, i - 4u), get_vec_comp(input.uv_v1, i - 4u));
}

float4 apply_swap(float4 c, uint tbl_idx) {
    uint sw = get_uvec_comp(u_swap_tables, tbl_idx & 3u);
    if (sw == 0xE4u) return c;
    return float4(
        get_vec_comp(c, sw & 3u),
        get_vec_comp(c, (sw >> 2u) & 3u),
        get_vec_comp(c, (sw >> 4u) & 3u),
        get_vec_comp(c, (sw >> 6u) & 3u)
    );
}

float3 get_konst_color(uint sel) {
    if (sel <= 7u) {
        float v = float(8u - sel) * 0.125f;
        return float3(v, v, v);
    } else if (sel >= 12u && sel <= 15u) {
        return u_konst_reg[sel - 12u].rgb;
    } else if (sel >= 16u && sel <= 31u) {
        uint comp = (sel - 16u) >> 2u;
        uint idx = (sel - 16u) & 3u;
        float v = get_vec_comp(u_konst_reg[idx], comp);
        return float3(v, v, v);
    }
    return float3(1.0f, 1.0f, 1.0f);
}

float get_konst_alpha(uint sel) {
    if (sel <= 7u) {
        return float(8u - sel) * 0.125f;
    } else if (sel >= 16u && sel <= 31u) {
        uint comp = (sel - 16u) >> 2u;
        uint idx = (sel - 16u) & 3u;
        return get_vec_comp(u_konst_reg[idx], comp);
    }
    return 1.0f;
}

float3 get_tev_color_in(uint sel, float4 r0, float4 r1, float4 r2, float4 r3, float4 texc, float4 rasc, float3 kc) {
    switch (sel & 15u) {
        case 0u:  return r0.rgb;
        case 1u:  return r0.aaa;
        case 2u:  return r1.rgb;
        case 3u:  return r1.aaa;
        case 4u:  return r2.rgb;
        case 5u:  return r2.aaa;
        case 6u:  return r3.rgb;
        case 7u:  return r3.aaa;
        case 8u:  return texc.rgb;
        case 9u:  return texc.aaa;
        case 10u: return rasc.rgb;
        case 11u: return rasc.aaa;
        case 12u: return float3(1.0f, 1.0f, 1.0f);
        case 13u: return float3(0.5f, 0.5f, 0.5f);
        case 14u: return kc;
        default:  return float3(0.0f, 0.0f, 0.0f);
    }
}

float get_tev_alpha_in(uint sel, float4 r0, float4 r1, float4 r2, float4 r3, float4 texc, float4 rasc, float ka) {
    switch (sel & 7u) {
        case 0u: return r0.a;
        case 1u: return r1.a;
        case 2u: return r2.a;
        case 3u: return r3.a;
        case 4u: return texc.a;
        case 5u: return rasc.a;
        case 6u: return ka;
        default: return 0.0f;
    }
}

bool alpha_cmp_op(uint op, uint a, uint refv) {
    switch (op & 7u) {
        case 0u: return false;
        case 1u: return a < refv;
        case 2u: return a == refv;
        case 3u: return a <= refv;
        case 4u: return a > refv;
        case 5u: return a != refv;
        case 6u: return a >= refv;
        default: return true;
    }
}

float4 sample_slot(uint slot, float2 uv) {
    switch (slot & 7u) {
        case 0u: return tex0.Sample(samp0, uv);
        case 1u: return tex1.Sample(samp1, uv);
        case 2u: return tex2.Sample(samp2, uv);
        case 3u: return tex3.Sample(samp3, uv);
        case 4u: return tex4.Sample(samp4, uv);
        case 5u: return tex5.Sample(samp5, uv);
        case 6u: return tex6.Sample(samp6, uv);
        default: return tex7.Sample(samp7, uv);
    }
}

float4 fs_main(VertexOut input) : SV_Target0 {
    uint stages = min(u_header.x, 16u);
    uint alpha_cmp = u_header.y;
    uint tex_bound_mask = u_header.z;
    uint fog_mode = u_header.w;

    float4 out_col;
    TevStage s0 = u_stages[0];

    if (stages == 1u && s0.a.x == 0x08F8AFu && s0.a.y == 0x08F2F0u && u_swap_tables.x == 0xE4u &&
        s0.b.y != 7u && (s0.b.x == 0u || s0.a.z == 0u)) {
        float2 uv = get_uv(s0.a.w, input);
        float4 texc = (s0.b.x != 0u && ((tex_bound_mask & 1u) != 0u)) ? tex0.Sample(samp0, uv) : float4(1, 1, 1, 1);
        out_col = saturate(texc * input.col);
    } else if (stages == 2u && s0.a.x == 0x08F8AFu && s0.a.y == 0x08F2F0u && u_swap_tables.x == 0xE4u &&
               s0.b.y != 7u && (s0.b.x == 0u || s0.a.z == 0u) &&
               u_stages[1].b.x == 0u && u_stages[1].a.x == 0x08F40Eu && u_stages[1].a.y == 0x08FF80u) {
        float2 uv = get_uv(s0.a.w, input);
        float4 texc = (s0.b.x != 0u && ((tex_bound_mask & 1u) != 0u)) ? tex0.Sample(samp0, uv) : float4(1, 1, 1, 1);
        float4 p = saturate(texc * input.col);
        float3 kc = get_konst_color(u_stages[1].b.z);
        out_col = float4(saturate(kc + p.rgb * u_tev_reg[2].rgb), p.a);
    } else if (stages == 1u && s0.b.x == 0u && s0.a.x == 0x08FFFAu && s0.a.y == 0x08FFD0u &&
               u_swap_tables.x == 0xE4u && s0.b.y != 7u) {
        out_col = saturate(input.col);
    } else {
        float4 r0 = u_tev_reg[0];
        float4 r1 = u_tev_reg[1];
        float4 r2 = u_tev_reg[2];
        float4 r3 = u_tev_reg[3];

        static const float kBias[4] = { 0.0f, 0.5f, -0.5f, 0.0f };
        static const float kScale[4] = { 1.0f, 2.0f, 4.0f, 0.5f };

        for (uint s = 0u; s < stages; ++s) {
            TevStage stg = u_stages[s];
            uint ae = stg.a.y;
            float4 texc = float4(1, 1, 1, 1);
            if (stg.b.x != 0u && ((tex_bound_mask & (1u << stg.a.z)) != 0u)) {
                float2 uv = get_uv(stg.a.w, input);
                texc = apply_swap(sample_slot(stg.a.z, uv), (ae >> 2u) & 3u);
            }
            float4 rasc = (stg.b.y == 7u) ? float4(0, 0, 0, 0) : apply_swap(input.col, ae & 3u);
            float3 kc = get_konst_color(stg.b.z);
            float ka = get_konst_alpha(stg.b.w);

            uint ce = stg.a.x;
            float3 ca = get_tev_color_in((ce >> 12u) & 15u, r0, r1, r2, r3, texc, rasc, kc);
            float3 cb = get_tev_color_in((ce >> 8u)  & 15u, r0, r1, r2, r3, texc, rasc, kc);
            float3 cc = get_tev_color_in((ce >> 4u)  & 15u, r0, r1, r2, r3, texc, rasc, kc);
            float3 cd = get_tev_color_in((ce >> 0u)  & 15u, r0, r1, r2, r3, texc, rasc, kc);
            uint cbias = (ce >> 16u) & 3u;
            bool csub = ((ce >> 18u) & 1u) != 0u;
            bool cclamp = ((ce >> 19u) & 1u) != 0u;
            uint cscale_bits = (ce >> 20u) & 3u;
            uint cdest = (ce >> 22u) & 3u;

            float3 out_rgb;
            if (cbias == 3u) {
                uint3 ia = uint3(saturate(ca) * 255.0f + 0.5f);
                uint3 ib = uint3(saturate(cb) * 255.0f + 0.5f);
                if (cscale_bits == 3u) {
                    bool3 cmp = csub ? (ia == ib) : (ia > ib);
                    out_rgb = cd + float3(cmp.x ? cc.x : 0.0f, cmp.y ? cc.y : 0.0f, cmp.z ? cc.z : 0.0f);
                } else {
                    uint va = ia.r, vb = ib.r;
                    if (cscale_bits == 1u) { va |= (ia.g << 8u); vb |= (ib.g << 8u); }
                    else if (cscale_bits == 2u) { va |= (ia.g << 8u) | (ia.b << 16u); vb |= (ib.g << 8u) | (ib.b << 16u); }
                    bool cmp = csub ? (va == vb) : (va > vb);
                    out_rgb = cd + (cmp ? cc : float3(0, 0, 0));
                }
            } else {
                float3 mixv = lerp(ca, cb, cc);
                out_rgb = (cd + (csub ? -mixv : mixv) + kBias[cbias]) * kScale[cscale_bits];
            }
            if (cclamp) out_rgb = saturate(out_rgb);

            float aa = get_tev_alpha_in((ae >> 13u) & 7u, r0, r1, r2, r3, texc, rasc, ka);
            float ab = get_tev_alpha_in((ae >> 10u) & 7u, r0, r1, r2, r3, texc, rasc, ka);
            float ac = get_tev_alpha_in((ae >> 7u)  & 7u, r0, r1, r2, r3, texc, rasc, ka);
            float ad = get_tev_alpha_in((ae >> 4u)  & 7u, r0, r1, r2, r3, texc, rasc, ka);
            uint abias = (ae >> 16u) & 3u;
            bool asub = ((ae >> 18u) & 1u) != 0u;
            bool aclamp = ((ae >> 19u) & 1u) != 0u;
            uint ascale_bits = (ae >> 20u) & 3u;
            uint adest = (ae >> 22u) & 3u;

            float out_a;
            if (abias == 3u) {
                uint3 ia = uint3(saturate(ca) * 255.0f + 0.5f);
                uint3 ib = uint3(saturate(cb) * 255.0f + 0.5f);
                uint va, vb;
                if (ascale_bits == 3u) {
                    va = uint(saturate(aa) * 255.0f + 0.5f);
                    vb = uint(saturate(ab) * 255.0f + 0.5f);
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
                float amix = lerp(aa, ab, ac);
                out_a = (ad + (asub ? -amix : amix) + kBias[abias]) * kScale[ascale_bits];
            }
            if (aclamp) out_a = saturate(out_a);

            if (cdest == 0u) r0.rgb = out_rgb;
            else if (cdest == 1u) r1.rgb = out_rgb;
            else if (cdest == 2u) r2.rgb = out_rgb;
            else r3.rgb = out_rgb;

            if (adest == 0u) r0.a = out_a;
            else if (adest == 1u) r1.a = out_a;
            else if (adest == 2u) r2.a = out_a;
            else r3.a = out_a;
        }
        out_col = saturate(r0);
    }

    uint comp0 = (alpha_cmp >> 16u) & 7u;
    uint comp1 = (alpha_cmp >> 19u) & 7u;
    uint logic = (alpha_cmp >> 22u) & 3u;
    if (!(comp0 == 7u && comp1 == 7u && logic == 0u)) {
        uint a8 = uint(saturate(out_col.a) * 255.0f + 0.5f);
        uint ref0 = alpha_cmp & 255u;
        uint ref1 = (alpha_cmp >> 8u) & 255u;
        bool r0c = alpha_cmp_op(comp0, a8, ref0);
        bool r1c = alpha_cmp_op(comp1, a8, ref1);
        bool pass = (logic == 0u) ? (r0c && r1c) : ((logic == 1u) ? (r0c || r1c) : ((logic == 2u) ? (r0c != r1c) : (r0c == r1c)));
        if (!pass) {
            discard;
        }
    }

    // GX Fog
    uint fog_type = fog_mode & 7u;
    if (fog_type != 0u) {
        bool fog_ortho = (fog_mode & 8u) != 0u;
        float z_hw = saturate(input.pos.z);
        float ze;
        if (fog_ortho) {
            ze = u_fog_params.x * z_hw;
        } else {
            float denom = u_fog_params.y - z_hw * u_fog_params.z;
            ze = (abs(denom) > 1e-6f) ? (u_fog_params.x / denom) : 1.0f;
        }
        float t = saturate(ze - u_fog_params.w);
        float f = 0.0f;
        if (fog_type == 2u) {
            f = t;
        } else if (fog_type == 4u) {
            f = 1.0f - exp2(-8.0f * t);
        } else if (fog_type == 5u) {
            f = 1.0f - exp2(-8.0f * t * t);
        } else if (fog_type == 6u) {
            float it = 1.0f - t;
            f = exp2(-8.0f * it);
        } else if (fog_type == 7u) {
            float it = 1.0f - t;
            f = exp2(-8.0f * it * it);
        }
        out_col.rgb = lerp(out_col.rgb, u_fog_color.rgb, saturate(f));
    }

    return out_col;
}
)HLSL";

struct MinimalD3DBlobVtbl {
    HRESULT (STDMETHODCALLTYPE *QueryInterface)(void*, const void*, void**);
    ULONG   (STDMETHODCALLTYPE *AddRef)(void*);
    ULONG   (STDMETHODCALLTYPE *Release)(void*);
    void*   (STDMETHODCALLTYPE *GetBufferPointer)(void*);
    SIZE_T  (STDMETHODCALLTYPE *GetBufferSize)(void*);
};
struct MinimalD3DBlob {
    const MinimalD3DBlobVtbl* lpVtbl;
};

using D3DCompileFn = HRESULT (WINAPI *)(
    const void* src_data, SIZE_T src_size, const char* src_name,
    const void* defines, void* include, const char* entrypoint,
    const char* target, UINT flags1, UINT flags2,
    MinimalD3DBlob** code, MinimalD3DBlob** error_msgs);

bool compile_hlsl_dxbc(const char* src, const char* entry, const char* target,
                       std::vector<uint8_t>& out_bytes, std::string& error_out) {
    HMODULE mod = LoadLibraryW(L"d3dcompiler_47.dll");
    if (!mod) {
        error_out = "d3dcompiler_47.dll not found";
        return false;
    }
    auto fn = reinterpret_cast<D3DCompileFn>(GetProcAddress(mod, "D3DCompile"));
    if (!fn) {
        FreeLibrary(mod);
        error_out = "D3DCompile symbol not found in d3dcompiler_47.dll";
        return false;
    }
    MinimalD3DBlob* code = nullptr;
    MinimalD3DBlob* errs = nullptr;
    // D3DCOMPILE_OPTIMIZATION_LEVEL3 = (1 << 15)
    const HRESULT hr = fn(src, std::strlen(src), "gx_tev.hlsl", nullptr, nullptr,
                          entry, target, (1u << 15u), 0u, &code, &errs);
    if (FAILED(hr) || !code) {
        if (errs) {
            const char* msg = static_cast<const char*>(errs->lpVtbl->GetBufferPointer(errs));
            const size_t len = static_cast<size_t>(errs->lpVtbl->GetBufferSize(errs));
            error_out = std::string("HLSL compile failed (") + entry + "): " + std::string(msg, len);
            errs->lpVtbl->Release(errs);
        } else {
            error_out = std::string("HLSL compile failed (") + entry + ")";
        }
        if (code) code->lpVtbl->Release(code);
        FreeLibrary(mod);
        return false;
    }
    const auto* ptr = static_cast<const uint8_t*>(code->lpVtbl->GetBufferPointer(code));
    const size_t sz = static_cast<size_t>(code->lpVtbl->GetBufferSize(code));
    out_bytes.assign(ptr, ptr + sz);
    code->lpVtbl->Release(code);
    if (errs) errs->lpVtbl->Release(errs);
    FreeLibrary(mod);
    return true;
}
#endif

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

void compute_aspect_blit_rect(Uint32 dst_w, Uint32 dst_h, float target_aspect,
                              Uint32& out_x, Uint32& out_y, Uint32& out_w, Uint32& out_h) noexcept {
    const float win_aspect = static_cast<float>(dst_w) / std::max(1.0f, static_cast<float>(dst_h));
    if (win_aspect > target_aspect) {
        out_h = dst_h;
        out_w = std::min<Uint32>(dst_w, std::max<Uint32>(1u, static_cast<Uint32>(std::lround(dst_h * target_aspect))));
        out_x = (dst_w - out_w) / 2u;
        out_y = 0u;
    } else {
        out_w = dst_w;
        out_h = std::min<Uint32>(dst_h, std::max<Uint32>(1u, static_cast<Uint32>(std::lround(dst_w / target_aspect))));
        out_x = 0u;
        out_y = (dst_h - out_h) / 2u;
    }
}

SDL_GPUTextureFormat choose_depth_format(SDL_GPUDevice* dev) noexcept {
    constexpr SDL_GPUTextureFormat kCandidates[] = {
        SDL_GPU_TEXTUREFORMAT_D32_FLOAT,
        SDL_GPU_TEXTUREFORMAT_D24_UNORM,
        SDL_GPU_TEXTUREFORMAT_D32_FLOAT_S8_UINT,
        SDL_GPU_TEXTUREFORMAT_D24_UNORM_S8_UINT,
        SDL_GPU_TEXTUREFORMAT_D16_UNORM,
    };
    for (SDL_GPUTextureFormat fmt : kCandidates) {
        if (SDL_GPUTextureSupportsFormat(dev, fmt, SDL_GPU_TEXTURETYPE_2D,
                                         SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET)) {
            return fmt;
        }
    }
    return SDL_GPU_TEXTUREFORMAT_D32_FLOAT;
}

class SdlGpuBackend final : public GpuBackend {
public:
    ~SdlGpuBackend() override { shutdown(); }

    const char* backend_name() const noexcept override {
        return device_ ? SDL_GetGPUDeviceDriver(device_) : "none";
    }

    bool init(SDL_Window* window, uint32_t fb_w, uint32_t fb_h, uint32_t scale,
              bool widescreen, std::string& error_out) override {
        window_ = window;
        fb_w_ = fb_w;
        fb_h_ = fb_h;
        scale_ = scale;
        efb_w_ = std::max<uint32_t>(fb_w_, 640u * scale_);
        efb_h_ = std::max<uint32_t>(fb_h_, 528u * scale_);
        widescreen_ = widescreen;

        SDL_GPUShaderFormat supported = 0;
#if defined(__APPLE__)
        supported |= SDL_GPU_SHADERFORMAT_MSL;
#endif
#if defined(_WIN32)
        supported |= SDL_GPU_SHADERFORMAT_DXBC;
#endif
#if defined(CR_HAS_SPIRV_SHADERS)
        supported |= SDL_GPU_SHADERFORMAT_SPIRV;
#endif
        if (supported == 0) {
            error_out = "No GPU shader format compiled for this platform";
            return false;
        }

        if (!SDL_WasInit(SDL_INIT_VIDEO)) {
            if (!SDL_InitSubSystem(SDL_INIT_VIDEO) && !window_) {
                // On headless Linux hosts without DISPLAY/WAYLAND_DISPLAY, fall back to SDL's offscreen
                // video driver so offscreen Vulkan GPU rendering and benchmarking still work.
                SDL_SetHint(SDL_HINT_VIDEO_DRIVER, "offscreen");
                if (!SDL_InitSubSystem(SDL_INIT_VIDEO)) {
                    SDL_SetHint(SDL_HINT_VIDEO_DRIVER, "dummy");
                    SDL_InitSubSystem(SDL_INIT_VIDEO);
                }
            }
        }
        device_ = SDL_CreateGPUDevice(supported, false, nullptr);
        if (!device_) {
            error_out = std::string("SDL_CreateGPUDevice failed: ") + SDL_GetError();
            return false;
        }

        if (window_) {
            if (!SDL_ClaimWindowForGPUDevice(device_, window_)) {
                error_out = std::string("SDL_ClaimWindowForGPUDevice failed: ") + SDL_GetError();
                shutdown();
                return false;
            }
            window_claimed_ = true;
            if (SDL_WindowSupportsGPUSwapchainComposition(device_, window_, SDL_GPU_SWAPCHAINCOMPOSITION_SDR) &&
                SDL_WindowSupportsGPUPresentMode(device_, window_, SDL_GPU_PRESENTMODE_VSYNC)) {
                SDL_SetGPUSwapchainParameters(device_, window_,
                                              SDL_GPU_SWAPCHAINCOMPOSITION_SDR,
                                              SDL_GPU_PRESENTMODE_VSYNC);
            }
        }

        if (!create_shaders(error_out)) {
            shutdown();
            return false;
        }

        // Create offscreen HD color & depth render targets (full 640x528 Wii EFB * scale so 512x512 copies never clip)
        SDL_GPUTextureCreateInfo col_ci{};
        col_ci.type = SDL_GPU_TEXTURETYPE_2D;
        col_ci.format = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;
        col_ci.usage = SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER;
        col_ci.width = efb_w_;
        col_ci.height = efb_h_;
        col_ci.layer_count_or_depth = 1;
        col_ci.num_levels = 1;
        col_ci.sample_count = SDL_GPU_SAMPLECOUNT_1;
        color_rt_ = SDL_CreateGPUTexture(device_, &col_ci);

        depth_format_ = choose_depth_format(device_);
        SDL_GPUTextureCreateInfo dep_ci{};
        dep_ci.type = SDL_GPU_TEXTURETYPE_2D;
        dep_ci.format = depth_format_;
        dep_ci.usage = SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET;
        dep_ci.width = efb_w_;
        dep_ci.height = efb_h_;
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

        // Initial vertex buffer (512 KB = 5,461 vertices; grows dynamically on demand)
        if (!ensure_vertex_buffer(512u * 1024u)) {
            error_out = "Failed to allocate GPU vertex buffer";
            shutdown();
            return false;
        }

        std::printf("[GpuBackend] Hardware GPU initialized (driver=%s, %ux%u, scale=%ux, %s)\n",
                    SDL_GetGPUDeviceDriver(device_), fb_w_, fb_h_, scale_,
                    widescreen_ ? "16:9" : "4:3");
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
        for (auto& [k, entry] : tex_cache_) {
            if (entry.tex) SDL_ReleaseGPUTexture(device_, entry.tex);
        }
        tex_cache_.clear();
        gpu_tex_bytes_ = 0;
        for (auto& [k, entry] : efb_pool_) {
            if (entry.tex) SDL_ReleaseGPUTexture(device_, entry.tex);
        }
        efb_pool_.clear();
        efb_texs_.clear();
        efb_op_texs_.clear();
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
        if (readback_rt_) { SDL_ReleaseGPUTexture(device_, readback_rt_); readback_rt_ = nullptr; }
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

        SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(device_);
        if (!cmd) return false;

        {
            gx::GxFifoProcessor::ScopedCpuTexPin tex_pin(gx);
            const size_t total_tex_bytes = prepare_frame_textures(frame, gx);
            if (!upload_frame_resources(cmd, frame, gx, vtx_bytes, total_tex_bytes)) {
                SDL_CancelGPUCommandBuffer(cmd);
                return false;
            }
        }

        record_render_passes(cmd, frame, vtx_bytes);
        present_or_readback(cmd, frame, readback_rgba);
        return true;
    }

private:
    bool create_shaders(std::string& error_out) {
        const SDL_GPUShaderFormat fmts = SDL_GetGPUShaderFormats(device_);
        SDL_GPUShaderCreateInfo vs_ci{};
        SDL_GPUShaderCreateInfo fs_ci{};
        vs_ci.stage = SDL_GPU_SHADERSTAGE_VERTEX;
        fs_ci.stage = SDL_GPU_SHADERSTAGE_FRAGMENT;
        fs_ci.num_samplers = 8;
        fs_ci.num_uniform_buffers = 1;

        std::vector<uint8_t> dxbc_vs;
        std::vector<uint8_t> dxbc_fs;

#if defined(__APPLE__)
        if (fmts & SDL_GPU_SHADERFORMAT_MSL) {
            vs_ci.code = reinterpret_cast<const Uint8*>(kGxMetalShaderSource);
            vs_ci.code_size = std::strlen(kGxMetalShaderSource);
            vs_ci.entrypoint = "vs_main";
            vs_ci.format = SDL_GPU_SHADERFORMAT_MSL;

            fs_ci.code = reinterpret_cast<const Uint8*>(kGxMetalShaderSource);
            fs_ci.code_size = std::strlen(kGxMetalShaderSource);
            fs_ci.entrypoint = "fs_main";
            fs_ci.format = SDL_GPU_SHADERFORMAT_MSL;
        }
#endif
#if defined(CR_HAS_SPIRV_SHADERS)
        if (!vs_ci.code && (fmts & SDL_GPU_SHADERFORMAT_SPIRV)) {
            vs_ci.code = cr::shaders::kGxSpirvVert;
            vs_ci.code_size = sizeof(cr::shaders::kGxSpirvVert);
            vs_ci.entrypoint = "main";
            vs_ci.format = SDL_GPU_SHADERFORMAT_SPIRV;

            fs_ci.code = cr::shaders::kGxSpirvFrag;
            fs_ci.code_size = sizeof(cr::shaders::kGxSpirvFrag);
            fs_ci.entrypoint = "main";
            fs_ci.format = SDL_GPU_SHADERFORMAT_SPIRV;
        }
#endif
#if defined(_WIN32)
        if (!vs_ci.code && (fmts & SDL_GPU_SHADERFORMAT_DXBC)) {
            if (!compile_hlsl_dxbc(kGxHlslShaderSource, "vs_main", "vs_5_1", dxbc_vs, error_out) ||
                !compile_hlsl_dxbc(kGxHlslShaderSource, "fs_main", "ps_5_1", dxbc_fs, error_out)) {
                return false;
            }
            vs_ci.code = dxbc_vs.data();
            vs_ci.code_size = dxbc_vs.size();
            vs_ci.entrypoint = "vs_main";
            vs_ci.format = SDL_GPU_SHADERFORMAT_DXBC;

            fs_ci.code = dxbc_fs.data();
            fs_ci.code_size = dxbc_fs.size();
            fs_ci.entrypoint = "fs_main";
            fs_ci.format = SDL_GPU_SHADERFORMAT_DXBC;
        }
#endif
        (void)fmts;
        (void)dxbc_vs;
        (void)dxbc_fs;

        if (!vs_ci.code || !fs_ci.code) {
            error_out = "Selected GPU driver does not support any compiled shader format";
            return false;
        }

        vs_ = SDL_CreateGPUShader(device_, &vs_ci);
        if (!vs_) {
            error_out = std::string("SDL_CreateGPUShader(VS) failed: ") + SDL_GetError();
            return false;
        }
        fs_ = SDL_CreateGPUShader(device_, &fs_ci);
        if (!fs_) {
            error_out = std::string("SDL_CreateGPUShader(FS) failed: ") + SDL_GetError();
            return false;
        }
        return true;
    }

    static uint64_t make_efb_pool_key(uint32_t dst_va, uint32_t w, uint32_t h) noexcept {
        return (static_cast<uint64_t>(dst_va) << 32u) |
               (static_cast<uint64_t>(w & 0xFFFFu) << 16u) |
               static_cast<uint64_t>(h & 0xFFFFu);
    }

    SDL_GPUTexture* ensure_efb_copy_tex(uint32_t dst_va, uint32_t w, uint32_t h) {
        const uint32_t cw = std::max<uint32_t>(1u, w);
        const uint32_t ch = std::max<uint32_t>(1u, h);
        const uint64_t key = make_efb_pool_key(dst_va, cw, ch);
        auto& entry = efb_pool_[key];
        if (entry.tex) {
            return entry.tex;
        }
        SDL_GPUTextureCreateInfo tci{};
        tci.type = SDL_GPU_TEXTURETYPE_2D;
        tci.format = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;
        tci.usage = SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER;
        tci.width = cw;
        tci.height = ch;
        tci.layer_count_or_depth = 1;
        tci.num_levels = 1;
        tci.sample_count = SDL_GPU_SAMPLECOUNT_1;
        entry.tex = SDL_CreateGPUTexture(device_, &tci);
        entry.w = cw;
        entry.h = ch;
        return entry.tex;
    }

    size_t prepare_frame_textures(const gx::FramePacket& frame, const gx::GxFifoProcessor& gx) {
        ++gpu_frame_tick_;
        // Byte-budget LRU eviction strictly BEFORE populating this frame's bindings (never evicts current frame)
        constexpr size_t kMaxGpuTexBytes = 64u * 1024u * 1024u;
        if (gpu_tex_bytes_ > kMaxGpuTexBytes || tex_cache_.size() > 4096u) {
            SDL_WaitForGPUIdle(device_);
            const size_t target_bytes = (kMaxGpuTexBytes * 3u) / 4u;
            std::vector<std::pair<uint64_t, gx::TextureKey>> lru;
            lru.reserve(tex_cache_.size());
            for (const auto& [k, entry] : tex_cache_) {
                lru.emplace_back(entry.last_used, k);
            }
            std::sort(lru.begin(), lru.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            for (const auto& [tick, k] : lru) {
                (void)tick;
                if (gpu_tex_bytes_ <= target_bytes && tex_cache_.size() <= 3072u) {
                    break;
                }
                if (auto it = tex_cache_.find(k); it != tex_cache_.end()) {
                    if (it->second.tex) SDL_ReleaseGPUTexture(device_, it->second.tex);
                    gpu_tex_bytes_ -= it->second.bytes;
                    tex_cache_.erase(it);
                }
            }
        }
        if (efb_pool_.size() > 64u) {
            SDL_WaitForGPUIdle(device_);
            for (auto& [k, entry] : efb_pool_) {
                if (entry.tex) SDL_ReleaseGPUTexture(device_, entry.tex);
            }
            efb_pool_.clear();
            efb_texs_.clear();
        }

        uploads_.clear();
        size_t total_tex_bytes = 0;

        draw_gpu_texs_.resize(frame.draws.size());
        efb_op_texs_.assign(frame.efb_copies.size(), nullptr);

        auto bind_draw_range = [&](size_t begin_i, size_t end_i) {
            for (size_t di = begin_i; di < end_i; ++di) {
                const auto& dc = frame.draws[di];
                draw_gpu_texs_[di].fill(dummy_tex_);
                for (int t = 0; t < 8; ++t) {
                    if (!dc.tex_bound[t]) continue;
                    const auto& key = dc.tex_keys[t];
                    const uint32_t dhash = dc.tex_data_hash[t];
                    // Prefer live GPU EFB copy target ONLY if it has already been produced in pass order
                    if (auto eit = efb_texs_.find(key.addr);
                        eit != efb_texs_.end() && eit->second.tex &&
                        eit->second.w == key.width && eit->second.h == key.height) {
                        draw_gpu_texs_[di][t] = eit->second.tex;
                        continue;
                    }
                    auto it = tex_cache_.find(key);
                    if (it != tex_cache_.end()) {
                        it->second.last_used = gpu_frame_tick_;
                        draw_gpu_texs_[di][t] = it->second.tex;
                        if (it->second.data_hash != dhash) {
                            if (const auto* cpu_tex = gx.get_or_decode_texture(key, dhash)) {
                                it->second.data_hash = dhash;
                                uploads_.push_back({key, it->second.tex, cpu_tex, cpu_tex->width, cpu_tex->height, cpu_tex->rgba8.size()});
                                total_tex_bytes += cpu_tex->rgba8.size();
                            }
                        }
                    } else if (const auto* cpu_tex = gx.get_or_decode_texture(key, dhash)) {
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
                            const size_t sz = cpu_tex->rgba8.size();
                            tex_cache_.emplace(key, CachedGpuTex{gt, dhash, sz, gpu_frame_tick_});
                            gpu_tex_bytes_ += sz;
                            draw_gpu_texs_[di][t] = gt;
                            uploads_.push_back({key, gt, cpu_tex, cpu_tex->width, cpu_tex->height, sz});
                            total_tex_bytes += sz;
                        }
                    }
                }
            }
        };

        // Interleave draw binding with EFB copy activation in exact pass order (mirrors software GxRenderer)
        size_t draw_cursor = 0u;
        for (size_t oi = 0; oi < frame.efb_copies.size(); ++oi) {
            const auto& op = frame.efb_copies[oi];
            const size_t seg_end = std::min<size_t>(op.draw_end, frame.draws.size());
            bind_draw_range(draw_cursor, seg_end);
            draw_cursor = seg_end;

            SDL_GPUTexture* target = ensure_efb_copy_tex(op.dst_va, op.dst_w, op.dst_h);
            efb_op_texs_[oi] = target;
            if (target) {
                efb_texs_[op.dst_va] = EfbTextureEntry{target, std::max<uint32_t>(1u, op.dst_w), std::max<uint32_t>(1u, op.dst_h)};
            }
        }
        if (draw_cursor < frame.draws.size()) {
            bind_draw_range(draw_cursor, frame.draws.size());
        }
        return total_tex_bytes;
    }

    bool upload_frame_resources(SDL_GPUCommandBuffer* cmd,
                                const gx::FramePacket& frame,
                                const gx::GxFifoProcessor& gx,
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
                std::memcpy(mapped + off, up.cpu_tex->rgba8.data(), up.bytes);
                off += up.bytes;
            }
            SDL_UnmapGPUTransferBuffer(device_, tex_xfer_);
            // Free redundant CPU RGBA8 copies now that pixels are staged for GPU upload
            for (const auto& up : uploads_) {
                gx.release_cpu_texture_pixels(up.key);
            }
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
                src.pixels_per_row = up.width;
                src.rows_per_layer = up.height;
                SDL_GPUTextureRegion dst{};
                dst.texture = up.gpu_tex;
                dst.w = up.width;
                dst.h = up.height;
                dst.d = 1;
                SDL_UploadToGPUTexture(copy, &src, &dst, false);
                off += static_cast<Uint32>(up.bytes);
            }
        }
        SDL_EndGPUCopyPass(copy);
        return true;
    }

    void record_draw_range(SDL_GPUCommandBuffer* cmd,
                           const gx::FramePacket& frame,
                           size_t draw_begin,
                           size_t draw_end,
                           size_t vtx_bytes,
                           bool clear_targets,
                           const float clear_col[4]) {
        SDL_GPUColorTargetInfo col_target{};
        col_target.texture = color_rt_;
        col_target.clear_color = {
            std::clamp(clear_col[0], 0.0f, 1.0f),
            std::clamp(clear_col[1], 0.0f, 1.0f),
            std::clamp(clear_col[2], 0.0f, 1.0f),
            std::clamp(clear_col[3], 0.0f, 1.0f),
        };
        col_target.load_op = clear_targets ? SDL_GPU_LOADOP_CLEAR : SDL_GPU_LOADOP_LOAD;
        col_target.store_op = SDL_GPU_STOREOP_STORE;

        SDL_GPUDepthStencilTargetInfo dep_target{};
        dep_target.texture = depth_rt_;
        dep_target.clear_depth = 1.0f;
        dep_target.load_op = clear_targets ? SDL_GPU_LOADOP_CLEAR : SDL_GPU_LOADOP_LOAD;
        dep_target.store_op = SDL_GPU_STOREOP_STORE;
        dep_target.stencil_load_op = SDL_GPU_LOADOP_DONT_CARE;
        dep_target.stencil_store_op = SDL_GPU_STOREOP_DONT_CARE;

        SDL_GPURenderPass* rp = SDL_BeginGPURenderPass(cmd, &col_target, 1, &dep_target);
        if (!rp) return;

        if (vtx_bytes > 0u && draw_begin < draw_end) {
            SDL_GPUBufferBinding vb{vtx_buf_, 0};
            SDL_BindGPUVertexBuffers(rp, 0, &vb, 1);

            SDL_GPUGraphicsPipeline* cur_pipe = nullptr;
            SDL_GPUViewport last_vp{};
            SDL_Rect last_sc{};
            bool has_vp = false;
            bool has_sc = false;
            const float sc = static_cast<float>(scale_);

            for (size_t di = draw_begin; di < draw_end; ++di) {
                const auto& dc = frame.draws[di];
                if (dc.vertex_count < 3u || dc.cull_mode == 3u) continue;
                if (dc.vp_w <= 0.0f || dc.vp_h <= 0.0f) continue;

                SDL_Rect sc_rect{};
                sc_rect.x = std::clamp(static_cast<int>(dc.scissor_x * scale_), 0, static_cast<int>(efb_w_));
                sc_rect.y = std::clamp(static_cast<int>(dc.scissor_y * scale_), 0, static_cast<int>(efb_h_));
                const int sx1 = std::clamp(static_cast<int>((dc.scissor_x + dc.scissor_w) * scale_), 0, static_cast<int>(efb_w_));
                const int sy1 = std::clamp(static_cast<int>((dc.scissor_y + dc.scissor_h) * scale_), 0, static_cast<int>(efb_h_));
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
                vp.min_depth = std::clamp(dc.vp_min_z, 0.0f, 1.0f);
                vp.max_depth = std::clamp(dc.vp_max_z, 0.0f, 1.0f);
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

                // Push full TEV + Swap Table + Fog uniform buffer
                GpuTevUniforms ubo{};
                ubo.header[0] = dc.num_tev_stages;
                ubo.header[1] = dc.alpha_cmp;
                ubo.header[2] = bound_mask;
                ubo.header[3] = static_cast<uint32_t>(dc.fog_type & 7u) | (dc.fog_ortho ? 8u : 0u);
                for (int st = 0; st < 4; ++st) {
                    ubo.swap_tables[st] = dc.swap_tables[st];
                }
                ubo.fog_params[0] = dc.fog_a;
                ubo.fog_params[1] = dc.fog_b_mag;
                ubo.fog_params[2] = dc.fog_b_scale;
                ubo.fog_params[3] = dc.fog_c;
                ubo.fog_color[0] = dc.fog_color[0];
                ubo.fog_color[1] = dc.fog_color[1];
                ubo.fog_color[2] = dc.fog_color[2];
                ubo.fog_color[3] = 0.0f;
                std::memcpy(ubo.tev_reg, dc.tev_reg, sizeof(ubo.tev_reg));
                std::memcpy(ubo.konst_reg, dc.konst_reg, sizeof(ubo.konst_reg));
                for (uint32_t s = 0; s < dc.num_tev_stages && s < 16u; ++s) {
                    const auto& stg = dc.tev_stages[s];
                    ubo.stages[s].a[0] = stg.color_env;
                    ubo.stages[s].a[1] = stg.alpha_env;
                    ubo.stages[s].a[2] = stg.tex_map;
                    ubo.stages[s].a[3] = stg.tex_coord;
                    ubo.stages[s].b[0] = stg.tex_enable ? 1u : 0u;
                    ubo.stages[s].b[1] = stg.ras_chan;
                    ubo.stages[s].b[2] = stg.kcolor_sel;
                    ubo.stages[s].b[3] = stg.kalpha_sel;
                }
                SDL_PushGPUFragmentUniformData(cmd, 0, &ubo, sizeof(ubo));

                SDL_DrawGPUPrimitives(rp, dc.vertex_count, 1, dc.first_vertex, 0);
            }
        }
        SDL_EndGPURenderPass(rp);
    }

    void record_render_passes(SDL_GPUCommandBuffer* cmd, const gx::FramePacket& frame, size_t vtx_bytes) {
        size_t draw_cursor = 0u;
        bool need_clear = true;
        float clear_col[4] = {
            frame.clear_color[0], frame.clear_color[1],
            frame.clear_color[2], frame.clear_color[3],
        };

        for (size_t oi = 0; oi < frame.efb_copies.size(); ++oi) {
            const auto& op = frame.efb_copies[oi];
            const size_t seg_end = std::min<size_t>(op.draw_end, frame.draws.size());
            record_draw_range(cmd, frame, draw_cursor, seg_end, vtx_bytes, need_clear, clear_col);
            draw_cursor = seg_end;

            SDL_GPUTexture* target_tex = (oi < efb_op_texs_.size()) ? efb_op_texs_[oi] : nullptr;
            if (target_tex) {
                if (op.is_depth_copy) {
                    // Do not pollute Z-buffer copy targets (e.g., Z16 DoF depth pass) with RGB color_rt_
                    SDL_GPUColorTargetInfo clr{};
                    clr.texture = target_tex;
                    clr.clear_color = {0.0f, 0.0f, 0.0f, 0.0f};
                    clr.load_op = SDL_GPU_LOADOP_CLEAR;
                    clr.store_op = SDL_GPU_STOREOP_STORE;
                    if (SDL_GPURenderPass* crp = SDL_BeginGPURenderPass(cmd, &clr, 1, nullptr)) {
                        SDL_EndGPURenderPass(crp);
                    }
                } else {
                    const Uint32 sx = std::min<Uint32>(op.src_x * scale_, efb_w_ - 1u);
                    const Uint32 sy = std::min<Uint32>(op.src_y * scale_, efb_h_ - 1u);
                    const Uint32 sw = std::min<Uint32>(std::max<Uint32>(1u, op.src_w * scale_), efb_w_ - sx);
                    const Uint32 sh = std::min<Uint32>(std::max<Uint32>(1u, op.src_h * scale_), efb_h_ - sy);
                    SDL_GPUBlitInfo blit{};
                    blit.source.texture = color_rt_;
                    blit.source.x = sx;
                    blit.source.y = sy;
                    blit.source.w = sw;
                    blit.source.h = sh;
                    blit.destination.texture = target_tex;
                    blit.destination.w = std::max<Uint32>(1u, op.dst_w);
                    blit.destination.h = std::max<Uint32>(1u, op.dst_h);
                    blit.load_op = SDL_GPU_LOADOP_DONT_CARE;
                    blit.filter = SDL_GPU_FILTER_LINEAR;
                    SDL_BlitGPUTexture(cmd, &blit);
                }
            }

            need_clear = op.clear_after;
            if (op.clear_after) {
                std::memcpy(clear_col, op.clear_color, sizeof(clear_col));
            }
        }

        // Final XFB pass (always runs if we haven't rendered yet, or if more draws remain, or if last EFB copy cleared)
        if (draw_cursor < frame.draws.size() || need_clear || frame.efb_copies.empty()) {
            record_draw_range(cmd, frame, draw_cursor, frame.draws.size(), vtx_bytes, need_clear, clear_col);
        }
    }

    void present_or_readback(SDL_GPUCommandBuffer* cmd,
                             const gx::FramePacket& frame,
                             std::vector<uint8_t>* readback_rgba) {
        const Uint32 src_x = std::min<Uint32>(frame.disp_src_x * scale_, efb_w_ - 1u);
        const Uint32 src_y = std::min<Uint32>(frame.disp_src_y * scale_, efb_h_ - 1u);
        const Uint32 src_w = std::min<Uint32>(std::max<Uint32>(1u, frame.disp_src_w * scale_), efb_w_ - src_x);
        const Uint32 src_h = std::min<Uint32>(std::max<Uint32>(1u, frame.disp_src_h * scale_), efb_h_ - src_y);

        if (window_) {
            SDL_GPUTexture* swap_tex = nullptr;
            Uint32 swap_w = 0, swap_h = 0;
            if (SDL_WaitAndAcquireGPUSwapchainTexture(cmd, window_, &swap_tex, &swap_w, &swap_h) &&
                swap_tex && swap_w > 0u && swap_h > 0u) {
                Uint32 dx = 0, dy = 0, dw = swap_w, dh = swap_h;
                const float target_aspect = widescreen_ ? (16.0f / 9.0f) : (4.0f / 3.0f);
                compute_aspect_blit_rect(swap_w, swap_h, target_aspect, dx, dy, dw, dh);

                SDL_GPUBlitInfo blit{};
                blit.source.texture = color_rt_;
                blit.source.x = src_x;
                blit.source.y = src_y;
                blit.source.w = src_w;
                blit.source.h = src_h;
                blit.destination.texture = swap_tex;
                blit.destination.x = dx;
                blit.destination.y = dy;
                blit.destination.w = dw;
                blit.destination.h = dh;
                blit.load_op = SDL_GPU_LOADOP_CLEAR;
                blit.clear_color = {0.0f, 0.0f, 0.0f, 1.0f};
                blit.filter = SDL_GPU_FILTER_LINEAR;
                SDL_BlitGPUTexture(cmd, &blit);
            }
        }

        if (readback_rgba) {
            const size_t fb_bytes = static_cast<size_t>(fb_w_) * fb_h_ * 4u;
            if (!readback_rt_) {
                SDL_GPUTextureCreateInfo rb_tci{};
                rb_tci.type = SDL_GPU_TEXTURETYPE_2D;
                rb_tci.format = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;
                rb_tci.usage = SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER;
                rb_tci.width = fb_w_;
                rb_tci.height = fb_h_;
                rb_tci.layer_count_or_depth = 1;
                rb_tci.num_levels = 1;
                rb_tci.sample_count = SDL_GPU_SAMPLECOUNT_1;
                readback_rt_ = SDL_CreateGPUTexture(device_, &rb_tci);
            }
            if (!readback_xfer_) {
                SDL_GPUTransferBufferCreateInfo rb_ci{};
                rb_ci.usage = SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD;
                rb_ci.size = static_cast<Uint32>(fb_bytes);
                readback_xfer_ = SDL_CreateGPUTransferBuffer(device_, &rb_ci);
            }
            if (readback_rt_ && readback_xfer_) {
                // Blit active GXCopyDisp EFB rect (e.g. 640x456) to 640x480 output matching Wii VI Y-scaling
                SDL_GPUBlitInfo rblit{};
                rblit.source.texture = color_rt_;
                rblit.source.x = src_x;
                rblit.source.y = src_y;
                rblit.source.w = src_w;
                rblit.source.h = src_h;
                rblit.destination.texture = readback_rt_;
                rblit.destination.w = fb_w_;
                rblit.destination.h = fb_h_;
                rblit.load_op = SDL_GPU_LOADOP_DONT_CARE;
                rblit.filter = SDL_GPU_FILTER_LINEAR;
                SDL_BlitGPUTexture(cmd, &rblit);

                if (SDL_GPUCopyPass* dl = SDL_BeginGPUCopyPass(cmd)) {
                    SDL_GPUTextureRegion src{};
                    src.texture = readback_rt_;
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
        const size_t new_cap = std::max<size_t>(bytes, std::max<size_t>(512u * 1024u, tex_xfer_cap_ * 2u));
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

        SDL_GPUVertexAttribute attrs[6] = {};
        attrs[0] = {0, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT4, 0};
        attrs[1] = {1, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT4, 16};
        attrs[2] = {2, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT4, 32};
        attrs[3] = {3, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT4, 48};
        attrs[4] = {4, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT4, 64};
        attrs[5] = {5, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT4, 80};

        SDL_GPUColorTargetDescription ctd{};
        ctd.format = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;
        ctd.blend_state.enable_blend = dc.blend_enable || dc.blend_subtract;
        if (dc.blend_subtract) {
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
        pci.vertex_input_state.num_vertex_attributes = 6;
        pci.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;
        pci.rasterizer_state.fill_mode = SDL_GPU_FILLMODE_FILL;
        pci.rasterizer_state.front_face = SDL_GPU_FRONTFACE_CLOCKWISE;
        if (dc.cull_mode == 1u) pci.rasterizer_state.cull_mode = SDL_GPU_CULLMODE_BACK;
        else if (dc.cull_mode == 2u) pci.rasterizer_state.cull_mode = SDL_GPU_CULLMODE_FRONT;
        else pci.rasterizer_state.cull_mode = SDL_GPU_CULLMODE_NONE;

        pci.depth_stencil_state.enable_depth_test = dc.depth_enable;
        pci.depth_stencil_state.enable_depth_write = dc.depth_enable && dc.depth_write;
        pci.depth_stencil_state.compare_op = map_gx_compare(dc.depth_func);

        pci.target_info.color_target_descriptions = &ctd;
        pci.target_info.num_color_targets = 1;
        pci.target_info.depth_stencil_format = depth_format_;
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
    uint32_t efb_w_ = 640;
    uint32_t efb_h_ = 528;
    uint32_t scale_ = 1;
    bool widescreen_ = false;
    SDL_GPUTextureFormat depth_format_ = SDL_GPU_TEXTUREFORMAT_D32_FLOAT;

    SDL_GPUShader* vs_ = nullptr;
    SDL_GPUShader* fs_ = nullptr;
    SDL_GPUTexture* color_rt_ = nullptr;
    SDL_GPUTexture* depth_rt_ = nullptr;
    SDL_GPUTexture* readback_rt_ = nullptr;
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
        gx::TextureKey key;
        SDL_GPUTexture* gpu_tex;
        const gx::DecodedTexture* cpu_tex;
        uint16_t width;
        uint16_t height;
        size_t bytes;
    };
    struct EfbTextureEntry {
        SDL_GPUTexture* tex = nullptr;
        uint32_t w = 0;
        uint32_t h = 0;
    };
    std::vector<PendingTex> uploads_;
    std::vector<std::array<SDL_GPUTexture*, 8>> draw_gpu_texs_;
    std::vector<SDL_GPUTexture*> efb_op_texs_;

    struct CachedGpuTex {
        SDL_GPUTexture* tex = nullptr;
        uint32_t data_hash = 0;
        size_t bytes = 0;
        uint64_t last_used = 0;
    };
    std::unordered_map<uint64_t, SDL_GPUGraphicsPipeline*> pipelines_;
    std::unordered_map<gx::TextureKey, CachedGpuTex, gx::TextureKeyHash> tex_cache_;
    size_t gpu_tex_bytes_ = 0;
    uint64_t gpu_frame_tick_ = 0;
    std::unordered_map<uint64_t, EfbTextureEntry> efb_pool_;
    std::unordered_map<uint32_t, EfbTextureEntry> efb_texs_;
};

} // namespace

std::unique_ptr<GpuBackend> create_sdl_gpu_backend() {
#if defined(__APPLE__) || defined(_WIN32) || defined(CR_HAS_SPIRV_SHADERS)
    return std::make_unique<SdlGpuBackend>();
#else
    return nullptr;
#endif
}

} // namespace cr
