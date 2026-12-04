#include "cr/renderer.hpp"
#include "cr/gpu_backend.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

#if defined(CR_PLATFORM_PS3) || defined(__lv2ppu__)
#include "cr/input_ps3.hpp"
#else
#include <thread>
#include <SDL3/SDL.h>
#endif

namespace cr {

namespace {

enum class TevFastPath : uint8_t {
    General = 0,
    PassColor,      // 1 stage: ce=0x08FFFA, ae=0x08FFD0 (no tex) -> rasc
    ModulateTex0,   // 1 stage: ce=0x08F8AF, ae=0x08F2F0 (tex0)   -> tex0 * rasc
    Nw4r2StageTex0, // 2 stage: s0=tex0*rasc, s1=konst + cprev*c1 (ce1=0x08F40E, ae1=0x08FF80)
};

inline float wrap_coord_fast(float c, uint8_t mode) noexcept {
    switch (mode & 3u) {
        case 0u: // CLAMP
            return std::clamp(c, 0.0f, 1.0f);
        case 1u: // REPEAT (1 instruction: frintm on ARM64, no fmod!)
            return c - std::floor(c);
        case 2u: { // MIRROR
            const float ac = std::fabs(c);
            const float r = ac - 2.0f * std::floor(ac * 0.5f);
            return (r > 1.0f) ? (2.0f - r) : r;
        }
        default:
            return std::clamp(c, 0.0f, 1.0f);
    }
}

inline void sample_tex_fast(const gx::DecodedTexture& tex, float u, float v,
                            uint8_t wrap_s, uint8_t wrap_t, float out[4]) noexcept {
    const int tw = static_cast<int>(tex.width);
    const int th = static_cast<int>(tex.height);
    if (tw <= 0 || th <= 0 || tex.rgba8.size() < static_cast<size_t>(tw) * static_cast<size_t>(th) * 4u) {
        out[0] = out[1] = out[2] = out[3] = 1.0f;
        return;
    }
    const float su = std::isfinite(u) ? u : 0.0f;
    const float sv = std::isfinite(v) ? v : 0.0f;
    const float wu = wrap_coord_fast(su, wrap_s);
    const float wv = wrap_coord_fast(sv, wrap_t);
    const float fx = wu * static_cast<float>(tw) - 0.5f;
    const float fy = wv * static_cast<float>(th) - 0.5f;
    const int fx_i = static_cast<int>(std::floor(fx));
    const int fy_i = static_cast<int>(std::floor(fy));
    const int x0 = ((wrap_s & 3u) == 1u) ? ((fx_i % tw + tw) % tw) : std::clamp(fx_i, 0, tw - 1);
    const int y0 = ((wrap_t & 3u) == 1u) ? ((fy_i % th + th) % th) : std::clamp(fy_i, 0, th - 1);
    const int x1 = ((wrap_s & 3u) == 1u) ? ((x0 + 1) % tw) : std::clamp(fx_i + 1, 0, tw - 1);
    const int y1 = ((wrap_t & 3u) == 1u) ? ((y0 + 1) % th) : std::clamp(fy_i + 1, 0, th - 1);
    const float tx = std::clamp(fx - static_cast<float>(fx_i), 0.0f, 1.0f);
    const float ty = std::clamp(fy - static_cast<float>(fy_i), 0.0f, 1.0f);
    const float w00 = (1.0f - tx) * (1.0f - ty) * (1.0f / 255.0f);
    const float w10 = tx * (1.0f - ty) * (1.0f / 255.0f);
    const float w01 = (1.0f - tx) * ty * (1.0f / 255.0f);
    const float w11 = tx * ty * (1.0f / 255.0f);

    const uint8_t* base = tex.rgba8.data();
    const uint8_t* p00 = base + (static_cast<size_t>(y0) * static_cast<size_t>(tw) + static_cast<size_t>(x0)) * 4u;
    const uint8_t* p10 = base + (static_cast<size_t>(y0) * static_cast<size_t>(tw) + static_cast<size_t>(x1)) * 4u;
    const uint8_t* p01 = base + (static_cast<size_t>(y1) * static_cast<size_t>(tw) + static_cast<size_t>(x0)) * 4u;
    const uint8_t* p11 = base + (static_cast<size_t>(y1) * static_cast<size_t>(tw) + static_cast<size_t>(x1)) * 4u;

    out[0] = p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11;
    out[1] = p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11;
    out[2] = p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11;
    out[3] = p00[3] * w00 + p10[3] * w10 + p01[3] * w01 + p11[3] * w11;
}

inline bool depth_pass(uint8_t func, float src, float dst) noexcept {
    // Quantize to 24-bit fixed-point depth (matching Wii GX EFB Z24 hardware)
    const uint32_t si = static_cast<uint32_t>(std::clamp(src, 0.0f, 1.0f) * 16777215.0f + 0.5f);
    const uint32_t di = static_cast<uint32_t>(std::clamp(dst, 0.0f, 1.0f) * 16777215.0f + 0.5f);
    switch (func & 7u) {
        case 0u: return false;
        case 1u: return si < di;
        case 2u: return si == di;
        case 3u: return si <= di;
        case 4u: return si > di;
        case 5u: return si != di;
        case 6u: return si >= di;
        case 7u: return true;
        default: return true;
    }
}

inline bool alpha_cmp_op(uint8_t op, uint8_t a, uint8_t ref) noexcept {
    switch (op & 7u) {
        case 0u: return false;
        case 1u: return a < ref;
        case 2u: return a == ref;
        case 3u: return a <= ref;
        case 4u: return a > ref;
        case 5u: return a != ref;
        case 6u: return a >= ref;
        case 7u: return true;
        default: return true;
    }
}

inline bool eval_alpha_test(uint32_t alpha_cmp, float alpha_f) noexcept {
    const uint8_t comp0 = static_cast<uint8_t>((alpha_cmp >> 16u) & 7u);
    const uint8_t comp1 = static_cast<uint8_t>((alpha_cmp >> 19u) & 7u);
    const uint8_t logic = static_cast<uint8_t>((alpha_cmp >> 22u) & 3u);
    const uint8_t a = static_cast<uint8_t>(std::clamp(alpha_f, 0.0f, 1.0f) * 255.0f + 0.5f);
    const uint8_t ref0 = static_cast<uint8_t>(alpha_cmp & 0xFFu);
    const uint8_t ref1 = static_cast<uint8_t>((alpha_cmp >> 8u) & 0xFFu);
    const bool r0 = alpha_cmp_op(comp0, a, ref0);
    const bool r1 = alpha_cmp_op(comp1, a, ref1);
    switch (logic) {
        case 0u: return r0 && r1;
        case 1u: return r0 || r1;
        case 2u: return r0 != r1;
        case 3u: return r0 == r1;
        default: return true;
    }
}

inline void get_konst_color(uint8_t sel, const float k[4][4], float out[3]) noexcept {
    if (sel <= 7u) {
        const float v = static_cast<float>(8u - sel) * (1.0f / 8.0f);
        out[0] = out[1] = out[2] = v;
    } else if (sel >= 12u && sel <= 15u) {
        const int idx = sel - 12;
        out[0] = k[idx][0]; out[1] = k[idx][1]; out[2] = k[idx][2];
    } else if (sel >= 16u && sel <= 31u) {
        const int comp = (sel - 16) >> 2;
        const int idx = (sel - 16) & 3;
        out[0] = out[1] = out[2] = k[idx][comp];
    } else {
        out[0] = out[1] = out[2] = 1.0f;
    }
}

inline float get_konst_alpha(uint8_t sel, const float k[4][4]) noexcept {
    if (sel <= 7u) {
        return static_cast<float>(8u - sel) * (1.0f / 8.0f);
    }
    if (sel >= 16u && sel <= 31u) {
        const int comp = (sel - 16) >> 2;
        const int idx = (sel - 16) & 3;
        return k[idx][comp];
    }
    return 1.0f;
}

inline void get_tev_color_in(uint8_t sel, const float reg[4][4], const float texc[4],
                             const float rasc[4], const float kc[3], float out[3]) noexcept {
    switch (sel & 0xFu) {
        case 0u:  out[0] = reg[0][0]; out[1] = reg[0][1]; out[2] = reg[0][2]; break;
        case 1u:  out[0] = out[1] = out[2] = reg[0][3]; break;
        case 2u:  out[0] = reg[1][0]; out[1] = reg[1][1]; out[2] = reg[1][2]; break;
        case 3u:  out[0] = out[1] = out[2] = reg[1][3]; break;
        case 4u:  out[0] = reg[2][0]; out[1] = reg[2][1]; out[2] = reg[2][2]; break;
        case 5u:  out[0] = out[1] = out[2] = reg[2][3]; break;
        case 6u:  out[0] = reg[3][0]; out[1] = reg[3][1]; out[2] = reg[3][2]; break;
        case 7u:  out[0] = out[1] = out[2] = reg[3][3]; break;
        case 8u:  out[0] = texc[0]; out[1] = texc[1]; out[2] = texc[2]; break;
        case 9u:  out[0] = out[1] = out[2] = texc[3]; break;
        case 10u: out[0] = rasc[0]; out[1] = rasc[1]; out[2] = rasc[2]; break;
        case 11u: out[0] = out[1] = out[2] = rasc[3]; break;
        case 12u: out[0] = out[1] = out[2] = 1.0f; break;
        case 13u: out[0] = out[1] = out[2] = 0.5f; break;
        case 14u: out[0] = kc[0]; out[1] = kc[1]; out[2] = kc[2]; break;
        case 15u: out[0] = out[1] = out[2] = 0.0f; break;
    }
}

inline float get_tev_alpha_in(uint8_t sel, const float reg[4][4], const float texc[4],
                              const float rasc[4], float ka) noexcept {
    switch (sel & 7u) {
        case 0u: return reg[0][3];
        case 1u: return reg[1][3];
        case 2u: return reg[2][3];
        case 3u: return reg[3][3];
        case 4u: return texc[3];
        case 5u: return rasc[3];
        case 6u: return ka;
        case 7u: return 0.0f;
        default: return 0.0f;
    }
}

inline void blend_factor_rgb(uint8_t f, bool is_src, const float s[4], const float d[4], float out[3]) noexcept {
    switch (f & 7u) {
        case 0u: out[0] = out[1] = out[2] = 0.0f; break;
        case 1u: out[0] = out[1] = out[2] = 1.0f; break;
        case 2u: {
            const float* c = is_src ? d : s;
            out[0] = c[0]; out[1] = c[1]; out[2] = c[2];
            break;
        }
        case 3u: {
            const float* c = is_src ? d : s;
            out[0] = 1.0f - c[0]; out[1] = 1.0f - c[1]; out[2] = 1.0f - c[2];
            break;
        }
        case 4u: out[0] = out[1] = out[2] = s[3]; break;
        case 5u: out[0] = out[1] = out[2] = 1.0f - s[3]; break;
        case 6u: out[0] = out[1] = out[2] = d[3]; break;
        case 7u: out[0] = out[1] = out[2] = 1.0f - d[3]; break;
    }
}

inline void apply_swap_sw(const float in[4], uint8_t sw, float out[4]) noexcept {
    if (sw == 0xE4u) {
        out[0] = in[0]; out[1] = in[1]; out[2] = in[2]; out[3] = in[3];
        return;
    }
    out[0] = in[sw & 3u];
    out[1] = in[(sw >> 2u) & 3u];
    out[2] = in[(sw >> 4u) & 3u];
    out[3] = in[(sw >> 6u) & 3u];
}

inline void eval_tev_general(const gx::DrawCall& dc,
                             const gx::DecodedTexture* const texs[8],
                             const gx::DrawVertex& v0,
                             const gx::DrawVertex& v1,
                             const gx::DrawVertex& v2,
                             float w0, float w1, float w2,
                             float invw0, float invw1, float invw2,
                             float w_corr,
                             const float rasc[4],
                             float out[4]) noexcept {
    static constexpr float kBiasTable[4] = {0.0f, 0.5f, -0.5f, 0.0f};
    static constexpr float kScaleTable[4] = {1.0f, 2.0f, 4.0f, 0.5f};

    float reg[4][4];
    std::memcpy(reg, dc.tev_reg, sizeof(reg));

    for (uint8_t s = 0; s < dc.num_tev_stages; ++s) {
        const auto& stg = dc.tev_stages[s];
        float texc[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        if (stg.tex_enable && texs[stg.tex_map]) {
            const uint8_t tc = stg.tex_coord & 7u;
            const float u = (w0 * v0.u[tc] * invw0 + w1 * v1.u[tc] * invw1 + w2 * v2.u[tc] * invw2) * w_corr;
            const float v = (w0 * v0.v[tc] * invw0 + w1 * v1.v[tc] * invw1 + w2 * v2.v[tc] * invw2) * w_corr;
            float raw_tex[4];
            sample_tex_fast(*texs[stg.tex_map], u, v, dc.tex_wrap_s[stg.tex_map], dc.tex_wrap_t[stg.tex_map], raw_tex);
            apply_swap_sw(raw_tex, dc.swap_tables[stg.tex_swap & 3u], texc);
        }
        float ras_buf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (stg.ras_chan != 7u) {
            apply_swap_sw(rasc, dc.swap_tables[stg.ras_swap & 3u], ras_buf);
        }
        const float* ras_in = ras_buf;

        float kc[3];
        get_konst_color(stg.kcolor_sel, dc.konst_reg, kc);
        const float ka = get_konst_alpha(stg.kalpha_sel, dc.konst_reg);

        const uint32_t ce = stg.color_env;
        float ca[3], cb[3], cc[3], cd[3];
        get_tev_color_in(static_cast<uint8_t>((ce >> 12u) & 0xFu), reg, texc, ras_in, kc, ca);
        get_tev_color_in(static_cast<uint8_t>((ce >> 8u) & 0xFu), reg, texc, ras_in, kc, cb);
        get_tev_color_in(static_cast<uint8_t>((ce >> 4u) & 0xFu), reg, texc, ras_in, kc, cc);
        get_tev_color_in(static_cast<uint8_t>((ce >> 0u) & 0xFu), reg, texc, ras_in, kc, cd);
        const uint32_t cbias = (ce >> 16u) & 3u;
        const bool csub = ((ce >> 18u) & 1u) != 0u;
        const bool cclamp = ((ce >> 19u) & 1u) != 0u;
        const uint32_t cscale_bits = (ce >> 20u) & 3u;
        const uint32_t cdest = (ce >> 22u) & 3u;

        const uint32_t ae = stg.alpha_env;
        const float aa = get_tev_alpha_in(static_cast<uint8_t>((ae >> 13u) & 7u), reg, texc, ras_in, ka);
        const float ab = get_tev_alpha_in(static_cast<uint8_t>((ae >> 10u) & 7u), reg, texc, ras_in, ka);
        const float ac = get_tev_alpha_in(static_cast<uint8_t>((ae >> 7u) & 7u), reg, texc, ras_in, ka);
        const float ad = get_tev_alpha_in(static_cast<uint8_t>((ae >> 4u) & 7u), reg, texc, ras_in, ka);
        const uint32_t abias = (ae >> 16u) & 3u;
        const bool asub = ((ae >> 18u) & 1u) != 0u;
        const bool aclamp = ((ae >> 19u) & 1u) != 0u;
        const uint32_t ascale_bits = (ae >> 20u) & 3u;
        const uint32_t adest = (ae >> 22u) & 3u;

        float out_rgb[3];
        if (cbias == 3u) {
            const uint32_t ia[3] = {
                static_cast<uint32_t>(std::clamp(ca[0], 0.0f, 1.0f) * 255.0f + 0.5f),
                static_cast<uint32_t>(std::clamp(ca[1], 0.0f, 1.0f) * 255.0f + 0.5f),
                static_cast<uint32_t>(std::clamp(ca[2], 0.0f, 1.0f) * 255.0f + 0.5f),
            };
            const uint32_t ib[3] = {
                static_cast<uint32_t>(std::clamp(cb[0], 0.0f, 1.0f) * 255.0f + 0.5f),
                static_cast<uint32_t>(std::clamp(cb[1], 0.0f, 1.0f) * 255.0f + 0.5f),
                static_cast<uint32_t>(std::clamp(cb[2], 0.0f, 1.0f) * 255.0f + 0.5f),
            };
            if (cscale_bits == 3u) {
                for (int ch = 0; ch < 3; ++ch) {
                    const bool cmp = csub ? (ia[ch] == ib[ch]) : (ia[ch] > ib[ch]);
                    out_rgb[ch] = cd[ch] + (cmp ? cc[ch] : 0.0f);
                }
            } else {
                uint32_t va = ia[0], vb = ib[0];
                if (cscale_bits == 1u) { va |= (ia[1] << 8u); vb |= (ib[1] << 8u); }
                else if (cscale_bits == 2u) { va |= (ia[1] << 8u) | (ia[2] << 16u); vb |= (ib[1] << 8u) | (ib[2] << 16u); }
                const bool cmp = csub ? (va == vb) : (va > vb);
                for (int ch = 0; ch < 3; ++ch) {
                    out_rgb[ch] = cd[ch] + (cmp ? cc[ch] : 0.0f);
                }
            }
            if (cclamp) {
                for (int ch = 0; ch < 3; ++ch) out_rgb[ch] = std::clamp(out_rgb[ch], 0.0f, 1.0f);
            }
        } else {
            const float cscale = kScaleTable[cscale_bits];
            for (int ch = 0; ch < 3; ++ch) {
                const float mixv = (1.0f - cc[ch]) * ca[ch] + cc[ch] * cb[ch];
                float res = (cd[ch] + (csub ? -mixv : mixv) + kBiasTable[cbias]) * cscale;
                if (cclamp) res = std::clamp(res, 0.0f, 1.0f);
                out_rgb[ch] = res;
            }
        }

        float out_a;
        if (abias == 3u) {
            uint32_t va = 0u, vb = 0u;
            if (ascale_bits == 3u) {
                va = static_cast<uint32_t>(std::clamp(aa, 0.0f, 1.0f) * 255.0f + 0.5f);
                vb = static_cast<uint32_t>(std::clamp(ab, 0.0f, 1.0f) * 255.0f + 0.5f);
            } else {
                const uint32_t ia0 = static_cast<uint32_t>(std::clamp(ca[0], 0.0f, 1.0f) * 255.0f + 0.5f);
                const uint32_t ib0 = static_cast<uint32_t>(std::clamp(cb[0], 0.0f, 1.0f) * 255.0f + 0.5f);
                const uint32_t ia1 = static_cast<uint32_t>(std::clamp(ca[1], 0.0f, 1.0f) * 255.0f + 0.5f);
                const uint32_t ib1 = static_cast<uint32_t>(std::clamp(cb[1], 0.0f, 1.0f) * 255.0f + 0.5f);
                const uint32_t ia2 = static_cast<uint32_t>(std::clamp(ca[2], 0.0f, 1.0f) * 255.0f + 0.5f);
                const uint32_t ib2 = static_cast<uint32_t>(std::clamp(cb[2], 0.0f, 1.0f) * 255.0f + 0.5f);
                va = ia0; vb = ib0;
                if (ascale_bits == 1u) { va |= (ia1 << 8u); vb |= (ib1 << 8u); }
                else if (ascale_bits == 2u) { va |= (ia1 << 8u) | (ia2 << 16u); vb |= (ib1 << 8u) | (ib2 << 16u); }
            }
            const bool cmp = asub ? (va == vb) : (va > vb);
            out_a = ad + (cmp ? ac : 0.0f);
        } else {
            const float amix = (1.0f - ac) * aa + ac * ab;
            out_a = (ad + (asub ? -amix : amix) + kBiasTable[abias]) * kScaleTable[ascale_bits];
        }
        if (aclamp) out_a = std::clamp(out_a, 0.0f, 1.0f);

        reg[cdest][0] = out_rgb[0];
        reg[cdest][1] = out_rgb[1];
        reg[cdest][2] = out_rgb[2];
        reg[adest][3] = out_a;
    }

    out[0] = std::clamp(reg[0][0], 0.0f, 1.0f);
    out[1] = std::clamp(reg[0][1], 0.0f, 1.0f);
    out[2] = std::clamp(reg[0][2], 0.0f, 1.0f);
    out[3] = std::clamp(reg[0][3], 0.0f, 1.0f);
}

inline void blend_pixel(const gx::DrawCall& dc, bool fast_src_alpha_blend,
                        const float src[4], uint8_t* dst_px) noexcept {
    if (dc.color_update) {
        if (fast_src_alpha_blend) {
            const float sa = src[3];
            const float ia = 1.0f - sa;
            dst_px[0] = static_cast<uint8_t>(std::clamp(src[0] * sa + (dst_px[0] * (1.0f / 255.0f)) * ia, 0.0f, 1.0f) * 255.0f + 0.5f);
            dst_px[1] = static_cast<uint8_t>(std::clamp(src[1] * sa + (dst_px[1] * (1.0f / 255.0f)) * ia, 0.0f, 1.0f) * 255.0f + 0.5f);
            dst_px[2] = static_cast<uint8_t>(std::clamp(src[2] * sa + (dst_px[2] * (1.0f / 255.0f)) * ia, 0.0f, 1.0f) * 255.0f + 0.5f);
        } else if (dc.blend_subtract) {
            for (int c = 0; c < 3; ++c) {
                const float res = dst_px[c] * (1.0f / 255.0f) - src[c];
                dst_px[c] = static_cast<uint8_t>(std::clamp(res, 0.0f, 1.0f) * 255.0f + 0.5f);
            }
        } else if (dc.blend_enable) {
            const float dst[4] = {dst_px[0] * (1.0f / 255.0f), dst_px[1] * (1.0f / 255.0f),
                                  dst_px[2] * (1.0f / 255.0f), dst_px[3] * (1.0f / 255.0f)};
            float sf[3], df[3];
            blend_factor_rgb(dc.src_factor, true, src, dst, sf);
            blend_factor_rgb(dc.dst_factor, false, src, dst, df);
            for (int c = 0; c < 3; ++c) {
                dst_px[c] = static_cast<uint8_t>(std::clamp(src[c] * sf[c] + dst[c] * df[c], 0.0f, 1.0f) * 255.0f + 0.5f);
            }
        } else {
            dst_px[0] = static_cast<uint8_t>(std::clamp(src[0], 0.0f, 1.0f) * 255.0f + 0.5f);
            dst_px[1] = static_cast<uint8_t>(std::clamp(src[1], 0.0f, 1.0f) * 255.0f + 0.5f);
            dst_px[2] = static_cast<uint8_t>(std::clamp(src[2], 0.0f, 1.0f) * 255.0f + 0.5f);
        }
    }
    if (dc.alpha_update) {
        dst_px[3] = static_cast<uint8_t>(std::clamp(src[3], 0.0f, 1.0f) * 255.0f + 0.5f);
    }
}

inline void apply_gx_fog(const gx::DrawCall& dc, float z_hw, float src[4]) noexcept {
    if (dc.fog_type == 0u) return;
    const float zc = std::clamp(z_hw, 0.0f, 1.0f);
    float ze = 0.0f;
    if (dc.fog_ortho) {
        ze = dc.fog_a * zc;
    } else {
        const float denom = dc.fog_b_mag - zc * dc.fog_b_scale;
        ze = (std::fabs(denom) > 1e-6f) ? (dc.fog_a / denom) : 1.0f;
    }
    const float t = std::clamp(ze - dc.fog_c, 0.0f, 1.0f);
    float f = 0.0f;
    switch (dc.fog_type) {
        case 2u: f = t; break;
        case 4u: f = 1.0f - std::pow(2.0f, -8.0f * t); break;
        case 5u: f = 1.0f - std::pow(2.0f, -8.0f * t * t); break;
        case 6u: { const float it = 1.0f - t; f = std::pow(2.0f, -8.0f * it); break; }
        case 7u: { const float it = 1.0f - t; f = std::pow(2.0f, -8.0f * it * it); break; }
        default: return;
    }
    f = std::clamp(f, 0.0f, 1.0f);
    const float inv_f = 1.0f - f;
    src[0] = src[0] * inv_f + dc.fog_color[0] * f;
    src[1] = src[1] * inv_f + dc.fog_color[1] * f;
    src[2] = src[2] * inv_f + dc.fog_color[2] * f;
}

inline void compute_present_rect(float win_w, float win_h, float target_aspect,
                                 float& out_x, float& out_y, float& out_w, float& out_h) noexcept {
    const float safe_w = std::max(1.0f, win_w);
    const float safe_h = std::max(1.0f, win_h);
    const float win_aspect = safe_w / safe_h;
    if (win_aspect > target_aspect) {
        out_h = safe_h;
        out_w = std::min(safe_w, safe_h * target_aspect);
        out_x = (safe_w - out_w) * 0.5f;
        out_y = 0.0f;
    } else {
        out_w = safe_w;
        out_h = std::min(safe_h, safe_w / target_aspect);
        out_x = 0.0f;
        out_y = (safe_h - out_h) * 0.5f;
    }
}

inline void resample_rgba_rect_bilinear(const std::vector<uint8_t>& src,
                                        uint32_t src_w, uint32_t src_h,
                                        uint32_t sx, uint32_t sy, uint32_t sw, uint32_t sh,
                                        uint32_t dst_w, uint32_t dst_h,
                                        std::vector<uint8_t>& dst) {
    dst.resize(static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h) * 4u);
    const float scale_x = static_cast<float>(sw) / static_cast<float>(dst_w);
    const float scale_y = static_cast<float>(sh) / static_cast<float>(dst_h);
    const int max_x = std::min(static_cast<int>(src_w) - 1, static_cast<int>(sx + sw) - 1);
    const int max_y = std::min(static_cast<int>(src_h) - 1, static_cast<int>(sy + sh) - 1);
    const int min_x = static_cast<int>(sx);
    const int min_y = static_cast<int>(sy);

    for (uint32_t y = 0; y < dst_h; ++y) {
        const float fy = static_cast<float>(sy) + (static_cast<float>(y) + 0.5f) * scale_y - 0.5f;
        const int fy_i = static_cast<int>(std::floor(fy));
        const int iy0 = std::clamp(fy_i, min_y, max_y);
        const int iy1 = std::clamp(fy_i + 1, min_y, max_y);
        const float ty = std::clamp(fy - static_cast<float>(fy_i), 0.0f, 1.0f);
        const float ity = 1.0f - ty;
        const uint8_t* row0 = src.data() + static_cast<size_t>(iy0) * src_w * 4u;
        const uint8_t* row1 = src.data() + static_cast<size_t>(iy1) * src_w * 4u;
        uint8_t* out_row = dst.data() + static_cast<size_t>(y) * dst_w * 4u;

        for (uint32_t x = 0; x < dst_w; ++x) {
            const float fx = static_cast<float>(sx) + (static_cast<float>(x) + 0.5f) * scale_x - 0.5f;
            const int fx_i = static_cast<int>(std::floor(fx));
            const int ix0 = std::clamp(fx_i, min_x, max_x);
            const int ix1 = std::clamp(fx_i + 1, min_x, max_x);
            const float tx = std::clamp(fx - static_cast<float>(fx_i), 0.0f, 1.0f);
            const float itx = 1.0f - tx;
            const float w00 = itx * ity;
            const float w10 = tx * ity;
            const float w01 = itx * ty;
            const float w11 = tx * ty;
            const uint8_t* p00 = row0 + static_cast<size_t>(ix0) * 4u;
            const uint8_t* p10 = row0 + static_cast<size_t>(ix1) * 4u;
            const uint8_t* p01 = row1 + static_cast<size_t>(ix0) * 4u;
            const uint8_t* p11 = row1 + static_cast<size_t>(ix1) * 4u;
            uint8_t* o = out_row + static_cast<size_t>(x) * 4u;
            for (int c = 0; c < 4; ++c) {
                const float v = p00[c] * w00 + p10[c] * w10 + p01[c] * w01 + p11[c] * w11;
                o[c] = static_cast<uint8_t>(std::clamp(v + 0.5f, 0.0f, 255.0f));
            }
        }
    }
}

inline bool write_rgba_ppm(const std::string& path,
                           const std::vector<uint8_t>& rgba,
                           uint32_t fb_w, uint32_t fb_h) {
    const size_t expected = static_cast<size_t>(fb_w) * static_cast<size_t>(fb_h) * 4u;
    if (fb_w == 0u || fb_h == 0u || rgba.size() < expected) {
        return false;
    }
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) {
        return false;
    }
    ofs << "P6\n" << fb_w << " " << fb_h << "\n255\n";
    std::vector<uint8_t> row(static_cast<size_t>(fb_w) * 3u);
    for (uint32_t y = 0; y < fb_h; ++y) {
        const uint8_t* src = rgba.data() + static_cast<size_t>(y) * fb_w * 4u;
        for (uint32_t x = 0; x < fb_w; ++x) {
            row[x * 3u + 0u] = src[x * 4u + 0u];
            row[x * 3u + 1u] = src[x * 4u + 1u];
            row[x * 3u + 2u] = src[x * 4u + 2u];
        }
        ofs.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(row.size()));
    }
    return static_cast<bool>(ofs);
}

inline gx::DrawVertex lerp_vertex(const gx::DrawVertex& a, const gx::DrawVertex& b, float t) noexcept {
    gx::DrawVertex o;
    o.x = a.x + (b.x - a.x) * t;
    o.y = a.y + (b.y - a.y) * t;
    o.z = a.z + (b.z - a.z) * t;
    o.w = a.w + (b.w - a.w) * t;
    o.r = a.r + (b.r - a.r) * t;
    o.g = a.g + (b.g - a.g) * t;
    o.b = a.b + (b.b - a.b) * t;
    o.a = a.a + (b.a - a.a) * t;
    for (int k = 0; k < 8; ++k) {
        o.u[k] = a.u[k] + (b.u[k] - a.u[k]) * t;
        o.v[k] = a.v[k] + (b.v[k] - a.v[k]) * t;
    }
    return o;
}

inline int clip_tri_near(const gx::DrawVertex& v0, const gx::DrawVertex& v1, const gx::DrawVertex& v2,
                         gx::DrawVertex out[6]) noexcept {
    // Match GPU clip-space near plane: gl_Position.z = w + z >= 0 (with w >= 1e-6 to avoid division by 0)
    constexpr float kMinW = 1e-6f;
    auto clip_poly = [](const gx::DrawVertex* in, int in_n, gx::DrawVertex* dst, auto dist_fn) -> int {
        int n = 0;
        for (int i = 0; i < in_n; ++i) {
            const auto& a = in[i];
            const auto& b = in[(i + 1) % in_n];
            const float da = dist_fn(a);
            const float db = dist_fn(b);
            const bool a_in = (da >= 0.0f);
            const bool b_in = (db >= 0.0f);
            if (a_in) {
                dst[n++] = a;
            }
            if (a_in != b_in) {
                const float denom = da - db;
                const float t = (std::fabs(denom) > 1e-9f) ? (da / denom) : 0.0f;
                dst[n++] = lerp_vertex(a, b, std::clamp(t, 0.0f, 1.0f));
            }
        }
        return n;
    };

    const gx::DrawVertex tri[3] = {v0, v1, v2};
    gx::DrawVertex tmp[5];
    const int n1 = clip_poly(tri, 3, tmp, [](const gx::DrawVertex& v) { return v.w - kMinW; });
    if (n1 < 3) return 0;
    gx::DrawVertex poly[6];
    const int n2 = clip_poly(tmp, n1, poly, [](const gx::DrawVertex& v) { return v.w + v.z; });
    if (n2 < 3) return 0;

    int tris = 0;
    const int max_tris = std::min(n2 - 2, 3);
    for (int i = 0; i < max_tris; ++i) {
        out[i * 3 + 0] = poly[0];
        out[i * 3 + 1] = poly[i + 1];
        out[i * 3 + 2] = poly[i + 2];
        ++tris;
    }
    return tris;
}

inline TevFastPath classify_tev(const gx::DrawCall& dc, const gx::DecodedTexture* const texs[8]) noexcept {
    if (dc.swap_tables[0] != 0xE4u) {
        return TevFastPath::General;
    }
    const auto& s0 = dc.tev_stages[0];
    if (dc.num_tev_stages == 1u) {
        if (!s0.tex_enable && s0.color_env == gx::kTevColorPassRas && s0.alpha_env == gx::kTevAlphaPassRas && s0.ras_chan != 7u) {
            return TevFastPath::PassColor;
        }
        if (s0.tex_enable && texs[s0.tex_map] && s0.color_env == gx::kTevColorModTexRas && s0.alpha_env == gx::kTevAlphaModTexRas && s0.ras_chan != 7u) {
            return TevFastPath::ModulateTex0;
        }
    } else if (dc.num_tev_stages == 2u) {
        const auto& s1 = dc.tev_stages[1];
        if (s0.tex_enable && texs[s0.tex_map] &&
            s0.color_env == gx::kTevColorModTexRas && s0.alpha_env == gx::kTevAlphaModTexRas && s0.ras_chan != 7u &&
            !s1.tex_enable && s1.color_env == gx::kTevColorNw4rKonstC1 && s1.alpha_env == gx::kTevAlphaNw4rPassPrev) {
            return TevFastPath::Nw4r2StageTex0;
        }
    }
    return TevFastPath::General;
}

} // namespace

GxRenderer::GxRenderer() = default;

GxRenderer::~GxRenderer() {
    shutdown();
}

void GxRenderer::start_worker_pool(uint32_t num_threads) {
#if defined(CR_PLATFORM_PS3) || defined(__lv2ppu__)
    (void)num_threads;
#else
    stop_worker_pool();
    if (num_threads <= 1u) return;
    pool_stop_ = false;
    pool_gen_ = 0;
    pool_active_ = 0;
    const uint32_t workers = num_threads - 1u;
    const int rows_per_band = static_cast<int>((efb_h_ + num_threads - 1u) / num_threads);
    pool_threads_.reserve(workers);
    for (uint32_t tid = 1u; tid < num_threads; ++tid) {
        const int y0 = static_cast<int>(tid) * rows_per_band;
        const int y1 = std::min(static_cast<int>(efb_h_), y0 + rows_per_band);
        pool_threads_.emplace_back([this, y0, y1]() {
            uint64_t seen_gen = 0;
            for (;;) {
                {
                    std::unique_lock<std::mutex> lk(pool_mtx_);
                    pool_cv_.wait(lk, [&]() { return pool_stop_ || pool_gen_ != seen_gen; });
                    if (pool_stop_) return;
                    seen_gen = pool_gen_;
                }
                if (y0 < y1) {
                    render_software_band(y0, y1);
                }
                {
                    std::lock_guard<std::mutex> lk(pool_mtx_);
                    if (--pool_active_ == 0u) {
                        pool_done_cv_.notify_one();
                    }
                }
            }
        });
    }
#endif
}

void GxRenderer::stop_worker_pool() {
#if !defined(CR_PLATFORM_PS3) && !defined(__lv2ppu__)
    if (pool_threads_.empty()) return;
    {
        std::lock_guard<std::mutex> lk(pool_mtx_);
        pool_stop_ = true;
    }
    pool_cv_.notify_all();
    for (auto& t : pool_threads_) {
        if (t.joinable()) t.join();
    }
    pool_threads_.clear();
#endif
}

bool GxRenderer::init(const RendererConfig& cfg, std::string& error_out) {
    shutdown();
    cfg_ = cfg;
    const uint32_t scale = std::clamp(cfg_.render_scale, 1u, 4u);
    cfg_.render_scale = scale;
    fb_w_ = 640u * scale;
    fb_h_ = 480u * scale;
    efb_w_ = 640u * scale;
    efb_h_ = 528u * scale;

#if defined(CR_PLATFORM_PS3) || defined(__lv2ppu__)
    if (!cfg_.headless) {
        ps3_input_ = std::make_unique<Ps3Input>();
        ps3_input_->init();
    }
    if (cfg_.use_gpu) {
        if (auto candidate = create_rsx_gpu_backend()) {
            std::string gerr;
            if (candidate->init(nullptr, fb_w_, fb_h_, scale, cfg_.widescreen, gerr)) {
                gpu_ = std::move(candidate);
                initialized_ = true;
                return true;
            }
            std::fprintf(stderr, "[GxRenderer] RSX init failed (%s), falling back to software rasterizer\n", gerr.c_str());
        }
    }
    color_buf_.assign(static_cast<size_t>(fb_w_) * fb_h_ * 4u, 0);
    sw_color_buf_.assign(static_cast<size_t>(efb_w_) * efb_h_ * 4u, 0);
    depth_buf_.assign(static_cast<size_t>(efb_w_) * efb_h_, 1.0f);
    std::printf("[GxRenderer] PS3 software fallback initialized (%ux%u, scale=%ux)\n", fb_w_, fb_h_, scale);
    initialized_ = true;
    return true;
#else
    if (!cfg_.headless) {
        if (!SDL_Init(SDL_INIT_VIDEO | SDL_INIT_GAMEPAD)) {
            error_out = std::string("SDL_Init(VIDEO|GAMEPAD) failed: ") + SDL_GetError();
            return false;
        }
        sdl_video_inited_ = true;
        window_ = SDL_CreateWindow("Captain Rainbow (Native PC Recompilation)",
                                   cfg_.window_width, cfg_.window_height,
                                   SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY);
        if (!window_) {
            error_out = std::string("SDL_CreateWindow failed: ") + SDL_GetError();
            shutdown();
            return false;
        }
        int gp_count = 0;
        if (SDL_JoystickID* ids = SDL_GetGamepads(&gp_count)) {
            if (gp_count > 0) {
                gamepad_ = SDL_OpenGamepad(ids[0]);
                if (gamepad_) {
                    std::printf("[GxRenderer] Opened gamepad: %s\n", SDL_GetGamepadName(gamepad_));
                }
            }
            SDL_free(ids);
        }
    }

    // Prefer hardware SDL3 GPU backend (Metal on macOS) when enabled
    if (cfg_.use_gpu) {
        if (auto candidate = create_sdl_gpu_backend()) {
            std::string gerr;
            const bool had_video = SDL_WasInit(SDL_INIT_VIDEO) != 0;
            if (candidate->init(window_, fb_w_, fb_h_, scale, cfg_.widescreen, gerr)) {
                if (!had_video && SDL_WasInit(SDL_INIT_VIDEO)) {
                    sdl_video_inited_ = true;
                }
                gpu_ = std::move(candidate);
                initialized_ = true;
                return true;
            }
            if (!had_video && SDL_WasInit(SDL_INIT_VIDEO)) {
                sdl_video_inited_ = true;
            }
            std::fprintf(stderr, "[GxRenderer] GPU init failed (%s), falling back to software rasterizer\n", gerr.c_str());
        }
    }

    // Software multi-threaded rasterizer fallback (full 640x528 Wii EFB * scale so 512x512 copies never clip)
    color_buf_.assign(static_cast<size_t>(fb_w_) * fb_h_ * 4u, 0);
    sw_color_buf_.assign(static_cast<size_t>(efb_w_) * efb_h_ * 4u, 0);
    depth_buf_.assign(static_cast<size_t>(efb_w_) * efb_h_, 1.0f);
    const uint32_t hw_threads = std::clamp(std::thread::hardware_concurrency(), 1u, 8u);
    start_worker_pool(hw_threads);

    if (!cfg_.headless && window_) {
        sdl_renderer_ = SDL_CreateRenderer(window_, nullptr);
        if (!sdl_renderer_) {
            error_out = std::string("SDL_CreateRenderer failed: ") + SDL_GetError();
            shutdown();
            return false;
        }
        SDL_SetRenderVSync(sdl_renderer_, 1);
        sdl_texture_ = SDL_CreateTexture(sdl_renderer_, SDL_PIXELFORMAT_RGBA32,
                                         SDL_TEXTUREACCESS_STREAMING,
                                         static_cast<int>(efb_w_), static_cast<int>(efb_h_));
        if (!sdl_texture_) {
            error_out = std::string("SDL_CreateTexture failed: ") + SDL_GetError();
            shutdown();
            return false;
        }
        // Wii GX EFB often clears alpha to 0 and disables alpha writes (GXSetAlphaUpdate(GX_FALSE)).
        // SDL3 defaults RGBA32 textures to SDL_BLENDMODE_BLEND, which would blend alpha=0 pixels
        // onto the black clear color and display a black screen unless blending is disabled.
        SDL_SetTextureBlendMode(sdl_texture_, SDL_BLENDMODE_NONE);
        SDL_SetTextureScaleMode(sdl_texture_, SDL_SCALEMODE_LINEAR);
        std::printf("[GxRenderer] SDL3 software fallback initialized (driver=%s, %ux%u, scale=%ux, threads=%u)\n",
                    SDL_GetRendererName(sdl_renderer_), fb_w_, fb_h_, scale, hw_threads);
    } else {
        std::printf("[GxRenderer] Headless software framebuffer initialized (%ux%u, scale=%ux, threads=%u)\n",
                    fb_w_, fb_h_, scale, hw_threads);
    }

    initialized_ = true;
    return true;
#endif
}

void GxRenderer::shutdown() {
    stop_worker_pool();
    sw_efb_texs_.clear();
    if (gpu_) {
        gpu_->shutdown();
        gpu_.reset();
    }
#if defined(CR_PLATFORM_PS3) || defined(__lv2ppu__)
    if (ps3_input_) {
        ps3_input_->shutdown();
        ps3_input_.reset();
    }
#else
    if (gamepad_) {
        SDL_CloseGamepad(gamepad_);
        gamepad_ = nullptr;
    }
    if (sdl_texture_) {
        SDL_DestroyTexture(sdl_texture_);
        sdl_texture_ = nullptr;
    }
    if (sdl_renderer_) {
        SDL_DestroyRenderer(sdl_renderer_);
        sdl_renderer_ = nullptr;
    }
    if (window_) {
        SDL_DestroyWindow(window_);
        window_ = nullptr;
    }
    if (sdl_video_inited_) {
        SDL_QuitSubSystem(SDL_INIT_VIDEO | SDL_INIT_GAMEPAD);
        sdl_video_inited_ = false;
    }
#endif
    initialized_ = false;
}

void GxRenderer::clear_software_targets(const float clear_col[4]) {
    const uint8_t rgba[4] = {
        static_cast<uint8_t>(std::clamp(clear_col[0], 0.0f, 1.0f) * 255.0f + 0.5f),
        static_cast<uint8_t>(std::clamp(clear_col[1], 0.0f, 1.0f) * 255.0f + 0.5f),
        static_cast<uint8_t>(std::clamp(clear_col[2], 0.0f, 1.0f) * 255.0f + 0.5f),
        static_cast<uint8_t>(std::clamp(clear_col[3], 0.0f, 1.0f) * 255.0f + 0.5f),
    };
    const size_t px_count = static_cast<size_t>(efb_w_) * efb_h_;
    uint8_t* dst = sw_color_buf_.data();
    for (size_t i = 0; i < px_count; ++i) {
        std::memcpy(dst + i * 4u, rgba, 4u);
    }
    std::fill(depth_buf_.begin(), depth_buf_.end(), 1.0f);
}

void GxRenderer::run_software_pass(size_t draw_begin, size_t draw_end) {
    if (draw_begin >= draw_end) {
        return;
    }
    cur_draw_begin_ = draw_begin;
    cur_draw_end_ = draw_end;
#if !defined(CR_PLATFORM_PS3) && !defined(__lv2ppu__)
    if (!pool_threads_.empty()) {
        const uint32_t total_threads = static_cast<uint32_t>(pool_threads_.size()) + 1u;
        const int rows_per_band = static_cast<int>((efb_h_ + total_threads - 1u) / total_threads);
        {
            std::lock_guard<std::mutex> lk(pool_mtx_);
            pool_active_ = static_cast<uint32_t>(pool_threads_.size());
            ++pool_gen_;
        }
        pool_cv_.notify_all();
        render_software_band(0, std::min(static_cast<int>(efb_h_), rows_per_band));
        {
            std::unique_lock<std::mutex> lk(pool_mtx_);
            pool_done_cv_.wait(lk, [&]() { return pool_active_ == 0u; });
        }
    } else
#endif
    {
        render_software_band(0, static_cast<int>(efb_h_));
    }
}

void GxRenderer::capture_software_efb(const gx::EfbCopyOp& op) {
    if (op.dst_w == 0u || op.dst_h == 0u || efb_w_ == 0u || efb_h_ == 0u) return;
    if (sw_efb_texs_.size() > 64u && sw_efb_texs_.find(op.dst_va) == sw_efb_texs_.end()) {
        sw_efb_texs_.clear();
    }
    auto& tex = sw_efb_texs_[op.dst_va];
    tex.width = static_cast<uint16_t>(op.dst_w);
    tex.height = static_cast<uint16_t>(op.dst_h);
    tex.rgba8.resize(static_cast<size_t>(op.dst_w) * op.dst_h * 4u);
    if (op.is_depth_copy) {
        std::fill(tex.rgba8.begin(), tex.rgba8.end(), 0u);
        return;
    }

    const uint32_t sx0 = std::min<uint32_t>(op.src_x * cfg_.render_scale, efb_w_ - 1u);
    const uint32_t sy0 = std::min<uint32_t>(op.src_y * cfg_.render_scale, efb_h_ - 1u);
    const uint32_t sw = std::min<uint32_t>(std::max<uint32_t>(1u, op.src_w * cfg_.render_scale), efb_w_ - sx0);
    const uint32_t sh = std::min<uint32_t>(std::max<uint32_t>(1u, op.src_h * cfg_.render_scale), efb_h_ - sy0);

    // Match hardware GPU SDL_GPU_FILTER_LINEAR blit downsampling
    resample_rgba_rect_bilinear(sw_color_buf_, efb_w_, efb_h_, sx0, sy0, sw, sh, op.dst_w, op.dst_h, tex.rgba8);
}

void GxRenderer::render_software_band(int band_y0, int band_y1) {
    const auto& frame = *cur_frame_;
    const gx::DrawVertex* verts = frame.vertices.data();
    const size_t nd = std::min(cur_draw_end_, frame.draws.size());
    for (size_t di = cur_draw_begin_; di < nd; ++di) {
        rasterize_draw(verts, frame.draws[di], cur_draw_texs_[di].data(), band_y0, band_y1);
    }
}

void GxRenderer::rasterize_draw(const gx::DrawVertex* verts,
                                const gx::DrawCall& dc,
                                const gx::DecodedTexture* const texs[8],
                                int band_y0,
                                int band_y1) {
    if (dc.cull_mode == 3u || dc.vertex_count < 3u || dc.vp_w <= 0.0f || dc.vp_h <= 0.0f) {
        return;
    }
    const float sc = static_cast<float>(cfg_.render_scale);
    const float vp_x = dc.vp_x * sc;
    const float vp_y = dc.vp_y * sc;
    const float vp_w = dc.vp_w * sc;
    const float vp_h = dc.vp_h * sc;
    const float half_vp_w = vp_w * 0.5f;
    const float half_vp_h = vp_h * 0.5f;
    const float vp_z_span = dc.vp_max_z - dc.vp_min_z;

    const int sc_x0 = std::clamp(static_cast<int>(dc.scissor_x * cfg_.render_scale), 0, static_cast<int>(efb_w_));
    const int sc_y0 = std::max(band_y0, std::clamp(static_cast<int>(dc.scissor_y * cfg_.render_scale), 0, static_cast<int>(efb_h_)));
    const int sc_x1 = std::clamp(static_cast<int>((dc.scissor_x + dc.scissor_w) * cfg_.render_scale), 0, static_cast<int>(efb_w_));
    const int sc_y1 = std::min(band_y1, std::clamp(static_cast<int>((dc.scissor_y + dc.scissor_h) * cfg_.render_scale), 0, static_cast<int>(efb_h_)));
    if (sc_x0 >= sc_x1 || sc_y0 >= sc_y1) {
        return;
    }

    const TevFastPath fast_tev = classify_tev(dc, texs);
    const auto& s0 = dc.tev_stages[0];
    const gx::DecodedTexture* fast_tex0 = (s0.tex_enable) ? texs[s0.tex_map] : nullptr;
    const uint8_t fast_tc0 = s0.tex_coord & 7u;
    const uint8_t fast_ws0 = dc.tex_wrap_s[s0.tex_map];
    const uint8_t fast_wt0 = dc.tex_wrap_t[s0.tex_map];
    float nw4r_k[3] = {0.0f, 0.0f, 0.0f};
    if (fast_tev == TevFastPath::Nw4r2StageTex0) {
        get_konst_color(dc.tev_stages[1].kcolor_sel, dc.konst_reg, nw4r_k);
    }

    const uint8_t ac_comp0 = static_cast<uint8_t>((dc.alpha_cmp >> 16u) & 7u);
    const uint8_t ac_comp1 = static_cast<uint8_t>((dc.alpha_cmp >> 19u) & 7u);
    const uint8_t ac_logic = static_cast<uint8_t>((dc.alpha_cmp >> 22u) & 3u);
    const bool has_alpha_test = !(ac_comp0 == 7u && ac_comp1 == 7u && ac_logic == 0u);
    const bool fast_src_alpha_blend = dc.blend_enable && !dc.blend_subtract &&
                                      dc.src_factor == 4u && dc.dst_factor == 5u;

    const gx::DrawVertex* tri_base = verts + dc.first_vertex;
    const uint32_t vcount = dc.vertex_count;

    for (uint32_t i = 0; i + 2u < vcount; i += 3u) {
        const auto& rv0 = tri_base[i + 0u];
        const auto& rv1 = tri_base[i + 1u];
        const auto& rv2 = tri_base[i + 2u];

        gx::DrawVertex clipped[9];
        int num_tris = 1;
        if (rv0.w < 0.01f || rv1.w < 0.01f || rv2.w < 0.01f ||
            rv0.w + rv0.z < 0.0f || rv1.w + rv1.z < 0.0f || rv2.w + rv2.z < 0.0f) [[unlikely]] {
            if (rv0.w <= 0.0f && rv1.w <= 0.0f && rv2.w <= 0.0f) continue;
            num_tris = clip_tri_near(rv0, rv1, rv2, clipped);
            if (num_tris == 0) continue;
        } else {
            clipped[0] = rv0; clipped[1] = rv1; clipped[2] = rv2;
        }

        for (int ti = 0; ti < num_tris; ++ti) {
            gx::DrawVertex v0 = clipped[ti * 3 + 0];
            gx::DrawVertex v1 = clipped[ti * 3 + 1];
            gx::DrawVertex v2 = clipped[ti * 3 + 2];

            float invw0 = 1.0f / v0.w;
            float invw1 = 1.0f / v1.w;
            float invw2 = 1.0f / v2.w;

            float sx0 = vp_x + (v0.x * invw0 + 1.0f) * half_vp_w;
            float sy0 = vp_y + (1.0f - v0.y * invw0) * half_vp_h;
            float sx1 = vp_x + (v1.x * invw1 + 1.0f) * half_vp_w;
            float sy1 = vp_y + (1.0f - v1.y * invw1) * half_vp_h;
            float sx2 = vp_x + (v2.x * invw2 + 1.0f) * half_vp_w;
            float sy2 = vp_y + (1.0f - v2.y * invw2) * half_vp_h;

            float area = (sx1 - sx0) * (sy2 - sy0) - (sy1 - sy0) * (sx2 - sx0);
            if (!std::isfinite(area) || std::fabs(area) < 1e-4f) continue;
            if (dc.cull_mode == 1u && area < 0.0f) continue;
            if (dc.cull_mode == 2u && area > 0.0f) continue;

            // Band Y & X rejection using NaN-safe inverted comparisons
            const float tri_min_y = std::min({sy0, sy1, sy2});
            const float tri_max_y = std::max({sy0, sy1, sy2});
            if (!(tri_max_y >= static_cast<float>(sc_y0) && tri_min_y < static_cast<float>(sc_y1))) {
                continue;
            }
            const float tri_min_x = std::min({sx0, sx1, sx2});
            const float tri_max_x = std::max({sx0, sx1, sx2});
            if (!(tri_max_x >= static_cast<float>(sc_x0) && tri_min_x < static_cast<float>(sc_x1))) {
                continue;
            }

            // Flip CCW triangles to CW so top-left edge rules remain exact with no cracks or double-blending
            if (area < 0.0f) {
                std::swap(v1, v2);
                std::swap(invw1, invw2);
                std::swap(sx1, sx2);
                std::swap(sy1, sy2);
                area = -area;
            }

            const int min_x = std::max(sc_x0, static_cast<int>(std::floor(tri_min_x)));
            const int max_x = std::min(sc_x1 - 1, static_cast<int>(std::ceil(tri_max_x)));
            const int min_y = std::max(sc_y0, static_cast<int>(std::floor(tri_min_y)));
            const int max_y = std::min(sc_y1 - 1, static_cast<int>(std::ceil(tri_max_y)));
            if (min_x > max_x || min_y > max_y) continue;

            const float sz0 = dc.vp_min_z + (1.0f + v0.z * invw0) * vp_z_span;
            const float sz1 = dc.vp_min_z + (1.0f + v1.z * invw1) * vp_z_span;
            const float sz2 = dc.vp_min_z + (1.0f + v2.z * invw2) * vp_z_span;

            const float inv_area = 1.0f / area;
            const bool is_ortho = (v0.w == 1.0f && v1.w == 1.0f && v2.w == 1.0f);

            const bool e0_tl = (sy2 < sy1) || (sy2 == sy1 && sx2 > sx1);
            const bool e1_tl = (sy0 < sy2) || (sy0 == sy2 && sx0 > sx2);
            const bool e2_tl = (sy1 < sy0) || (sy1 == sy0 && sx1 > sx0);

            // Incremental edge stepping coefficients (replaces 6 muls/pixel with 3 adds/pixel!)
            const float de0_dx = sy1 - sy2;
            const float de0_dy = sx2 - sx1;
            const float de1_dx = sy2 - sy0;
            const float de1_dy = sx0 - sx2;
            const float de2_dx = sy0 - sy1;
            const float de2_dy = sx1 - sx0;

            const float start_fx = static_cast<float>(min_x) + 0.5f;
            const float start_fy = static_cast<float>(min_y) + 0.5f;
            float e0_row = (sx1 - start_fx) * (sy2 - start_fy) - (sy1 - start_fy) * (sx2 - start_fx);
            float e1_row = (sx2 - start_fx) * (sy0 - start_fy) - (sy2 - start_fy) * (sx0 - start_fx);
            float e2_row = (sx0 - start_fx) * (sy1 - start_fy) - (sy0 - start_fy) * (sx1 - start_fx);

            // Pre-multiply perspective-correct vertex attributes once per triangle
            const float r0 = v0.r * invw0, r1 = v1.r * invw1, r2 = v2.r * invw2;
            const float g0 = v0.g * invw0, g1 = v1.g * invw1, g2 = v2.g * invw2;
            const float b0 = v0.b * invw0, b1 = v1.b * invw1, b2 = v2.b * invw2;
            const float a0 = v0.a * invw0, a1 = v1.a * invw1, a2 = v2.a * invw2;
            const float u0_f = v0.u[fast_tc0] * invw0, u1_f = v1.u[fast_tc0] * invw1, u2_f = v2.u[fast_tc0] * invw2;
            const float v0_f = v0.v[fast_tc0] * invw0, v1_f = v1.v[fast_tc0] * invw1, v2_f = v2.v[fast_tc0] * invw2;

            for (int py = min_y; py <= max_y; ++py) {
                float e0 = e0_row;
                float e1 = e1_row;
                float e2 = e2_row;
                const size_t row_off = static_cast<size_t>(py) * efb_w_;

                for (int px = min_x; px <= max_x; ++px, e0 += de0_dx, e1 += de1_dx, e2 += de2_dx) {
                    if ((e0_tl ? (e0 < 0.0f) : (e0 <= 0.0f)) ||
                        (e1_tl ? (e1 < 0.0f) : (e1 <= 0.0f)) ||
                        (e2_tl ? (e2 < 0.0f) : (e2 <= 0.0f))) {
                        continue;
                    }

                    const float w0 = e0 * inv_area;
                    const float w1 = e1 * inv_area;
                    const float w2 = 1.0f - w0 - w1;

                    const float z = sz0 + w1 * (sz1 - sz0) + w2 * (sz2 - sz0);
                    if (z < dc.vp_min_z || z > dc.vp_max_z) {
                        continue;
                    }
                    const size_t pidx = row_off + static_cast<size_t>(px);
                    if (dc.depth_enable && !depth_pass(dc.depth_func, z, depth_buf_[pidx])) {
                        continue;
                    }

                    const float w_corr = is_ortho ? 1.0f : (1.0f / std::max(w0 * invw0 + w1 * invw1 + w2 * invw2, 1e-6f));

                    float src[4];
                    if (fast_tev == TevFastPath::ModulateTex0) {
                        const float u = (w0 * u0_f + w1 * u1_f + w2 * u2_f) * w_corr;
                        const float v = (w0 * v0_f + w1 * v1_f + w2 * v2_f) * w_corr;
                        float texc[4];
                        sample_tex_fast(*fast_tex0, u, v, fast_ws0, fast_wt0, texc);
                        src[0] = std::clamp(texc[0] * (w0 * r0 + w1 * r1 + w2 * r2) * w_corr, 0.0f, 1.0f);
                        src[1] = std::clamp(texc[1] * (w0 * g0 + w1 * g1 + w2 * g2) * w_corr, 0.0f, 1.0f);
                        src[2] = std::clamp(texc[2] * (w0 * b0 + w1 * b1 + w2 * b2) * w_corr, 0.0f, 1.0f);
                        src[3] = std::clamp(texc[3] * (w0 * a0 + w1 * a1 + w2 * a2) * w_corr, 0.0f, 1.0f);
                    } else if (fast_tev == TevFastPath::Nw4r2StageTex0) {
                        const float u = (w0 * u0_f + w1 * u1_f + w2 * u2_f) * w_corr;
                        const float v = (w0 * v0_f + w1 * v1_f + w2 * v2_f) * w_corr;
                        float texc[4];
                        sample_tex_fast(*fast_tex0, u, v, fast_ws0, fast_wt0, texc);
                        const float p0 = std::clamp(texc[0] * (w0 * r0 + w1 * r1 + w2 * r2) * w_corr, 0.0f, 1.0f);
                        const float p1 = std::clamp(texc[1] * (w0 * g0 + w1 * g1 + w2 * g2) * w_corr, 0.0f, 1.0f);
                        const float p2 = std::clamp(texc[2] * (w0 * b0 + w1 * b1 + w2 * b2) * w_corr, 0.0f, 1.0f);
                        src[0] = std::clamp(nw4r_k[0] + p0 * dc.tev_reg[2][0], 0.0f, 1.0f);
                        src[1] = std::clamp(nw4r_k[1] + p1 * dc.tev_reg[2][1], 0.0f, 1.0f);
                        src[2] = std::clamp(nw4r_k[2] + p2 * dc.tev_reg[2][2], 0.0f, 1.0f);
                        src[3] = std::clamp(texc[3] * (w0 * a0 + w1 * a1 + w2 * a2) * w_corr, 0.0f, 1.0f);
                    } else if (fast_tev == TevFastPath::PassColor) {
                        src[0] = std::clamp((w0 * r0 + w1 * r1 + w2 * r2) * w_corr, 0.0f, 1.0f);
                        src[1] = std::clamp((w0 * g0 + w1 * g1 + w2 * g2) * w_corr, 0.0f, 1.0f);
                        src[2] = std::clamp((w0 * b0 + w1 * b1 + w2 * b2) * w_corr, 0.0f, 1.0f);
                        src[3] = std::clamp((w0 * a0 + w1 * a1 + w2 * a2) * w_corr, 0.0f, 1.0f);
                    } else {
                        const float rasc[4] = {
                            (w0 * r0 + w1 * r1 + w2 * r2) * w_corr,
                            (w0 * g0 + w1 * g1 + w2 * g2) * w_corr,
                            (w0 * b0 + w1 * b1 + w2 * b2) * w_corr,
                            (w0 * a0 + w1 * a1 + w2 * a2) * w_corr,
                        };
                        eval_tev_general(dc, texs, v0, v1, v2, w0, w1, w2, invw0, invw1, invw2, w_corr, rasc, src);
                    }

                    if (has_alpha_test && !eval_alpha_test(dc.alpha_cmp, src[3])) {
                        continue;
                    }

                    if (dc.fog_type != 0u) {
                        apply_gx_fog(dc, z, src);
                    }

                    if (dc.depth_enable && dc.depth_write) {
                        depth_buf_[pidx] = z;
                    }

                    blend_pixel(dc, fast_src_alpha_blend, src, &sw_color_buf_[pidx * 4u]);
                }
                e0_row += de0_dy;
                e1_row += de1_dy;
                e2_row += de2_dy;
            }
        }
    }
}

bool GxRenderer::poll_sdl_events() {
#if defined(CR_PLATFORM_PS3) || defined(__lv2ppu__)
    if (ps3_input_) {
        return ps3_input_->poll(input_);
    }
    return true;
#else
    SDL_Event ev;
    while (SDL_PollEvent(&ev)) {
        if (ev.type == SDL_EVENT_QUIT) {
            return false;
        }
        if (ev.type == SDL_EVENT_KEY_DOWN && ev.key.key == SDLK_ESCAPE) {
            return false;
        }
        if (ev.type == SDL_EVENT_GAMEPAD_ADDED && !gamepad_) {
            gamepad_ = SDL_OpenGamepad(ev.gdevice.which);
            if (gamepad_) {
                std::printf("[GxRenderer] Gamepad connected: %s\n", SDL_GetGamepadName(gamepad_));
            }
        }
        if (ev.type == SDL_EVENT_GAMEPAD_REMOVED && gamepad_) {
            if (SDL_GetGamepadID(gamepad_) == ev.gdevice.which) {
                SDL_CloseGamepad(gamepad_);
                gamepad_ = nullptr;
                std::printf("[GxRenderer] Gamepad disconnected\n");
            }
        }
    }
    update_input_from_sdl();
    return true;
#endif
}

bool GxRenderer::render_and_present(const gx::FramePacket& frame, const gx::GxFifoProcessor& gx) {
    if (!initialized_) {
        return true;
    }

    std::string dump_target;
    if (cfg_.dump_frame > 0u && frame.frame_index == cfg_.dump_frame && !cfg_.dump_path.empty()) {
        dump_target = cfg_.dump_path;
    } else if (auto dit = cfg_.dump_frames.find(frame.frame_index); dit != cfg_.dump_frames.end() && !dit->second.empty()) {
        dump_target = dit->second;
    }
    const bool want_dump = !dump_target.empty();
    const bool want_bench = cfg_.force_render && (frame.frame_index >= cfg_.force_render_from);
    const bool want_readback = want_dump || cfg_.readback_rgba;
    if (cfg_.headless && !want_readback && !want_bench) {
        last_render_ms_ = 0.0;
        return true;
    }
    const auto t_start = std::chrono::steady_clock::now();

    // Hardware GPU path (SDL3 Metal/Vulkan/D3D12 on desktop, RSX on PS3)
    if (gpu_) {
#if defined(CR_PLATFORM_PS3) || defined(__lv2ppu__)
        if (!cfg_.headless && !poll_sdl_events()) {
            return false;
        }
#else
        if (!cfg_.headless && window_ && !poll_sdl_events()) {
            return false;
        }
#endif
        const bool ok = gpu_->render_frame(frame, gx, want_readback ? &color_buf_ : nullptr);
        if (ok && want_dump && save_ppm(dump_target)) {
            std::printf("[GxRenderer] Saved GPU frame %u screenshot to %s (%zu batched draws, %zu tris, %ux%u)\n",
                        frame.frame_index, dump_target.c_str(), frame.draws.size(),
                        frame.vertices.size() / 3u, fb_w_, fb_h_);
        }
        const auto t_end = std::chrono::steady_clock::now();
        last_render_ms_ = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        return true;
    }

    // Software fallback (supports multi-pass GXCopyTex EFB captures + parallel band rasterization)
    cur_frame_ = &frame;
    cur_draw_texs_.resize(frame.draws.size());

    auto bind_draw_range_texs = [&](size_t begin_i, size_t end_i) {
        for (size_t di = begin_i; di < end_i; ++di) {
            const auto& dc = frame.draws[di];
            cur_draw_texs_[di].fill(nullptr);
            for (int t = 0; t < 8; ++t) {
                if (!dc.tex_bound[t]) continue;
                const auto& key = dc.tex_keys[t];
                if (auto eit = sw_efb_texs_.find(key.addr);
                    eit != sw_efb_texs_.end() &&
                    eit->second.width == key.width && eit->second.height == key.height) {
                    cur_draw_texs_[di][t] = &eit->second;
                } else {
                    cur_draw_texs_[di][t] = gx.get_or_decode_texture(key, dc.tex_data_hash[t]);
                }
            }
        }
    };

    clear_software_targets(frame.clear_color);
    size_t draw_cursor = 0u;
    for (const auto& op : frame.efb_copies) {
        const size_t seg_end = std::min<size_t>(op.draw_end, frame.draws.size());
        {
            gx::GxFifoProcessor::ScopedCpuTexPin tex_pin(gx);
            bind_draw_range_texs(draw_cursor, seg_end);
            run_software_pass(draw_cursor, seg_end);
        }
        capture_software_efb(op);
        draw_cursor = seg_end;
        if (op.clear_after) {
            clear_software_targets(op.clear_color);
        }
    }
    if (draw_cursor < frame.draws.size()) {
        gx::GxFifoProcessor::ScopedCpuTexPin tex_pin(gx);
        bind_draw_range_texs(draw_cursor, frame.draws.size());
        run_software_pass(draw_cursor, frame.draws.size());
    }

    const uint32_t disp_x = std::min<uint32_t>(frame.disp_src_x * cfg_.render_scale, efb_w_ - 1u);
    const uint32_t disp_y = std::min<uint32_t>(frame.disp_src_y * cfg_.render_scale, efb_h_ - 1u);
    const uint32_t disp_w = std::min<uint32_t>(std::max<uint32_t>(1u, frame.disp_src_w * cfg_.render_scale), efb_w_ - disp_x);
    const uint32_t disp_h = std::min<uint32_t>(std::max<uint32_t>(1u, frame.disp_src_h * cfg_.render_scale), efb_h_ - disp_y);

    if (want_readback) {
        if (disp_x == 0u && disp_y == 0u && disp_w == fb_w_ && disp_h == fb_h_ && efb_w_ == fb_w_) {
            color_buf_.resize(static_cast<size_t>(fb_w_) * fb_h_ * 4u);
            std::memcpy(color_buf_.data(), sw_color_buf_.data(), color_buf_.size());
        } else {
            resample_rgba_rect_bilinear(sw_color_buf_, efb_w_, efb_h_,
                                        disp_x, disp_y, disp_w, disp_h,
                                        fb_w_, fb_h_, color_buf_);
        }
        if (want_dump && save_ppm(dump_target)) {
            std::printf("[GxRenderer] Saved frame %u screenshot to %s (%zu batched draws, %zu tris, %ux%u)\n",
                        frame.frame_index, dump_target.c_str(), frame.draws.size(),
                        frame.vertices.size() / 3u, fb_w_, fb_h_);
        }
    }

#if defined(CR_PLATFORM_PS3) || defined(__lv2ppu__)
    if (!cfg_.headless && !poll_sdl_events()) {
        return false;
    }
#else
    if (!cfg_.headless && sdl_renderer_ && sdl_texture_) {
        if (!poll_sdl_events()) {
            return false;
        }
        SDL_UpdateTexture(sdl_texture_, nullptr, sw_color_buf_.data(), static_cast<int>(efb_w_ * 4u));
        SDL_SetRenderDrawColor(sdl_renderer_, 0, 0, 0, 255);
        SDL_RenderClear(sdl_renderer_);
        int out_w = static_cast<int>(fb_w_);
        int out_h = static_cast<int>(fb_h_);
        SDL_GetCurrentRenderOutputSize(sdl_renderer_, &out_w, &out_h);
        SDL_FRect src_rect{
            static_cast<float>(disp_x),
            static_cast<float>(disp_y),
            static_cast<float>(disp_w),
            static_cast<float>(disp_h),
        };
        SDL_FRect dst_rect{};
        const float target_aspect = cfg_.widescreen ? (16.0f / 9.0f) : (4.0f / 3.0f);
        compute_present_rect(static_cast<float>(out_w), static_cast<float>(out_h), target_aspect,
                             dst_rect.x, dst_rect.y, dst_rect.w, dst_rect.h);
        SDL_RenderTexture(sdl_renderer_, sdl_texture_, &src_rect, &dst_rect);
        SDL_RenderPresent(sdl_renderer_);
    }
#endif

    const auto t_end = std::chrono::steady_clock::now();
    last_render_ms_ = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    return true;
}

void GxRenderer::update_input_from_sdl() {
#if defined(CR_PLATFORM_PS3) || defined(__lv2ppu__)
    if (ps3_input_) {
        (void)ps3_input_->poll(input_);
    }
#else
    InputState st;
    const bool* keys = SDL_GetKeyboardState(nullptr);
    if (keys) {
        if (keys[SDL_SCANCODE_W]) st.stick_y += 1.0f;
        if (keys[SDL_SCANCODE_S]) st.stick_y -= 1.0f;
        if (keys[SDL_SCANCODE_D]) st.stick_x += 1.0f;
        if (keys[SDL_SCANCODE_A]) st.stick_x -= 1.0f;
        const float mag2 = st.stick_x * st.stick_x + st.stick_y * st.stick_y;
        if (mag2 > 1.0f) {
            const float inv = 1.0f / std::sqrt(mag2);
            st.stick_x *= inv;
            st.stick_y *= inv;
        }
        if (keys[SDL_SCANCODE_SPACE] || keys[SDL_SCANCODE_RETURN]) st.buttons |= 0x0800u;
        if (keys[SDL_SCANCODE_LSHIFT] || keys[SDL_SCANCODE_B]) st.buttons |= 0x0400u;
        if (keys[SDL_SCANCODE_Q]) st.buttons |= 0x2000u;
        if (keys[SDL_SCANCODE_E]) st.buttons |= 0x4000u;
        if (keys[SDL_SCANCODE_1]) st.buttons |= 0x0200u;
        if (keys[SDL_SCANCODE_2]) st.buttons |= 0x0100u;
        if (keys[SDL_SCANCODE_TAB]) st.buttons |= 0x0010u;
        if (keys[SDL_SCANCODE_BACKSPACE]) st.buttons |= 0x1000u;
        if (keys[SDL_SCANCODE_UP]) st.buttons |= 0x0008u;
        if (keys[SDL_SCANCODE_DOWN]) st.buttons |= 0x0004u;
        if (keys[SDL_SCANCODE_LEFT]) st.buttons |= 0x0001u;
        if (keys[SDL_SCANCODE_RIGHT]) st.buttons |= 0x0002u;
        if (keys[SDL_SCANCODE_F]) st.shake = true;
    }

    float mx = 0.0f, my = 0.0f;
    const SDL_MouseButtonFlags mb = SDL_GetMouseState(&mx, &my);
    if (mb & SDL_BUTTON_LMASK) st.buttons |= 0x0800u;
    if (mb & SDL_BUTTON_RMASK) st.buttons |= 0x0400u;
    if (mx != last_mouse_x_ || my != last_mouse_y_) {
        last_mouse_x_ = mx;
        last_mouse_y_ = my;
        use_gp_ir_ = false;
    }
    int win_w = 1, win_h = 1;
    if (window_) {
        SDL_GetWindowSize(window_, &win_w, &win_h);
    }
    float pr_x = 0.0f, pr_y = 0.0f, pr_w = static_cast<float>(std::max(1, win_w)), pr_h = static_cast<float>(std::max(1, win_h));
    const float target_aspect = cfg_.widescreen ? (16.0f / 9.0f) : (4.0f / 3.0f);
    compute_present_rect(static_cast<float>(std::max(1, win_w)), static_cast<float>(std::max(1, win_h)),
                         target_aspect, pr_x, pr_y, pr_w, pr_h);
    const float mouse_ir_x = std::clamp(((mx - pr_x) / std::max(1.0f, pr_w)) * 2.0f - 1.0f, -1.0f, 1.0f);
    const float mouse_ir_y = std::clamp(((my - pr_y) / std::max(1.0f, pr_h)) * 2.0f - 1.0f, -1.0f, 1.0f);
    st.ir_x = use_gp_ir_ ? gp_ir_x_ : mouse_ir_x;
    st.ir_y = use_gp_ir_ ? gp_ir_y_ : mouse_ir_y;

    if (gamepad_) {
        auto axis = [this](SDL_GamepadAxis a) -> float {
            const float v = static_cast<float>(SDL_GetGamepadAxis(gamepad_, a)) / 32767.0f;
            return (std::fabs(v) > 0.15f) ? std::clamp(v, -1.0f, 1.0f) : 0.0f;
        };
        const float lx = axis(SDL_GAMEPAD_AXIS_LEFTX);
        const float ly = -axis(SDL_GAMEPAD_AXIS_LEFTY);
        if (lx != 0.0f || ly != 0.0f) {
            st.stick_x = lx;
            st.stick_y = ly;
        }
        const float rx = axis(SDL_GAMEPAD_AXIS_RIGHTX);
        const float ry = axis(SDL_GAMEPAD_AXIS_RIGHTY);
        if (rx != 0.0f || ry != 0.0f) {
            if (!use_gp_ir_) {
                gp_ir_x_ = mouse_ir_x;
                gp_ir_y_ = mouse_ir_y;
                use_gp_ir_ = true;
            }
            gp_ir_x_ = std::clamp(gp_ir_x_ + rx * 0.04f, -1.0f, 1.0f);
            gp_ir_y_ = std::clamp(gp_ir_y_ + ry * 0.04f, -1.0f, 1.0f);
            st.ir_x = gp_ir_x_;
            st.ir_y = gp_ir_y_;
        }
        if (SDL_GetGamepadButton(gamepad_, SDL_GAMEPAD_BUTTON_SOUTH)) st.buttons |= 0x0800u;
        if (SDL_GetGamepadButton(gamepad_, SDL_GAMEPAD_BUTTON_EAST)) st.buttons |= 0x0400u;
        if (SDL_GetGamepadButton(gamepad_, SDL_GAMEPAD_BUTTON_WEST)) st.buttons |= 0x4000u;
        if (SDL_GetGamepadButton(gamepad_, SDL_GAMEPAD_BUTTON_NORTH)) st.shake = true;
        if (SDL_GetGamepadButton(gamepad_, SDL_GAMEPAD_BUTTON_LEFT_SHOULDER) ||
            axis(SDL_GAMEPAD_AXIS_LEFT_TRIGGER) > 0.3f) {
            st.buttons |= 0x2000u;
        }
        if (SDL_GetGamepadButton(gamepad_, SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER) ||
            axis(SDL_GAMEPAD_AXIS_RIGHT_TRIGGER) > 0.3f) {
            st.buttons |= 0x0400u;
        }
        if (SDL_GetGamepadButton(gamepad_, SDL_GAMEPAD_BUTTON_START)) st.buttons |= 0x0010u;
        if (SDL_GetGamepadButton(gamepad_, SDL_GAMEPAD_BUTTON_BACK)) st.buttons |= 0x1000u;
        if (SDL_GetGamepadButton(gamepad_, SDL_GAMEPAD_BUTTON_GUIDE)) st.buttons |= 0x8000u;
        if (SDL_GetGamepadButton(gamepad_, SDL_GAMEPAD_BUTTON_DPAD_UP)) st.buttons |= 0x0008u;
        if (SDL_GetGamepadButton(gamepad_, SDL_GAMEPAD_BUTTON_DPAD_DOWN)) st.buttons |= 0x0004u;
        if (SDL_GetGamepadButton(gamepad_, SDL_GAMEPAD_BUTTON_DPAD_LEFT)) st.buttons |= 0x0001u;
        if (SDL_GetGamepadButton(gamepad_, SDL_GAMEPAD_BUTTON_DPAD_RIGHT)) st.buttons |= 0x0002u;
    }

    st.ir_valid = true;
    input_ = st;
#endif
}

const char* GxRenderer::backend_name() const noexcept {
    return gpu_ ? gpu_->backend_name() : "software";
}

bool GxRenderer::save_ppm(const std::string& path) const {
    return write_rgba_ppm(path, color_buf_, fb_w_, fb_h_);
}

} // namespace cr
