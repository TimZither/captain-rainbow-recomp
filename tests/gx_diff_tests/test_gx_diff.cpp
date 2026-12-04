#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "cr/gx.hpp"
#include "cr/memory.hpp"
#include "cr/renderer.hpp"

namespace {

constexpr uint32_t kWidth = 640u;
constexpr uint32_t kHeight = 480u;

struct ImageDiffMetrics {
    double mae = 0.0;
    double rmse = 0.0;
    double psnr_db = 99.99;
    uint32_t max_diff = 0u;
    double mismatch_pct = 0.0;
    uint32_t mismatch_pixels = 0u;
    uint32_t total_pixels = 0u;
};

struct SceneResult {
    std::string name;
    bool sw_check_ok = false;
    bool gpu_compared = false;
    bool passed = false;
    double sw_ms = 0.0;
    double gpu_ms = 0.0;
    ImageDiffMetrics diff;
    std::string note;
};

ImageDiffMetrics compare_rgba8(const std::vector<uint8_t>& a,
                               const std::vector<uint8_t>& b,
                               uint32_t width,
                               uint32_t height,
                               uint32_t pixel_tol = 4u) {
    ImageDiffMetrics m;
    m.total_pixels = width * height;
    const size_t expected = static_cast<size_t>(width) * static_cast<size_t>(height) * 4u;
    if (a.size() < expected || b.size() < expected || m.total_pixels == 0u) {
        m.mae = 255.0;
        m.rmse = 255.0;
        m.psnr_db = 0.0;
        m.max_diff = 255u;
        m.mismatch_pct = 100.0;
        m.mismatch_pixels = m.total_pixels;
        return m;
    }

    uint64_t sum_abs = 0u;
    uint64_t sum_sq = 0u;
    uint32_t max_d = 0u;
    uint32_t bad_px = 0u;

    for (uint32_t i = 0; i < m.total_pixels; ++i) {
        const size_t off = static_cast<size_t>(i) * 4u;
        const uint32_t dr = static_cast<uint32_t>(std::abs(static_cast<int>(a[off + 0u]) - static_cast<int>(b[off + 0u])));
        const uint32_t dg = static_cast<uint32_t>(std::abs(static_cast<int>(a[off + 1u]) - static_cast<int>(b[off + 1u])));
        const uint32_t db = static_cast<uint32_t>(std::abs(static_cast<int>(a[off + 2u]) - static_cast<int>(b[off + 2u])));
        sum_abs += dr + dg + db;
        sum_sq += static_cast<uint64_t>(dr) * dr + static_cast<uint64_t>(dg) * dg + static_cast<uint64_t>(db) * db;
        const uint32_t px_max = std::max({dr, dg, db});
        if (px_max > max_d) max_d = px_max;
        if (px_max > pixel_tol) ++bad_px;
    }

    const double channels = static_cast<double>(m.total_pixels) * 3.0;
    m.mae = static_cast<double>(sum_abs) / channels;
    const double mse = static_cast<double>(sum_sq) / channels;
    m.rmse = std::sqrt(mse);
    m.psnr_db = (mse <= 1e-12) ? 99.99 : (10.0 * std::log10((255.0 * 255.0) / mse));
    m.max_diff = max_d;
    m.mismatch_pixels = bad_px;
    m.mismatch_pct = (100.0 * static_cast<double>(bad_px)) / static_cast<double>(m.total_pixels);
    return m;
}

bool write_ppm_rgb(const std::filesystem::path& path,
                   const std::vector<uint8_t>& rgba,
                   uint32_t width,
                   uint32_t height) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;
    ofs << "P6\n" << width << " " << height << "\n255\n";
    std::vector<uint8_t> row(static_cast<size_t>(width) * 3u);
    for (uint32_t y = 0; y < height; ++y) {
        const uint8_t* src = rgba.data() + static_cast<size_t>(y) * width * 4u;
        for (uint32_t x = 0; x < width; ++x) {
            row[x * 3u + 0u] = src[x * 4u + 0u];
            row[x * 3u + 1u] = src[x * 4u + 1u];
            row[x * 3u + 2u] = src[x * 4u + 2u];
        }
        ofs.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(row.size()));
    }
    return static_cast<bool>(ofs);
}

bool write_diff_ppm(const std::filesystem::path& path,
                    const std::vector<uint8_t>& a,
                    const std::vector<uint8_t>& b,
                    uint32_t width,
                    uint32_t height,
                    uint32_t amplify = 10u) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;
    ofs << "P6\n" << width << " " << height << "\n255\n";
    std::vector<uint8_t> row(static_cast<size_t>(width) * 3u);
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            const size_t off = (static_cast<size_t>(y) * width + x) * 4u;
            for (uint32_t c = 0; c < 3u; ++c) {
                const uint32_t d = static_cast<uint32_t>(std::abs(static_cast<int>(a[off + c]) - static_cast<int>(b[off + c])));
                row[x * 3u + c] = static_cast<uint8_t>(std::min<uint32_t>(255u, d * amplify));
            }
        }
        ofs.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(row.size()));
    }
    return static_cast<bool>(ofs);
}

cr::gx::FramePacket make_frame(uint32_t idx, float r, float g, float b, float a = 1.0f) {
    cr::gx::FramePacket fp;
    fp.frame_index = idx;
    fp.disp_src_x = 0u;
    fp.disp_src_y = 0u;
    fp.disp_src_w = kWidth;
    fp.disp_src_h = kHeight;
    fp.clear_color[0] = r;
    fp.clear_color[1] = g;
    fp.clear_color[2] = b;
    fp.clear_color[3] = a;
    return fp;
}

cr::gx::DrawCall make_dc(uint32_t first_vtx, uint32_t count) {
    cr::gx::DrawCall dc;
    dc.first_vertex = first_vtx;
    dc.vertex_count = count;
    dc.vp_x = 0.0f;
    dc.vp_y = 0.0f;
    dc.vp_w = static_cast<float>(kWidth);
    dc.vp_h = static_cast<float>(kHeight);
    dc.scissor_x = 0u;
    dc.scissor_y = 0u;
    dc.scissor_w = kWidth;
    dc.scissor_h = kHeight;
    dc.cull_mode = 0u;
    return dc;
}

void push_rect(std::vector<cr::gx::DrawVertex>& verts,
               float x0, float y0, float x1, float y1,
               float z_left, float z_right,
               float r, float g, float b, float a,
               uint32_t uv_slot = 0u,
               float u_max = 1.0f,
               float v_max = 1.0f) {
    auto mk = [&](float x, float y, float z, float u, float v) {
        cr::gx::DrawVertex dv;
        dv.x = x; dv.y = y; dv.z = z; dv.w = 1.0f;
        dv.r = r; dv.g = g; dv.b = b; dv.a = a;
        dv.u[uv_slot] = u;
        dv.v[uv_slot] = v;
        return dv;
    };
    // CW in screen space (y1 = top in NDC Y-up, y0 = bottom)
    const auto tl = mk(x0, y1, z_left,  0.0f,  0.0f);
    const auto tr = mk(x1, y1, z_right, u_max, 0.0f);
    const auto br = mk(x1, y0, z_right, u_max, v_max);
    const auto bl = mk(x0, y0, z_left,  0.0f,  v_max);
    verts.push_back(tl); verts.push_back(tr); verts.push_back(br);
    verts.push_back(tl); verts.push_back(br); verts.push_back(bl);
}

void write_rgba8_checker_8x8(cr::Memory& mem, uint32_t va,
                             const uint8_t c0[4], const uint8_t c1[4]) {
    // Wii RGBA8 layout: 4x4 tiles (each tile = 32B AR + 32B GB = 64B). 8x8 = 2x2 tiles.
    for (uint32_t ty = 0; ty < 2u; ++ty) {
        for (uint32_t tx = 0; tx < 2u; ++tx) {
            const uint32_t tile_base = va + (ty * 2u + tx) * 64u;
            const uint8_t* col = ((tx ^ ty) & 1u) ? c1 : c0;
            for (uint32_t i = 0; i < 16u; ++i) {
                mem.write8(tile_base + i * 2u + 0u, col[3]);
                mem.write8(tile_base + i * 2u + 1u, col[0]);
                mem.write8(tile_base + 32u + i * 2u + 0u, col[1]);
                mem.write8(tile_base + 32u + i * 2u + 1u, col[2]);
            }
        }
    }
}

void write_solid_rgba8_4x4(cr::Memory& mem, uint32_t va,
                           uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    for (uint32_t i = 0; i < 16u; ++i) {
        mem.write8(va + i * 2u + 0u, a);
        mem.write8(va + i * 2u + 1u, r);
        mem.write8(va + 32u + i * 2u + 0u, g);
        mem.write8(va + 32u + i * 2u + 1u, b);
    }
}

bool px_near(const std::vector<uint8_t>& rgba, uint32_t x, uint32_t y,
             int er, int eg, int eb, int tol = 8) {
    const size_t off = (static_cast<size_t>(y) * kWidth + x) * 4u;
    if (off + 3u >= rgba.size()) return false;
    return std::abs(static_cast<int>(rgba[off + 0u]) - er) <= tol &&
           std::abs(static_cast<int>(rgba[off + 1u]) - eg) <= tol &&
           std::abs(static_cast<int>(rgba[off + 2u]) - eb) <= tol;
}

struct SceneSpec {
    std::string name;
    cr::gx::FramePacket frame;
    double min_psnr_db = 32.0;
    double max_mae = 3.0;
    std::function<bool(const std::vector<uint8_t>&)> sw_sanity;
};

std::vector<SceneSpec> build_scenes(cr::Memory& mem) {
    std::vector<SceneSpec> scenes;
    uint32_t frame_id = 1u;

    // 1. Clear color + Gouraud shaded CW triangle with backface culling
    {
        SceneSpec s;
        s.name = "clear_and_gouraud";
        s.frame = make_frame(frame_id++, 0.10f, 0.20f, 0.40f, 1.0f);
        cr::gx::DrawVertex v0, v1, v2;
        v0.x = -0.75f; v0.y =  0.75f; v0.z = -0.5f; v0.r = 1.0f; v0.g = 0.0f; v0.b = 0.0f; v0.a = 1.0f;
        v1.x =  0.75f; v1.y =  0.75f; v1.z = -0.5f; v1.r = 0.0f; v1.g = 1.0f; v1.b = 0.0f; v1.a = 1.0f;
        v2.x =  0.00f; v2.y = -0.75f; v2.z = -0.5f; v2.r = 0.0f; v2.g = 0.0f; v2.b = 1.0f; v2.a = 1.0f;
        s.frame.vertices = {v0, v1, v2};
        // Also emit a CCW backfacing quad that MUST be culled
        cr::gx::DrawVertex b0, b1, b2;
        b0.x = -0.9f; b0.y = -0.9f; b0.z = -0.4f; b0.r = 1.0f; b0.g = 1.0f; b0.b = 0.0f; b0.a = 1.0f;
        b1.x =  0.9f; b1.y = -0.9f; b1.z = -0.4f; b1.r = 1.0f; b1.g = 1.0f; b1.b = 0.0f; b1.a = 1.0f;
        b2.x =  0.0f; b2.y =  0.9f; b2.z = -0.4f; b2.r = 1.0f; b2.g = 1.0f; b2.b = 0.0f; b2.a = 1.0f;
        s.frame.vertices.push_back(b0);
        s.frame.vertices.push_back(b1);
        s.frame.vertices.push_back(b2);

        auto dc = make_dc(0u, 6u);
        dc.cull_mode = 1u; // BACK
        dc.num_tev_stages = 1u;
        dc.tev_stages[0].color_env = cr::gx::kTevColorPassRas;
        dc.tev_stages[0].alpha_env = cr::gx::kTevAlphaPassRas;
        s.frame.draws.push_back(dc);

        s.sw_sanity = [](const std::vector<uint8_t>& px) {
            return px_near(px, 20u, 460u, 26, 51, 102) && // background clear
                   px_near(px, 320u, 240u, 64, 64, 128, 25); // Gouraud interior
        };
        scenes.push_back(std::move(s));
    }

    // 2. Textured RGBA8 checkerboard + ModulateTex0 fast path + REPEAT wrap
    {
        const uint32_t tex_va = 0x80200000u;
        const uint8_t c0[4] = {0xF0u, 0x30u, 0x20u, 0xFFu};
        const uint8_t c1[4] = {0x20u, 0xE0u, 0xF0u, 0xFFu};
        write_rgba8_checker_8x8(mem, tex_va, c0, c1);

        SceneSpec s;
        s.name = "textured_rgba8_modulate";
        s.min_psnr_db = 28.0; // slight bilinear boundary differences between GPU/SW
        s.max_mae = 5.0;
        s.frame = make_frame(frame_id++, 0.05f, 0.05f, 0.05f, 1.0f);
        push_rect(s.frame.vertices, -0.8f, -0.8f, 0.8f, 0.8f, -0.5f, -0.5f, 1.0f, 0.8f, 0.9f, 1.0f, 0u, 2.0f, 2.0f);

        auto dc = make_dc(0u, 6u);
        dc.tex_bound[0] = true;
        dc.tex_keys[0] = cr::gx::TextureKey{tex_va, 8u, 8u, 6u, 0u, 0u, 0u};
        dc.tex_data_hash[0] = 0xA0000001u;
        dc.tex_wrap_s[0] = 1u; // REPEAT
        dc.tex_wrap_t[0] = 1u;
        dc.num_tev_stages = 1u;
        dc.tev_stages[0].color_env = cr::gx::kTevColorModTexRas;
        dc.tev_stages[0].alpha_env = cr::gx::kTevAlphaModTexRas;
        dc.tev_stages[0].tex_enable = true;
        dc.tev_stages[0].tex_map = 0u;
        dc.tev_stages[0].tex_coord = 0u;
        s.frame.draws.push_back(dc);

        s.sw_sanity = [](const std::vector<uint8_t>& px) {
            return px_near(px, 10u, 10u, 13, 13, 13) &&
                   px_near(px, 128u, 96u, 240, 38, 29, 20);
        };
        scenes.push_back(std::move(s));
    }

    // 3. NW4R 2-stage TEV fast path + alpha_cmp discard
    {
        const uint32_t tex_va = 0x80202000u;
        write_solid_rgba8_4x4(mem, tex_va, 0xCCu, 0x66u, 0x33u, 0xFFu);

        SceneSpec s;
        s.name = "nw4r_2stage_alpha_cmp";
        s.frame = make_frame(frame_id++, 0.0f, 0.0f, 0.0f, 1.0f);
        push_rect(s.frame.vertices, -0.7f, -0.7f, 0.7f, 0.7f, -0.5f, -0.5f, 1.0f, 1.0f, 1.0f, 0.8f, 0u);
        push_rect(s.frame.vertices, -0.4f, -0.4f, 0.4f, 0.4f, -0.5f, -0.5f, 1.0f, 1.0f, 1.0f, 0.1f, 0u);

        auto dc0 = make_dc(0u, 6u);
        dc0.tex_bound[0] = true;
        dc0.tex_keys[0] = cr::gx::TextureKey{tex_va, 4u, 4u, 6u, 0u, 0u, 0u};
        dc0.tex_data_hash[0] = 0xA0000002u;
        dc0.num_tev_stages = 2u;
        dc0.tev_stages[0].color_env = cr::gx::kTevColorModTexRas;
        dc0.tev_stages[0].alpha_env = cr::gx::kTevAlphaModTexRas;
        dc0.tev_stages[0].tex_enable = true;
        dc0.tev_stages[0].tex_map = 0u;
        dc0.tev_stages[0].tex_coord = 0u;
        dc0.tev_stages[1].color_env = cr::gx::kTevColorNw4rKonstC1;
        dc0.tev_stages[1].alpha_env = cr::gx::kTevAlphaNw4rPassPrev;
        dc0.tev_stages[1].tex_enable = false;
        dc0.tev_stages[1].kcolor_sel = 12u; // konst_reg[0]
        dc0.konst_reg[0][0] = 0.15f;
        dc0.konst_reg[0][1] = 0.25f;
        dc0.konst_reg[0][2] = 0.35f;
        dc0.konst_reg[0][3] = 1.0f;
        dc0.tev_reg[2][0] = 0.5f;
        dc0.tev_reg[2][1] = 1.0f;
        dc0.tev_reg[2][2] = 1.0f;
        dc0.tev_reg[2][3] = 1.0f;
        s.frame.draws.push_back(dc0);

        // Second quad has alpha=0.1 (~25) and requires a > 128 -> must be discarded!
        auto dc1 = make_dc(6u, 6u);
        dc1.num_tev_stages = 1u;
        dc1.tev_stages[0].color_env = cr::gx::kTevColorPassRas;
        dc1.tev_stages[0].alpha_env = cr::gx::kTevAlphaPassRas;
        dc1.alpha_cmp = (4u << 16u) | (7u << 19u) | 128u;
        s.frame.draws.push_back(dc1);

        s.sw_sanity = [](const std::vector<uint8_t>& px) {
            // Expected center: R = 0.15 + 0.8*0.5 = 0.55 (~140), G = 0.25 + 0.4 = 0.65 (~166), B = 0.35 + 0.2 = 0.55 (~140)
            return px_near(px, 320u, 240u, 140, 166, 140, 10);
        };
        scenes.push_back(std::move(s));
    }

    // 4. Depth ordering (Wii NDC Z [-1 near .. 0 far])
    {
        SceneSpec s;
        s.name = "depth_ordering";
        s.frame = make_frame(frame_id++, 0.0f, 0.0f, 0.0f, 1.0f);
        push_rect(s.frame.vertices, -0.8f, -0.5f, 0.2f, 0.5f, -0.85f, -0.85f, 0.9f, 0.1f, 0.1f, 1.0f); // near red
        push_rect(s.frame.vertices, -0.2f, -0.5f, 0.8f, 0.5f, -0.50f, -0.50f, 0.1f, 0.9f, 0.1f, 1.0f); // mid green
        push_rect(s.frame.vertices, -0.6f, -0.8f, 0.6f, 0.8f, -0.20f, -0.20f, 0.1f, 0.2f, 0.9f, 1.0f); // far blue

        for (uint32_t i = 0; i < 3u; ++i) {
            auto dc = make_dc(i * 6u, 6u);
            dc.depth_enable = true;
            dc.depth_write = true;
            dc.depth_func = 3u; // LEQUAL
            dc.num_tev_stages = 1u;
            dc.tev_stages[0].color_env = cr::gx::kTevColorPassRas;
            dc.tev_stages[0].alpha_env = cr::gx::kTevAlphaPassRas;
            s.frame.draws.push_back(dc);
        }

        s.sw_sanity = [](const std::vector<uint8_t>& px) {
            return px_near(px, 320u, 240u, 230, 26, 26, 10) &&  // near red wins center
                   px_near(px, 460u, 240u, 26, 230, 26, 10) &&  // mid green wins right
                   px_near(px, 320u, 70u, 26, 51, 230, 10);     // far blue visible at top
        };
        scenes.push_back(std::move(s));
    }

    // 5. Alpha blending + subtractive blend
    {
        SceneSpec s;
        s.name = "alpha_blending";
        s.frame = make_frame(frame_id++, 0.20f, 0.40f, 0.60f, 1.0f);
        push_rect(s.frame.vertices, -0.8f, -0.8f, 0.2f, 0.8f, -0.5f, -0.5f, 1.0f, 0.2f, 0.0f, 0.5f); // src_alpha blend
        push_rect(s.frame.vertices, -0.1f, -0.8f, 0.8f, 0.8f, -0.5f, -0.5f, 0.1f, 0.2f, 0.2f, 1.0f); // subtract

        auto dc0 = make_dc(0u, 6u);
        dc0.blend_enable = true;
        dc0.src_factor = 4u; // SRC_ALPHA
        dc0.dst_factor = 5u; // INV_SRC_ALPHA
        dc0.num_tev_stages = 1u;
        dc0.tev_stages[0].color_env = cr::gx::kTevColorPassRas;
        dc0.tev_stages[0].alpha_env = cr::gx::kTevAlphaPassRas;
        s.frame.draws.push_back(dc0);

        auto dc1 = make_dc(6u, 6u);
        dc1.blend_enable = true;
        dc1.blend_subtract = true;
        dc1.num_tev_stages = 1u;
        dc1.tev_stages[0].color_env = cr::gx::kTevColorPassRas;
        dc1.tev_stages[0].alpha_env = cr::gx::kTevAlphaPassRas;
        s.frame.draws.push_back(dc1);

        s.sw_sanity = [](const std::vector<uint8_t>& px) {
            return px_near(px, 180u, 240u, 153, 76, 76, 10) &&
                   px_near(px, 460u, 240u, 26, 51, 102, 10);
        };
        scenes.push_back(std::move(s));
    }

    // 6. General TEV loop: tex1 + konst_reg[1] + non-identity TEV swap table
    {
        const uint32_t tex1_va = 0x80204000u;
        write_solid_rgba8_4x4(mem, tex1_va, 0x40u, 0x80u, 0xFFu, 0xFFu);

        SceneSpec s;
        s.name = "tev_swap_and_multi_tex";
        s.frame = make_frame(frame_id++, 0.0f, 0.0f, 0.0f, 1.0f);
        push_rect(s.frame.vertices, -0.7f, -0.7f, 0.7f, 0.7f, -0.5f, -0.5f, 1.0f, 1.0f, 1.0f, 1.0f, 1u);

        auto dc = make_dc(0u, 6u);
        dc.tex_bound[1] = true;
        dc.tex_keys[1] = cr::gx::TextureKey{tex1_va, 4u, 4u, 6u, 0u, 0u, 0u};
        dc.tex_data_hash[1] = 0xA0000003u;
        // Swap table 1: R<-B(2), G<-R(0), B<-G(1), A<-A(3) -> 2 | (0<<2) | (1<<4) | (3<<6) = 0xD2
        dc.swap_tables[1] = 0xD2u;
        dc.num_tev_stages = 1u;
        dc.tev_stages[0].color_env = 0x08F8EFu; // KC * TEXC
        dc.tev_stages[0].alpha_env = cr::gx::kTevAlphaPassRas | (1u << 2u); // tex_swap = 1 in BP alpha_env[3:2]
        dc.tev_stages[0].tex_enable = true;
        dc.tev_stages[0].tex_map = 1u;
        dc.tev_stages[0].tex_coord = 1u;
        dc.tev_stages[0].tex_swap = 1u;
        dc.tev_stages[0].kcolor_sel = 13u; // konst_reg[1]
        dc.konst_reg[1][0] = 1.0f;
        dc.konst_reg[1][1] = 1.0f;
        dc.konst_reg[1][2] = 0.5f;
        dc.konst_reg[1][3] = 1.0f;
        s.frame.draws.push_back(dc);

        s.sw_sanity = [](const std::vector<uint8_t>& px) {
            // Swapped tex (B=255, R=64, G=128) * konst(1, 1, 0.5) = (255, 64, 64)
            return px_near(px, 320u, 240u, 255, 64, 64, 10);
        };
        scenes.push_back(std::move(s));
    }

    // 7. Orthographic linear GX fog gradient across depth
    {
        SceneSpec s;
        s.name = "gx_linear_fog";
        s.frame = make_frame(frame_id++, 0.0f, 0.0f, 0.0f, 1.0f);
        // Sloped quad: left edge z=-0.9 (near, z_hw=0.1), right edge z=-0.1 (far, z_hw=0.9)
        push_rect(s.frame.vertices, -0.8f, -0.7f, 0.8f, 0.7f, -0.9f, -0.1f, 0.9f, 0.1f, 0.1f, 1.0f);

        auto dc = make_dc(0u, 6u);
        dc.num_tev_stages = 1u;
        dc.tev_stages[0].color_env = cr::gx::kTevColorPassRas;
        dc.tev_stages[0].alpha_env = cr::gx::kTevAlphaPassRas;
        dc.fog_type = 2u; // LINEAR
        dc.fog_ortho = true;
        dc.fog_a = 1.0f;
        dc.fog_c = 0.0f;
        dc.fog_color[0] = 0.2f;
        dc.fog_color[1] = 0.6f;
        dc.fog_color[2] = 0.9f;
        s.frame.draws.push_back(dc);

        s.sw_sanity = [](const std::vector<uint8_t>& px) {
            // Left is mostly red, right is mostly fog blue
            return px_near(px, 100u, 240u, 200, 45, 55, 25) &&
                   px_near(px, 540u, 240u, 80, 135, 195, 25);
        };
        scenes.push_back(std::move(s));
    }

    // 8. Multi-pass GXCopyTex EFB copy -> sample copied EFB texture in pass 2
    {
        constexpr uint32_t kEfbVa = 0x80280000u;
        SceneSpec s;
        s.name = "efb_copy_pass";
        s.min_psnr_db = 28.0;
        s.max_mae = 5.0;
        s.frame = make_frame(frame_id++, 0.0f, 0.8f, 0.2f, 1.0f);

        // Pass 1: draw bright yellow rectangle onto green background
        push_rect(s.frame.vertices, -0.5f, -0.5f, 0.5f, 0.5f, -0.5f, -0.5f, 1.0f, 0.9f, 0.0f, 1.0f);
        auto dc0 = make_dc(0u, 6u);
        dc0.num_tev_stages = 1u;
        dc0.tev_stages[0].color_env = cr::gx::kTevColorPassRas;
        dc0.tev_stages[0].alpha_env = cr::gx::kTevAlphaPassRas;
        s.frame.draws.push_back(dc0);

        // Copy EFB (640x480) -> 160x120 texture at kEfbVa, then clear EFB to dark navy
        cr::gx::EfbCopyOp op;
        op.draw_end = 1u;
        op.src_x = 0u;
        op.src_y = 0u;
        op.src_w = kWidth;
        op.src_h = kHeight;
        op.dst_va = kEfbVa;
        op.dst_w = 160u;
        op.dst_h = 120u;
        op.copy_fmt = 6u;
        op.is_depth_copy = false;
        op.clear_after = true;
        op.clear_color[0] = 0.05f;
        op.clear_color[1] = 0.05f;
        op.clear_color[2] = 0.25f;
        op.clear_color[3] = 1.0f;
        s.frame.efb_copies.push_back(op);

        // Pass 2: sample copied EFB texture onto a smaller centered quad
        push_rect(s.frame.vertices, -0.6f, -0.6f, 0.6f, 0.6f, -0.5f, -0.5f, 1.0f, 1.0f, 1.0f, 1.0f, 0u);
        auto dc1 = make_dc(6u, 6u);
        dc1.tex_bound[0] = true;
        dc1.tex_keys[0] = cr::gx::TextureKey{kEfbVa, 160u, 120u, 6u, 0u, 0u, 0u};
        dc1.tex_data_hash[0] = 0u;
        dc1.num_tev_stages = 1u;
        dc1.tev_stages[0].color_env = cr::gx::kTevColorModTexRas;
        dc1.tev_stages[0].alpha_env = cr::gx::kTevAlphaModTexRas;
        dc1.tev_stages[0].tex_enable = true;
        dc1.tev_stages[0].tex_map = 0u;
        dc1.tev_stages[0].tex_coord = 0u;
        s.frame.draws.push_back(dc1);

        s.sw_sanity = [](const std::vector<uint8_t>& px) {
            return px_near(px, 20u, 20u, 13, 13, 64, 10) &&      // pass 2 navy clear
                   px_near(px, 170u, 240u, 0, 204, 51, 15) &&    // copied pass 1 green border
                   px_near(px, 320u, 240u, 255, 230, 0, 15);     // copied pass 1 yellow center
        };
        scenes.push_back(std::move(s));
    }

    // 9. Wii VI active GXCopyDisp rect scaling (640x456 EFB -> 640x480 XFB output)
    {
        SceneSpec s;
        s.name = "vi_disp_crop_456";
        s.frame = make_frame(frame_id++, 0.0f, 0.0f, 0.0f, 1.0f);
        s.frame.disp_src_w = 640u;
        s.frame.disp_src_h = 456u; // Matches R7CJ01 NTSC VI active height!
        push_rect(s.frame.vertices, -1.0f, -1.0f, 1.0f, 1.0f, -0.5f, -0.5f, 0.9f, 0.85f, 0.8f, 1.0f);
        push_rect(s.frame.vertices, -0.5f, -0.5f, 0.5f, 0.5f, -0.5f, -0.5f, 0.2f, 0.5f, 0.95f, 1.0f);

        for (uint32_t i = 0; i < 2u; ++i) {
            auto dc = make_dc(i * 6u, 6u);
            dc.vp_w = 640.0f;
            dc.vp_h = 456.0f;
            dc.scissor_w = 640u;
            dc.scissor_h = 456u;
            dc.num_tev_stages = 1u;
            dc.tev_stages[0].color_env = cr::gx::kTevColorPassRas;
            dc.tev_stages[0].alpha_env = cr::gx::kTevAlphaPassRas;
            s.frame.draws.push_back(dc);
        }

        s.sw_sanity = [](const std::vector<uint8_t>& px) {
            // Bottom row y=475 must be scaled from the 456-tall background (NOT black!)
            return px_near(px, 320u, 475u, 230, 217, 204, 10) &&
                   px_near(px, 320u, 240u, 51, 128, 242, 10);
        };
        scenes.push_back(std::move(s));
    }

    // 10. Tall 512x512 offscreen EFB pass -> GXCopyTex preserving rows 480..511
    {
        constexpr uint32_t kTallEfbVa = 0x802C0000u;
        SceneSpec s;
        s.name = "efb_copy_512x512_tall";
        s.min_psnr_db = 28.0;
        s.max_mae = 5.0;
        s.frame = make_frame(frame_id++, 0.0f, 0.0f, 0.0f, 1.0f);

        // Pass 1: 512x512 EFB render (cyan field + orange band strictly in rows 480..511)
        push_rect(s.frame.vertices, -1.0f, -1.0f, 1.0f, 1.0f, -0.5f, -0.5f, 0.1f, 0.7f, 0.9f, 1.0f);
        push_rect(s.frame.vertices, -1.0f, -1.0f, 1.0f, -0.875f, -0.4f, -0.4f, 1.0f, 0.4f, 0.0f, 1.0f);
        for (uint32_t i = 0; i < 2u; ++i) {
            auto dc = make_dc(i * 6u, 6u);
            dc.vp_w = 512.0f;
            dc.vp_h = 512.0f;
            dc.scissor_w = 512u;
            dc.scissor_h = 512u;
            dc.num_tev_stages = 1u;
            dc.tev_stages[0].color_env = cr::gx::kTevColorPassRas;
            dc.tev_stages[0].alpha_env = cr::gx::kTevAlphaPassRas;
            s.frame.draws.push_back(dc);
        }

        // Copy full 512x512 EFB -> 256x256 texture, then clear EFB
        cr::gx::EfbCopyOp op;
        op.draw_end = 2u;
        op.src_x = 0u;
        op.src_y = 0u;
        op.src_w = 512u;
        op.src_h = 512u;
        op.dst_va = kTallEfbVa;
        op.dst_w = 256u;
        op.dst_h = 256u;
        op.copy_fmt = 6u;
        op.is_depth_copy = false;
        op.clear_after = true;
        op.clear_color[0] = 0.05f;
        op.clear_color[1] = 0.05f;
        op.clear_color[2] = 0.05f;
        op.clear_color[3] = 1.0f;
        s.frame.efb_copies.push_back(op);

        // Pass 2: sample copied 512x512 texture across the 640x480 screen
        push_rect(s.frame.vertices, -1.0f, -1.0f, 1.0f, 1.0f, -0.5f, -0.5f, 1.0f, 1.0f, 1.0f, 1.0f, 0u);
        auto dc2 = make_dc(12u, 6u);
        dc2.tex_bound[0] = true;
        dc2.tex_keys[0] = cr::gx::TextureKey{kTallEfbVa, 256u, 256u, 6u, 0u, 0u, 0u};
        dc2.tex_data_hash[0] = 0u;
        dc2.num_tev_stages = 1u;
        dc2.tev_stages[0].color_env = cr::gx::kTevColorModTexRas;
        dc2.tev_stages[0].alpha_env = cr::gx::kTevAlphaModTexRas;
        dc2.tev_stages[0].tex_enable = true;
        dc2.tev_stages[0].tex_map = 0u;
        dc2.tev_stages[0].tex_coord = 0u;
        s.frame.draws.push_back(dc2);

        s.sw_sanity = [](const std::vector<uint8_t>& px) {
            // Middle must be cyan; bottom rows (sampled from EFB rows 480..511) must be orange
            return px_near(px, 320u, 240u, 26, 179, 230, 15) &&
                   px_near(px, 320u, 468u, 255, 102, 0, 15);
        };
        scenes.push_back(std::move(s));
    }

    // 11. CLAMP edge sampling at u=0, v=0 (regression test for 50% texel-1 bleed bug)
    {
        const uint32_t tex_va = 0x80206000u;
        // 4x4 RGBA8 tile: col 0 = pure red, cols 1..3 = pure blue
        for (uint32_t y = 0; y < 4u; ++y) {
            for (uint32_t x = 0; x < 4u; ++x) {
                const uint32_t i = y * 4u + x;
                const uint8_t r = (x == 0u) ? 255u : 0u;
                const uint8_t g = 0u;
                const uint8_t b = (x == 0u) ? 0u : 255u;
                mem.write8(tex_va + i * 2u + 0u, 255u);
                mem.write8(tex_va + i * 2u + 1u, r);
                mem.write8(tex_va + 32u + i * 2u + 0u, g);
                mem.write8(tex_va + 32u + i * 2u + 1u, b);
            }
        }

        SceneSpec s;
        s.name = "clamp_edge_u0_v0";
        s.frame = make_frame(frame_id++, 0.0f, 0.0f, 0.0f, 1.0f);
        // Sample uv=(0,0) across the entire quad with CLAMP -> must be 100% pure red (255,0,0)
        push_rect(s.frame.vertices, -0.8f, -0.8f, 0.8f, 0.8f, -0.5f, -0.5f, 1.0f, 1.0f, 1.0f, 1.0f, 0u, 0.0f, 0.0f);

        auto dc = make_dc(0u, 6u);
        dc.tex_bound[0] = true;
        dc.tex_keys[0] = cr::gx::TextureKey{tex_va, 4u, 4u, 6u, 0u, 0u, 0u};
        dc.tex_data_hash[0] = 0xA0000011u;
        dc.tex_wrap_s[0] = 0u; // CLAMP
        dc.tex_wrap_t[0] = 0u; // CLAMP
        dc.num_tev_stages = 1u;
        dc.tev_stages[0].color_env = cr::gx::kTevColorModTexRas;
        dc.tev_stages[0].alpha_env = cr::gx::kTevAlphaModTexRas;
        dc.tev_stages[0].tex_enable = true;
        dc.tev_stages[0].tex_map = 0u;
        dc.tev_stages[0].tex_coord = 0u;
        s.frame.draws.push_back(dc);

        s.sw_sanity = [](const std::vector<uint8_t>& px) {
            return px_near(px, 320u, 240u, 255, 0, 0, 4);
        };
        scenes.push_back(std::move(s));
    }

    // 12. EFB pass-order binding: Draw 0 samples RAM tex at VA before GXCopyTex overwrites same VA for Draw 1
    {
        constexpr uint32_t kSharedVa = 0x80290000u;
        // 4x4 solid magenta RAM texture at kSharedVa
        write_solid_rgba8_4x4(mem, kSharedVa, 0xFFu, 0x00u, 0xCCu, 0xFFu);

        SceneSpec s;
        s.name = "efb_pre_copy_same_va";
        s.min_psnr_db = 28.0;
        s.max_mae = 5.0;
        s.frame = make_frame(frame_id++, 0.1f, 0.5f, 0.1f, 1.0f);

        // Pass 1 (before copy): Draw 0 samples magenta RAM texture at kSharedVa tinted by cyan -> blue (0, 0, 204)
        push_rect(s.frame.vertices, -0.9f, -0.7f, -0.1f, 0.7f, -0.5f, -0.5f, 0.0f, 1.0f, 1.0f, 1.0f, 0u);
        auto dc0 = make_dc(0u, 6u);
        dc0.tex_bound[0] = true;
        dc0.tex_keys[0] = cr::gx::TextureKey{kSharedVa, 4u, 4u, 6u, 0u, 0u, 0u};
        dc0.tex_data_hash[0] = 0xA0000012u;
        dc0.num_tev_stages = 1u;
        dc0.tev_stages[0].color_env = cr::gx::kTevColorModTexRas;
        dc0.tev_stages[0].alpha_env = cr::gx::kTevAlphaModTexRas;
        dc0.tev_stages[0].tex_enable = true;
        dc0.tev_stages[0].tex_map = 0u;
        dc0.tev_stages[0].tex_coord = 0u;
        s.frame.draws.push_back(dc0);

        // Copy EFB (left blue quad + green bg) -> 4x4 texture at kSharedVa (NO clear after!)
        cr::gx::EfbCopyOp op;
        op.draw_end = 1u;
        op.src_x = 0u;
        op.src_y = 0u;
        op.src_w = 320u;
        op.src_h = 480u;
        op.dst_va = kSharedVa;
        op.dst_w = 4u;
        op.dst_h = 4u;
        op.copy_fmt = 6u;
        op.is_depth_copy = false;
        op.clear_after = false;
        s.frame.efb_copies.push_back(op);

        // Pass 2 (after copy): Draw 1 samples newly copied 4x4 EFB texture at kSharedVa (blue, NOT magenta!)
        push_rect(s.frame.vertices, 0.1f, -0.7f, 0.9f, 0.7f, -0.5f, -0.5f, 1.0f, 1.0f, 1.0f, 1.0f, 0u);
        auto dc1 = make_dc(6u, 6u);
        dc1.tex_bound[0] = true;
        dc1.tex_keys[0] = cr::gx::TextureKey{kSharedVa, 4u, 4u, 6u, 0u, 0u, 0u};
        dc1.tex_data_hash[0] = 0xA0000012u;
        dc1.num_tev_stages = 1u;
        dc1.tev_stages[0].color_env = cr::gx::kTevColorModTexRas;
        dc1.tev_stages[0].alpha_env = cr::gx::kTevAlphaModTexRas;
        dc1.tev_stages[0].tex_enable = true;
        dc1.tev_stages[0].tex_map = 0u;
        dc1.tev_stages[0].tex_coord = 0u;
        s.frame.draws.push_back(dc1);

        s.sw_sanity = [](const std::vector<uint8_t>& px) {
            return px_near(px, 160u, 240u, 0, 0, 204, 10) &&   // left = magenta RAM tex * cyan
                   px_near(px, 480u, 240u, 0, 0, 204, 40);     // right = EFB copy (blue, proves EFB replaced magenta RAM!)
        };
        scenes.push_back(std::move(s));
    }

    // 13. Clip-space near-w (w = 0.005) + perspective EXP fog
    {
        SceneSpec s;
        s.name = "perspective_fog_and_near_w";
        s.frame = make_frame(frame_id++, 0.05f, 0.05f, 0.1f, 1.0f);
        // Quad with small positive w=0.005, z=-0.0025 (NDC z=-0.5 -> hw z=0.5, previously dropped by w>=0.01!)
        const float w = 0.005f;
        const float z = -0.0025f;
        auto mk = [&](float ndc_x, float ndc_y) {
            cr::gx::DrawVertex dv;
            dv.x = ndc_x * w; dv.y = ndc_y * w; dv.z = z; dv.w = w;
            dv.r = 1.0f; dv.g = 0.2f; dv.b = 0.1f; dv.a = 1.0f;
            return dv;
        };
        const auto tl = mk(-0.7f,  0.7f);
        const auto tr = mk( 0.7f,  0.7f);
        const auto br = mk( 0.7f, -0.7f);
        const auto bl = mk(-0.7f, -0.7f);
        s.frame.vertices = {tl, tr, br, tl, br, bl};

        auto dc = make_dc(0u, 6u);
        dc.num_tev_stages = 1u;
        dc.tev_stages[0].color_env = cr::gx::kTevColorPassRas;
        dc.tev_stages[0].alpha_env = cr::gx::kTevAlphaPassRas;
        dc.fog_type = 4u; // EXP
        dc.fog_ortho = false;
        dc.fog_a = 0.25f;
        dc.fog_b_mag = 1.0f;
        dc.fog_b_scale = 1.0f;
        dc.fog_c = 0.35f; // ze = 0.25 / (1.0 - 0.5) = 0.5; t = 0.15; f = 1 - 2^(-1.2) ~= 0.565
        dc.fog_color[0] = 0.2f;
        dc.fog_color[1] = 0.8f;
        dc.fog_color[2] = 0.9f;
        s.frame.draws.push_back(dc);

        s.sw_sanity = [](const std::vector<uint8_t>& px) {
            // Blended red (1,0.2,0.1) toward cyan fog (0.2,0.8,0.9) by ~0.565 -> ~(140, 137, 141)
            return px_near(px, 320u, 240u, 140, 137, 141, 20);
        };
        scenes.push_back(std::move(s));
    }

    return scenes;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4u);
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else out.push_back(c);
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    std::string json_out_path;
    std::string dump_dir;
    bool require_gpu = false;
    double override_min_psnr = -1.0;
    double override_max_mae = -1.0;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--json" && i + 1 < argc) {
            json_out_path = argv[++i];
        } else if (arg == "--dump-dir" && i + 1 < argc) {
            dump_dir = argv[++i];
        } else if (arg == "--require-gpu") {
            require_gpu = true;
        } else if (arg == "--min-psnr" && i + 1 < argc) {
            override_min_psnr = std::strtod(argv[++i], nullptr);
        } else if (arg == "--max-mae" && i + 1 < argc) {
            override_max_mae = std::strtod(argv[++i], nullptr);
        } else if (arg == "-h" || arg == "--help") {
            std::printf("Usage: %s [--json <out.json>] [--dump-dir <dir>] [--require-gpu] [--min-psnr <dB>] [--max-mae <val>]\n", argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            return 2;
        }
    }

    if (!dump_dir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(dump_dir, ec);
    }

    cr::Memory mem;
    cr::gx::GxFifoProcessor gx(mem);
    auto scenes = build_scenes(mem);

    cr::GxRenderer sw_renderer;
    cr::RendererConfig sw_cfg;
    sw_cfg.headless = true;
    sw_cfg.use_gpu = false;
    sw_cfg.readback_rgba = true;
    sw_cfg.render_scale = 1u;
    std::string err;
    if (!sw_renderer.init(sw_cfg, err)) {
        std::fprintf(stderr, "[gx_diff_tests] Failed to init software renderer: %s\n", err.c_str());
        return 1;
    }

    cr::GxRenderer gpu_renderer;
    cr::RendererConfig gpu_cfg;
    gpu_cfg.headless = true;
    gpu_cfg.use_gpu = true;
    gpu_cfg.readback_rgba = true;
    gpu_cfg.render_scale = 1u;
    bool has_gpu = false;
    std::string gpu_driver = "none";
    if (gpu_renderer.init(gpu_cfg, err) && gpu_renderer.using_gpu()) {
        has_gpu = true;
        gpu_driver = gpu_renderer.backend_name();
        std::printf("[gx_diff_tests] Comparing software rasterizer vs hardware GPU (driver=%s) across %zu scenes\n",
                    gpu_driver.c_str(), scenes.size());
    } else {
        std::printf("[gx_diff_tests] No hardware GPU available (%s); running software sanity checks%s\n",
                    err.empty() ? "fallback" : err.c_str(),
                    require_gpu ? " [FAIL: --require-gpu]" : " [GPU diff skipped]");
    }

    std::vector<SceneResult> results;
    int failures = 0;

    for (const auto& sc : scenes) {
        SceneResult r;
        r.name = sc.name;

        const bool sw_ok = sw_renderer.render_and_present(sc.frame, gx);
        r.sw_ms = sw_renderer.last_render_ms();
        const auto& sw_buf = sw_renderer.color_buffer();
        r.sw_check_ok = sw_ok && sc.sw_sanity(sw_buf);

        if (!dump_dir.empty()) {
            write_ppm_rgb(std::filesystem::path(dump_dir) / (sc.name + "_sw.ppm"), sw_buf, kWidth, kHeight);
        }

        if (has_gpu) {
            const bool gpu_ok = gpu_renderer.render_and_present(sc.frame, gx);
            r.gpu_ms = gpu_renderer.last_render_ms();
            r.gpu_compared = gpu_ok;
            const auto& gpu_buf = gpu_renderer.color_buffer();
            r.diff = compare_rgba8(sw_buf, gpu_buf, kWidth, kHeight, 4u);

            const double min_psnr = (override_min_psnr >= 0.0) ? override_min_psnr : sc.min_psnr_db;
            const double max_mae = (override_max_mae >= 0.0) ? override_max_mae : sc.max_mae;
            const bool diff_ok = gpu_ok && (r.diff.psnr_db >= min_psnr) && (r.diff.mae <= max_mae);
            r.passed = r.sw_check_ok && diff_ok;

            if (!dump_dir.empty()) {
                write_ppm_rgb(std::filesystem::path(dump_dir) / (sc.name + "_gpu.ppm"), gpu_buf, kWidth, kHeight);
                write_diff_ppm(std::filesystem::path(dump_dir) / (sc.name + "_diff.ppm"), sw_buf, gpu_buf, kWidth, kHeight);
            }

            if (!r.sw_check_ok) r.note = "software sanity check failed";
            else if (!gpu_ok) r.note = "GPU render_frame failed";
            else if (!diff_ok) {
                std::ostringstream oss;
                oss << std::fixed << std::setprecision(2)
                    << "PSNR=" << r.diff.psnr_db << " dB (min " << min_psnr
                    << "), MAE=" << r.diff.mae << " (max " << max_mae << ")";
                r.note = oss.str();
            }

            std::printf("  %-26s [%s] PSNR=%6.2f dB  MAE=%5.2f  maxDiff=%3u  mismatch=%5.2f%%  sw=%5.2fms  gpu=%5.2fms%s%s\n",
                        sc.name.c_str(),
                        r.passed ? "PASS" : "FAIL",
                        r.diff.psnr_db, r.diff.mae, r.diff.max_diff, r.diff.mismatch_pct,
                        r.sw_ms, r.gpu_ms,
                        r.note.empty() ? "" : "  -- ",
                        r.note.c_str());
        } else {
            r.passed = r.sw_check_ok && !require_gpu;
            if (!r.sw_check_ok) r.note = "software sanity check failed";
            else if (require_gpu) r.note = "GPU required but unavailable";
            else r.note = "GPU unavailable (software sanity passed)";

            std::printf("  %-26s [%s] sw=%5.2fms  (%s)\n",
                        sc.name.c_str(),
                        r.passed ? "PASS" : "FAIL",
                        r.sw_ms, r.note.c_str());
        }

        if (!r.passed) ++failures;
        results.push_back(std::move(r));
    }

    gpu_renderer.shutdown();
    sw_renderer.shutdown();

    if (!json_out_path.empty()) {
        std::ofstream jf(json_out_path);
        if (jf) {
            jf << std::fixed << std::setprecision(4);
            jf << "{\n";
            jf << "  \"width\": " << kWidth << ",\n";
            jf << "  \"height\": " << kHeight << ",\n";
            jf << "  \"has_gpu\": " << (has_gpu ? "true" : "false") << ",\n";
            jf << "  \"gpu_driver\": \"" << json_escape(gpu_driver) << "\",\n";
            jf << "  \"failures\": " << failures << ",\n";
            jf << "  \"scenes\": [\n";
            for (size_t i = 0; i < results.size(); ++i) {
                const auto& r = results[i];
                jf << "    {\n";
                jf << "      \"name\": \"" << json_escape(r.name) << "\",\n";
                jf << "      \"passed\": " << (r.passed ? "true" : "false") << ",\n";
                jf << "      \"sw_check_ok\": " << (r.sw_check_ok ? "true" : "false") << ",\n";
                jf << "      \"gpu_compared\": " << (r.gpu_compared ? "true" : "false") << ",\n";
                jf << "      \"sw_ms\": " << r.sw_ms << ",\n";
                jf << "      \"gpu_ms\": " << r.gpu_ms << ",\n";
                jf << "      \"psnr_db\": " << r.diff.psnr_db << ",\n";
                jf << "      \"mae\": " << r.diff.mae << ",\n";
                jf << "      \"rmse\": " << r.diff.rmse << ",\n";
                jf << "      \"max_diff\": " << r.diff.max_diff << ",\n";
                jf << "      \"mismatch_pct\": " << r.diff.mismatch_pct << ",\n";
                jf << "      \"note\": \"" << json_escape(r.note) << "\"\n";
                jf << "    }" << (i + 1 < results.size() ? "," : "") << "\n";
            }
            jf << "  ]\n";
            jf << "}\n";
        }
    }

    if (failures == 0) {
        std::printf("[gx_diff_tests] All %zu GX differential scenes PASSED!\n", results.size());
        return 0;
    }
    std::fprintf(stderr, "[gx_diff_tests] %d / %zu scene(s) FAILED.\n", failures, results.size());
    return 1;
}
