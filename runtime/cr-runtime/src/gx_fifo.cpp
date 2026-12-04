#include "cr/gx.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>

namespace cr::gx {

namespace {

inline uint16_t be16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8u) | p[1]);
}

inline uint32_t be32(const uint8_t* p) noexcept {
    return (static_cast<uint32_t>(p[0]) << 24u) |
           (static_cast<uint32_t>(p[1]) << 16u) |
           (static_cast<uint32_t>(p[2]) << 8u) |
           static_cast<uint32_t>(p[3]);
}

inline float be_f32(const uint8_t* p) noexcept {
    return std::bit_cast<float>(be32(p));
}

inline uint32_t phys_to_va(uint32_t phys) noexcept {
    return 0x80000000u | (phys & 0x1FFFFFFFu);
}

inline size_t comp_size(uint32_t fmt) noexcept {
    switch (fmt) {
        case 0u: case 1u: return 1u; // U8, S8
        case 2u: case 3u: return 2u; // U16, S16
        case 4u: return 4u;          // F32
        default: return 0u;
    }
}

inline size_t color_size(uint32_t fmt) noexcept {
    switch (fmt) {
        case 0u: return 2u; // RGB565
        case 1u: return 3u; // RGB8
        case 2u: return 4u; // RGBX8
        case 3u: return 2u; // RGBA4
        case 4u: return 3u; // RGBA6
        case 5u: return 4u; // RGBA8
        default: return 0u;
    }
}

constexpr float kInvPow2[32] = {
    1.0f,           1.0f / 2.0f,        1.0f / 4.0f,         1.0f / 8.0f,
    1.0f / 16.0f,   1.0f / 32.0f,       1.0f / 64.0f,        1.0f / 128.0f,
    1.0f / 256.0f,  1.0f / 512.0f,      1.0f / 1024.0f,      1.0f / 2048.0f,
    1.0f / 4096.0f, 1.0f / 8192.0f,     1.0f / 16384.0f,     1.0f / 32768.0f,
    1.0f / 65536.0f, 1.0f / 131072.0f,  1.0f / 262144.0f,    1.0f / 524288.0f,
    1.0f / 1048576.0f, 1.0f / 2097152.0f, 1.0f / 4194304.0f, 1.0f / 8388608.0f,
    1.0f / 16777216.0f, 1.0f / 33554432.0f, 1.0f / 67108864.0f, 1.0f / 134217728.0f,
    1.0f / 268435456.0f, 1.0f / 536870912.0f, 1.0f / 1073741824.0f, 1.0f / 2147483648.0f,
};

inline float read_comp(const uint8_t* p, uint32_t fmt, uint32_t shift, size_t& adv) noexcept {
    const float scale = kInvPow2[shift & 31u];
    switch (fmt) {
        case 0u: adv = 1u; return static_cast<float>(p[0]) * scale;
        case 1u: adv = 1u; return static_cast<float>(static_cast<int8_t>(p[0])) * scale;
        case 2u: adv = 2u; return static_cast<float>(be16(p)) * scale;
        case 3u: adv = 2u; return static_cast<float>(static_cast<int16_t>(be16(p))) * scale;
        case 4u: adv = 4u; return be_f32(p);
        default: adv = 0u; return 0.0f;
    }
}

inline void read_color(const uint8_t* p, uint32_t fmt, float out[4], size_t& adv) noexcept {
    out[0] = out[1] = out[2] = out[3] = 1.0f;
    switch (fmt) {
        case 0u: { // RGB565
            adv = 2u;
            const uint16_t v = be16(p);
            out[0] = static_cast<float>((v >> 11u) & 31u) / 31.0f;
            out[1] = static_cast<float>((v >> 5u) & 63u) / 63.0f;
            out[2] = static_cast<float>(v & 31u) / 31.0f;
            out[3] = 1.0f;
            break;
        }
        case 1u: { // RGB8
            adv = 3u;
            out[0] = p[0] / 255.0f;
            out[1] = p[1] / 255.0f;
            out[2] = p[2] / 255.0f;
            out[3] = 1.0f;
            break;
        }
        case 2u: { // RGBX8
            adv = 4u;
            out[0] = p[0] / 255.0f;
            out[1] = p[1] / 255.0f;
            out[2] = p[2] / 255.0f;
            out[3] = 1.0f;
            break;
        }
        case 3u: { // RGBA4
            adv = 2u;
            const uint16_t v = be16(p);
            out[0] = static_cast<float>((v >> 12u) & 15u) / 15.0f;
            out[1] = static_cast<float>((v >> 8u) & 15u) / 15.0f;
            out[2] = static_cast<float>((v >> 4u) & 15u) / 15.0f;
            out[3] = static_cast<float>(v & 15u) / 15.0f;
            break;
        }
        case 4u: { // RGBA6
            adv = 3u;
            const uint32_t v = (static_cast<uint32_t>(p[0]) << 16u) |
                               (static_cast<uint32_t>(p[1]) << 8u) | p[2];
            out[0] = static_cast<float>((v >> 18u) & 63u) / 63.0f;
            out[1] = static_cast<float>((v >> 12u) & 63u) / 63.0f;
            out[2] = static_cast<float>((v >> 6u) & 63u) / 63.0f;
            out[3] = static_cast<float>(v & 63u) / 63.0f;
            break;
        }
        case 5u: { // RGBA8
            adv = 4u;
            out[0] = p[0] / 255.0f;
            out[1] = p[1] / 255.0f;
            out[2] = p[2] / 255.0f;
            out[3] = p[3] / 255.0f;
            break;
        }
        default:
            adv = 0u;
            break;
    }
}

void get_tex_vat(uint32_t vat_a, uint32_t vat_b, uint32_t vat_c, uint32_t t,
                 uint32_t& cnt, uint32_t& fmt, uint32_t& shft) noexcept {
    switch (t) {
        case 0u: cnt = (vat_a >> 21u) & 1u; fmt = (vat_a >> 22u) & 7u; shft = (vat_a >> 25u) & 31u; break;
        case 1u: cnt = (vat_b >> 0u) & 1u;  fmt = (vat_b >> 1u) & 7u;  shft = (vat_b >> 4u) & 31u;  break;
        case 2u: cnt = (vat_b >> 9u) & 1u;  fmt = (vat_b >> 10u) & 7u; shft = (vat_b >> 13u) & 31u; break;
        case 3u: cnt = (vat_b >> 18u) & 1u; fmt = (vat_b >> 19u) & 7u; shft = (vat_b >> 22u) & 31u; break;
        case 4u: cnt = (vat_b >> 27u) & 1u; fmt = (vat_b >> 28u) & 7u; shft = (vat_c >> 0u) & 31u;  break;
        case 5u: cnt = (vat_c >> 5u) & 1u;  fmt = (vat_c >> 6u) & 7u;  shft = (vat_c >> 9u) & 31u;  break;
        case 6u: cnt = (vat_c >> 14u) & 1u; fmt = (vat_c >> 15u) & 7u; shft = (vat_c >> 18u) & 31u; break;
        case 7u: cnt = (vat_c >> 23u) & 1u; fmt = (vat_c >> 24u) & 7u; shft = (vat_c >> 27u) & 31u; break;
        default: cnt = 0; fmt = 0; shft = 0; break;
    }
}

} // namespace

GxFifoProcessor::GxFifoProcessor(const Memory& mem)
    : mem_(mem), tmem_(1024u * 1024u, 0) {
    reset();
}

void GxFifoProcessor::reset() {
    fifo_buf_.clear();
    fifo_buf_.reserve(65536);
    fifo_head_ = 0;
    scratch_verts_.clear();
    scratch_verts_.reserve(4096);
    draw_state_dirty_ = true;
    vtx_size_dirty_ = true;
    std::memset(cached_vtx_size_, 0, sizeof(cached_vtx_size_));
    vcd_lo_ = 0;
    vcd_hi_ = 0;
    std::memset(vat_a_, 0, sizeof(vat_a_));
    std::memset(vat_b_, 0, sizeof(vat_b_));
    std::memset(vat_c_, 0, sizeof(vat_c_));
    std::memset(array_base_, 0, sizeof(array_base_));
    std::memset(array_stride_, 0, sizeof(array_stride_));
    matindex_a_ = 0;
    matindex_b_ = 0;
    xf_pos_mtx_.fill(0.0f);
    // Identity default for matrix 0 (mirrored into wrap-around padding)
    xf_pos_mtx_[0] = xf_pos_mtx_[256] = 1.0f;
    xf_pos_mtx_[5] = xf_pos_mtx_[261] = 1.0f;
    xf_pos_mtx_[10] = xf_pos_mtx_[266] = 1.0f;
    xf_nrm_mtx_.fill(0.0f);
    xf_dual_mtx_.fill(0.0f);
    // Identity default for GX_PTIDENTITY (dual index 61 -> row 244)
    xf_dual_mtx_[244] = 1.0f;
    xf_dual_mtx_[249] = 1.0f;
    xf_dual_mtx_[254] = 1.0f;
    xf_dual_tex_enable_ = false;
    xf_proj_[0] = 1.0f; xf_proj_[1] = 0.0f; xf_proj_[2] = 1.0f;
    xf_proj_[3] = 0.0f; xf_proj_[4] = -1.0f; xf_proj_[5] = 0.0f;
    xf_proj_type_ = 1u;
    xf_vp_[0] = 320.0f; xf_vp_[1] = -240.0f; xf_vp_[2] = 16777215.0f;
    xf_vp_[3] = 662.0f; xf_vp_[4] = 582.0f;  xf_vp_[5] = 16777215.0f;
    std::memset(xf_texmtx_info_, 0, sizeof(xf_texmtx_info_));
    std::memset(xf_dual_info_, 0, sizeof(xf_dual_info_));
    xf_mat_color_[0] = xf_mat_color_[1] = 0xFFFFFFFFu;
    xf_amb_color_[0] = xf_amb_color_[1] = 0xFFFFFFFFu;
    xf_color_ctrl_[0] = xf_color_ctrl_[1] = 0u;
    xf_alpha_ctrl_[0] = xf_alpha_ctrl_[1] = 0u;
    for (auto& lt : xf_lights_) {
        lt = GxLight{};
    }
    xf_num_texgens_ = 0u;
    bp_regs_.fill(0);
    bp_regs_[0x41u] = 0x18u;       // CMODE0: color & alpha update enabled by default
    bp_regs_[0xF3u] = 0x003F0000u; // ALPHACOMPARE: ALWAYS AND ALWAYS by default
    for (uint32_t t = 0; t < 4u; ++t) {
        bp_regs_[0xF6u + t * 2u] = 0x4u; // Identity swap table RG (R=0, G=1)
        bp_regs_[0xF7u + t * 2u] = 0xEu; // Identity swap table BA (B=2, A=3)
    }
    bp_mask_ = 0xFFFFFFu;
    for (int i = 0; i < 4; ++i) {
        const float def_tev = (i < 2) ? 0.0f : 1.0f;
        for (int c = 0; c < 4; ++c) {
            tev_reg_[i][c] = def_tev;
            konst_reg_[i][c] = 1.0f;
        }
    }
    std::fill(tmem_.begin(), tmem_.end(), 0u);
    for (auto& slot : tex_slots_) {
        slot = TexSlot{};
    }
    current_frame_ = FramePacket{};
    current_frame_.vertices.reserve(8192);
    current_frame_.draws.reserve(256);
    next_frame_clear_color_[0] = 0.0f;
    next_frame_clear_color_[1] = 0.0f;
    next_frame_clear_color_[2] = 0.0f;
    next_frame_clear_color_[3] = 1.0f;
    has_next_frame_clear_color_ = false;
    tex_cache_.clear();
    tex_cache_bytes_ = 0;
    tex_lru_tick_ = 0;
    dynamic_tex_gen_.clear();
    frame_counter_ = 0;
    efb_copy_count_ = 0;
    tex_inval_count_ = 0;
    total_wg_bytes_ = 0;
    total_draw_calls_ = 0;
    total_triangles_ = 0;
}

void GxFifoProcessor::write_wgpipe(const void* data, size_t size) {
    if (size == 0) {
        return;
    }
    total_wg_bytes_ += size;
    const auto* bytes = static_cast<const uint8_t*>(data);

    // Fast path: if no partial command is buffered, try consuming directly from caller buffer
    if (fifo_head_ == fifo_buf_.size()) {
        fifo_head_ = 0;
        fifo_buf_.clear();
        size_t pos = 0;
        while (pos < size) {
            const size_t step = try_consume_command(bytes + pos, size - pos, false);
            if (step == 0) break;
            pos += step;
        }
        if (pos < size) {
            fifo_buf_.insert(fifo_buf_.end(), bytes + pos, bytes + size);
        }
        return;
    }

    fifo_buf_.insert(fifo_buf_.end(), bytes, bytes + size);
    const size_t total = fifo_buf_.size();
    while (fifo_head_ < total) {
        const size_t step = try_consume_command(fifo_buf_.data() + fifo_head_,
                                                total - fifo_head_, false);
        if (step == 0) {
            break;
        }
        fifo_head_ += step;
    }
    if (fifo_head_ == total) {
        fifo_head_ = 0;
        fifo_buf_.clear();
    } else if (fifo_head_ >= 16384u) {
        const size_t rem = total - fifo_head_;
        std::memmove(fifo_buf_.data(), fifo_buf_.data() + fifo_head_, rem);
        fifo_buf_.resize(rem);
        fifo_head_ = 0;
    }
}

void GxFifoProcessor::process_stream(const uint8_t* buf, size_t len, bool is_dl) {
    size_t pos = 0;
    while (pos < len) {
        const size_t step = try_consume_command(buf + pos, len - pos, is_dl);
        if (step == 0) {
            break;
        }
        pos += step;
    }
}

size_t GxFifoProcessor::try_consume_command(const uint8_t* buf, size_t avail, bool is_dl) {
    if (avail == 0) {
        return 0;
    }
    const uint8_t cmd = buf[0];
    switch (cmd) {
        case 0x00u: // NOP
        case 0x48u: // INVAL_VTX
            return 1u;

        case 0x08u: { // LOAD_CP_REG
            if (avail < 6u) return 0u;
            handle_cp_reg(buf[1], be32(buf + 2));
            return 6u;
        }

        case 0x10u: { // LOAD_XF_REG
            if (avail < 5u) return 0u;
            const uint32_t count = static_cast<uint32_t>(be16(buf + 1)) + 1u;
            const uint16_t addr = be16(buf + 3);
            const size_t total = 5u + static_cast<size_t>(count) * 4u;
            if (avail < total) return 0u;
            for (uint32_t k = 0; k < count; ++k) {
                handle_xf_reg(static_cast<uint16_t>(addr + k), be32(buf + 5u + k * 4u));
            }
            return total;
        }

        case 0x20u:
        case 0x28u:
        case 0x30u:
        case 0x38u: { // LOAD_INDX_A/B/C/D
            if (avail < 5u) return 0u;
            handle_load_indx(cmd, be32(buf + 1));
            return 5u;
        }

        case 0x40u: { // CALL_DL
            if (avail < 9u) return 0u;
            if (!is_dl) {
                const uint32_t dl_phys = be32(buf + 1);
                const uint32_t dl_size = be32(buf + 5);
                if (dl_size > 0u && dl_size <= 8u * 1024u * 1024u) {
                    if (const uint8_t* dl_ptr = mem_.translate_range(phys_to_va(dl_phys), dl_size)) {
                        process_stream(dl_ptr, dl_size, true);
                    }
                }
            }
            return 9u;
        }

        case 0x61u: { // LOAD_BP_REG
            if (avail < 5u) return 0u;
            const uint8_t reg = buf[1];
            const uint32_t val = (static_cast<uint32_t>(buf[2]) << 16u) |
                                 (static_cast<uint32_t>(buf[3]) << 8u) |
                                 static_cast<uint32_t>(buf[4]);
            handle_bp_reg(reg, val);
            return 5u;
        }

        default:
            if (cmd >= 0x80u && cmd < 0xC0u) {
                if (avail < 3u) return 0u;
                const uint8_t vat = cmd & 7u;
                const uint16_t vtx_count = be16(buf + 1);
                if (vtx_size_dirty_) [[unlikely]] {
                    for (uint8_t v = 0; v < 8u; ++v) {
                        cached_vtx_size_[v] = vertex_byte_size(v);
                    }
                    vtx_size_dirty_ = false;
                }
                const size_t vtx_sz = cached_vtx_size_[vat];
                const size_t total = 3u + static_cast<size_t>(vtx_count) * vtx_sz;
                if (avail < total) return 0u;
                handle_draw(cmd, vtx_count, buf + 3, static_cast<size_t>(vtx_count) * vtx_sz);
                return total;
            }
            // Unknown byte: skip 1 byte to avoid stalling
            return 1u;
    }
}

void GxFifoProcessor::handle_cp_reg(uint8_t reg, uint32_t val) {
    if (reg == 0x30u) {
        matindex_a_ = val;
    } else if (reg == 0x40u) {
        matindex_b_ = val;
    } else if (reg == 0x50u) {
        if (vcd_lo_ != val) { vcd_lo_ = val; vtx_size_dirty_ = true; }
    } else if (reg == 0x60u) {
        if (vcd_hi_ != val) { vcd_hi_ = val; vtx_size_dirty_ = true; }
    } else if (reg >= 0x70u && reg < 0x78u) {
        if (vat_a_[reg - 0x70u] != val) { vat_a_[reg - 0x70u] = val; vtx_size_dirty_ = true; }
    } else if (reg >= 0x80u && reg < 0x88u) {
        if (vat_b_[reg - 0x80u] != val) { vat_b_[reg - 0x80u] = val; vtx_size_dirty_ = true; }
    } else if (reg >= 0x90u && reg < 0x98u) {
        if (vat_c_[reg - 0x90u] != val) { vat_c_[reg - 0x90u] = val; vtx_size_dirty_ = true; }
    } else if (reg >= 0xA0u && reg < 0xB0u) {
        array_base_[reg - 0xA0u] = val;
    } else if (reg >= 0xB0u && reg < 0xC0u) {
        array_stride_[reg - 0xB0u] = val;
    }
}

void GxFifoProcessor::handle_xf_reg(uint16_t addr, uint32_t val) {
    const float fv = std::bit_cast<float>(val);
    if (addr < 0x0100u) {
        xf_pos_mtx_[addr] = fv;
        if (addr < 12u) {
            xf_pos_mtx_[256u + addr] = fv;
        }
    } else if (addr >= 0x0400u && addr < 0x0460u) {
        const uint32_t idx = addr - 0x0400u;
        xf_nrm_mtx_[idx] = fv;
        if (idx < 9u) {
            xf_nrm_mtx_[96u + idx] = fv;
        }
    } else if (addr >= 0x0500u && addr < 0x0600u) {
        xf_dual_mtx_[addr - 0x0500u] = fv;
    } else if (addr >= 0x0600u && addr < 0x0680u) {
        const uint32_t lidx = (addr - 0x0600u) >> 4u;
        const uint32_t reg = (addr - 0x0600u) & 0xFu;
        auto& lt = xf_lights_[lidx];
        switch (reg) {
            case 3u:
                lt.color[0] = static_cast<float>((val >> 24u) & 0xFFu) / 255.0f;
                lt.color[1] = static_cast<float>((val >> 16u) & 0xFFu) / 255.0f;
                lt.color[2] = static_cast<float>((val >> 8u) & 0xFFu) / 255.0f;
                lt.color[3] = static_cast<float>(val & 0xFFu) / 255.0f;
                break;
            case 4u: lt.cos_att[0] = fv; break;
            case 5u: lt.cos_att[1] = fv; break;
            case 6u: lt.cos_att[2] = fv; break;
            case 7u: lt.dist_att[0] = fv; break;
            case 8u: lt.dist_att[1] = fv; break;
            case 9u: lt.dist_att[2] = fv; break;
            case 10u: lt.pos[0] = fv; break;
            case 11u: lt.pos[1] = fv; break;
            case 12u: lt.pos[2] = fv; break;
            case 13u: lt.dir[0] = fv; break;
            case 14u: lt.dir[1] = fv; break;
            case 15u: lt.dir[2] = fv; break;
            default: break;
        }
    } else if (addr == 0x100Au || addr == 0x100Bu) {
        xf_amb_color_[addr - 0x100Au] = val;
    } else if (addr == 0x100Cu || addr == 0x100Du) {
        xf_mat_color_[addr - 0x100Cu] = val;
    } else if (addr == 0x100Eu || addr == 0x100Fu) {
        xf_color_ctrl_[addr - 0x100Eu] = val;
    } else if (addr == 0x1010u || addr == 0x1011u) {
        xf_alpha_ctrl_[addr - 0x1010u] = val;
    } else if (addr == 0x1012u) {
        xf_dual_tex_enable_ = (val & 1u) != 0u;
    } else if (addr == 0x1018u) {
        xf_num_texgens_ = val & 0xFu;
    } else if (addr >= 0x101Au && addr <= 0x101Fu) {
        if (xf_vp_[addr - 0x101Au] != fv) {
            xf_vp_[addr - 0x101Au] = fv;
            draw_state_dirty_ = true;
        }
    } else if (addr >= 0x1020u && addr <= 0x1025u) {
        xf_proj_[addr - 0x1020u] = fv;
    } else if (addr == 0x1026u) {
        xf_proj_type_ = val & 1u;
    } else if (addr >= 0x1040u && addr <= 0x1047u) {
        xf_texmtx_info_[addr - 0x1040u] = val;
    } else if (addr >= 0x1050u && addr <= 0x1057u) {
        xf_dual_info_[addr - 0x1050u] = val;
    }
}

void GxFifoProcessor::handle_load_indx(uint8_t cmd, uint32_t val) {
    uint32_t arr = 12u;
    switch (cmd) {
        case 0x20u: arr = 12u; break;
        case 0x28u: arr = 13u; break;
        case 0x30u: arr = 14u; break;
        case 0x38u: arr = 15u; break;
        default: break;
    }
    const uint32_t idx = (val >> 16u) & 0xFFFFu;
    const uint32_t len = ((val >> 12u) & 0xFu) + 1u;
    const uint16_t xf_addr = static_cast<uint16_t>(val & 0xFFFu);
    const uint32_t guest_addr = phys_to_va(array_base_[arr] + idx * array_stride_[arr]);
    for (uint32_t k = 0; k < len; ++k) {
        handle_xf_reg(static_cast<uint16_t>(xf_addr + k), mem_.read32(guest_addr + k * 4u));
    }
}

void GxFifoProcessor::handle_bp_reg(uint8_t reg, uint32_t val) {
    // BP 0xFE (BPMASK): single-use 24-bit write mask applied to the immediately following BP write
    if (reg == 0xFEu) {
        bp_mask_ = val & 0xFFFFFFu;
        return;
    }
    if (bp_mask_ != 0xFFFFFFu) {
        val = (bp_regs_[reg] & ~bp_mask_) | (val & bp_mask_);
        bp_mask_ = 0xFFFFFFu;
    }

    if (bp_regs_[reg] != val) {
        bp_regs_[reg] = val;
        if (reg == 0x00u || reg == 0x20u || reg == 0x21u || reg == 0x59u ||
            (reg >= 0x28u && reg <= 0x2Fu) || reg == 0x40u || reg == 0x41u ||
            (reg >= 0x80u && reg <= 0xBCu) || (reg >= 0xC0u && reg <= 0xE7u) ||
            (reg >= 0xEEu && reg <= 0xF3u) || (reg >= 0xF6u && reg <= 0xFDu)) {
            draw_state_dirty_ = true;
        }
    } else if (reg < 0x52u || (reg > 0x66u && reg < 0xE0u) || reg > 0xE7u) {
        return; // Redundant BP register write with identical value
    }

    // Texture slots 0..3
    if (reg >= 0x80u && reg < 0x84u) tex_slots_[reg - 0x80u].mode0 = val;
    else if (reg >= 0x88u && reg < 0x8Cu) tex_slots_[reg - 0x88u].image0 = val;
    else if (reg >= 0x94u && reg < 0x98u) tex_slots_[reg - 0x94u].image3 = val;
    else if (reg >= 0x98u && reg < 0x9Cu) tex_slots_[reg - 0x98u].tlut = val;
    // Texture slots 4..7
    else if (reg >= 0xA0u && reg < 0xA4u) tex_slots_[4u + (reg - 0xA0u)].mode0 = val;
    else if (reg >= 0xA8u && reg < 0xACu) tex_slots_[4u + (reg - 0xA8u)].image0 = val;
    else if (reg >= 0xB4u && reg < 0xB8u) tex_slots_[4u + (reg - 0xB4u)].image3 = val;
    else if (reg >= 0xB8u && reg < 0xBCu) tex_slots_[4u + (reg - 0xB8u)].tlut = val;
    // TLUT load trigger (TextureKey hashes active TLUT bytes, so prior draws keep their palette cleanly)
    else if (reg == 0x65u) {
        const uint32_t src_phys = (bp_regs_[0x64u] & 0xFFFFFFu) << 5u;
        const uint32_t tmem_off = (val & 0x3FFu) << 9u;
        const uint32_t count_bytes = ((val >> 10u) & 0x7FFu) * 32u;
        const uint32_t dst_off = tmem_off & 0xFFFFFu;
        const uint32_t clamped = std::min<uint32_t>(count_bytes, static_cast<uint32_t>(tmem_.size()) - dst_off);
        if (clamped > 0u) {
            if (const uint8_t* src = mem_.translate_range(phys_to_va(src_phys), clamped)) {
                std::memcpy(tmem_.data() + dst_off, src, clamped);
            }
        }
        draw_state_dirty_ = true;
    }
    // Texture cache invalidate (GXInvalidateTexAll): mark state dirty so dynamic textures re-hash cleanly
    else if (reg == 0x66u) {
        ++tex_inval_count_;
        draw_state_dirty_ = true;
    }
    // TEV color & konst registers (BP 0xE0..0xE7)
    else if (reg >= 0xE0u && reg <= 0xE7u) {
        draw_state_dirty_ = true;
        const uint32_t idx = (reg - 0xE0u) >> 1u;
        const bool is_hi = ((reg - 0xE0u) & 1u) != 0u;
        const bool is_konst = (val & (1u << 23u)) != 0u;
        const auto s11 = [](uint32_t v) -> float {
            const int32_t s = static_cast<int32_t>(v << 21u) >> 21;
            return static_cast<float>(s) / 255.0f;
        };
        if (is_konst) {
            if (!is_hi) {
                konst_reg_[idx][0] = static_cast<float>(val & 0xFFu) / 255.0f;
                konst_reg_[idx][3] = static_cast<float>((val >> 12u) & 0xFFu) / 255.0f;
            } else {
                konst_reg_[idx][2] = static_cast<float>(val & 0xFFu) / 255.0f;
                konst_reg_[idx][1] = static_cast<float>((val >> 12u) & 0xFFu) / 255.0f;
            }
        } else {
            if (!is_hi) {
                tev_reg_[idx][0] = s11(val & 0x7FFu);
                tev_reg_[idx][3] = s11((val >> 12u) & 0x7FFu);
            } else {
                tev_reg_[idx][2] = s11(val & 0x7FFu);
                tev_reg_[idx][1] = s11((val >> 12u) & 0x7FFu);
            }
        }
    }
    // EFB Copy Trigger (GXCopyDisp / GXCopyTex)
    else if (reg == 0x52u) {
        const bool copy_to_xfb = (val & (1u << 14u)) != 0u;
        const bool clear_after = (val & (1u << 11u)) != 0u;
        // Extract clear color from BP 0x4F (AR) & 0x50 (GB)
        const uint32_t ar = bp_regs_[0x4Fu];
        const uint32_t gb = bp_regs_[0x50u];
        const float copy_clear[4] = {
            static_cast<float>(ar & 0xFFu) / 255.0f,
            static_cast<float>((gb >> 8u) & 0xFFu) / 255.0f,
            static_cast<float>(gb & 0xFFu) / 255.0f,
            static_cast<float>((ar >> 8u) & 0xFFu) / 255.0f,
        };

        if (copy_to_xfb) {
            if (current_frame_.efb_copies.empty() && !has_next_frame_clear_color_) {
                std::memcpy(current_frame_.clear_color, copy_clear, sizeof(copy_clear));
            }
            if (clear_after) {
                std::memcpy(next_frame_clear_color_, copy_clear, sizeof(copy_clear));
                has_next_frame_clear_color_ = true;
            } else {
                has_next_frame_clear_color_ = false;
            }
            const uint32_t src_tl = bp_regs_[0x49u];
            const uint32_t src_wh = bp_regs_[0x4Au];
            const uint32_t sx = src_tl & 0x3FFu;
            const uint32_t sy = (src_tl >> 10u) & 0x3FFu;
            const uint32_t sw = (src_wh != 0u) ? ((src_wh & 0x3FFu) + 1u) : 640u;
            const uint32_t sh = (src_wh != 0u) ? (((src_wh >> 10u) & 0x3FFu) + 1u) : 480u;
            current_frame_.disp_src_x = std::min<uint32_t>(sx, 639u);
            current_frame_.disp_src_y = std::min<uint32_t>(sy, 527u);
            current_frame_.disp_src_w = std::clamp<uint32_t>(sw, 1u, 640u - current_frame_.disp_src_x);
            current_frame_.disp_src_h = std::clamp<uint32_t>(sh, 1u, 528u - current_frame_.disp_src_y);
            ++efb_copy_count_;
            present_frame();
        } else {
            // GXCopyTex: record an offscreen EFB-to-texture copy pass (even when draw_end == 0)
            const uint32_t src_tl = bp_regs_[0x49u];
            const uint32_t src_wh = bp_regs_[0x4Au];
            const uint32_t dst_phys = (bp_regs_[0x4Bu] & 0xFFFFFFu) << 5u;
            const uint32_t src_x = src_tl & 0x3FFu;
            const uint32_t src_y = (src_tl >> 10u) & 0x3FFu;
            const uint32_t src_w = (src_wh & 0x3FFu) + 1u;
            const uint32_t src_h = ((src_wh >> 10u) & 0x3FFu) + 1u;
            const bool half_scale = (val & (1u << 10u)) != 0u;
            const uint32_t dst_w = half_scale ? std::max<uint32_t>(1u, src_w / 2u) : src_w;
            const uint32_t dst_h = half_scale ? std::max<uint32_t>(1u, src_h / 2u) : src_h;
            const uint8_t copy_fmt = static_cast<uint8_t>(((val >> 4u) & 7u) | (((val >> 3u) & 1u) << 3u));
            const bool is_depth_copy = (copy_fmt == 0xBu || copy_fmt == 0xCu);
            if (dst_phys != 0u && src_w > 0u && src_h > 0u && src_w <= 640u && src_h <= 528u) {
                EfbCopyOp op{};
                op.draw_end = static_cast<uint32_t>(current_frame_.draws.size());
                op.src_x = src_x;
                op.src_y = src_y;
                op.src_w = src_w;
                op.src_h = src_h;
                op.dst_va = phys_to_va(dst_phys);
                op.dst_w = dst_w;
                op.dst_h = dst_h;
                op.copy_fmt = copy_fmt;
                op.is_depth_copy = is_depth_copy;
                op.clear_after = clear_after;
                std::memcpy(op.clear_color, copy_clear, sizeof(op.clear_color));
                current_frame_.efb_copies.push_back(op);
                draw_state_dirty_ = true;
            } else if (clear_after) {
                current_frame_.draws.clear();
                current_frame_.vertices.clear();
                current_frame_.efb_copies.clear();
                std::memcpy(current_frame_.clear_color, copy_clear, sizeof(copy_clear));
                draw_state_dirty_ = true;
            }
        }
    }
}

void GxFifoProcessor::present_frame() {
    current_frame_.frame_index = ++frame_counter_;
    if (on_frame_) {
        on_frame_(current_frame_, *this);
    }
    current_frame_.draws.clear();
    current_frame_.vertices.clear();
    current_frame_.efb_copies.clear();
    if (has_next_frame_clear_color_) {
        std::memcpy(current_frame_.clear_color, next_frame_clear_color_, sizeof(next_frame_clear_color_));
    }
    draw_state_dirty_ = true;
    if (tex_cache_bytes_ > max_tex_cache_bytes_) {
        evict_cpu_tex_cache_if_needed(0u);
    }
}

size_t GxFifoProcessor::vertex_byte_size(uint8_t vat) const noexcept {
    const uint32_t va = vat_a_[vat & 7u];
    const uint32_t vb = vat_b_[vat & 7u];
    const uint32_t vc = vat_c_[vat & 7u];
    size_t sz = 0;

    // Matrix indices (PMIDX + T0..T7MIDX)
    for (uint32_t b = 0; b < 9u; ++b) {
        if ((vcd_lo_ >> b) & 1u) {
            sz += 1u;
        }
    }

    // POS
    const uint32_t pos_attr = (vcd_lo_ >> 9u) & 3u;
    if (pos_attr == 1u) {
        const uint32_t cnt = ((va & 1u) != 0u) ? 3u : 2u;
        sz += cnt * comp_size((va >> 1u) & 7u);
    } else if (pos_attr == 2u) {
        sz += 1u;
    } else if (pos_attr == 3u) {
        sz += 2u;
    }

    // NRM
    const uint32_t nrm_attr = (vcd_lo_ >> 11u) & 3u;
    const bool nrm_nbt = ((va >> 9u) & 1u) != 0u;
    const bool nrm_idx3 = ((va >> 31u) & 1u) != 0u;
    if (nrm_attr == 1u) {
        const uint32_t comps = nrm_nbt ? 9u : 3u;
        sz += comps * comp_size((va >> 10u) & 7u);
    } else if (nrm_attr == 2u) {
        sz += (nrm_nbt && nrm_idx3) ? 3u : 1u;
    } else if (nrm_attr == 3u) {
        sz += (nrm_nbt && nrm_idx3) ? 6u : 2u;
    }

    // CLR0, CLR1
    for (uint32_t c = 0; c < 2u; ++c) {
        const uint32_t ca = (vcd_lo_ >> (13u + 2u * c)) & 3u;
        if (ca == 1u) {
            const uint32_t fmt = (c == 0u) ? ((va >> 14u) & 7u) : ((va >> 18u) & 7u);
            sz += color_size(fmt);
        } else if (ca == 2u) {
            sz += 1u;
        } else if (ca == 3u) {
            sz += 2u;
        }
    }

    // TEX0..7
    for (uint32_t t = 0; t < 8u; ++t) {
        const uint32_t ta = (vcd_hi_ >> (2u * t)) & 3u;
        if (ta == 1u) {
            uint32_t cnt = 0, fmt = 0, shft = 0;
            get_tex_vat(va, vb, vc, t, cnt, fmt, shft);
            sz += (cnt + 1u) * comp_size(fmt);
        } else if (ta == 2u) {
            sz += 1u;
        } else if (ta == 3u) {
            sz += 2u;
        }
    }

    return sz;
}

uint32_t GxFifoProcessor::hash_tlut_slice(uint8_t format, uint32_t tlut_off, uint8_t tlut_fmt) const noexcept {
    if (format < 8u || format > 10u) {
        return 0u;
    }
    const uint32_t bytes = (format == 8u) ? 32u : ((format == 9u) ? 512u : 32768u);
    uint32_t h = 2166136261u ^ static_cast<uint32_t>(tlut_fmt);
    const uint32_t base = tlut_off & 0xFFFFFu;
    for (uint32_t i = 0; i < bytes; ++i) {
        h ^= tmem_[(base + i) & 0xFFFFFu];
        h *= 16777619u;
    }
    return h;
}

uint32_t GxFifoProcessor::hash_texture_ram(uint32_t guest_addr, uint16_t width, uint16_t height,
                                           uint8_t format, uint32_t tlut_hash) const noexcept {
    // Compute Wii tiled texture byte size for sampling
    uint32_t bw = 4u, bh = 4u, bpt = 32u;
    switch (format & 0xFu) {
        case 0u: case 8u: case 14u: bw = 8u; bh = 8u; bpt = 32u; break; // I4, C4, CMPR
        case 1u: case 2u: case 9u:  bw = 8u; bh = 4u; bpt = 32u; break; // I8, IA4, C8
        case 3u: case 4u: case 5u: case 10u: bw = 4u; bh = 4u; bpt = 32u; break; // IA8, RGB565, RGB5A3, C14X2
        case 6u: bw = 4u; bh = 4u; bpt = 64u; break; // RGBA8
        default: bw = 4u; bh = 4u; bpt = 32u; break;
    }
    const uint32_t tiles_x = (static_cast<uint32_t>(width) + bw - 1u) / bw;
    const uint32_t tiles_y = (static_cast<uint32_t>(height) + bh - 1u) / bh;
    const size_t total_bytes = static_cast<size_t>(tiles_x) * static_cast<size_t>(tiles_y) * bpt;

    uint32_t h = 2166136261u ^ tlut_hash;
    if (auto it = dynamic_tex_gen_.find(guest_addr); it != dynamic_tex_gen_.end()) {
        h ^= it->second * 2654435761u;
        h *= 16777619u;
    }
    if (total_bytes < 4u) {
        return h;
    }
    const uint8_t* p = mem_.translate_range(guest_addr, total_bytes);
    if (!p) {
        return h;
    }
    // Sample up to 64 evenly-spaced 32-bit words across the texture (catches THP video & dynamic updates in ~10ns)
    const size_t words = total_bytes / 4u;
    const size_t samples = std::min<size_t>(words, 64u);
    const size_t stride = std::max<size_t>(1u, words / samples);
    for (size_t i = 0; i < words; i += stride) {
        uint32_t w = 0u;
        std::memcpy(&w, p + i * 4u, 4u);
        h ^= w;
        h *= 16777619u;
    }
    uint32_t tail = 0u;
    std::memcpy(&tail, p + total_bytes - 4u, 4u);
    h ^= tail;
    h *= 16777619u;
    return h;
}

void GxFifoProcessor::evict_cpu_tex_cache_if_needed(size_t incoming_bytes) const {
    if (tex_cache_bytes_ + incoming_bytes <= max_tex_cache_bytes_ && tex_cache_.size() < 4096u) {
        return;
    }
    // Evict least-recently-used entries down to 75% of budget to amortize scan cost
    const size_t target_bytes = (max_tex_cache_bytes_ * 3u) / 4u;
    std::vector<std::pair<uint64_t, TextureKey>> order;
    order.reserve(tex_cache_.size());
    for (const auto& [k, entry] : tex_cache_) {
        if (tex_pin_depth_ > 0u && entry.last_used >= tex_pin_epoch_) {
            continue; // Pinned for active render/upload pass; never invalidate live raw pointers
        }
        order.emplace_back(entry.last_used, k);
    }
    std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    for (const auto& [tick, k] : order) {
        (void)tick;
        if (tex_cache_bytes_ + incoming_bytes <= target_bytes && tex_cache_.size() < 3072u) {
            break;
        }
        if (auto it = tex_cache_.find(k); it != tex_cache_.end()) {
            tex_cache_bytes_ -= it->second.tex.rgba8.size();
            tex_cache_.erase(it);
        }
    }
}

void GxFifoProcessor::release_cpu_texture_pixels(const TextureKey& key) const noexcept {
    if (auto it = tex_cache_.find(key); it != tex_cache_.end()) {
        tex_cache_bytes_ -= it->second.tex.rgba8.size();
        tex_cache_.erase(it);
    }
}

const DecodedTexture* GxFifoProcessor::get_or_decode_texture(const TextureKey& key, uint32_t data_hash) const {
    if (const auto it = tex_cache_.find(key); it != tex_cache_.end()) {
        it->second.last_used = ++tex_lru_tick_;
        if (it->second.tex.data_hash == data_hash) {
            return &it->second.tex;
        }
        const size_t old_sz = it->second.tex.rgba8.size();
        // Dynamic guest RAM changed (e.g., THP movie frame or OSFont dynamic glyph) -> decode in-place!
        if (decode_gx_texture(mem_, key.addr, key.width, key.height, key.format,
                              tmem_.data(), key.tlut_off, key.tlut_fmt, it->second.tex.rgba8)) {
            it->second.tex.data_hash = data_hash;
        }
        tex_cache_bytes_ = (tex_cache_bytes_ - old_sz) + it->second.tex.rgba8.size();
        return &it->second.tex;
    }
    DecodedTexture tex;
    tex.width = key.width;
    tex.height = key.height;
    tex.data_hash = data_hash;
    if (!decode_gx_texture(mem_, key.addr, key.width, key.height, key.format,
                           tmem_.data(), key.tlut_off, key.tlut_fmt, tex.rgba8)) {
        return nullptr;
    }
    const size_t sz = tex.rgba8.size();
    evict_cpu_tex_cache_if_needed(sz);
    tex_cache_bytes_ += sz;
    auto [it, _] = tex_cache_.emplace(key, CachedCpuTexture{std::move(tex), ++tex_lru_tick_});
    return &it->second.tex;
}

void GxFifoProcessor::decode_draw_vertices(uint8_t vat, uint16_t vtx_count,
                                           const uint8_t* vtx_data, size_t vtx_bytes) {
    const uint32_t va = vat_a_[vat];
    const uint32_t vb = vat_b_[vat];
    const uint32_t vc = vat_c_[vat];

    // Hoist all draw-invariant attribute descriptors & guest RAM array base addresses
    const bool has_pmidx = (vcd_lo_ & 1u) != 0u;
    bool has_tmidx[8] = {};
    bool any_tmidx = false;
    for (uint32_t t = 0; t < 8u; ++t) {
        has_tmidx[t] = ((vcd_lo_ >> (1u + t)) & 1u) != 0u;
        any_tmidx |= has_tmidx[t];
    }

    const uint32_t pos_attr = (vcd_lo_ >> 9u) & 3u;
    const uint32_t pos_cnt = ((va & 1u) != 0u) ? 3u : 2u;
    const uint32_t pos_fmt = (va >> 1u) & 7u;
    const uint32_t pos_shft = (va >> 4u) & 31u;
    const size_t pos_elem_bytes = pos_cnt * comp_size(pos_fmt);
    const uint32_t pos_va = phys_to_va(array_base_[0]);
    const uint32_t pos_stride = array_stride_[0];

    const uint32_t nrm_attr = (vcd_lo_ >> 11u) & 3u;
    const bool nrm_nbt = ((va >> 9u) & 1u) != 0u;
    const bool nrm_idx3 = ((va >> 31u) & 1u) != 0u;
    const uint32_t nrm_fmt = (va >> 10u) & 7u;
    const uint32_t nrm_shft = (nrm_fmt == 1u) ? 6u : ((nrm_fmt == 3u) ? 14u : 0u);
    const size_t nrm_elem_bytes = 3u * comp_size(nrm_fmt);
    const size_t nrm_skip_direct = (nrm_nbt ? 9u : 3u) * comp_size(nrm_fmt);
    const size_t nrm_skip_idx = (nrm_attr == 2u) ? ((nrm_nbt && nrm_idx3) ? 3u : 1u)
                                                 : ((nrm_nbt && nrm_idx3) ? 6u : 2u);
    const uint32_t nrm_va = phys_to_va(array_base_[1]);
    const uint32_t nrm_stride = array_stride_[1];

    const uint32_t ca0 = (vcd_lo_ >> 13u) & 3u;
    const uint32_t ca1 = (vcd_lo_ >> 15u) & 3u;
    const uint32_t cfmt0 = (va >> 14u) & 7u;
    const uint32_t cfmt1 = (va >> 18u) & 7u;
    const size_t clr0_elem_bytes = color_size(cfmt0);
    const size_t c1_skip = (ca1 == 1u) ? color_size(cfmt1) : ((ca1 == 2u) ? 1u : ((ca1 == 3u) ? 2u : 0u));
    const uint32_t clr0_va = phys_to_va(array_base_[2]);
    const uint32_t clr0_stride = array_stride_[2];

    const uint32_t cctrl = xf_color_ctrl_[0];
    const uint32_t actrl = xf_alpha_ctrl_[0];
    const bool light_en = ((cctrl >> 1u) & 1u) != 0u;
    const uint32_t lmask = light_en ? (((cctrl >> 2u) & 0xFu) | (((cctrl >> 11u) & 0xFu) << 4u)) : 0u;
    const uint32_t diff_fn = (cctrl >> 7u) & 3u;
    const bool att_en = ((cctrl >> 9u) & 1u) != 0u;
    const bool amb_from_vtx = ((cctrl >> 6u) & 1u) != 0u;
    const float reg_mat[4] = {
        static_cast<float>((xf_mat_color_[0] >> 24u) & 0xFFu) * (1.0f / 255.0f),
        static_cast<float>((xf_mat_color_[0] >> 16u) & 0xFFu) * (1.0f / 255.0f),
        static_cast<float>((xf_mat_color_[0] >> 8u) & 0xFFu) * (1.0f / 255.0f),
        static_cast<float>(xf_mat_color_[0] & 0xFFu) * (1.0f / 255.0f),
    };
    const float reg_amb[3] = {
        static_cast<float>((xf_amb_color_[0] >> 24u) & 0xFFu) * (1.0f / 255.0f),
        static_cast<float>((xf_amb_color_[0] >> 16u) & 0xFFu) * (1.0f / 255.0f),
        static_cast<float>((xf_amb_color_[0] >> 8u) & 0xFFu) * (1.0f / 255.0f),
    };
    const bool need_nrm = (light_en && lmask != 0u);

    // Pre-decode active texcoord descriptors (all 8 channels supported)
    uint32_t tc_attr[8] = {}, tc_cnt[8] = {}, tc_fmt[8] = {}, tc_shft[8] = {}, tc_stride[8] = {}, tc_va[8] = {};
    size_t tc_elem_bytes[8] = {};
    uint32_t max_active_tc = 0u;
    if (vcd_hi_ != 0u) {
        for (uint32_t t = 0; t < 8u; ++t) {
            tc_attr[t] = (vcd_hi_ >> (2u * t)) & 3u;
            if (tc_attr[t] != 0u) {
                get_tex_vat(va, vb, vc, t, tc_cnt[t], tc_fmt[t], tc_shft[t]);
                tc_elem_bytes[t] = (tc_cnt[t] + 1u) * comp_size(tc_fmt[t]);
                if (tc_attr[t] >= 2u) {
                    tc_va[t] = phys_to_va(array_base_[4 + t]);
                    tc_stride[t] = array_stride_[4 + t];
                }
                max_active_tc = t + 1u;
            }
        }
    }

    const uint32_t num_texgens = std::min<uint32_t>(std::max<uint32_t>(xf_num_texgens_, 2u), 8u);
    uint32_t tc_src_row[8] = {};
    uint32_t tc_midx_def[8] = {};
    uint32_t tc_proj[8] = {};
    uint32_t tc_input_form[8] = {};
    bool any_texgen_nrm = false;
    for (uint32_t t = 0; t < num_texgens; ++t) {
        const uint32_t info = xf_texmtx_info_[t];
        tc_proj[t] = (info >> 1u) & 1u;
        tc_input_form[t] = (info >> 2u) & 1u;
        tc_src_row[t] = (info >> 7u) & 0x1Fu;
        if (tc_src_row[t] == 1u) {
            any_texgen_nrm = true;
        }
        if (t < 4u) {
            tc_midx_def[t] = (matindex_a_ >> (6u + 6u * t)) & 0x3Fu;
        } else {
            tc_midx_def[t] = (matindex_b_ >> (6u * (t - 4u))) & 0x3Fu;
        }
    }
    const bool decode_nrm = need_nrm || any_texgen_nrm;

    scratch_verts_.clear();
    if (scratch_verts_.capacity() < vtx_count) {
        scratch_verts_.reserve(vtx_count);
    }

    size_t pos = 0;
    const uint8_t default_pos_mtx = static_cast<uint8_t>(matindex_a_ & 0x3Fu);

    // Pre-compute combined MVP matrix once per draw when position matrix is constant & lighting doesn't need view-space pos
    const bool use_pre_mvp = !has_pmidx && !need_nrm;
    float mvp[16];
    if (use_pre_mvp) {
        const size_t pbase = (static_cast<size_t>(default_pos_mtx) * 4u) & 0xFFu;
        const float* pm = &xf_pos_mtx_[pbase];
        if (xf_proj_type_ == 0u) {
            for (int c = 0; c < 4; ++c) {
                mvp[0 + c]  = xf_proj_[0] * pm[0 + c] + xf_proj_[1] * pm[8 + c];
                mvp[4 + c]  = xf_proj_[2] * pm[4 + c] + xf_proj_[3] * pm[8 + c];
                mvp[8 + c]  = xf_proj_[4] * pm[8 + c];
                mvp[12 + c] = -pm[8 + c];
            }
            mvp[11] += xf_proj_[5];
        } else {
            for (int c = 0; c < 4; ++c) {
                mvp[0 + c]  = xf_proj_[0] * pm[0 + c];
                mvp[4 + c]  = xf_proj_[2] * pm[4 + c];
                mvp[8 + c]  = xf_proj_[4] * pm[8 + c];
                mvp[12 + c] = 0.0f;
            }
            mvp[3]  += xf_proj_[1];
            mvp[7]  += xf_proj_[3];
            mvp[11] += xf_proj_[5];
            mvp[15]  = 1.0f;
        }
    }

    for (uint16_t vi = 0; vi < vtx_count && pos < vtx_bytes; ++vi) {
        uint8_t pos_mtx = default_pos_mtx;
        if (has_pmidx) {
            pos_mtx = vtx_data[pos++] & 0x3Fu;
        }
        uint32_t vtx_tmidx[8];
        if (any_tmidx) {
            for (uint32_t t = 0; t < 8u; ++t) {
                vtx_tmidx[t] = has_tmidx[t] ? (vtx_data[pos++] & 0x3Fu) : tc_midx_def[t];
            }
        } else {
            std::memcpy(vtx_tmidx, tc_midx_def, sizeof(vtx_tmidx));
        }

        // Position
        float px = 0.0f, py = 0.0f, pz = 0.0f;
        if (pos_attr == 1u) {
            size_t adv = 0;
            px = read_comp(vtx_data + pos, pos_fmt, pos_shft, adv); pos += adv;
            py = read_comp(vtx_data + pos, pos_fmt, pos_shft, adv); pos += adv;
            if (pos_cnt == 3u) { pz = read_comp(vtx_data + pos, pos_fmt, pos_shft, adv); pos += adv; }
        } else if (pos_attr >= 2u) {
            const uint32_t idx = (pos_attr == 2u) ? vtx_data[pos++] : be16(vtx_data + pos);
            if (pos_attr == 3u) pos += 2u;
            if (const uint8_t* p = mem_.translate_range(pos_va + idx * pos_stride, pos_elem_bytes)) {
                if (pos_fmt == 4u) {
                    px = be_f32(p);
                    py = be_f32(p + 4);
                    if (pos_cnt == 3u) pz = be_f32(p + 8);
                } else if (pos_fmt == 3u) {
                    const float sc = kInvPow2[pos_shft & 31u];
                    px = static_cast<float>(static_cast<int16_t>(be16(p))) * sc;
                    py = static_cast<float>(static_cast<int16_t>(be16(p + 2))) * sc;
                    if (pos_cnt == 3u) pz = static_cast<float>(static_cast<int16_t>(be16(p + 4))) * sc;
                } else {
                    size_t adv = 0, off = 0;
                    px = read_comp(p + off, pos_fmt, pos_shft, adv); off += adv;
                    py = read_comp(p + off, pos_fmt, pos_shft, adv); off += adv;
                    if (pos_cnt == 3u) { pz = read_comp(p + off, pos_fmt, pos_shft, adv); }
                }
            }
        }

        // Normal (skip decoding completely if neither lighting nor texgen needs normals!)
        float nx = 0.0f, ny = 0.0f, nz = 1.0f;
        bool has_nrm = false;
        if (nrm_attr == 1u) {
            if (decode_nrm) {
                size_t adv = 0, off = pos;
                nx = read_comp(vtx_data + off, nrm_fmt, nrm_shft, adv); off += adv;
                ny = read_comp(vtx_data + off, nrm_fmt, nrm_shft, adv); off += adv;
                nz = read_comp(vtx_data + off, nrm_fmt, nrm_shft, adv);
                has_nrm = true;
            }
            pos += nrm_skip_direct;
        } else if (nrm_attr >= 2u) {
            if (decode_nrm) {
                const uint32_t idx = (nrm_attr == 2u) ? vtx_data[pos] : be16(vtx_data + pos);
                if (const uint8_t* p = mem_.translate_range(nrm_va + idx * nrm_stride, nrm_elem_bytes)) {
                    size_t adv = 0, off = 0;
                    nx = read_comp(p + off, nrm_fmt, nrm_shft, adv); off += adv;
                    ny = read_comp(p + off, nrm_fmt, nrm_shft, adv); off += adv;
                    nz = read_comp(p + off, nrm_fmt, nrm_shft, adv);
                    has_nrm = true;
                }
            }
            pos += nrm_skip_idx;
        }

        // Color 0 & 1
        float vtx_col0[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        bool has_vtx_col0 = false;
        if (ca0 == 1u) {
            size_t adv = 0;
            read_color(vtx_data + pos, cfmt0, vtx_col0, adv);
            has_vtx_col0 = true;
            pos += adv;
        } else if (ca0 >= 2u) {
            const uint32_t idx = (ca0 == 2u) ? vtx_data[pos++] : be16(vtx_data + pos);
            if (ca0 == 3u) pos += 2u;
            if (const uint8_t* p = mem_.translate_range(clr0_va + idx * clr0_stride, clr0_elem_bytes)) {
                size_t adv = 0;
                read_color(p, cfmt0, vtx_col0, adv);
                has_vtx_col0 = true;
            }
        }
        pos += c1_skip;

        DrawVertex dv;
        float vx = 0.0f, vy = 0.0f, vz = 0.0f;
        if (use_pre_mvp) {
            dv.x = mvp[0]  * px + mvp[1]  * py + mvp[2]  * pz + mvp[3];
            dv.y = mvp[4]  * px + mvp[5]  * py + mvp[6]  * pz + mvp[7];
            dv.z = mvp[8]  * px + mvp[9]  * py + mvp[10] * pz + mvp[11];
            dv.w = mvp[12] * px + mvp[13] * py + mvp[14] * pz + mvp[15];
        } else {
            const size_t pbase = (static_cast<size_t>(pos_mtx) * 4u) & 0xFFu;
            const float* pm = &xf_pos_mtx_[pbase];
            vx = pm[0] * px + pm[1] * py + pm[2] * pz + pm[3];
            vy = pm[4] * px + pm[5] * py + pm[6] * pz + pm[7];
            vz = pm[8] * px + pm[9] * py + pm[10] * pz + pm[11];
            if (xf_proj_type_ == 0u) {
                dv.x = xf_proj_[0] * vx + xf_proj_[1] * vz;
                dv.y = xf_proj_[2] * vy + xf_proj_[3] * vz;
                dv.z = xf_proj_[4] * vz + xf_proj_[5];
                dv.w = -vz;
            } else {
                dv.x = xf_proj_[0] * vx + xf_proj_[1];
                dv.y = xf_proj_[2] * vy + xf_proj_[3];
                dv.z = xf_proj_[4] * vz + xf_proj_[5];
                dv.w = 1.0f;
            }
        }

        // Evaluate GX Color Channel 0
        const bool mat_from_vtx_c = ((cctrl & 1u) != 0u) && has_vtx_col0;
        const bool mat_from_vtx_a = ((actrl & 1u) != 0u) && has_vtx_col0;
        float col0[4] = {
            mat_from_vtx_c ? vtx_col0[0] : reg_mat[0],
            mat_from_vtx_c ? vtx_col0[1] : reg_mat[1],
            mat_from_vtx_c ? vtx_col0[2] : reg_mat[2],
            mat_from_vtx_a ? vtx_col0[3] : reg_mat[3],
        };
        if (light_en) {
            float accum[3] = {
                (amb_from_vtx && has_vtx_col0) ? vtx_col0[0] : reg_amb[0],
                (amb_from_vtx && has_vtx_col0) ? vtx_col0[1] : reg_amb[1],
                (amb_from_vtx && has_vtx_col0) ? vtx_col0[2] : reg_amb[2],
            };
            if (lmask != 0u) {
                const size_t nbase = (static_cast<size_t>(pos_mtx) * 3u) % 96u;
                const float* nm = &xf_nrm_mtx_[nbase];
                float vnx = nm[0] * nx + nm[1] * ny + nm[2] * nz;
                float vny = nm[3] * nx + nm[4] * ny + nm[5] * nz;
                float vnz = nm[6] * nx + nm[7] * ny + nm[8] * nz;
                const float nlen2 = vnx * vnx + vny * vny + vnz * vnz;
                if (nlen2 > 1e-12f) {
                    const float inv_nlen = 1.0f / std::sqrt(nlen2);
                    vnx *= inv_nlen; vny *= inv_nlen; vnz *= inv_nlen;
                } else if (!has_nrm) {
                    vnx = 0.0f; vny = 0.0f; vnz = 1.0f;
                }
                for (uint32_t m = lmask; m != 0u; m &= (m - 1u)) {
                    const uint32_t li = static_cast<uint32_t>(std::countr_zero(m));
                    const auto& lt = xf_lights_[li];
                    float lx = lt.pos[0] - vx;
                    float ly = lt.pos[1] - vy;
                    float lz = lt.pos[2] - vz;
                    const float d2 = lx * lx + ly * ly + lz * lz;
                    const float d = std::sqrt(std::max(d2, 1e-8f));
                    const float inv_d = 1.0f / d;
                    lx *= inv_d; ly *= inv_d; lz *= inv_d;
                    float dot = vnx * lx + vny * ly + vnz * lz;
                    if (diff_fn == 2u) dot = std::max(0.0f, dot);
                    else if (diff_fn == 0u) dot = 1.0f;
                    float att = 1.0f;
                    if (att_en) {
                        const float att_denom = lt.dist_att[0] + lt.dist_att[1] * d + lt.dist_att[2] * d2;
                        if (att_denom > 1e-5f) {
                            att = std::clamp(1.0f / att_denom, 0.0f, 1.0f);
                        }
                    }
                    const float w = dot * att;
                    accum[0] += lt.color[0] * w;
                    accum[1] += lt.color[1] * w;
                    accum[2] += lt.color[2] * w;
                }
            }
            col0[0] *= std::clamp(accum[0], 0.0f, 1.0f);
            col0[1] *= std::clamp(accum[1], 0.0f, 1.0f);
            col0[2] *= std::clamp(accum[2], 0.0f, 1.0f);
        }

        // TexCoords (fast S16/F32 indexed path + safe bounds check)
        float raw_u[8], raw_v[8];
        for (uint32_t t = 0; t < max_active_tc; ++t) {
            const uint32_t ta = tc_attr[t];
            if (ta == 0u) { raw_u[t] = 0.0f; raw_v[t] = 0.0f; continue; }
            if (ta == 1u) {
                size_t adv = 0;
                raw_u[t] = read_comp(vtx_data + pos, tc_fmt[t], tc_shft[t], adv); pos += adv;
                raw_v[t] = (tc_cnt[t] == 1u) ? read_comp(vtx_data + pos, tc_fmt[t], tc_shft[t], adv) : 0.0f;
                if (tc_cnt[t] == 1u) pos += adv;
            } else {
                const uint32_t idx = (ta == 2u) ? vtx_data[pos++] : be16(vtx_data + pos);
                if (ta == 3u) pos += 2u;
                if (const uint8_t* p = mem_.translate_range(tc_va[t] + idx * tc_stride[t], tc_elem_bytes[t])) {
                    if (tc_fmt[t] == 3u) {
                        const float sc = kInvPow2[tc_shft[t] & 31u];
                        raw_u[t] = static_cast<float>(static_cast<int16_t>(be16(p))) * sc;
                        raw_v[t] = (tc_cnt[t] == 1u) ? (static_cast<float>(static_cast<int16_t>(be16(p + 2))) * sc) : 0.0f;
                    } else if (tc_fmt[t] == 4u) {
                        raw_u[t] = be_f32(p);
                        raw_v[t] = (tc_cnt[t] == 1u) ? be_f32(p + 4) : 0.0f;
                    } else {
                        size_t adv = 0;
                        raw_u[t] = read_comp(p, tc_fmt[t], tc_shft[t], adv);
                        raw_v[t] = (tc_cnt[t] == 1u) ? read_comp(p + adv, tc_fmt[t], tc_shft[t], adv) : 0.0f;
                    }
                } else {
                    raw_u[t] = 0.0f;
                    raw_v[t] = 0.0f;
                }
            }
        }

        dv.r = col0[0];
        dv.g = col0[1];
        dv.b = col0[2];
        dv.a = col0[3];
        for (uint32_t t = 0; t < num_texgens; ++t) {
            const uint32_t sr = tc_src_row[t];
            float in0 = 0.0f, in1 = 0.0f, in2 = 1.0f;
            if (sr == 0u) {
                // GX_TG_POS (used for projected shadow maps / world-space UVs)
                in0 = px; in1 = py; in2 = pz;
            } else if (sr == 1u) {
                // GX_TG_NRM (sphere / environment mapping)
                in0 = nx; in1 = ny; in2 = nz;
            } else if (sr >= 5u && sr < 13u) {
                const uint32_t si = sr - 5u;
                in0 = (si < max_active_tc) ? raw_u[si] : 0.0f;
                in1 = (si < max_active_tc) ? raw_v[si] : 0.0f;
                in2 = (tc_input_form[t] != 0u) ? 0.0f : 1.0f;
            } else {
                in0 = (t < max_active_tc) ? raw_u[t] : 0.0f;
                in1 = (t < max_active_tc) ? raw_v[t] : 0.0f;
                in2 = 1.0f;
            }

            const uint32_t midx = vtx_tmidx[t];
            float sx = in0, sy = in1, sz = in2;
            const bool is_stq = (tc_proj[t] != 0u);
            if (midx < 60u) {
                const size_t base = (static_cast<size_t>(midx) * 4u) & 0xFFu;
                const float* m = &xf_pos_mtx_[base];
                sx = m[0] * in0 + m[1] * in1 + m[2] * in2 + m[3];
                sy = m[4] * in0 + m[5] * in1 + m[6] * in2 + m[7];
                sz = (is_stq || xf_dual_tex_enable_) ? (m[8] * in0 + m[9] * in1 + m[10] * in2 + m[11]) : 1.0f;
            }

            if (xf_dual_tex_enable_) {
                const uint32_t dinfo = xf_dual_info_[t];
                if ((dinfo & 0x100u) != 0u) {
                    const float len2 = sx * sx + sy * sy + sz * sz;
                    if (len2 > 1e-12f) {
                        const float inv = 1.0f / std::sqrt(len2);
                        sx *= inv; sy *= inv; sz *= inv;
                    }
                }
                const uint32_t didx = dinfo & 0x3Fu;
                if (didx < 61u) {
                    const size_t dbase = (static_cast<size_t>(didx) * 4u) & 0xFFu;
                    const float* dm = &xf_dual_mtx_[dbase];
                    const float ds = dm[0] * sx + dm[1] * sy + dm[2] * sz + dm[3];
                    const float dt = dm[4] * sx + dm[5] * sy + dm[6] * sz + dm[7];
                    const float dq = dm[8] * sx + dm[9] * sy + dm[10] * sz + dm[11];
                    if (std::fabs(dq) > 1e-6f) {
                        sx = ds / dq;
                        sy = dt / dq;
                    } else {
                        sx = ds;
                        sy = dt;
                    }
                } else if (is_stq && std::fabs(sz) > 1e-6f) {
                    sx /= sz;
                    sy /= sz;
                }
            } else if (is_stq && std::fabs(sz) > 1e-6f) {
                sx /= sz;
                sy /= sz;
            }

            dv.u[t] = sx;
            dv.v[t] = sy;
        }
        scratch_verts_.push_back(dv);
    }
}

uint32_t GxFifoProcessor::assemble_primitives(uint8_t prim, uint8_t cull_mode, uint32_t first_vert) {
    auto& out_verts = current_frame_.vertices;
    auto emit_tri = [&](const DrawVertex& a, const DrawVertex& b, const DrawVertex& c) {
        // Clip-space frustum & backface culling (huge speedup on large 3D scenes like Mimin Island)
        if (a.w <= 0.0f && b.w <= 0.0f && c.w <= 0.0f) return;
        if (a.w > 0.0f && b.w > 0.0f && c.w > 0.0f) {
            if ((a.x < -a.w && b.x < -b.w && c.x < -c.w) ||
                (a.x >  a.w && b.x >  b.w && c.x >  c.w) ||
                (a.y < -a.w && b.y < -b.w && c.y < -c.w) ||
                (a.y >  a.w && b.y >  b.w && c.y >  c.w) ||
                (a.z < -a.w && b.z < -b.w && c.z < -c.w) ||
                (a.z >  0.0f && b.z >  0.0f && c.z >  0.0f)) {
                return;
            }
            if (cull_mode != 0u) {
                const float sa = (b.x * a.w - a.x * b.w) * (a.y * c.w - c.y * a.w) -
                                 (a.y * b.w - b.y * a.w) * (c.x * a.w - a.x * c.w);
                if (cull_mode == 1u && sa <= 0.0f) return; // Cull back-facing
                if (cull_mode == 2u && sa >= 0.0f) return; // Cull front-facing
            }
        }
        out_verts.push_back(a);
        out_verts.push_back(b);
        out_verts.push_back(c);
    };

    const size_t nv = scratch_verts_.size();
    switch (prim) {
        case 0x80u: // GX_QUADS
        case 0x88u: // GX_QUADS_2
            for (size_t k = 0; k + 3u < nv; k += 4u) {
                emit_tri(scratch_verts_[k + 0u], scratch_verts_[k + 1u], scratch_verts_[k + 2u]);
                emit_tri(scratch_verts_[k + 0u], scratch_verts_[k + 2u], scratch_verts_[k + 3u]);
            }
            break;
        case 0x90u: // GX_TRIANGLES
            for (size_t k = 0; k + 2u < nv; k += 3u) {
                emit_tri(scratch_verts_[k + 0u], scratch_verts_[k + 1u], scratch_verts_[k + 2u]);
            }
            break;
        case 0x98u: // GX_TRIANGLESTRIP
            for (size_t k = 0; k + 2u < nv; ++k) {
                if ((k & 1u) == 0u) {
                    emit_tri(scratch_verts_[k + 0u], scratch_verts_[k + 1u], scratch_verts_[k + 2u]);
                } else {
                    emit_tri(scratch_verts_[k + 1u], scratch_verts_[k + 0u], scratch_verts_[k + 2u]);
                }
            }
            break;
        case 0xA0u: // GX_TRIANGLEFAN
            for (size_t k = 1u; k + 1u < nv; ++k) {
                emit_tri(scratch_verts_[0], scratch_verts_[k], scratch_verts_[k + 1u]);
            }
            break;
        default:
            return 0u;
    }
    return static_cast<uint32_t>(out_verts.size()) - first_vert;
}

void GxFifoProcessor::build_and_push_draw_call(uint32_t first_vert, uint32_t added,
                                               uint8_t cull_mode, uint32_t genmode) {
    DrawCall dc;
    dc.first_vertex = first_vert;
    dc.vertex_count = added;
    const uint32_t sc_tl = bp_regs_[0x20u];
    const uint32_t sc_br = bp_regs_[0x21u];
    const uint32_t sc_off_reg = bp_regs_[0x59u];
    const int32_t off_x = (sc_off_reg != 0u) ? static_cast<int32_t>((sc_off_reg & 0x3FFu) << 1u) : 342;
    const int32_t off_y = (sc_off_reg != 0u) ? static_cast<int32_t>(((sc_off_reg >> 10u) & 0x3FFu) << 1u) : 342;

    dc.vp_w = std::fabs(xf_vp_[0]) * 2.0f;
    dc.vp_h = std::fabs(xf_vp_[1]) * 2.0f;
    dc.vp_x = xf_vp_[3] - std::fabs(xf_vp_[0]) - static_cast<float>(off_x);
    dc.vp_y = xf_vp_[4] - std::fabs(xf_vp_[1]) - static_cast<float>(off_y);
    if (xf_vp_[2] != 0.0f || xf_vp_[5] != 0.0f) {
        float z0 = std::clamp((xf_vp_[5] - xf_vp_[2]) / 16777215.0f, 0.0f, 1.0f);
        float z1 = std::clamp(xf_vp_[5] / 16777215.0f, 0.0f, 1.0f);
        if (z0 > z1) std::swap(z0, z1);
        dc.vp_min_z = z0;
        dc.vp_max_z = z1;
    }

    if (sc_br != 0u) {
        const int32_t sx0 = std::max<int32_t>(0, static_cast<int32_t>((sc_tl >> 12u) & 0x7FFu) - off_x);
        const int32_t sy0 = std::max<int32_t>(0, static_cast<int32_t>(sc_tl & 0x7FFu) - off_y);
        const int32_t sx1 = std::max<int32_t>(0, static_cast<int32_t>((sc_br >> 12u) & 0x7FFu) - off_x + 1);
        const int32_t sy1 = std::max<int32_t>(0, static_cast<int32_t>(sc_br & 0x7FFu) - off_y + 1);
        if (sx1 > sx0 && sy1 > sy0) {
            dc.scissor_x = static_cast<uint32_t>(sx0);
            dc.scissor_y = static_cast<uint32_t>(sy0);
            dc.scissor_w = static_cast<uint32_t>(sx1 - sx0);
            dc.scissor_h = static_cast<uint32_t>(sy1 - sy0);
        } else {
            dc.scissor_x = 0u;
            dc.scissor_y = 0u;
            dc.scissor_w = 0u;
            dc.scissor_h = 0u;
        }
    }

    const uint32_t cmode0 = bp_regs_[0x41u];
    dc.blend_enable = (cmode0 & 1u) != 0u;
    dc.color_update = (cmode0 & (1u << 3u)) != 0u;
    dc.alpha_update = (cmode0 & (1u << 4u)) != 0u;
    dc.dst_factor = static_cast<uint8_t>((cmode0 >> 5u) & 7u);
    dc.src_factor = static_cast<uint8_t>((cmode0 >> 8u) & 7u);
    dc.blend_subtract = dc.blend_enable && ((cmode0 & (1u << 11u)) != 0u);

    const uint32_t zmode = bp_regs_[0x40u];
    dc.depth_enable = (zmode & 1u) != 0u;
    dc.depth_func = static_cast<uint8_t>((zmode >> 1u) & 7u);
    dc.depth_write = (zmode & (1u << 4u)) != 0u;

    dc.cull_mode = cull_mode;
    const uint32_t num_stages = std::clamp(((genmode >> 10u) & 0xFu) + 1u, 1u, 16u);
    dc.num_tev_stages = static_cast<uint8_t>(num_stages);
    dc.alpha_cmp = bp_regs_[0xF3u];

    // Decode Wii GX fog registers (BP 0xEE..0xF2)
    const uint32_t fog_p3 = bp_regs_[0xF1u];
    const uint8_t fog_fsel = static_cast<uint8_t>((fog_p3 >> 21u) & 7u);
    if (fog_fsel != 0u) {
        const uint32_t fog_p0 = bp_regs_[0xEEu];
        const uint32_t fog_p1 = bp_regs_[0xEFu];
        const uint32_t fog_p2 = bp_regs_[0xF0u];
        const uint32_t fog_col = bp_regs_[0xF2u];
        const uint32_t a_bits = (fog_p0 & 0xFFFFFu) << 12u;
        const uint32_t c_bits = (fog_p3 & 0xFFFFFu) << 12u;
        const uint32_t b_mag = fog_p1 & 0xFFFFFFu;
        const uint32_t b_shift = std::min<uint32_t>(fog_p2 & 0x1Fu, 24u);
        dc.fog_type = fog_fsel;
        dc.fog_ortho = ((fog_p3 >> 20u) & 1u) != 0u;
        dc.fog_a = std::bit_cast<float>(a_bits);
        dc.fog_b_mag = static_cast<float>(b_mag) / 16777216.0f;
        dc.fog_b_scale = 1.0f / static_cast<float>(1u << b_shift);
        dc.fog_c = std::bit_cast<float>(c_bits);
        dc.fog_color[0] = static_cast<float>((fog_col >> 16u) & 0xFFu) / 255.0f;
        dc.fog_color[1] = static_cast<float>((fog_col >> 8u) & 0xFFu) / 255.0f;
        dc.fog_color[2] = static_cast<float>(fog_col & 0xFFu) / 255.0f;
        if (!std::isfinite(dc.fog_a) || !std::isfinite(dc.fog_c)) {
            dc.fog_type = 0u;
        }
    }

    std::memcpy(dc.tev_reg, tev_reg_, sizeof(dc.tev_reg));
    std::memcpy(dc.konst_reg, konst_reg_, sizeof(dc.konst_reg));

    // Extract 4 TEV swap tables from BP 0xF6..0xFD bits 0..3
    for (uint32_t t = 0; t < 4u; ++t) {
        const uint32_t lo = bp_regs_[0xF6u + t * 2u] & 0xFu; // R(bits 0..1), G(bits 2..3)
        const uint32_t hi = bp_regs_[0xF7u + t * 2u] & 0xFu; // B(bits 0..1), A(bits 2..3)
        dc.swap_tables[t] = static_cast<uint8_t>(lo | (hi << 4u));
    }

    for (uint32_t s = 0; s < num_stages; ++s) {
        auto& stg = dc.tev_stages[s];
        stg.color_env = bp_regs_[0xC0u + s * 2u];
        stg.alpha_env = bp_regs_[0xC1u + s * 2u];
        stg.ras_swap = static_cast<uint8_t>(stg.alpha_env & 3u);
        stg.tex_swap = static_cast<uint8_t>((stg.alpha_env >> 2u) & 3u);
        const uint32_t tref = bp_regs_[0x28u + (s >> 1u)];
        const uint32_t tshift = (s & 1u) ? 12u : 0u;
        stg.tex_map = static_cast<uint8_t>((tref >> (tshift + 0u)) & 7u);
        stg.tex_coord = static_cast<uint8_t>((tref >> (tshift + 3u)) & 7u);
        stg.tex_enable = ((tref >> (tshift + 6u)) & 1u) != 0u;
        stg.ras_chan = static_cast<uint8_t>((tref >> (tshift + 7u)) & 7u);

        const uint32_t ksel = bp_regs_[0xF6u + (s >> 1u)];
        const uint32_t kshift = (s & 1u) ? 14u : 4u;
        stg.kcolor_sel = static_cast<uint8_t>((ksel >> kshift) & 0x1Fu);
        stg.kalpha_sel = static_cast<uint8_t>((ksel >> (kshift + 5u)) & 0x1Fu);

        if (stg.tex_enable && !dc.tex_bound[stg.tex_map]) {
            const auto& ts = tex_slots_[stg.tex_map];
            if (ts.image3 != 0u) {
                const uint16_t tw = static_cast<uint16_t>((ts.image0 & 0x3FFu) + 1u);
                const uint16_t th = static_cast<uint16_t>(((ts.image0 >> 10u) & 0x3FFu) + 1u);
                const uint8_t tfmt = static_cast<uint8_t>((ts.image0 >> 20u) & 0xFu);
                const uint32_t taddr = phys_to_va((ts.image3 & 0xFFFFFFu) << 5u);
                const uint32_t tlut_off = (ts.tlut & 0x3FFu) << 9u;
                const uint8_t tlut_fmt = static_cast<uint8_t>((ts.tlut >> 10u) & 3u);
                const bool paletted = (tfmt >= 8u && tfmt <= 10u);
                const uint32_t thash = paletted ? hash_tlut_slice(tfmt, tlut_off, tlut_fmt) : 0u;
                const TextureKey key{
                    taddr, tw, th, tfmt,
                    paletted ? tlut_fmt : uint8_t{0},
                    paletted ? tlut_off : 0u,
                    thash,
                };
                const uint32_t dhash = hash_texture_ram(taddr, tw, th, tfmt, thash);
                dc.tex_bound[stg.tex_map] = true;
                dc.tex_keys[stg.tex_map] = key;
                dc.tex_data_hash[stg.tex_map] = dhash;
                dc.tex_wrap_s[stg.tex_map] = static_cast<uint8_t>(ts.mode0 & 3u);
                dc.tex_wrap_t[stg.tex_map] = static_cast<uint8_t>((ts.mode0 >> 2u) & 3u);
                (void)get_or_decode_texture(key, dhash);
            }
        }
    }

    ++total_draw_calls_;
    draw_state_dirty_ = false;
    current_frame_.draws.push_back(std::move(dc));
}

void GxFifoProcessor::handle_draw(uint8_t cmd, uint16_t vtx_count, const uint8_t* vtx_data, size_t vtx_bytes) {
    if (vtx_count == 0u || vtx_bytes == 0u) {
        return;
    }
    const uint32_t genmode = bp_regs_[0x00u];
    const uint8_t cull_mode = static_cast<uint8_t>((genmode >> 14u) & 3u);
    if (cull_mode == 3u) {
        return; // GX_CULL_ALL
    }

    decode_draw_vertices(cmd & 7u, vtx_count, vtx_data, vtx_bytes);

    const uint32_t first_vert = static_cast<uint32_t>(current_frame_.vertices.size());
    const uint32_t added = assemble_primitives(cmd & 0xF8u, cull_mode, first_vert);
    if (added == 0u) {
        return;
    }

    total_triangles_ += added / 3u;

    // Batch consecutive draws with identical BP/XF pipeline state into a single DrawCall!
    if (!draw_state_dirty_ && !current_frame_.draws.empty()) {
        auto& prev = current_frame_.draws.back();
        if (prev.first_vertex + prev.vertex_count == first_vert) {
            prev.vertex_count += added;
            return;
        }
    }

    build_and_push_draw_call(first_vert, added, cull_mode, genmode);
}

} // namespace cr::gx
