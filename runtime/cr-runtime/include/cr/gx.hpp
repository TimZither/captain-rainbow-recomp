#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <unordered_map>
#include <vector>

#include "cr/memory.hpp"

namespace cr::gx {

// Decoded vertex in clip/NDC space ready for GPU or software rasterization
struct DrawVertex {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 1.0f;
    float r = 1.0f;
    float g = 1.0f;
    float b = 1.0f;
    float a = 1.0f;
    float u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
};

struct TextureKey {
    uint32_t addr = 0;
    uint16_t width = 0;
    uint16_t height = 0;
    uint8_t format = 0;
    uint8_t tlut_fmt = 0;
    uint32_t tlut_off = 0;
    uint32_t tlut_hash = 0;

    bool operator==(const TextureKey& o) const noexcept {
        return addr == o.addr && width == o.width && height == o.height &&
               format == o.format && tlut_fmt == o.tlut_fmt &&
               tlut_off == o.tlut_off && tlut_hash == o.tlut_hash;
    }
};

struct TextureKeyHash {
    size_t operator()(const TextureKey& k) const noexcept {
        size_t h = std::hash<uint32_t>{}(k.addr);
        h ^= (std::hash<uint32_t>{}((static_cast<uint32_t>(k.width) << 16u) | k.height) << 1u);
        h ^= (std::hash<uint32_t>{}((static_cast<uint32_t>(k.format) << 8u) | k.tlut_fmt) << 2u);
        h ^= (std::hash<uint32_t>{}(k.tlut_hash ^ k.tlut_off) << 3u);
        return h;
    }
};

struct DecodedTexture {
    uint16_t width = 0;
    uint16_t height = 0;
    uint32_t data_hash = 0;
    std::vector<uint8_t> rgba8; // width * height * 4
};

struct TevStage {
    uint32_t color_env = 0;
    uint32_t alpha_env = 0;
    uint8_t tex_map = 0;
    uint8_t tex_coord = 0;
    bool tex_enable = false;
    uint8_t ras_chan = 0;
    uint8_t kcolor_sel = 0;
    uint8_t kalpha_sel = 0;
    uint8_t ras_swap = 0;
    uint8_t tex_swap = 0;
};

// Well-known TEV stage environment patterns shared by Metal & software fast paths
inline constexpr uint32_t kTevColorPassRas = 0x08FFFAu;
inline constexpr uint32_t kTevAlphaPassRas = 0x08FFD0u;
inline constexpr uint32_t kTevColorModTexRas = 0x08F8AFu;
inline constexpr uint32_t kTevAlphaModTexRas = 0x08F2F0u;
inline constexpr uint32_t kTevColorNw4rKonstC1 = 0x08F40Eu;
inline constexpr uint32_t kTevAlphaNw4rPassPrev = 0x08FF80u;

struct DrawCall {
    uint32_t first_vertex = 0; // Index into FramePacket::vertices (3 vertices per triangle)
    uint32_t vertex_count = 0;
    // Multi-texture slots (0..7)
    std::array<bool, 8> tex_bound = {};
    std::array<TextureKey, 8> tex_keys = {};
    std::array<uint32_t, 8> tex_data_hash = {};
    std::array<uint8_t, 8> tex_wrap_s = {};
    std::array<uint8_t, 8> tex_wrap_t = {};
    // Full GX TEV pipeline state
    uint8_t num_tev_stages = 1;
    std::array<TevStage, 16> tev_stages = {};
    // 4 TEV swap tables (each 4 channel indices 0..3 packed into 8 bits: r | g<<2 | b<<4 | a<<6)
    std::array<uint8_t, 4> swap_tables = {0xE4u, 0xE4u, 0xE4u, 0xE4u};
    float tev_reg[4][4] = {
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
        {1.0f, 1.0f, 1.0f, 1.0f},
        {1.0f, 1.0f, 1.0f, 1.0f},
    };
    float konst_reg[4][4] = {
        {1.0f, 1.0f, 1.0f, 1.0f},
        {1.0f, 1.0f, 1.0f, 1.0f},
        {1.0f, 1.0f, 1.0f, 1.0f},
        {1.0f, 1.0f, 1.0f, 1.0f},
    };
    uint32_t alpha_cmp = 0x003F0000u; // default ALWAYS AND ALWAYS
    // Blend, write-mask, depth, and cull state
    bool blend_enable = false;
    bool color_update = true;
    bool alpha_update = true;
    uint8_t src_factor = 4; // SRC_ALPHA
    uint8_t dst_factor = 5; // INV_SRC_ALPHA
    bool blend_subtract = false;
    bool depth_enable = false;
    bool depth_write = false;
    uint8_t depth_func = 3; // LEQUAL
    uint8_t cull_mode = 0;  // 0=NONE, 1=BACK, 2=FRONT, 3=ALL
    float vp_x = 0.0f;
    float vp_y = 0.0f;
    float vp_w = 640.0f;
    float vp_h = 480.0f;
    float vp_min_z = 0.0f;
    float vp_max_z = 1.0f;
    uint32_t scissor_x = 0;
    uint32_t scissor_y = 0;
    uint32_t scissor_w = 640;
    uint32_t scissor_h = 480;
    // GX Fog state (BP 0xEE..0xF2)
    uint8_t fog_type = 0;   // 0=NONE, 2=LIN, 4=EXP, 5=EXP2, 6=REVEXP, 7=REVEXP2
    bool fog_ortho = false; // true = orthographic fog, false = perspective fog
    float fog_a = 0.0f;
    float fog_b_mag = 0.0f;
    float fog_b_scale = 1.0f;
    float fog_c = 0.0f;
    float fog_color[3] = {0.0f, 0.0f, 0.0f};
};

struct EfbCopyOp {
    uint32_t draw_end = 0; // Render draws up to this index before copying EFB -> texture
    uint32_t src_x = 0;
    uint32_t src_y = 0;
    uint32_t src_w = 0;
    uint32_t src_h = 0;
    uint32_t dst_va = 0;
    uint32_t dst_w = 0;
    uint32_t dst_h = 0;
    uint8_t copy_fmt = 0;
    bool is_depth_copy = false;
    bool clear_after = false;
    float clear_color[4] = {0.0f, 0.0f, 0.0f, 1.0f};
};

struct FramePacket {
    uint32_t frame_index = 0;
    uint32_t disp_src_x = 0;
    uint32_t disp_src_y = 0;
    uint32_t disp_src_w = 640;
    uint32_t disp_src_h = 480;
    float clear_color[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    std::vector<DrawVertex> vertices;
    std::vector<DrawCall> draws;
    std::vector<EfbCopyOp> efb_copies;
};

// Decode GC/Wii tiled texture from guest RAM into RGBA8.
bool decode_gx_texture(const Memory& mem,
                       uint32_t guest_addr,
                       uint16_t width,
                       uint16_t height,
                       uint8_t format,
                       const uint8_t* tmem,
                       uint32_t tlut_tmem_off,
                       uint8_t tlut_fmt,
                       std::vector<uint8_t>& out_rgba8);

class GxFifoProcessor {
public:
    using FrameReadyFn = std::function<void(const FramePacket&, const GxFifoProcessor&)>;

    explicit GxFifoProcessor(const Memory& mem);

    void reset();
    void set_frame_callback(FrameReadyFn cb) { on_frame_ = std::move(cb); }

    // Feed raw bytes written to GX Write-Gather Pipe (0xCC008000).
    void write_wgpipe(const void* data, size_t size);

    // Flush current accumulated draw calls as a frame (e.g. on EFB copy or VIWaitForRetrace).
    void present_frame();

    [[nodiscard]] const DecodedTexture* get_or_decode_texture(const TextureKey& key, uint32_t data_hash = 0u) const;
    void release_cpu_texture_pixels(const TextureKey& key) const noexcept;
    void set_max_tex_cache_bytes(size_t max_bytes) noexcept { max_tex_cache_bytes_ = max_bytes; }
    [[nodiscard]] size_t tex_cache_bytes() const noexcept { return tex_cache_bytes_; }

    // Pin all textures decoded/accessed during an active render or upload pass so LRU eviction
    // cannot invalidate raw DecodedTexture* pointers held by the renderer or GPU uploader.
    void begin_cpu_tex_pin() const noexcept {
        if (tex_pin_depth_++ == 0u) {
            tex_pin_epoch_ = ++tex_lru_tick_;
        }
    }
    void end_cpu_tex_pin() const {
        if (tex_pin_depth_ > 0u && --tex_pin_depth_ == 0u) {
            if (tex_cache_bytes_ > max_tex_cache_bytes_ || tex_cache_.size() >= 4096u) {
                evict_cpu_tex_cache_if_needed(0u);
            }
        }
    }
    struct ScopedCpuTexPin {
        const GxFifoProcessor& gx;
        explicit ScopedCpuTexPin(const GxFifoProcessor& g) noexcept : gx(g) { gx.begin_cpu_tex_pin(); }
        ~ScopedCpuTexPin() { gx.end_cpu_tex_pin(); }
        ScopedCpuTexPin(const ScopedCpuTexPin&) = delete;
        ScopedCpuTexPin& operator=(const ScopedCpuTexPin&) = delete;
    };

    // Notify GX that guest RAM at [addr] was dynamically updated (e.g., OSFont dynamic glyph write).
    void notify_dynamic_tex_write(uint32_t addr) noexcept {
        ++dynamic_tex_gen_[addr];
        draw_state_dirty_ = true;
    }

    [[nodiscard]] uint64_t total_wg_bytes() const noexcept { return total_wg_bytes_; }
    [[nodiscard]] uint64_t total_draw_calls() const noexcept { return total_draw_calls_; }
    [[nodiscard]] uint64_t total_triangles() const noexcept { return total_triangles_; }
    [[nodiscard]] uint32_t efb_copy_count() const noexcept { return efb_copy_count_; }
    [[nodiscard]] uint32_t tex_inval_count() const noexcept { return tex_inval_count_; }
    [[nodiscard]] bool has_pending_draws() const noexcept { return !current_frame_.draws.empty(); }

private:
    void process_stream(const uint8_t* buf, size_t len, bool is_dl);
    size_t try_consume_command(const uint8_t* buf, size_t avail, bool is_dl);

    void handle_cp_reg(uint8_t reg, uint32_t val);
    void handle_xf_reg(uint16_t addr, uint32_t val);
    void handle_bp_reg(uint8_t reg, uint32_t val);
    void handle_load_indx(uint8_t cmd, uint32_t val);
    void handle_draw(uint8_t cmd, uint16_t vtx_count, const uint8_t* vtx_data, size_t vtx_bytes);
    void decode_draw_vertices(uint8_t vat, uint16_t vtx_count, const uint8_t* vtx_data, size_t vtx_bytes);
    uint32_t assemble_primitives(uint8_t prim, uint8_t cull_mode, uint32_t first_vert);
    void build_and_push_draw_call(uint32_t first_vert, uint32_t added, uint8_t cull_mode, uint32_t genmode);
    [[nodiscard]] uint32_t hash_tlut_slice(uint8_t format, uint32_t tlut_off, uint8_t tlut_fmt) const noexcept;
    [[nodiscard]] uint32_t hash_texture_ram(uint32_t guest_addr, uint16_t width, uint16_t height,
                                            uint8_t format, uint32_t tlut_hash) const noexcept;

    [[nodiscard]] size_t vertex_byte_size(uint8_t vat) const noexcept;

    const Memory& mem_;
    FrameReadyFn on_frame_;
    std::vector<uint8_t> fifo_buf_;
    size_t fifo_head_ = 0;
    std::vector<DrawVertex> scratch_verts_;
    bool draw_state_dirty_ = true;
    size_t cached_vtx_size_[8] = {};
    bool vtx_size_dirty_ = true;

    // CP state
    uint32_t vcd_lo_ = 0;
    uint32_t vcd_hi_ = 0;
    uint32_t vat_a_[8] = {};
    uint32_t vat_b_[8] = {};
    uint32_t vat_c_[8] = {};
    uint32_t array_base_[16] = {};
    uint32_t array_stride_[16] = {};
    uint32_t matindex_a_ = 0;
    uint32_t matindex_b_ = 0;

    // XF state (padded by 12/9 floats mirroring head elements for branchless hardware wrap-around)
    std::array<float, 268> xf_pos_mtx_ = {};
    std::array<float, 105> xf_nrm_mtx_ = {};
    std::array<float, 256> xf_dual_mtx_ = {};
    bool xf_dual_tex_enable_ = false;
    float xf_proj_[6] = {1.0f, 0.0f, 1.0f, 0.0f, -1.0f, 0.0f};
    uint32_t xf_proj_type_ = 1; // 0=persp, 1=ortho
    float xf_vp_[6] = {320.0f, -240.0f, 16777215.0f, 662.0f, 582.0f, 16777215.0f};
    uint32_t xf_texmtx_info_[8] = {};
    uint32_t xf_dual_info_[8] = {};
    uint32_t xf_mat_color_[2] = {0xFFFFFFFFu, 0xFFFFFFFFu};
    uint32_t xf_amb_color_[2] = {0xFFFFFFFFu, 0xFFFFFFFFu};
    uint32_t xf_color_ctrl_[2] = {0u, 0u};
    uint32_t xf_alpha_ctrl_[2] = {0u, 0u};
    struct GxLight {
        float color[4] = {0.0f, 0.0f, 0.0f, 1.0f};
        float cos_att[3] = {1.0f, 0.0f, 0.0f};
        float dist_att[3] = {1.0f, 0.0f, 0.0f};
        float pos[3] = {0.0f, 0.0f, 0.0f};
        float dir[3] = {0.0f, 0.0f, -1.0f};
    };
    GxLight xf_lights_[8] = {};
    uint32_t xf_num_texgens_ = 0;

    // BP state
    std::array<uint32_t, 256> bp_regs_ = {};
    uint32_t bp_mask_ = 0xFFFFFFu;
    float tev_reg_[4][4] = {
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
        {1.0f, 1.0f, 1.0f, 1.0f},
        {1.0f, 1.0f, 1.0f, 1.0f},
    };
    float konst_reg_[4][4] = {
        {1.0f, 1.0f, 1.0f, 1.0f},
        {1.0f, 1.0f, 1.0f, 1.0f},
        {1.0f, 1.0f, 1.0f, 1.0f},
        {1.0f, 1.0f, 1.0f, 1.0f},
    };
    std::vector<uint8_t> tmem_; // 1 MB simulated TMEM for TLUTs

    // Texture slots (0..7)
    struct TexSlot {
        uint32_t mode0 = 0;
        uint32_t image0 = 0; // width-1, height-1, format
        uint32_t image3 = 0; // physical address >> 5
        uint32_t tlut = 0;   // tmem offset + fmt
    };
    TexSlot tex_slots_[8] = {};

    // Current frame accumulation
    FramePacket current_frame_;
    float next_frame_clear_color_[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    bool has_next_frame_clear_color_ = false;
    uint32_t frame_counter_ = 0;
    uint32_t efb_copy_count_ = 0;
    uint32_t tex_inval_count_ = 0;
    uint64_t total_wg_bytes_ = 0;
    uint64_t total_draw_calls_ = 0;
    uint64_t total_triangles_ = 0;

    struct CachedCpuTexture {
        DecodedTexture tex;
        uint64_t last_used = 0;
    };
    void evict_cpu_tex_cache_if_needed(size_t incoming_bytes) const;

    std::unordered_map<uint32_t, uint32_t> dynamic_tex_gen_;
    mutable std::unordered_map<TextureKey, CachedCpuTexture, TextureKeyHash> tex_cache_;
    mutable size_t tex_cache_bytes_ = 0;
    mutable uint64_t tex_lru_tick_ = 0;
    mutable uint32_t tex_pin_depth_ = 0;
    mutable uint64_t tex_pin_epoch_ = 0;
    size_t max_tex_cache_bytes_ = 32u * 1024u * 1024u; // 32 MB LRU CPU decoded texture budget
};

} // namespace cr::gx
