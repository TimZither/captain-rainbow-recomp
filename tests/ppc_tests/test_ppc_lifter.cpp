#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "analyzer.hpp"
#include "dol.hpp"
#include "cr/audio.hpp"
#include "cr/dispatch.hpp"
#include "cr/gpu_backend.hpp"
#include "cr/gx.hpp"
#include "cr/hle.hpp"
#include "cr/hle_nand.hpp"
#include "cr/memory.hpp"
#include "cr/os_threads.hpp"
#include "cr/ppc_context.hpp"
#include "cr/wii_loader.hpp"
#include "lifter.hpp"

namespace {

int g_failures = 0;

#define CHECK(expr)                                                                                  \
    do {                                                                                             \
        if (!(expr)) {                                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);                     \
            ++g_failures;                                                                            \
        }                                                                                            \
    } while (0)

#define CHECK_NEAR(a, b, eps) CHECK(std::fabs((a) - (b)) <= (eps))

void test_cr_and_masks() {
    cr::PpcContext ctx;
    ctx.cmp_signed(0, -5, 10);
    CHECK(ctx.cr_field(0) == 8u); // LT
    ctx.cmp_signed(2, 42, 42);
    CHECK(ctx.cr_field(2) == 2u); // EQ
    ctx.cmp_unsigned(3, 0xFFFFFFFFu, 1u);
    CHECK(ctx.cr_field(3) == 4u); // GT
    ctx.cmp_float(4, std::numeric_limits<double>::quiet_NaN(), 1.0);
    CHECK(ctx.cr_field(4) == 1u); // UN

    ctx.set_cr_bit(0, false);
    ctx.set_cr_bit(31, true);
    CHECK(ctx.cr_bit(0) == 0u);
    CHECK(ctx.cr_bit(31) == 1u);

    // Mask normal & wraparound
    CHECK(cr::ppc_mask(0, 31) == 0xFFFFFFFFu);
    CHECK(cr::ppc_mask(0, 29) == 0xFFFFFFFCu);
    CHECK(cr::ppc_mask(24, 31) == 0x000000FFu);
    CHECK(cr::ppc_mask(28, 3) == 0xF000000Fu);

    CHECK(cr::rotl32(0x12345678u, 8u) == 0x34567812u);
    CHECK(cr::clz32(0u) == 32u);
    CHECK(cr::clz32(0x00100000u) == 11u);
}

void test_memory_mirrors_and_wgpipe() {
    cr::Memory mem;

    // MEM1 cached vs uncached mirror
    mem.write32(0x80100000u, 0x12345678u);
    CHECK(mem.read32(0xC0100000u) == 0x12345678u);
    CHECK(mem.read8(0x80100000u) == 0x12u);
    CHECK(mem.read8(0x80100003u) == 0x78u);
    CHECK(mem.read32_le(0x80100000u) == 0x78563412u);

    // MEM2 cached vs uncached mirror
    mem.write16(0x90200004u, 0xABCDu);
    CHECK(mem.read16(0xD0200004u) == 0xABCDu);
    CHECK(mem.read16_le(0x90200004u) == 0xCDABu);

    // Locked cache
    mem.write_f32(0xE0000010u, 3.25f);
    CHECK_NEAR(mem.read_f32(0xE0000010u), 3.25f, 1e-6f);

    // GX Write-Gather Pipe capture
    std::vector<uint8_t> fifo;
    mem.set_wgpipe_handler([&](const void* data, size_t sz) {
        const auto* b = static_cast<const uint8_t*>(data);
        fifo.insert(fifo.end(), b, b + sz);
    });
    mem.write8(0xCC008000u, 0x90u);
    mem.write_f32(0xCC008000u, 1.0f);
    CHECK(fifo.size() == 5u);
    CHECK(fifo[0] == 0x90u);
    CHECK(fifo[1] == 0x3Fu && fifo[2] == 0x80u && fifo[3] == 0x00u && fifo[4] == 0x00u);

    // Region-boundary, wraparound, and cross-region range checks
    CHECK(mem.translate_range(0x817FFFFCu, 4u) != nullptr);
    CHECK(mem.translate_range(0x817FFFFEu, 4u) == nullptr);
    CHECK(mem.translate_range(0x817FFF00u, 0x0E800200u) == nullptr); // MEM1 -> MEM2 cross-region must fail
    CHECK(!mem.zero_bytes(0x817FFFF0u, 0x20u));
    CHECK(!mem.write_bytes(0x93FFFFF8u, fifo.data(), 16u));
}

void test_paired_singles_quantization() {
    cr::PpcContext ctx;
    cr::Memory mem;

    // GQR0 = float32 load & store
    ctx.gqr[0] = 0u;
    ctx.set_ps(1, 1.5, -2.25);
    mem.psq_store(ctx, 1, 0x80010000u, 0, 0);
    mem.psq_load(ctx, 2, 0x80010000u, 0, 0);
    CHECK_NEAR(ctx.f[2].ps0, 1.5, 1e-6);
    CHECK_NEAR(ctx.f[2].ps1, -2.25, 1e-6);

    // W=1 loads ps0 from memory and sets ps1 = 1.0
    mem.psq_load(ctx, 3, 0x80010000u, 1, 0);
    CHECK_NEAR(ctx.f[3].ps0, 1.5, 1e-6);
    CHECK_NEAR(ctx.f[3].ps1, 1.0, 1e-6);

    // GQR1 = s16 (type=7) with scale=4 (value * 16 on store, value / 16 on load)
    ctx.gqr[1] = (7u) | (4u << 8u) | (7u << 16u) | (4u << 24u);
    ctx.set_ps(4, 3.5, -1.25);
    mem.psq_store(ctx, 4, 0x80010020u, 0, 1);
    CHECK(static_cast<int16_t>(mem.read16(0x80010020u)) == 56);
    CHECK(static_cast<int16_t>(mem.read16(0x80010022u)) == -20);
    mem.psq_load(ctx, 5, 0x80010020u, 0, 1);
    CHECK_NEAR(ctx.f[5].ps0, 3.5, 1e-6);
    CHECK_NEAR(ctx.f[5].ps1, -1.25, 1e-6);

    // GQR2 = u8 (type=4) with negative scale=-2 (6-bit two's complement: 0x3E)
    ctx.gqr[2] = (4u) | (0x3Eu << 8u) | (4u << 16u) | (0x3Eu << 24u);
    ctx.set_ps(6, 40.0, 2000.0); // 40 * 2^-2 = 10, 2000 * 2^-2 = 500 -> clamped to 255
    mem.psq_store(ctx, 6, 0x80010040u, 0, 2);
    CHECK(mem.read8(0x80010040u) == 10u);
    CHECK(mem.read8(0x80010041u) == 255u);
    mem.psq_load(ctx, 7, 0x80010040u, 0, 2);
    CHECK_NEAR(ctx.f[7].ps0, 40.0, 1e-6);
    CHECK_NEAR(ctx.f[7].ps1, 1020.0, 1e-6);

    // NaN store into quantized integer must clamp cleanly to 0 (no UB)
    ctx.set_ps(8, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN());
    mem.psq_store(ctx, 8, 0x80010060u, 0, 1);
    CHECK(static_cast<int16_t>(mem.read16(0x80010060u)) == 0);
    CHECK(static_cast<int16_t>(mem.read16(0x80010062u)) == 0);
}

void test_dispatch_table() {
    cr::DispatchTable tbl;
    tbl.configure_dense_range(0x80004000u, 0x80010002u); // Non-4-aligned end must not OOB

    auto fn_orig = [](cr::PpcContext& ctx, cr::Memory&) { ctx.r[3] = 111u; };
    auto fn_hle = [](cr::PpcContext& ctx, cr::Memory&) { ctx.r[3] = 222u; };
    auto fn_text2 = [](cr::PpcContext& ctx, cr::Memory&) { ctx.r[3] = 333u; };

    tbl.register_fn(0x8000403Cu, fn_orig);
    tbl.register_fn(0x800022B0u, fn_text2);

    cr::PpcContext ctx;
    cr::Memory mem;
    tbl.call(ctx, mem, 0x8000403Cu);
    CHECK(ctx.r[3] == 111u);

    tbl.register_hle(0x8000403Cu, fn_hle);
    tbl.call(ctx, mem, 0x8000403Cu);
    CHECK(ctx.r[3] == 222u);

    tbl.call(ctx, mem, 0x800022B0u);
    CHECK(ctx.r[3] == 333u);
}

void test_lifter_sanity() {
    cr::recomp::Lifter lifter;
    cr::recomp::FunctionInfo fn;
    fn.start = 0x80004000u;
    fn.end = 0x80004040u;
    fn.name = "sub_80004000";
    cr::recomp::AnalysisResult analysis;
    cr::recomp::LiftStats stats;

    // Sample instructions: addi r3, r4, 16; rlwinm r0, r5, 2, 0, 29; ps_add f1, f2, f3; psq_l f4, 8(r3), 0, 1; blr
    const uint32_t insns[] = {
        0x38640010u, // addi r3, r4, 16
        0x54A0103Au, // rlwinm r0, r5, 2, 0, 29
        0x1022182Au, // ps_add f1, f2, f3
        0xE0831008u, // psq_l f4, 8(r3), 0, 1
        0x4E800020u, // blr
    };

    std::ostringstream oss;
    uint32_t pc = fn.start;
    for (uint32_t w : insns) {
        CHECK(lifter.lift_instruction(pc, w, fn, analysis, oss, stats));
        pc += 4u;
    }
    CHECK(stats.unknown_instructions == 0u);
    const std::string code = oss.str();
    CHECK(code.find("ctx.r[3] = ctx.r[4] + 0x00000010u;") != std::string::npos);
    CHECK(code.find("cr::rotl32(ctx.r[5], 2u)") != std::string::npos);
    CHECK(code.find("ctx.set_ps(1u") != std::string::npos);
    CHECK(code.find("mem.psq_load(ctx, 4u") != std::string::npos);
    CHECK(code.find("return;") != std::string::npos);
}

void test_gx_bp_mask() {
    cr::Memory mem;
    cr::gx::GxFifoProcessor gx(mem);

    std::vector<cr::gx::DrawCall> captured;
    gx.set_frame_callback([&](const cr::gx::FramePacket& fp, const cr::gx::GxFifoProcessor&) {
        for (const auto& dc : fp.draws) {
            captured.push_back(dc);
        }
    });

    auto push_bp = [&](uint8_t reg, uint32_t val) {
        const uint8_t pkt[5] = {
            0x61u, reg,
            static_cast<uint8_t>((val >> 16u) & 0xFFu),
            static_cast<uint8_t>((val >> 8u) & 0xFFu),
            static_cast<uint8_t>(val & 0xFFu),
        };
        gx.write_wgpipe(pkt, sizeof(pkt));
    };
    auto push_cp = [&](uint8_t reg, uint32_t val) {
        const uint8_t pkt[6] = {
            0x08u, reg,
            static_cast<uint8_t>((val >> 24u) & 0xFFu),
            static_cast<uint8_t>((val >> 16u) & 0xFFu),
            static_cast<uint8_t>((val >> 8u) & 0xFFu),
            static_cast<uint8_t>(val & 0xFFu),
        };
        gx.write_wgpipe(pkt, sizeof(pkt));
    };
    auto push_tri = [&]() {
        // Direct 2D F32 positions (vcd_lo POS=1, vat0 POS cnt=0 (XY) fmt=4 (F32))
        const uint8_t hdr[3] = {0x90u, 0x00u, 0x03u};
        gx.write_wgpipe(hdr, sizeof(hdr));
        const float coords[6] = {-0.5f, -0.5f, 0.5f, -0.5f, 0.0f, 0.5f};
        for (float f : coords) {
            uint32_t bits = 0;
            std::memcpy(&bits, &f, 4);
            const uint8_t be[4] = {
                static_cast<uint8_t>((bits >> 24u) & 0xFFu),
                static_cast<uint8_t>((bits >> 16u) & 0xFFu),
                static_cast<uint8_t>((bits >> 8u) & 0xFFu),
                static_cast<uint8_t>(bits & 0xFFu),
            };
            gx.write_wgpipe(be, sizeof(be));
        }
    };

    push_cp(0x50u, 1u << 9u); // VCD_LO: POS direct
    push_cp(0x70u, 4u << 1u); // VAT0_A: POS 2D F32

    // Masked BP 0x41 write (like NW4R::g3d): preserve color_update (bit 3) & alpha_update (bit 4)
    push_bp(0xFEu, 0x00FFE3u);
    push_bp(0x41u, 0x0004A1u); // blend=1, src=4, dst=5, bits 3&4=0 in payload
    push_tri();

    // Subsequent unmasked BP 0x41 write: BPMASK must have reset to 0xFFFFFF so bits 3&4 clear
    push_bp(0x41u, 0x000000u);
    push_tri();

    // Trigger EFB copy to XFB
    push_bp(0x52u, 1u << 14u);

    CHECK(captured.size() == 2u);
    if (captured.size() == 2u) {
        CHECK(captured[0].color_update == true);
        CHECK(captured[0].alpha_update == true);
        CHECK(captured[0].blend_enable == true);
        CHECK(captured[0].src_factor == 4u);
        CHECK(captured[0].dst_factor == 5u);
        CHECK(captured[1].color_update == false);
        CHECK(captured[1].alpha_update == false);
        CHECK(captured[1].blend_enable == false);
    }
}

void test_gx_textures() {
    cr::Memory mem;
    std::vector<uint8_t> tmem(1024u * 1024u, 0u);
    std::vector<uint8_t> rgba;

    // 1. I4 (format 0): 8x8 tile with top-left pixels = 0xF (255), 0x0 (0)
    const uint32_t i4_addr = 0x80100000u;
    mem.zero_bytes(i4_addr, 32u);
    mem.write8(i4_addr, 0xF0u);
    CHECK(cr::gx::decode_gx_texture(mem, i4_addr, 8, 8, 0, tmem.data(), 0, 0, rgba));
    CHECK(rgba.size() == 8u * 8u * 4u);
    CHECK(rgba[0] == 255u && rgba[3] == 255u);
    CHECK(rgba[4] == 0u && rgba[7] == 0u);

    // 2. RGB565 (format 4): 4x4 block filled with pure red (0xF800)
    const uint32_t r565_addr = 0x80101000u;
    for (uint32_t i = 0; i < 16u; ++i) {
        mem.write16(r565_addr + i * 2u, 0xF800u);
    }
    CHECK(cr::gx::decode_gx_texture(mem, r565_addr, 4, 4, 4, tmem.data(), 0, 0, rgba));
    CHECK(rgba.size() == 4u * 4u * 4u);
    CHECK(rgba[0] == 255u && rgba[1] == 0u && rgba[2] == 0u && rgba[3] == 255u);

    // 3. RGBA8 (format 6): 4x4 block (32B AR + 32B GB) with pixel (0,0) = (0x12, 0x34, 0x56, 0x78)
    const uint32_t rgba8_addr = 0x80102000u;
    mem.zero_bytes(rgba8_addr, 64u);
    mem.write8(rgba8_addr + 0u, 0x78u);  // A
    mem.write8(rgba8_addr + 1u, 0x12u);  // R
    mem.write8(rgba8_addr + 32u, 0x34u); // G
    mem.write8(rgba8_addr + 33u, 0x56u); // B
    CHECK(cr::gx::decode_gx_texture(mem, rgba8_addr, 4, 4, 6, tmem.data(), 0, 0, rgba));
    CHECK(rgba[0] == 0x12u && rgba[1] == 0x34u && rgba[2] == 0x56u && rgba[3] == 0x78u);

    // 4. CI8 (format 9) + RGB565 TLUT (tlut_fmt = 1): index 5 -> pure green (0x07E0)
    const uint32_t ci8_addr = 0x80103000u;
    mem.zero_bytes(ci8_addr, 32u);
    mem.write8(ci8_addr, 5u);
    tmem[5u * 2u + 0u] = 0x07u;
    tmem[5u * 2u + 1u] = 0xE0u;
    CHECK(cr::gx::decode_gx_texture(mem, ci8_addr, 8, 4, 9, tmem.data(), 0, 1, rgba));
    CHECK(rgba[0] == 0u && rgba[1] == 255u && rgba[2] == 0u && rgba[3] == 255u);

    // 5. CMPR (format 14): 8x8 block, subblock (0,0) transparent mode (c0 <= c1) with index 3 = transparent
    const uint32_t cmpr_addr = 0x80104000u;
    mem.zero_bytes(cmpr_addr, 32u);
    mem.write16(cmpr_addr + 0u, 0x001Fu); // c0 = pure blue (31)
    mem.write16(cmpr_addr + 2u, 0xF800u); // c1 = pure red (63488 > c0 -> transparent mode)
    mem.write8(cmpr_addr + 4u, 0x0Fu);    // px0=0 (c0 blue), px1=0, px2=3 (transparent), px3=3
    CHECK(cr::gx::decode_gx_texture(mem, cmpr_addr, 8, 8, 14, tmem.data(), 0, 0, rgba));
    CHECK(rgba[0] == 0u && rgba[1] == 0u && rgba[2] == 255u && rgba[3] == 255u);
    CHECK(rgba[8] == 0u && rgba[9] == 0u && rgba[10] == 0u && rgba[11] == 0u);

    // 6. Out-of-bounds texture address is rejected cleanly
    CHECK(!cr::gx::decode_gx_texture(mem, 0x817FFFE0u, 64, 64, 6, tmem.data(), 0, 0, rgba));
}

void test_gx_fog_and_efb_copy() {
    cr::Memory mem;
    cr::gx::GxFifoProcessor gx(mem);

    cr::gx::FramePacket captured;
    gx.set_frame_callback([&](const cr::gx::FramePacket& fp, const cr::gx::GxFifoProcessor&) {
        captured = fp;
    });

    auto push_bp = [&](uint8_t reg, uint32_t val) {
        const uint8_t pkt[5] = {
            0x61u, reg,
            static_cast<uint8_t>((val >> 16u) & 0xFFu),
            static_cast<uint8_t>((val >> 8u) & 0xFFu),
            static_cast<uint8_t>(val & 0xFFu),
        };
        gx.write_wgpipe(pkt, sizeof(pkt));
    };
    auto push_cp = [&](uint8_t reg, uint32_t val) {
        const uint8_t pkt[6] = {
            0x08u, reg,
            static_cast<uint8_t>((val >> 24u) & 0xFFu),
            static_cast<uint8_t>((val >> 16u) & 0xFFu),
            static_cast<uint8_t>((val >> 8u) & 0xFFu),
            static_cast<uint8_t>(val & 0xFFu),
        };
        gx.write_wgpipe(pkt, sizeof(pkt));
    };
    auto push_tri = [&]() {
        const uint8_t hdr[3] = {0x90u, 0x00u, 0x03u};
        gx.write_wgpipe(hdr, sizeof(hdr));
        const float coords[6] = {-0.5f, -0.5f, 0.5f, -0.5f, 0.0f, 0.5f};
        for (float f : coords) {
            const uint32_t bits = std::bit_cast<uint32_t>(f);
            const uint8_t be[4] = {
                static_cast<uint8_t>((bits >> 24u) & 0xFFu),
                static_cast<uint8_t>((bits >> 16u) & 0xFFu),
                static_cast<uint8_t>((bits >> 8u) & 0xFFu),
                static_cast<uint8_t>(bits & 0xFFu),
            };
            gx.write_wgpipe(be, sizeof(be));
        }
    };

    push_cp(0x50u, 1u << 9u); // VCD_LO: POS direct
    push_cp(0x70u, 4u << 1u); // VAT0_A: POS 2D F32

    // Configure linear perspective fog: A=0.5, B_mag=0x400000, B_shift=2, C=0.25, color=#4080C0
    const uint32_t a20 = std::bit_cast<uint32_t>(0.5f) >> 12u;
    const uint32_t c20 = std::bit_cast<uint32_t>(0.25f) >> 12u;
    push_bp(0xEEu, a20);
    push_bp(0xEFu, 0x400000u);
    push_bp(0xF0u, 2u);
    push_bp(0xF1u, (2u << 21u) | c20); // fsel=2 (LINEAR), proj=0 (PERSP)
    push_bp(0xF2u, 0x4080C0u);
    push_tri();

    // Trigger GXCopyTex (128x128 from (0,0) -> 0x80200000 with clear=1)
    push_bp(0x49u, 0u);
    push_bp(0x4Au, (127u << 10u) | 127u);
    push_bp(0x4Bu, 0x00200000u >> 5u);
    push_bp(0x52u, (1u << 11u)); // clear_after=1, copy_to_xfb=0

    // Disable fog and emit second draw
    push_bp(0xF1u, 0u);
    push_tri();

    // Present XFB
    push_bp(0x52u, 1u << 14u);

    CHECK(captured.draws.size() == 2u);
    CHECK(captured.efb_copies.size() == 1u);
    if (captured.draws.size() == 2u && captured.efb_copies.size() == 1u) {
        const auto& d0 = captured.draws[0];
        CHECK(d0.fog_type == 2u);
        CHECK(d0.fog_ortho == false);
        CHECK(std::fabs(d0.fog_a - 0.5f) < 1e-4f);
        CHECK(std::fabs(d0.fog_b_mag - 0.25f) < 1e-4f);
        CHECK(std::fabs(d0.fog_b_scale - 0.25f) < 1e-4f);
        CHECK(std::fabs(d0.fog_c - 0.25f) < 1e-4f);
        CHECK(std::fabs(d0.fog_color[0] - (64.0f / 255.0f)) < 1e-3f);
        CHECK(std::fabs(d0.fog_color[1] - (128.0f / 255.0f)) < 1e-3f);
        CHECK(std::fabs(d0.fog_color[2] - (192.0f / 255.0f)) < 1e-3f);

        CHECK(captured.draws[1].fog_type == 0u);
        const auto& op = captured.efb_copies[0];
        CHECK(op.draw_end == 1u);
        CHECK(op.dst_va == 0x80200000u);
        CHECK(op.dst_w == 128u && op.dst_h == 128u);
        CHECK(op.clear_after == true);
    }
}

void test_audio_adpcm_and_loop() {
    cr::Memory mem;
    cr::AudioEngine audio;
    std::string err;
    CHECK(audio.init(true, err));

    // Setup 1-voice AXPB table at 0x80300000 and DMA output buffer at 0x80310000
    const uint32_t pb = 0x80300000u;
    const uint32_t adpcm_va = 0x80301000u;
    const uint32_t dma_va = 0x80310000u;
    mem.write32(0x80624C28u, pb);
    mem.write32(0x80624C34u, 1u);

    // 1 ADPCM frame (8 bytes = header + 14 nibbles): scale_shift=4 (scale=16), predictor 0 (coefs=0,0)
    mem.write8(adpcm_va + 0u, 0x04u); // pred=0, scale=1<<4=16
    for (uint32_t i = 1u; i < 8u; ++i) {
        mem.write8(adpcm_va + i, 0x77u); // +7 nibbles -> +112 each
    }

    const uint32_t start_nib = (adpcm_va & 0x1FFFFFFFu) * 2u;
    const uint32_t end_nib = start_nib + 15u;
    mem.zero_bytes(pb, 0xC0u);
    mem.write16(pb + 0x10u, 1u);      // running = 1
    mem.write16(pb + 0x14u, 0x8000u); // vol_l = 1.0
    mem.write16(pb + 0x18u, 0x8000u); // vol_r = 1.0
    mem.write16(pb + 0x6Au, 0x7FFFu); // ve_cur = max
    mem.write16(pb + 0x6Eu, 1u);      // loop_flag = 1
    mem.write16(pb + 0x70u, 0u);      // format = 0 (DSP-ADPCM)
    mem.write32(pb + 0x72u, start_nib); // loop_addr
    mem.write32(pb + 0x76u, end_nib);   // end_addr
    mem.write32(pb + 0x7Au, start_nib); // cur_addr
    mem.write16(pb + 0xA6u, 1u);        // ratio_hi = 1 (1.0x pitch)
    mem.write16(pb + 0xA8u, 0u);        // ratio_lo = 0
    mem.write16(pb + 0xB6u, 0x0100u);   // loop_yn1 = 256
    mem.write16(pb + 0xB8u, 0x0080u);   // loop_yn2 = 128

    audio.mix_ax_to_guest_dma(mem, dma_va, 96u * 4u);
    CHECK(audio.last_active_voices() == 1u);
    CHECK(audio.total_frames_mixed() == 1u);
    // Voice looped cleanly so it is still running and emitted non-zero stereo samples
    CHECK(mem.read16(pb + 0x10u) == 1u);
    bool nonzero = false;
    for (uint32_t s = 0; s < 96u; ++s) {
        const int16_t l = static_cast<int16_t>(mem.read16(dma_va + s * 4u));
        const int16_t r = static_cast<int16_t>(mem.read16(dma_va + s * 4u + 2u));
        if (l != 0 && l == r) {
            nonzero = true;
            break;
        }
    }
    CHECK(nonzero);
    audio.shutdown();
}

void test_nand_safe_write_and_traversal() {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path tmp_root = fs::current_path(ec) / "cr_unit_test_nand";
    fs::remove_all(tmp_root, ec);

    cr::Memory mem;
    cr::DispatchTable table;
    cr::hle::install_nand_hooks(table, tmp_root.string());

    auto write_cstr = [&](uint32_t addr, const char* s) {
        mem.write_bytes(addr, s, std::strlen(s) + 1u);
    };
    auto call_hle = [&](uint32_t addr, cr::PpcContext& ctx) {
        auto fn = table.lookup_hle(addr);
        CHECK(fn != nullptr);
        if (fn) fn(ctx, mem);
    };

    const uint32_t kPathAddr = 0x80400000u;
    const uint32_t kInfoAddr = 0x80400200u;
    const uint32_t kBufAddr  = 0x80400400u;
    const uint32_t kSafeBuf  = 0x80401000u;

    // 1. Create and safe-write a file atomically
    cr::PpcContext ctx{};
    ctx.r[13] = 0x8062AE60u;
    call_hle(0x802826E0u, ctx); // NANDInit
    write_cstr(kPathAddr, "test_save.bin");
    ctx.r[3] = kPathAddr;
    ctx.r[4] = 0x3Fu;
    ctx.r[5] = 0u;
    call_hle(0x802807DCu, ctx); // NANDCreate
    CHECK(static_cast<int32_t>(ctx.r[3]) == 0);

    ctx.r[3] = kPathAddr;
    ctx.r[4] = kInfoAddr;
    ctx.r[5] = 2u; // NAND_ACCESS_WRITE
    ctx.r[6] = kSafeBuf;
    ctx.r[7] = 0x4000u;
    call_hle(0x8028185Cu, ctx); // NANDSafeOpen
    CHECK(static_cast<int32_t>(ctx.r[3]) == 0);

    const char payload[] = "CAPTAIN_RAINBOW_OK";
    mem.write_bytes(kBufAddr, payload, sizeof(payload) - 1u);
    ctx.r[3] = kInfoAddr;
    ctx.r[4] = kBufAddr;
    ctx.r[5] = static_cast<uint32_t>(sizeof(payload) - 1u);
    call_hle(0x80280C24u, ctx); // NANDWrite
    CHECK(ctx.r[3] == sizeof(payload) - 1u);

    ctx.r[3] = kInfoAddr;
    call_hle(0x80281C10u, ctx); // NANDSafeClose
    CHECK(static_cast<int32_t>(ctx.r[3]) == 0);
    CHECK(fs::exists(tmp_root / "test_save.bin", ec));

    // Verify zero leftover .tmp_* files
    size_t tmp_files = 0;
    for (const auto& ent : fs::directory_iterator(tmp_root, ec)) {
        if (ent.path().filename().string().find(".tmp_") != std::string::npos) {
            ++tmp_files;
        }
    }
    CHECK(tmp_files == 0u);

    // 2. NANDSafeCancel must discard staged edits without touching committed file
    ctx.r[3] = kPathAddr;
    ctx.r[4] = kInfoAddr;
    ctx.r[5] = 2u;
    call_hle(0x8028185Cu, ctx);
    CHECK(static_cast<int32_t>(ctx.r[3]) == 0);
    mem.write_bytes(kBufAddr, "BAD", 3u);
    ctx.r[3] = kInfoAddr;
    ctx.r[4] = kBufAddr;
    ctx.r[5] = 3u;
    call_hle(0x80280C24u, ctx);
    ctx.r[3] = kInfoAddr;
    call_hle(0x80281E48u, ctx); // NANDSafeCancel
    CHECK(static_cast<int32_t>(ctx.r[3]) == 0);
    CHECK(fs::file_size(tmp_root / "test_save.bin", ec) == sizeof(payload) - 1u);

    // 3. Path traversal and save-root deletion must be rejected
    write_cstr(kPathAddr, "../../escaped.bin");
    ctx.r[3] = kPathAddr;
    ctx.r[4] = 0x3Fu;
    ctx.r[5] = 0u;
    call_hle(0x802807DCu, ctx); // NANDCreate
    CHECK(static_cast<int32_t>(ctx.r[3]) < 0);

    write_cstr(kPathAddr, "/title/00010000/5237434a/data");
    ctx.r[3] = kPathAddr;
    call_hle(0x8028093Cu, ctx); // NANDDelete on save root
    CHECK(static_cast<int32_t>(ctx.r[3]) < 0);
    CHECK(fs::exists(tmp_root, ec));

    cr::hle::shutdown_nand();
    fs::remove_all(tmp_root, ec);
}

void test_gx_disp_rect_swap_and_invalidation() {
    cr::Memory mem;
    cr::gx::GxFifoProcessor gx(mem);
    cr::gx::FramePacket captured;
    gx.set_frame_callback([&](const cr::gx::FramePacket& fp, const cr::gx::GxFifoProcessor&) {
        captured = fp;
    });

    auto push_bp = [&](uint8_t reg, uint32_t val) {
        const uint8_t pkt[5] = {
            0x61u, reg,
            static_cast<uint8_t>((val >> 16u) & 0xFFu),
            static_cast<uint8_t>((val >> 8u) & 0xFFu),
            static_cast<uint8_t>(val & 0xFFu),
        };
        gx.write_wgpipe(pkt, sizeof(pkt));
    };
    auto push_cp = [&](uint8_t reg, uint32_t val) {
        const uint8_t pkt[6] = {
            0x08u, reg,
            static_cast<uint8_t>((val >> 24u) & 0xFFu),
            static_cast<uint8_t>((val >> 16u) & 0xFFu),
            static_cast<uint8_t>((val >> 8u) & 0xFFu),
            static_cast<uint8_t>(val & 0xFFu),
        };
        gx.write_wgpipe(pkt, sizeof(pkt));
    };

    // Write a 4x4 RGB565 texture at 0x80240000 (32 bytes = all black initially)
    const uint32_t tex_va = 0x80240000u;
    mem.zero_bytes(tex_va, 32u);

    // Configure VCD (direct 2D F32 pos) + VAT0 + 1 TEV stage using swap table 1
    push_cp(0x50u, 1u << 9u);
    push_cp(0x70u, 4u << 1u);
    push_bp(0x00u, 0x000000u); // 1 TEV stage
    push_bp(0x88u, (3u) | (3u << 10u) | (4u << 20u)); // 4x4 RGB565 in slot 0
    push_bp(0x94u, (tex_va & 0x1FFFFFFFu) >> 5u);
    push_bp(0x28u, 1u << 6u); // stage 0: tex_enable=1, tex_map=0
    push_bp(0xF8u, 0x0Bu);    // swap table 1 RG: R=3(A), G=2(B)
    push_bp(0xF9u, 0x01u);    // swap table 1 BA: B=1(G), A=0(R)
    push_bp(0xC1u, 0x08F2F4u); // stage 0 alpha_env with tex_swap=1

    auto emit_tri = [&]() {
        uint8_t draw[3 + 3 * 8] = {0x90u, 0x00u, 0x03u};
        const float pts[6] = {-0.5f, -0.5f, 0.5f, -0.5f, 0.0f, 0.5f};
        for (int i = 0; i < 6; ++i) {
            const uint32_t bits = std::bit_cast<uint32_t>(pts[i]);
            draw[3 + i * 4 + 0] = static_cast<uint8_t>((bits >> 24u) & 0xFFu);
            draw[3 + i * 4 + 1] = static_cast<uint8_t>((bits >> 16u) & 0xFFu);
            draw[3 + i * 4 + 2] = static_cast<uint8_t>((bits >> 8u) & 0xFFu);
            draw[3 + i * 4 + 3] = static_cast<uint8_t>(bits & 0xFFu);
        }
        gx.write_wgpipe(draw, sizeof(draw));
    };

    emit_tri();
    // Depth copy (Z16 -> copy_fmt = 0xB)
    push_bp(0x49u, 0u);
    push_bp(0x4Au, (639u) | (455u << 10u));
    push_bp(0x4Bu, (0x00250000u) >> 5u);
    push_bp(0x52u, 0x01003Bu);

    // GXCopyDisp with active 640x456 EFB rect
    push_bp(0x49u, 0u);
    push_bp(0x4Au, (639u) | (455u << 10u));
    push_bp(0x52u, 0x004803u);

    CHECK(captured.disp_src_x == 0u && captured.disp_src_y == 0u);
    CHECK(captured.disp_src_w == 640u && captured.disp_src_h == 456u);
    CHECK(captured.efb_copies.size() == 1u);
    if (!captured.efb_copies.empty()) {
        CHECK(captured.efb_copies[0].copy_fmt == 0xBu);
        CHECK(captured.efb_copies[0].is_depth_copy == true);
    }
    CHECK(captured.draws.size() == 1u);
    if (!captured.draws.empty()) {
        const auto& dc = captured.draws[0];
        CHECK(dc.swap_tables[0] == 0xE4u);
        CHECK(dc.swap_tables[1] == 0x1Bu);
        CHECK(dc.tev_stages[0].tex_swap == 1u);
        const uint32_t hash1 = dc.tex_data_hash[0];
        const auto* t1 = gx.get_or_decode_texture(dc.tex_keys[0], hash1);
        CHECK(t1 != nullptr && t1->rgba8[0] == 0u);

        // Mutate texture RAM to solid white RGB565 + emit BP 0x66 -> must re-hash and decode white in-place!
        for (uint32_t o = 0; o < 32u; ++o) mem.write8(tex_va + o, 0xFFu);
        push_bp(0x66u, 0x001000u);
        CHECK(gx.tex_inval_count() == 1u);
        emit_tri();
        push_bp(0x52u, 0x004803u);
        CHECK(captured.draws.size() == 1u);
        if (!captured.draws.empty()) {
            const uint32_t hash2 = captured.draws[0].tex_data_hash[0];
            CHECK(hash2 != hash1);
            const auto* t2 = gx.get_or_decode_texture(captured.draws[0].tex_keys[0], hash2);
            CHECK(t2 != nullptr && t2->rgba8[0] == 255u && t2->rgba8[1] == 255u && t2->rgba8[2] == 255u);
        }
    }
}

void test_wii_loader_case_insensitive() {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path tmp_root = fs::temp_directory_path(ec) / "cr_unit_test_wii_loader_ci";
    fs::remove_all(tmp_root, ec);

    const fs::path sys_dir = tmp_root / "SYS";
    const fs::path audio_dir = tmp_root / "FILES" / "Audio";
    CHECK(fs::create_directories(sys_dir, ec));
    CHECK(fs::create_directories(audio_dir, ec));

    auto write_be32 = [](std::vector<uint8_t>& buf, size_t off, uint32_t v) {
        buf[off + 0] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
        buf[off + 1] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
        buf[off + 2] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
        buf[off + 3] = static_cast<uint8_t>(v & 0xFFu);
    };
    auto write_file = [](const fs::path& p, const void* data, size_t sz) {
        std::ofstream f(p, std::ios::binary);
        f.write(static_cast<const char*>(data), static_cast<std::streamsize>(sz));
        return static_cast<bool>(f);
    };

    // Minimal valid MAIN.DOL: 0x100 header + 4-byte text0 at 0x80004000 (`blr`)
    std::vector<uint8_t> dol(0x104u, 0u);
    write_be32(dol, 0x00u, 0x100u);      // text0 file offset
    write_be32(dol, 0x48u, 0x80004000u); // text0 load addr
    write_be32(dol, 0x90u, 4u);          // text0 size
    write_be32(dol, 0xE0u, 0x80004000u); // entry point
    write_be32(dol, 0x100u, 0x4E800020u); // blr
    CHECK(write_file(sys_dir / "MAIN.DOL", dol.data(), dol.size()));

    // Minimal BOOT.BIN
    std::vector<uint8_t> boot(0x440u, 0u);
    std::memcpy(boot.data(), "R7CJ01", 6u);
    CHECK(write_file(sys_dir / "BOOT.BIN", boot.data(), boot.size()));

    // Minimal FST.BIN: root(0), dir "audio"(1), file "test.brstm"(2)
    const char strtab[] = "audio\0test.brstm";
    std::vector<uint8_t> fst(3u * 12u + sizeof(strtab), 0u);
    // Entry 0: root dir, num_entries = 3
    write_be32(fst, 0u, 0x01000000u);
    write_be32(fst, 4u, 0u);
    write_be32(fst, 8u, 3u);
    // Entry 1: dir "audio" (str_off=0), parent=0, next=3
    write_be32(fst, 12u, 0x01000000u);
    write_be32(fst, 16u, 0u);
    write_be32(fst, 20u, 3u);
    // Entry 2: file "test.brstm" (str_off=6), fst_offset=0x100, size=5
    write_be32(fst, 24u, 6u);
    write_be32(fst, 28u, 0x100u);
    write_be32(fst, 32u, 5u);
    std::memcpy(fst.data() + 36u, strtab, sizeof(strtab));
    CHECK(write_file(sys_dir / "FST.BIN", fst.data(), fst.size()));

    // Mixed-case host file matching lowercase FST entry "/audio/test.brstm"
    const char payload[] = "HELLO";
    CHECK(write_file(audio_dir / "Test.BRSTM", payload, 5u));

    cr::Memory mem;
    cr::WiiBootImage img;
    std::string err;
    CHECK(cr::load_wii_data_dir(tmp_root.string(), mem, img, err));
    CHECK(img.entry_point == 0x80004000u);
    CHECK(mem.read32(0x80004000u) == 0x4E800020u);

    const int32_t entry_num = img.lookup_path("/audio/test.brstm");
    CHECK(entry_num == 2);
    const cr::FstEntry* ent = img.get_entry(entry_num);
    CHECK(ent != nullptr);
    if (ent) {
        CHECK(fs::exists(ent->host_path, ec));
        CHECK(fs::equivalent(fs::path(ent->host_path), audio_dir / "Test.BRSTM", ec));
        std::ifstream ifs(ent->host_path, std::ios::binary);
        std::string got((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        CHECK(got == "HELLO");
    }

    fs::remove_all(tmp_root, ec);
}

void test_gpu_backend_render_and_tev() {
    auto gpu = cr::create_sdl_gpu_backend();
    if (!gpu) {
        std::printf("[test_gpu_backend_render_and_tev] skipped (no SDL GPU backend)\n");
        return;
    }

    constexpr uint32_t kW = 64u;
    constexpr uint32_t kH = 64u;
    std::string err;
    if (!gpu->init(nullptr, kW, kH, 1u, false, err)) {
        std::printf("[test_gpu_backend_render_and_tev] skipped (%s)\n", err.c_str());
        return;
    }
    std::printf("[test_gpu_backend_render_and_tev] running on GPU driver=%s\n", gpu->backend_name());

    cr::Memory mem;
    cr::gx::GxFifoProcessor gx(mem);
    std::vector<uint8_t> rgba;

    auto make_frame = [&](float cr_r, float cr_g, float cr_b, float cr_a) {
        cr::gx::FramePacket fp;
        fp.disp_src_x = 0u;
        fp.disp_src_y = 0u;
        fp.disp_src_w = kW;
        fp.disp_src_h = kH;
        fp.clear_color[0] = cr_r;
        fp.clear_color[1] = cr_g;
        fp.clear_color[2] = cr_b;
        fp.clear_color[3] = cr_a;
        return fp;
    };
    auto make_dc = [&](uint32_t first_vtx, uint32_t vtx_count) {
        cr::gx::DrawCall dc;
        dc.first_vertex = first_vtx;
        dc.vertex_count = vtx_count;
        dc.vp_x = 0.0f;
        dc.vp_y = 0.0f;
        dc.vp_w = static_cast<float>(kW);
        dc.vp_h = static_cast<float>(kH);
        dc.scissor_x = 0u;
        dc.scissor_y = 0u;
        dc.scissor_w = kW;
        dc.scissor_h = kH;
        dc.cull_mode = 0u;
        return dc;
    };
    auto push_quad = [](std::vector<cr::gx::DrawVertex>& verts, float z,
                        float r, float g, float b, float a, uint32_t uv_slot = 0u) {
        auto mk = [&](float x, float y, float u, float v) {
            cr::gx::DrawVertex dv;
            dv.x = x; dv.y = y; dv.z = z; dv.w = 1.0f;
            dv.r = r; dv.g = g; dv.b = b; dv.a = a;
            dv.u[uv_slot] = u;
            dv.v[uv_slot] = v;
            return dv;
        };
        const auto tl = mk(-1.0f,  1.0f, 0.0f, 0.0f);
        const auto tr = mk( 1.0f,  1.0f, 1.0f, 0.0f);
        const auto br = mk( 1.0f, -1.0f, 1.0f, 1.0f);
        const auto bl = mk(-1.0f, -1.0f, 0.0f, 1.0f);
        verts.push_back(tl); verts.push_back(tr); verts.push_back(br);
        verts.push_back(tl); verts.push_back(br); verts.push_back(bl);
    };
    auto px_near = [&](uint32_t x, uint32_t y, int er, int eg, int eb, int ea, int tol = 4) {
        const size_t idx = (static_cast<size_t>(y) * kW + x) * 4u;
        if (idx + 3u >= rgba.size()) return false;
        return std::abs(static_cast<int>(rgba[idx + 0u]) - er) <= tol &&
               std::abs(static_cast<int>(rgba[idx + 1u]) - eg) <= tol &&
               std::abs(static_cast<int>(rgba[idx + 2u]) - eb) <= tol &&
               std::abs(static_cast<int>(rgba[idx + 3u]) - ea) <= tol;
    };
    auto write_solid_rgba8_4x4 = [&](uint32_t va, uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
        for (uint32_t i = 0; i < 16u; ++i) {
            mem.write8(va + i * 2u + 0u, a);
            mem.write8(va + i * 2u + 1u, r);
            mem.write8(va + 32u + i * 2u + 0u, g);
            mem.write8(va + 32u + i * 2u + 1u, b);
        }
    };

    // 1. Clear color
    {
        auto fp = make_frame(0.25f, 0.50f, 0.75f, 1.0f);
        CHECK(gpu->render_frame(fp, gx, &rgba));
        CHECK(rgba.size() == kW * kH * 4u);
        CHECK(px_near(32u, 32u, 64, 128, 191, 255));
    }

    // 2. PassColor + Y-up + CW front-face with backface culling
    {
        auto fp = make_frame(0.0f, 0.0f, 0.25f, 1.0f);
        cr::gx::DrawVertex v0, v1, v2;
        v0.x = -0.8f; v0.y = 0.9f; v0.z = -0.5f; v0.r = 1.0f; v0.g = 0.0f; v0.b = 0.0f; v0.a = 1.0f;
        v1.x =  0.8f; v1.y = 0.9f; v1.z = -0.5f; v1.r = 1.0f; v1.g = 0.0f; v1.b = 0.0f; v1.a = 1.0f;
        v2.x =  0.0f; v2.y = 0.1f; v2.z = -0.5f; v2.r = 1.0f; v2.g = 0.0f; v2.b = 0.0f; v2.a = 1.0f;
        fp.vertices = {v0, v1, v2};
        auto dc = make_dc(0u, 3u);
        dc.cull_mode = 1u; // BACK
        dc.num_tev_stages = 1u;
        dc.tev_stages[0].color_env = cr::gx::kTevColorPassRas;
        dc.tev_stages[0].alpha_env = cr::gx::kTevAlphaPassRas;
        fp.draws.push_back(dc);

        CHECK(gpu->render_frame(fp, gx, &rgba));
        CHECK(px_near(32u, 14u, 255, 0, 0, 255)); // Inside upper triangle
        CHECK(px_near(32u, 52u, 0, 0, 64, 255));  // Outside (clear color)
    }

    // 3. ModulateTex0 fast path + RGBA8 texture upload
    {
        const uint32_t tex0_va = 0x80200000u;
        write_solid_rgba8_4x4(tex0_va, 0x00u, 0xFFu, 0x40u, 0xFFu);

        auto fp = make_frame(0.0f, 0.0f, 0.0f, 1.0f);
        push_quad(fp.vertices, -0.5f, 1.0f, 0.5f, 1.0f, 1.0f, 0u);
        auto dc = make_dc(0u, 6u);
        dc.tex_bound[0] = true;
        dc.tex_keys[0] = cr::gx::TextureKey{tex0_va, 4u, 4u, 6u, 0u, 0u, 0u};
        dc.tex_data_hash[0] = 0x11111111u;
        dc.num_tev_stages = 1u;
        dc.tev_stages[0].color_env = cr::gx::kTevColorModTexRas;
        dc.tev_stages[0].alpha_env = cr::gx::kTevAlphaModTexRas;
        dc.tev_stages[0].tex_enable = true;
        dc.tev_stages[0].tex_map = 0u;
        dc.tev_stages[0].tex_coord = 0u;
        fp.draws.push_back(dc);

        CHECK(gpu->render_frame(fp, gx, &rgba));
        CHECK(px_near(32u, 32u, 0, 128, 64, 255));
    }

    // 4. NW4R 2-stage TEV fast path + alpha_cmp discard
    {
        auto fp = make_frame(0.0f, 0.0f, 0.0f, 1.0f);
        push_quad(fp.vertices, -0.5f, 0.5f, 0.25f, 0.0f, 0.2f, 0u);
        push_quad(fp.vertices, -0.5f, 1.0f, 1.0f, 1.0f, 0.1f, 0u);

        auto dc0 = make_dc(0u, 6u);
        dc0.num_tev_stages = 2u;
        dc0.tev_stages[0].color_env = cr::gx::kTevColorModTexRas;
        dc0.tev_stages[0].alpha_env = cr::gx::kTevAlphaModTexRas;
        dc0.tev_stages[0].tex_enable = false;
        dc0.tev_stages[1].color_env = cr::gx::kTevColorNw4rKonstC1;
        dc0.tev_stages[1].alpha_env = cr::gx::kTevAlphaNw4rPassPrev;
        dc0.tev_stages[1].tex_enable = false;
        dc0.tev_stages[1].kcolor_sel = 12u; // konst_reg[0]
        dc0.konst_reg[0][0] = 0.25f;
        dc0.konst_reg[0][1] = 0.10f;
        dc0.konst_reg[0][2] = 0.50f;
        dc0.konst_reg[0][3] = 1.00f;
        dc0.tev_reg[2][0] = 1.0f;
        dc0.tev_reg[2][1] = 1.0f;
        dc0.tev_reg[2][2] = 1.0f;
        dc0.tev_reg[2][3] = 1.0f;
        fp.draws.push_back(dc0);

        auto dc1 = make_dc(6u, 6u);
        dc1.num_tev_stages = 1u;
        dc1.tev_stages[0].color_env = cr::gx::kTevColorPassRas;
        dc1.tev_stages[0].alpha_env = cr::gx::kTevAlphaPassRas;
        // Alpha compare: (a > 128) AND ALWAYS -> alpha=0.1 (~25) must discard!
        dc1.alpha_cmp = (4u << 16u) | (7u << 19u) | 128u;
        fp.draws.push_back(dc1);

        CHECK(gpu->render_frame(fp, gx, &rgba));
        CHECK(px_near(32u, 32u, 191, 89, 128, 51));
    }

    // 5. Depth test (Wii NDC Z [-1 near .. 0 far] -> Vulkan [0 near .. 1 far])
    {
        auto fp = make_frame(0.0f, 0.0f, 0.0f, 1.0f);
        push_quad(fp.vertices, -0.8f, 1.0f, 0.0f, 0.0f, 1.0f, 0u); // Near red (z=0.2)
        push_quad(fp.vertices, -0.2f, 0.0f, 0.0f, 1.0f, 1.0f, 0u); // Far blue (z=0.8)

        auto make_depth_dc = [&](uint32_t first) {
            auto dc = make_dc(first, 6u);
            dc.depth_enable = true;
            dc.depth_write = true;
            dc.depth_func = 3u; // LEQUAL
            dc.num_tev_stages = 1u;
            dc.tev_stages[0].color_env = cr::gx::kTevColorPassRas;
            dc.tev_stages[0].alpha_env = cr::gx::kTevAlphaPassRas;
            return dc;
        };
        fp.draws.push_back(make_depth_dc(0u));
        fp.draws.push_back(make_depth_dc(6u));

        CHECK(gpu->render_frame(fp, gx, &rgba));
        CHECK(px_near(32u, 32u, 255, 0, 0, 255));
    }

    // 6. General TEV loop sampling tex1 + konst_reg[1]
    {
        const uint32_t tex1_va = 0x80210000u;
        write_solid_rgba8_4x4(tex1_va, 0x20u, 0x40u, 0xFFu, 0xFFu);

        auto fp = make_frame(0.0f, 0.0f, 0.0f, 1.0f);
        push_quad(fp.vertices, -0.5f, 1.0f, 1.0f, 1.0f, 1.0f, 1u);

        auto dc = make_dc(0u, 6u);
        dc.tex_bound[1] = true;
        dc.tex_keys[1] = cr::gx::TextureKey{tex1_va, 4u, 4u, 6u, 0u, 0u, 0u};
        dc.tex_data_hash[1] = 0x22222222u;
        dc.num_tev_stages = 1u;
        // d=15(0), a=15(0), b=14(KC), c=8(TEXC), clamp=1 -> KC * TEXC
        dc.tev_stages[0].color_env = 0x08F8EFu;
        dc.tev_stages[0].alpha_env = cr::gx::kTevAlphaPassRas;
        dc.tev_stages[0].tex_enable = true;
        dc.tev_stages[0].tex_map = 1u;
        dc.tev_stages[0].tex_coord = 1u;
        dc.tev_stages[0].kcolor_sel = 13u; // konst_reg[1]
        dc.konst_reg[1][0] = 1.0f;
        dc.konst_reg[1][1] = 0.5f;
        dc.konst_reg[1][2] = 0.5f;
        dc.konst_reg[1][3] = 1.0f;
        fp.draws.push_back(dc);

        CHECK(gpu->render_frame(fp, gx, &rgba));
        CHECK(px_near(32u, 32u, 32, 32, 128, 255));
    }

    gpu->shutdown();
}

void test_os_threads_lifecycle_cancel_and_shutdown() {
    cr::Memory mem;
    auto& dispatch = cr::DispatchTable::global();

    static cr::hle::OsThreadScheduler* s_sched = nullptr;
    static std::atomic<int> s_in_guest{0};
    static std::atomic<int> s_max_concurrent{0};
    static std::atomic<int> s_worker_runs{0};

    constexpr uint32_t kMainThread = 0x80500000u;
    constexpr uint32_t kWorkerA    = 0x80501000u;
    constexpr uint32_t kWorkerB    = 0x80502000u;
    constexpr uint32_t kWorkerC    = 0x80503000u;
    constexpr uint32_t kWorkerD    = 0x80504000u;
    constexpr uint32_t kQueue1     = 0x80510000u;
    constexpr uint32_t kQueue2     = 0x80510100u;

    constexpr uint32_t kFnSleepReturn = 0x80020100u;
    constexpr uint32_t kFnSelfCancel  = 0x80020110u;
    constexpr uint32_t kFnRunAndExit  = 0x80020120u;
    constexpr uint32_t kFnSleepEver   = 0x80020130u;

    struct Track {
        static void enter() {
            const int cur = s_in_guest.fetch_add(1, std::memory_order_acq_rel) + 1;
            int prev = s_max_concurrent.load(std::memory_order_relaxed);
            while (cur > prev && !s_max_concurrent.compare_exchange_weak(prev, cur)) {}
        }
        static void leave() {
            s_in_guest.fetch_sub(1, std::memory_order_acq_rel);
        }
    };

    dispatch.register_fn(kFnSleepReturn, [](cr::PpcContext& ctx, cr::Memory&) {
        Track::enter();
        s_worker_runs.fetch_add(1);
        Track::leave();
        s_sched->sleep_thread(kQueue1);
        Track::enter();
        ctx.r[3] = ctx.r[3] + 100u;
        Track::leave();
    });
    dispatch.register_fn(kFnSelfCancel, [](cr::PpcContext& ctx, cr::Memory&) {
        Track::enter();
        const uint32_t self_addr = ctx.r[3];
        Track::leave();
        s_sched->cancel_thread(self_addr);
    });
    dispatch.register_fn(kFnRunAndExit, [](cr::PpcContext& ctx, cr::Memory&) {
        Track::enter();
        s_worker_runs.fetch_add(1);
        ctx.r[3] = 0xCAFEu;
        Track::leave();
    });
    dispatch.register_fn(kFnSleepEver, [](cr::PpcContext&, cr::Memory&) {
        s_sched->sleep_thread(kQueue2);
    });

    {
        cr::hle::OsThreadScheduler sched;
        s_sched = &sched;
        s_in_guest.store(0);
        s_max_concurrent.store(0);
        s_worker_runs.store(0);

        sched.init(mem, kMainThread);
        CHECK(sched.current_thread_addr() == kMainThread);

        // 1. Self-join must return false cleanly (no infinite spin)
        uint32_t self_val = 0xDEADu;
        CHECK(!sched.join_thread(kMainThread, &self_val));

        // 2. High-priority worker preempts on resume, sleeps on queue, wakes, and joins with exit_val
        CHECK(sched.create_thread(kWorkerA, kFnSleepReturn, 23u, 0x80580000u, 0x4000u, 8, 0));
        CHECK(sched.resume_thread(kWorkerA) == 1);
        CHECK(s_worker_runs.load() == 1);
        sched.wakeup_thread(kQueue1);
        uint32_t val_a = 0;
        CHECK(sched.join_thread(kWorkerA, &val_a));
        CHECK(val_a == 123u);

        // 3. Cancel sleeping worker B from main, then immediately reuse B's exact thread_addr (no deadlock/UAF!)
        CHECK(sched.create_thread(kWorkerB, kFnSleepEver, 0u, 0x80588000u, 0x4000u, 8, 0));
        sched.resume_thread(kWorkerB);
        sched.cancel_thread(kWorkerB);
        CHECK(sched.create_thread(kWorkerB, kFnRunAndExit, 0u, 0x80588000u, 0x4000u, 8, 0));
        sched.resume_thread(kWorkerB);
        uint32_t val_b = 0;
        CHECK(sched.join_thread(kWorkerB, &val_b));
        CHECK(val_b == 0xCAFEu);

        // 4. Self-cancel while another worker is ready must preserve single-active-thread invariant
        CHECK(sched.create_thread(kWorkerD, kFnRunAndExit, 0u, 0x80594000u, 0x4000u, 16, 0));
        sched.resume_thread(kWorkerD);
        CHECK(sched.create_thread(kWorkerC, kFnSelfCancel, kWorkerC, 0x80590000u, 0x4000u, 8, 0));
        sched.resume_thread(kWorkerC);
        uint32_t val_d = 0;
        CHECK(sched.join_thread(kWorkerD, &val_d));
        CHECK(val_d == 0xCAFEu);
        CHECK(s_max_concurrent.load() <= 1);

        // 5. Destroy stack-allocated scheduler while a worker is still sleeping -> must join cleanly (no ASan UAF!)
        CHECK(sched.create_thread(kWorkerA, kFnSleepEver, 0u, 0x80580000u, 0x4000u, 8, 0));
        sched.resume_thread(kWorkerA);
    }
    s_sched = nullptr;
}

void test_hle_boot_retrace_dvd_and_clock() {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path tmp_nand = fs::temp_directory_path(ec) / "cr_unit_test_hle_boot_nand";
    fs::remove_all(tmp_nand, ec);

    cr::Memory mem;
    cr::WiiBootImage boot;
    cr::DispatchTable table;
    cr::hle::RuntimeConfig cfg;
    cfg.renderer.headless = true;
    cfg.renderer.use_gpu = false;
    cfg.max_frames = 0u;
    cfg.nand_dir = tmp_nand.string();

    cr::hle::install_r7cj01_hooks(table, mem, boot, cfg);
    auto& st = cr::hle::RuntimeState::instance();

    auto call_hle = [&](uint32_t addr, cr::PpcContext& ctx) {
        auto fn = table.lookup_hle(addr);
        CHECK(fn != nullptr);
        if (fn) fn(ctx, mem);
    };

    // 1. Headless OSGetTick must keep advancing monotonically past 16.6ms (20,000 calls) without freezing
    cr::PpcContext ctx{};
    call_hle(0x80258D84u, ctx); // OSGetTick
    const uint32_t t0 = ctx.r[3];
    uint32_t t_prev = t0;
    for (int i = 0; i < 20000; ++i) {
        call_hle(0x80258D84u, ctx);
        CHECK(ctx.r[3] > t_prev);
        t_prev = ctx.r[3];
    }
    CHECK((t_prev - t0) > 1012000u);

    // 2. VIWaitForRetrace after an empty VBlank must NOT double-present/wipe a subsequent GXCopyDisp frame
    uint32_t callback_count = 0u;
    uint32_t last_draw_count = 999u;
    st.gx->set_frame_callback([&](const cr::gx::FramePacket& fp, const cr::gx::GxFifoProcessor&) {
        ++callback_count;
        last_draw_count = static_cast<uint32_t>(fp.draws.size());
    });

    // Empty VBlank (no draws, no GXCopyDisp): should NOT fire spurious empty present_frame
    call_hle(0x80267A48u, ctx); // VIWaitForRetrace
    CHECK(callback_count == 0u);

    // Push a triangle + GXCopyDisp, then call VIWaitForRetrace -> callback must fire ONCE with 1 draw
    auto push_bp = [&](uint8_t reg, uint32_t val) {
        const uint8_t pkt[5] = {
            0x61u, reg,
            static_cast<uint8_t>((val >> 16u) & 0xFFu),
            static_cast<uint8_t>((val >> 8u) & 0xFFu),
            static_cast<uint8_t>(val & 0xFFu),
        };
        st.gx->write_wgpipe(pkt, sizeof(pkt));
    };
    auto push_cp = [&](uint8_t reg, uint32_t val) {
        const uint8_t pkt[6] = {
            0x08u, reg,
            static_cast<uint8_t>((val >> 24u) & 0xFFu),
            static_cast<uint8_t>((val >> 16u) & 0xFFu),
            static_cast<uint8_t>((val >> 8u) & 0xFFu),
            static_cast<uint8_t>(val & 0xFFu),
        };
        st.gx->write_wgpipe(pkt, sizeof(pkt));
    };
    push_cp(0x50u, 1u << 9u);
    push_cp(0x70u, 4u << 1u);
    uint8_t tri[3 + 24] = {0x90u, 0x00u, 0x03u};
    const float pts[6] = {-0.5f, -0.5f, 0.5f, -0.5f, 0.0f, 0.5f};
    for (int i = 0; i < 6; ++i) {
        const uint32_t b = std::bit_cast<uint32_t>(pts[i]);
        tri[3 + i * 4 + 0] = static_cast<uint8_t>((b >> 24u) & 0xFFu);
        tri[3 + i * 4 + 1] = static_cast<uint8_t>((b >> 16u) & 0xFFu);
        tri[3 + i * 4 + 2] = static_cast<uint8_t>((b >> 8u) & 0xFFu);
        tri[3 + i * 4 + 3] = static_cast<uint8_t>(b & 0xFFu);
    }
    st.gx->write_wgpipe(tri, sizeof(tri));
    push_bp(0x52u, 1u << 14u); // GXCopyDisp -> presents 1-draw frame
    CHECK(callback_count == 1u);
    CHECK(last_draw_count == 1u);

    call_hle(0x80267A48u, ctx); // VIWaitForRetrace -> must NOT fire a 2nd blank present_frame!
    CHECK(callback_count == 1u);
    CHECK(last_draw_count == 1u);

    // 3. Failed DVDReadAsyncPrio must transition DVDCommandBlock state from BUSY (1) to FATAL_ERROR (-1)
    const uint32_t fi_va = 0x80420000u;
    mem.zero_bytes(fi_va, 0x40u);
    mem.write32(fi_va + 0x30u, 0xDEADBEEFu); // unknown FST offset
    mem.write32(fi_va + 0x34u, 64u);
    ctx.r[3] = fi_va;
    ctx.r[4] = 0x80430000u;
    ctx.r[5] = 64u;
    ctx.r[6] = 0u;
    ctx.r[7] = 0u;
    call_hle(0x8025E2B0u, ctx); // DVDReadAsyncPrio
    CHECK(ctx.r[3] == 1u);
    CHECK(mem.read32(fi_va + 0x0Cu) == 1u); // DVD_STATE_BUSY before flush
    call_hle(0x80267A48u, ctx); // VIWaitForRetrace flushes pending DVD read
    CHECK(mem.read32(fi_va + 0x0Cu) == 0xFFFFFFFFu); // DVD_STATE_FATAL_ERROR (not stuck BUSY!)

    st.shutdown();
    fs::remove_all(tmp_nand, ec);
}

void test_gx_tlut_16k_scissor_offset_and_clear_color() {
    cr::Memory mem;
    cr::gx::GxFifoProcessor gx(mem);

    std::vector<cr::gx::FramePacket> frames;
    gx.set_frame_callback([&](const cr::gx::FramePacket& fp, const cr::gx::GxFifoProcessor&) {
        frames.push_back(fp);
    });

    auto push_bp = [&](uint8_t reg, uint32_t val) {
        const uint8_t pkt[5] = {
            0x61u, reg,
            static_cast<uint8_t>((val >> 16u) & 0xFFu),
            static_cast<uint8_t>((val >> 8u) & 0xFFu),
            static_cast<uint8_t>(val & 0xFFu),
        };
        gx.write_wgpipe(pkt, sizeof(pkt));
    };
    auto push_cp = [&](uint8_t reg, uint32_t val) {
        const uint8_t pkt[6] = {
            0x08u, reg,
            static_cast<uint8_t>((val >> 24u) & 0xFFu),
            static_cast<uint8_t>((val >> 16u) & 0xFFu),
            static_cast<uint8_t>((val >> 8u) & 0xFFu),
            static_cast<uint8_t>(val & 0xFFu),
        };
        gx.write_wgpipe(pkt, sizeof(pkt));
    };
    auto push_xf_f32 = [&](uint16_t addr, float f) {
        const uint32_t bits = std::bit_cast<uint32_t>(f);
        const uint8_t pkt[9] = {
            0x10u, 0x00u, 0x00u,
            static_cast<uint8_t>((addr >> 8u) & 0xFFu),
            static_cast<uint8_t>(addr & 0xFFu),
            static_cast<uint8_t>((bits >> 24u) & 0xFFu),
            static_cast<uint8_t>((bits >> 16u) & 0xFFu),
            static_cast<uint8_t>((bits >> 8u) & 0xFFu),
            static_cast<uint8_t>(bits & 0xFFu),
        };
        gx.write_wgpipe(pkt, sizeof(pkt));
    };
    auto push_tri = [&]() {
        uint8_t tri[3 + 24] = {0x90u, 0x00u, 0x03u};
        const float pts[6] = {-0.5f, -0.5f, 0.5f, -0.5f, 0.0f, 0.5f};
        for (int i = 0; i < 6; ++i) {
            const uint32_t b = std::bit_cast<uint32_t>(pts[i]);
            tri[3 + i * 4 + 0] = static_cast<uint8_t>((b >> 24u) & 0xFFu);
            tri[3 + i * 4 + 1] = static_cast<uint8_t>((b >> 16u) & 0xFFu);
            tri[3 + i * 4 + 2] = static_cast<uint8_t>((b >> 8u) & 0xFFu);
            tri[3 + i * 4 + 3] = static_cast<uint8_t>(b & 0xFFu);
        }
        gx.write_wgpipe(tri, sizeof(tri));
    };

    // 1. 16K C14X2 TLUT load (count = 0x400 blocks = 32768 bytes) + entry 10000 RGB565 pure red (0xF800)
    const uint32_t tlut_va = 0x80300000u;
    const uint32_t tex_va = 0x80320000u;
    mem.zero_bytes(tlut_va, 32768u);
    mem.write16(tlut_va + 10000u * 2u, 0xF800u);
    mem.zero_bytes(tex_va, 32u);
    mem.write16(tex_va, 10000u); // pixel 0 -> palette index 10000

    push_bp(0x64u, (tlut_va & 0x1FFFFFFFu) >> 5u);
    push_bp(0x65u, (0x400u << 10u) | 0u); // 11-bit count = 1024 blocks -> 32768 bytes into TMEM[0]

    push_cp(0x50u, 1u << 9u);
    push_cp(0x70u, 4u << 1u);
    push_bp(0x88u, (3u) | (3u << 10u) | (10u << 20u)); // 4x4 C14X2 (format=10)
    push_bp(0x94u, (tex_va & 0x1FFFFFFFu) >> 5u);
    push_bp(0x98u, (1u << 10u) | 0u); // tlut_fmt=1 (RGB565), tmem_off=0
    push_bp(0x28u, 1u << 6u); // stage 0 tex_enable=1

    // 2. GXCopyTex before any draws (draw_end == 0) must be recorded
    push_bp(0x49u, 0u);
    push_bp(0x4Au, (63u) | (63u << 10u));
    push_bp(0x4Bu, (0x00340000u) >> 5u);
    push_bp(0x4Fu, 0xFF00u); // clear_color = black (A=255, R=0)
    push_bp(0x50u, 0x0000u); // G=0, B=0
    push_bp(0x52u, (1u << 11u)); // GXCopyTex with clear_after=1 (black)

    // 3. SCISSOR_OFFSET (BP 0x59) must shift both viewport and scissor origin equally
    const uint32_t off_x = 342u + 64u;
    const uint32_t off_y = 342u + 32u;
    push_bp(0x59u, ((off_x >> 1u) & 0x3FFu) | (((off_y >> 1u) & 0x3FFu) << 10u));
    push_bp(0x20u, (off_x << 12u) | off_y);
    push_bp(0x21u, ((off_x + 319u) << 12u) | (off_y + 239u));
    push_xf_f32(0x101Au, 160.0f); // half_w
    push_xf_f32(0x101Bu, -120.0f); // half_h
    push_xf_f32(0x101Du, static_cast<float>(off_x) + 160.0f); // center_x
    push_xf_f32(0x101Eu, static_cast<float>(off_y) + 120.0f); // center_y

    // 4. CMODE0 blend_subtract with blend_enable=0 must yield blend_subtract == false
    push_bp(0x41u, (1u << 11u) | 0x18u); // subtract bit set, blend_enable=0
    push_tri();

    // 5. GXCopyDisp with a different clear color (blue) must NOT overwrite pass-0 clear_color (black)
    push_bp(0x4Fu, 0xFF00u);
    push_bp(0x50u, 0x00FFu); // blue for NEXT frame
    push_bp(0x52u, (1u << 14u) | (1u << 11u));

    CHECK(frames.size() == 1u);
    if (!frames.empty()) {
        const auto& fp = frames[0];
        CHECK(fp.efb_copies.size() == 1u);
        if (!fp.efb_copies.empty()) {
            CHECK(fp.efb_copies[0].draw_end == 0u);
        }
        // Pass-0 clear_color stays default black, NOT overwritten to blue!
        CHECK_NEAR(fp.clear_color[2], 0.0f, 1e-4f);
        CHECK(fp.draws.size() == 1u);
        if (!fp.draws.empty()) {
            const auto& dc = fp.draws[0];
            CHECK_NEAR(dc.vp_x, 0.0f, 1e-3f);
            CHECK_NEAR(dc.vp_y, 0.0f, 1e-3f);
            CHECK(dc.scissor_x == 0u && dc.scissor_y == 0u);
            CHECK(dc.scissor_w == 320u && dc.scissor_h == 240u);
            CHECK(dc.blend_enable == false && dc.blend_subtract == false);
            const auto* t = gx.get_or_decode_texture(dc.tex_keys[0], dc.tex_data_hash[0]);
            CHECK(t != nullptr);
            if (t && t->rgba8.size() >= 4u) {
                CHECK(t->rgba8[0] == 255u && t->rgba8[1] == 0u && t->rgba8[2] == 0u);
            }
        }
    }

    // Frame 2 must inherit blue next_frame_clear_color_
    push_tri();
    push_bp(0x52u, (1u << 14u));
    CHECK(frames.size() == 2u);
    if (frames.size() == 2u) {
        CHECK_NEAR(frames[1].clear_color[2], 1.0f, 1e-3f);
    }
}

void test_audio_pcm_nonloop_ratio_zero_and_multichunk() {
    cr::Memory mem;
    cr::AudioEngine audio;
    std::string err;
    CHECK(audio.init(true, err));

    const uint32_t pb = 0x80300000u;
    const uint32_t pcm_va = 0x80302000u;
    const uint32_t dma_va = 0x80310000u;
    mem.write32(0x80624C28u, pb);
    mem.write32(0x80624C34u, 1u);

    // 1. Non-looping 3-sample PCM16 [10000, 20000, 30000] at 1.0x pitch must emit ALL 3 samples then stop
    mem.write16(pcm_va + 0u, 10000u);
    mem.write16(pcm_va + 2u, 20000u);
    mem.write16(pcm_va + 4u, 30000u);
    const uint32_t pcm_idx = (pcm_va & 0x1FFFFFFFu) / 2u;

    mem.zero_bytes(pb, 0x140u);
    mem.write16(pb + 0x10u, 1u);      // running = 1
    mem.write16(pb + 0x14u, 0x8000u); // vol_l = 1.0
    mem.write16(pb + 0x18u, 0x8000u); // vol_r = 1.0
    mem.write16(pb + 0x6Au, 0x8000u); // ve_cur = 1.0 (0x8000)
    mem.write16(pb + 0x6Eu, 0u);      // loop_flag = 0
    mem.write16(pb + 0x70u, 10u);     // format = 10 (PCM16)
    mem.write32(pb + 0x76u, pcm_idx + 2u); // end_addr inclusive
    mem.write32(pb + 0x7Au, pcm_idx);      // cur_addr
    mem.write32(pb + 0xA6u, 0x00010000u);  // ratio = 1.0

    audio.mix_ax_to_guest_dma(mem, dma_va, 96u * 4u);
    CHECK(mem.read16(pb + 0x10u) == 0u); // Stopped after draining all 3 samples
    bool saw_10k = false, saw_20k = false, saw_30k = false;
    for (uint32_t s = 0; s < 10u; ++s) {
        const int16_t l = static_cast<int16_t>(mem.read16(dma_va + s * 4u));
        if (std::abs(l - 10000) <= 4) saw_10k = true;
        if (std::abs(l - 20000) <= 4) saw_20k = true;
        if (std::abs(l - 30000) <= 4) saw_30k = true;
    }
    CHECK(saw_10k && saw_20k && saw_30k);

    // 2. ratio == 0 pauses playback cleanly (cur_addr must NOT advance)
    mem.zero_bytes(pb, 0x140u);
    mem.write16(pb + 0x10u, 1u);
    mem.write16(pb + 0x14u, 0x8000u);
    mem.write16(pb + 0x18u, 0x8000u);
    mem.write16(pb + 0x6Au, 0x8000u);
    mem.write16(pb + 0x70u, 10u);
    mem.write32(pb + 0x76u, pcm_idx + 2u);
    mem.write32(pb + 0x7Au, pcm_idx);
    mem.write32(pb + 0xA6u, 0u); // ratio = 0
    audio.mix_ax_to_guest_dma(mem, dma_va, 96u * 4u);
    CHECK(mem.read16(pb + 0x10u) == 1u);
    CHECK(mem.read32(pb + 0x7Au) == pcm_idx);

    // 3. Multi-chunk DMA (192 frames = 768 bytes) must ramp ve_delta only once (96 samples, not 192)
    mem.zero_bytes(pb, 0x140u);
    mem.write16(pb + 0x10u, 1u);
    mem.write16(pb + 0x14u, 0x8000u);
    mem.write16(pb + 0x18u, 0x8000u);
    mem.write16(pb + 0x6Au, 0u);   // ve_cur = 0
    mem.write16(pb + 0x6Cu, 100u); // ve_delta = +100
    mem.write16(pb + 0x6Eu, 1u);   // looping
    mem.write16(pb + 0x70u, 10u);
    mem.write32(pb + 0x72u, pcm_idx);
    mem.write32(pb + 0x76u, pcm_idx + 2u);
    mem.write32(pb + 0x7Au, pcm_idx);
    mem.write32(pb + 0xA6u, 0x00010000u);
    audio.mix_ax_to_guest_dma(mem, dma_va, 192u * 4u);
    CHECK(mem.read16(pb + 0x6Au) == 9600u);

    audio.shutdown();
}

void test_nand_partial_safe_write_and_chdir() {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path tmp_root = fs::temp_directory_path(ec) / "cr_unit_test_nand_c2";
    fs::remove_all(tmp_root, ec);

    cr::Memory mem;
    cr::DispatchTable table;
    cr::hle::install_nand_hooks(table, tmp_root.string());

    auto write_cstr = [&](uint32_t addr, const char* s) {
        mem.write_bytes(addr, s, std::strlen(s) + 1u);
    };
    auto call_hle = [&](uint32_t addr, cr::PpcContext& ctx) {
        auto fn = table.lookup_hle(addr);
        CHECK(fn != nullptr);
        if (fn) fn(ctx, mem);
    };

    const uint32_t kPathAddr = 0x80400000u;
    const uint32_t kInfoAddr = 0x80400200u;
    const uint32_t kBufAddr  = 0x80400400u;
    const uint32_t kSafeBuf  = 0x80401000u;

    cr::PpcContext ctx{};
    ctx.r[13] = 0x8062AE60u;
    call_hle(0x802826E0u, ctx); // NANDInit

    // 1. Create "partial.bin" with 18 bytes, then reopen NAND_ACCESS_WRITE (acc=2) and overwrite first 3 bytes
    write_cstr(kPathAddr, "partial.bin");
    ctx.r[3] = kPathAddr; ctx.r[4] = 0x3Fu; ctx.r[5] = 0u;
    call_hle(0x802807DCu, ctx); // NANDCreate
    CHECK(static_cast<int32_t>(ctx.r[3]) == 0);

    ctx.r[3] = kPathAddr; ctx.r[4] = kInfoAddr; ctx.r[5] = 2u; ctx.r[6] = kSafeBuf; ctx.r[7] = 0x4000u;
    call_hle(0x8028185Cu, ctx); // NANDSafeOpen
    mem.write_bytes(kBufAddr, "CAPTAIN_RAINBOW_OK", 18u);
    ctx.r[3] = kInfoAddr; ctx.r[4] = kBufAddr; ctx.r[5] = 18u;
    call_hle(0x80280C24u, ctx); // NANDWrite
    ctx.r[3] = kInfoAddr;
    call_hle(0x80281C10u, ctx); // NANDSafeClose
    CHECK(static_cast<int32_t>(ctx.r[3]) == 0);

    // Double-close must return error (< 0)
    ctx.r[3] = kInfoAddr;
    call_hle(0x80281C10u, ctx);
    CHECK(static_cast<int32_t>(ctx.r[3]) < 0);

    // Reopen acc=2 and write "XYZ" at offset 0 -> must preserve remaining 15 bytes!
    ctx.r[3] = kPathAddr; ctx.r[4] = kInfoAddr; ctx.r[5] = 2u; ctx.r[6] = kSafeBuf; ctx.r[7] = 0x4000u;
    call_hle(0x8028185Cu, ctx);
    CHECK(static_cast<int32_t>(ctx.r[3]) == 0);
    mem.write_bytes(kBufAddr, "XYZ", 3u);
    ctx.r[3] = kInfoAddr; ctx.r[4] = kBufAddr; ctx.r[5] = 3u;
    call_hle(0x80280C24u, ctx);
    ctx.r[3] = kInfoAddr;
    call_hle(0x80281C10u, ctx);
    CHECK(static_cast<int32_t>(ctx.r[3]) == 0);

    // Verify full 18-byte content is "XYZTAIN_RAINBOW_OK"
    std::ifstream ifs(tmp_root / "partial.bin", std::ios::binary);
    std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    CHECK(content == "XYZTAIN_RAINBOW_OK");

    // 2. NANDChangeDir relative normalization + traversal rejection
    write_cstr(kPathAddr, "subdir");
    ctx.r[3] = kPathAddr;
    call_hle(0x80282B78u, ctx); // NANDChangeDir("subdir")
    CHECK(static_cast<int32_t>(ctx.r[3]) == 0);

    write_cstr(kPathAddr, "..");
    ctx.r[3] = kPathAddr;
    call_hle(0x80282B78u, ctx); // NANDChangeDir("..") -> back to home
    CHECK(static_cast<int32_t>(ctx.r[3]) == 0);

    // Escaping above home must fail
    write_cstr(kPathAddr, "..");
    ctx.r[3] = kPathAddr;
    call_hle(0x80282B78u, ctx);
    CHECK(static_cast<int32_t>(ctx.r[3]) < 0);

    // Creating a file now must succeed inside save_root
    write_cstr(kPathAddr, "after_chdir.bin");
    ctx.r[3] = kPathAddr; ctx.r[4] = 0x3Fu; ctx.r[5] = 0u;
    call_hle(0x802807DCu, ctx);
    CHECK(static_cast<int32_t>(ctx.r[3]) == 0);
    CHECK(fs::exists(tmp_root / "after_chdir.bin", ec));

    // 3. Unmapped info_ptr in NANDSafeOpen must fail cleanly with zero leaked .tmp_ files
    write_cstr(kPathAddr, "partial.bin");
    ctx.r[3] = kPathAddr; ctx.r[4] = 0x70000000u; ctx.r[5] = 2u; ctx.r[6] = kSafeBuf; ctx.r[7] = 0x4000u;
    call_hle(0x8028185Cu, ctx);
    CHECK(static_cast<int32_t>(ctx.r[3]) < 0);
    size_t leaked_tmp = 0;
    for (const auto& ent : fs::directory_iterator(tmp_root, ec)) {
        if (ent.path().filename().string().find(".tmp_") != std::string::npos) ++leaked_tmp;
    }
    CHECK(leaked_tmp == 0u);

    cr::hle::shutdown_nand();
    fs::remove_all(tmp_root, ec);
}

void test_lifter_ub_free_oe_atomic_and_mftb() {
    cr::recomp::Lifter lifter;
    cr::recomp::FunctionInfo fn;
    fn.start = 0x80004000u;
    fn.end = 0x80004020u;
    fn.name = "sub_80004000";
    cr::recomp::AnalysisResult analysis;
    cr::recomp::LiftStats stats;

    // 1. Verify mulli, mullw, neg (no signed overflow UB), addo. (OE=1,Rc=1), lwarx, stwcx., mftb
    const uint32_t insns[] = {
        (7u << 26u) | (3u << 21u) | (4u << 16u) | 0x7FFFu,                          // mulli r3, r4, 32767
        (31u << 26u) | (3u << 21u) | (4u << 16u) | (5u << 11u) | (235u << 1u),      // mullw r3, r4, r5
        (31u << 26u) | (3u << 21u) | (4u << 16u) | (104u << 1u),                    // neg r3, r4
        (31u << 26u) | (3u << 21u) | (4u << 16u) | (5u << 11u) | (1u << 10u) | (266u << 1u) | 1u, // addo. r3, r4, r5
        (31u << 26u) | (6u << 21u) | (0u << 16u) | (4u << 11u) | (20u << 1u),       // lwarx r6, 0, r4
        (31u << 26u) | (7u << 21u) | (0u << 16u) | (4u << 11u) | (150u << 1u) | 1u, // stwcx. r7, 0, r4
        (31u << 26u) | (8u << 21u) | (12u << 16u) | (8u << 11u) | (371u << 1u),     // mftb r8 (tbr=268 -> (12<<5)|8)
    };
    std::ostringstream oss;
    uint32_t pc = fn.start;
    for (uint32_t w : insns) {
        CHECK(lifter.lift_instruction(pc, w, fn, analysis, oss, stats));
        pc += 4u;
    }
    CHECK(stats.unknown_instructions == 0u);
    const std::string code = oss.str();
    CHECK(code.find("static_cast<int32_t>(ctx.r[4]) *") == std::string::npos); // no signed mul UB
    CHECK(code.find("-static_cast<int32_t>") == std::string::npos);            // no signed neg UB
    CHECK(code.find("ctx.set_ov(cr::PpcContext::add_ov(a, b, r));") != std::string::npos);
    CHECK(code.find("ctx.reserve_valid = true;") != std::string::npos);
    CHECK(code.find("ctx.reserve_valid && (ctx.reserve_addr == ea)") != std::string::npos);

    // 2. Trailing label on zero-word must emit `;` before `}` (valid C++20)
    std::vector<uint8_t> raw_dol(0x108u, 0u);
    auto put32 = [&](size_t off, uint32_t v) {
        raw_dol[off + 0] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
        raw_dol[off + 1] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
        raw_dol[off + 2] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
        raw_dol[off + 3] = static_cast<uint8_t>(v & 0xFFu);
    };
    put32(0x00u, 0x100u);      // text0 off
    put32(0x48u, 0x80004000u); // text0 va
    put32(0x90u, 8u);          // text0 size
    put32(0xE0u, 0x80004000u); // entry
    put32(0x100u, 0x4E800020u); // blr
    put32(0x104u, 0x00000000u); // trailing zero word
    cr::recomp::DolImage dol;
    std::string derr;
    CHECK(dol.load_from_bytes(raw_dol, derr));
    cr::recomp::FunctionInfo fn2;
    fn2.start = 0x80004000u;
    fn2.end = 0x80004008u;
    fn2.name = "sub_trailing";
    fn2.local_labels.insert(0x80004004u);
    std::ostringstream fn_oss;
    lifter.emit_function(dol, fn2, analysis, fn_oss, stats);
    const std::string fn_code = fn_oss.str();
    CHECK(fn_code.find("L_80004004:\n    ;\n}") != std::string::npos);

    // 3. PpcContext::read_spr(268) (mftb) must advance monotonically (never stay 0)
    cr::PpcContext ctx;
    const uint32_t tb1 = ctx.read_spr(268u);
    const uint32_t tb2 = ctx.read_spr(268u);
    CHECK(tb2 > tb1);
    CHECK(cr::PpcContext::add_ov(0x7FFFFFFFu, 1u, 0x80000000u));
    CHECK(!cr::PpcContext::add_ov(10u, 20u, 30u));
    CHECK(cr::PpcContext::mullw_ov(0x10000u, 0x10000u));
    CHECK(!cr::PpcContext::mullw_ov(100u, 200u));
}

void test_analyzer_jump_table_clobber_and_switch_span() {
    // Build a synthetic DOL with:
    //   .text0 @ 0x80004000 (14 words = 0x38 bytes): non-extabindex switch where r4 holds a decoy .data ptr
    //     before being clobbered by rlwinm r4, r3, 2, 28, 29, while r5 holds the real jump table @ 0x80100010.
    //   .data0 @ 0x80100000 (0x20 bytes): decoy word at +0x00, 2-entry jump table [0x80004028, 0x80004030] at +0x10.
    const uint32_t text_words[] = {
        (15u << 26u) | (4u << 21u) | (0u << 16u) | 0x8010u,                     // 0x4000: lis r4, 0x8010
        (14u << 26u) | (4u << 21u) | (4u << 16u) | 0x0000u,                     // 0x4004: addi r4, r4, 0 (decoy .data ptr)
        (21u << 26u) | (3u << 21u) | (4u << 16u) | (2u << 11u) | (28u << 6u) | (29u << 1u), // 0x4008: rlwinm r4, r3, 2, 28, 29 (clobbers r4!)
        (15u << 26u) | (5u << 21u) | (0u << 16u) | 0x8010u,                     // 0x400C: lis r5, 0x8010
        (14u << 26u) | (5u << 21u) | (5u << 16u) | 0x0010u,                     // 0x4010: addi r5, r5, 0x10 (real jtbl)
        (31u << 26u) | (0u << 21u) | (4u << 16u) | (5u << 11u) | (23u << 1u),   // 0x4014: lwzx r0, r4, r5
        0x7C0903A6u,                                                            // 0x4018: mtctr r0
        0x4E800420u,                                                            // 0x401C: bctr
        0x60000000u,                                                            // 0x4020: nop
        0x60000000u,                                                            // 0x4024: nop
        (14u << 26u) | (3u << 21u) | (0u << 16u) | 1u,                          // 0x4028: case0: li r3, 1
        0x4E800020u,                                                            // 0x402C: blr
        (14u << 26u) | (3u << 21u) | (0u << 16u) | 2u,                          // 0x4030: case1: li r3, 2
        0x4E800020u,                                                            // 0x4034: blr
    };
    const uint32_t data_words[] = {
        0x12345678u, 0x00000000u, 0x00000000u, 0x00000000u, // 0x80100000..0x8010000C (decoy)
        0x80004028u, 0x80004030u, 0x00000000u, 0x00000000u, // 0x80100010: real 2-entry jump table
    };

    const uint32_t text_sz = static_cast<uint32_t>(sizeof(text_words));
    const uint32_t data_sz = static_cast<uint32_t>(sizeof(data_words));
    std::vector<uint8_t> raw(0x100u + text_sz + data_sz, 0u);
    auto put32 = [&](size_t off, uint32_t v) {
        raw[off + 0] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
        raw[off + 1] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
        raw[off + 2] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
        raw[off + 3] = static_cast<uint8_t>(v & 0xFFu);
    };
    put32(0x00u, 0x100u);              // text0 off
    put32(0x48u, 0x80004000u);         // text0 addr
    put32(0x90u, text_sz);             // text0 size
    put32(0x1Cu, 0x100u + text_sz);    // data0 off
    put32(0x64u, 0x80100000u);         // data0 addr
    put32(0xACu, data_sz);             // data0 size
    put32(0xE0u, 0x80004000u);         // entry
    for (size_t i = 0; i < sizeof(text_words) / 4u; ++i) put32(0x100u + i * 4u, text_words[i]);
    for (size_t i = 0; i < sizeof(data_words) / 4u; ++i) put32(0x100u + text_sz + i * 4u, data_words[i]);

    cr::recomp::DolImage dol;
    std::string err;
    CHECK(dol.load_from_bytes(raw, err));

    cr::recomp::Analyzer analyzer;
    const auto res = analyzer.analyze(dol);
    CHECK(res.jump_table_count == 1u);
    CHECK(res.functions.size() == 1u); // case1 must NOT be split across case0's blr!
    if (!res.functions.empty()) {
        const auto& f = res.functions[0];
        CHECK(f.start == 0x80004000u && f.end == 0x80004038u);
        CHECK(f.jump_tables.size() == 1u);
        if (!f.jump_tables.empty()) {
            const auto& jt = f.jump_tables.at(0x8000401Cu);
            CHECK(jt.table_addr == 0x80100010u);
            CHECK(jt.targets.size() == 2u);
            if (jt.targets.size() == 2u) {
                CHECK(jt.targets[0] == 0x80004028u && jt.targets[1] == 0x80004030u);
            }
        }
    }
}

void test_dol_malformed_bounds() {
    auto put32 = [](std::vector<uint8_t>& buf, size_t off, uint32_t v) {
        buf[off + 0] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
        buf[off + 1] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
        buf[off + 2] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
        buf[off + 3] = static_cast<uint8_t>(v & 0xFFu);
    };

    // 1. 32-bit virtual address wraparound must be rejected
    std::vector<uint8_t> wrap_dol(0x108u, 0u);
    put32(wrap_dol, 0x00u, 0x100u);
    put32(wrap_dol, 0x48u, 0xFFFFFFFCu);
    put32(wrap_dol, 0x90u, 8u);
    cr::recomp::DolImage dol;
    std::string err;
    CHECK(!dol.load_from_bytes(wrap_dol, err));
    CHECK(dol.text_sections().empty());

    // 2. Partial load failure (section 0 valid, section 1 truncated) must leave zero sections behind
    std::vector<uint8_t> part_dol(0x104u, 0u);
    put32(part_dol, 0x00u, 0x100u);
    put32(part_dol, 0x48u, 0x80004000u);
    put32(part_dol, 0x90u, 4u);
    put32(part_dol, 0x04u, 0x100u);
    put32(part_dol, 0x4Cu, 0x80005000u);
    put32(part_dol, 0x94u, 64u); // exceeds file size
    CHECK(!dol.load_from_bytes(part_dol, err));
    CHECK(dol.text_sections().empty());
}

void test_memory_demand_paged_and_endian_helpers() {
    cr::Memory mem;
    // Demand-paged zero-initialized MEM1 and MEM2
    CHECK(mem.read32(0x80001000u) == 0u);
    CHECK(mem.read32(0x90001000u) == 0u);

    // Big-endian write/read + little-endian byte-reversed helpers (lwbrx/lhbrx/stwbrx/sthbrx)
    mem.write32(0x80001000u, 0x11223344u);
    CHECK(mem.read8(0x80001000u) == 0x11u);
    CHECK(mem.read8(0x80001003u) == 0x44u);
    CHECK(mem.read32_le(0x80001000u) == 0x44332211u);
    CHECK(mem.read16_le(0x80001000u) == 0x2211u);

    mem.write32_le(0x90002000u, 0xAABBCCDDu);
    CHECK(mem.read32(0x90002000u) == 0xDDCCBBAAu);
    mem.write16_le(0x90002004u, 0x1234u);
    CHECK(mem.read16(0x90002004u) == 0x3412u);

    // reset() must clear both MEM1 and MEM2 cleanly (via MADV_DONTNEED on POSIX)
    mem.reset();
    CHECK(mem.read32(0x80001000u) == 0u);
    CHECK(mem.read32(0x90002000u) == 0u);
    CHECK(mem.read16(0x90002004u) == 0u);
}

void test_dispatch_table_compact_memory_and_prologue() {
    auto& tbl = cr::DispatchTable::global();
    // Configure full 3.8 MB Wii .text range (950,000 instruction slots)
    tbl.configure_dense_range(0x80004000u, 0x803C4000u);

    static int g_fn_hits = 0;
    static int g_hle_hits = 0;
    static int g_trace_hits = 0;
    g_fn_hits = g_hle_hits = g_trace_hits = 0;

    auto normal_fn = [](cr::PpcContext&, cr::Memory&) { ++g_fn_hits; };
    auto hle_fn = [](cr::PpcContext&, cr::Memory&) { ++g_hle_hits; };
    auto trace_cb = [](uint32_t, const cr::PpcContext&) { ++g_trace_hits; };

    tbl.register_fn(0x80004100u, normal_fn);
    tbl.register_fn(0x80004200u, normal_fn);
    tbl.register_hle(0x80004200u, hle_fn);
    tbl.register_fn(0x81000000u, normal_fn); // sparse out-of-range

    // Compact table must stay well under 2.5 MB (vs 15.2 MB before optimization!)
    const size_t bytes = tbl.memory_bytes();
    CHECK(bytes > 0u && bytes < 2500000u);

    cr::PpcContext ctx;
    cr::Memory mem;
    tbl.set_trace_callback(trace_cb);

    CHECK(!cr::dispatch_prologue(0x80004100u, ctx, mem));
    CHECK(g_trace_hits == 1 && g_hle_hits == 0);
    tbl.call(ctx, mem, 0x80004100u);
    CHECK(g_fn_hits == 1);

    CHECK(cr::dispatch_prologue(0x80004200u, ctx, mem));
    CHECK(g_trace_hits == 2 && g_hle_hits == 1);

    CHECK(tbl.lookup(0x80004100u) == normal_fn);
    CHECK(tbl.lookup(0x80004200u) == hle_fn);
    CHECK(tbl.lookup(0x81000000u) == normal_fn);

    tbl.clear();
}

void test_gx_cpu_tex_lru_and_release() {
    cr::Memory mem;
    cr::gx::GxFifoProcessor gx(mem);
    gx.set_max_tex_cache_bytes(1024u); // Tight 1 KB RGBA8 CPU cache budget (each 16x16 RGBA8 = 1024 B)

    // Write two distinct 16x16 I8 textures in guest MEM1 (256 bytes each)
    for (uint32_t i = 0; i < 256u; ++i) {
        mem.write8(0x80100000u + i, static_cast<uint8_t>(i));
        mem.write8(0x80101000u + i, static_cast<uint8_t>(255u - i));
    }

    cr::gx::TextureKey k1{};
    k1.addr = 0x80100000u;
    k1.width = 16u;
    k1.height = 16u;
    k1.format = 1u; // I8

    cr::gx::TextureKey k2 = k1;
    k2.addr = 0x80101000u;

    const auto* t1 = gx.get_or_decode_texture(k1, 111u);
    CHECK(t1 != nullptr && t1->rgba8.size() == 1024u);
    CHECK(gx.tex_cache_bytes() == 1024u);

    // Decoding k2 must evict LRU k1 to keep CPU cache <= 1024 B
    const auto* t2 = gx.get_or_decode_texture(k2, 222u);
    CHECK(t2 != nullptr && t2->rgba8.size() == 1024u);
    CHECK(gx.tex_cache_bytes() <= 1024u);

    // ScopedCpuTexPin must prevent mid-pass eviction (no UAF on t1_pinned when k2 is decoded)
    {
        cr::gx::GxFifoProcessor::ScopedCpuTexPin pin(gx);
        const auto* t1_pinned = gx.get_or_decode_texture(k1, 111u);
        const auto* t2_pinned = gx.get_or_decode_texture(k2, 222u);
        CHECK(t1_pinned != nullptr && t2_pinned != nullptr);
        CHECK(t1_pinned->rgba8[0] == 0u && t2_pinned->rgba8[0] == 255u);
    }
    CHECK(gx.tex_cache_bytes() <= 1024u);

    // Post-GPU-upload pixel release must drop CPU RGBA8 memory to 0 and re-decode cleanly if needed again
    gx.release_cpu_texture_pixels(k1);
    gx.release_cpu_texture_pixels(k2);
    CHECK(gx.tex_cache_bytes() == 0u);
    const auto* t2_again = gx.get_or_decode_texture(k2, 222u);
    CHECK(t2_again != nullptr && t2_again->rgba8.size() == 1024u);
    CHECK(t2_again->rgba8[0] == 255u);
}

} // namespace

int main() {
    test_cr_and_masks();
    test_memory_mirrors_and_wgpipe();
    test_paired_singles_quantization();
    test_dispatch_table();
    test_lifter_sanity();
    test_gx_bp_mask();
    test_gx_textures();
    test_gx_fog_and_efb_copy();
    test_audio_adpcm_and_loop();
    test_nand_safe_write_and_traversal();
    test_gx_disp_rect_swap_and_invalidation();
    test_wii_loader_case_insensitive();
    test_gpu_backend_render_and_tev();
    test_os_threads_lifecycle_cancel_and_shutdown();
    test_hle_boot_retrace_dvd_and_clock();
    test_gx_tlut_16k_scissor_offset_and_clear_color();
    test_audio_pcm_nonloop_ratio_zero_and_multichunk();
    test_nand_partial_safe_write_and_chdir();
    test_lifter_ub_free_oe_atomic_and_mftb();
    test_analyzer_jump_table_clobber_and_switch_span();
    test_dol_malformed_bounds();
    test_memory_demand_paged_and_endian_helpers();
    test_dispatch_table_compact_memory_and_prologue();
    test_gx_cpu_tex_lru_and_release();

    if (g_failures == 0) {
        std::printf("All PPC runtime & lifter tests PASSED!\n");
        return 0;
    }
    std::fprintf(stderr, "%d test(s) FAILED.\n", g_failures);
    return 1;
}
