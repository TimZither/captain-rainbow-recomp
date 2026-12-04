#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "analyzer.hpp"
#include "cr/dispatch.hpp"
#include "cr/gx.hpp"
#include "cr/memory.hpp"
#include "cr/ppc_context.hpp"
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

} // namespace

int main() {
    test_cr_and_masks();
    test_memory_mirrors_and_wgpipe();
    test_paired_singles_quantization();
    test_dispatch_table();
    test_lifter_sanity();
    test_gx_bp_mask();

    if (g_failures == 0) {
        std::printf("All PPC runtime & lifter tests PASSED!\n");
        return 0;
    }
    std::fprintf(stderr, "%d test(s) FAILED.\n", g_failures);
    return 1;
}
