#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

namespace cr {

struct Fpr {
    double ps0 = 0.0;
    double ps1 = 0.0;
};

struct PpcContext {
    static constexpr uint32_t kXerSo = 0x80000000u;
    static constexpr uint32_t kXerOv = 0x40000000u;
    static constexpr uint32_t kXerCa = 0x20000000u;

    uint32_t r[32] = {};
    Fpr f[32] = {};
    uint32_t cr = 0;
    uint32_t xer = 0;
    uint32_t lr = 0;
    uint32_t ctr = 0;
    uint32_t fpscr = 0;
    uint32_t msr = 0x00002032u;
    uint32_t gqr[8] = {};
    uint32_t sprg[4] = {};
    uint32_t srr0 = 0;
    uint32_t srr1 = 0;
    uint32_t hid0 = 0;
    uint32_t hid2 = 0xE0000000u; // PSE enabled
    uint32_t hid4 = 0;
    uint32_t sr[16] = {};
    uint32_t wpar = 0x0C008000u;
    uint32_t dma_u = 0;
    uint32_t dma_l = 0;
    uint64_t timebase = 0;
    uint32_t reserve_addr = 0;
    bool reserve_valid = false;

    [[nodiscard]] static inline bool add_ov(uint32_t a, uint32_t b, uint32_t res) noexcept {
        return (((a ^ res) & (b ^ res)) >> 31u) != 0u;
    }

    [[nodiscard]] static inline bool subf_ov(uint32_t a, uint32_t b, uint32_t res) noexcept {
        // Overflow on (b - a) occurs when b and a have opposite signs and res sign differs from b
        return (((b ^ a) & (b ^ res)) >> 31u) != 0u;
    }

    [[nodiscard]] static inline bool mullw_ov(uint32_t a, uint32_t b) noexcept {
        const int64_t p = static_cast<int64_t>(static_cast<int32_t>(a)) *
                          static_cast<int64_t>(static_cast<int32_t>(b));
        return p < std::numeric_limits<int32_t>::min() || p > std::numeric_limits<int32_t>::max();
    }

    [[nodiscard]] inline uint32_t cr_bit(uint32_t bit) const noexcept {
        return (cr >> (31u - (bit & 31u))) & 1u;
    }

    inline void set_cr_bit(uint32_t bit, bool v) noexcept {
        const uint32_t mask = 1u << (31u - (bit & 31u));
        if (v) {
            cr |= mask;
        } else {
            cr &= ~mask;
        }
    }

    [[nodiscard]] inline uint32_t cr_field(uint32_t crf) const noexcept {
        return (cr >> (28u - 4u * (crf & 7u))) & 0xFu;
    }

    inline void set_cr_field(uint32_t crf, uint32_t nib) noexcept {
        const uint32_t shift = 28u - 4u * (crf & 7u);
        cr = (cr & ~(0xFu << shift)) | ((nib & 0xFu) << shift);
    }

    [[nodiscard]] inline uint32_t xer_so_bit() const noexcept {
        return (xer >> 31u) & 1u;
    }

    [[nodiscard]] inline uint32_t ca() const noexcept {
        return (xer >> 29u) & 1u;
    }

    inline void set_ca(bool c) noexcept {
        if (c) {
            xer |= kXerCa;
        } else {
            xer &= ~kXerCa;
        }
    }

    inline void set_ov(bool ov) noexcept {
        if (ov) {
            xer |= (kXerOv | kXerSo);
        } else {
            xer &= ~kXerOv;
        }
    }

    inline void update_cr0(int32_t val) noexcept {
        uint32_t nib = xer_so_bit();
        if (val < 0) {
            nib |= 8u;
        } else if (val > 0) {
            nib |= 4u;
        } else {
            nib |= 2u;
        }
        set_cr_field(0, nib);
    }

    inline void update_cr1() noexcept {
        set_cr_field(1, (fpscr >> 28u) & 0xFu);
    }

    inline void cmp_signed(uint32_t crf, int32_t a, int32_t b) noexcept {
        uint32_t nib = xer_so_bit();
        if (a < b) {
            nib |= 8u;
        } else if (a > b) {
            nib |= 4u;
        } else {
            nib |= 2u;
        }
        set_cr_field(crf, nib);
    }

    inline void cmp_unsigned(uint32_t crf, uint32_t a, uint32_t b) noexcept {
        uint32_t nib = xer_so_bit();
        if (a < b) {
            nib |= 8u;
        } else if (a > b) {
            nib |= 4u;
        } else {
            nib |= 2u;
        }
        set_cr_field(crf, nib);
    }

    inline void cmp_float(uint32_t crf, double a, double b) noexcept {
        uint32_t nib = 0;
        if (std::isnan(a) || std::isnan(b)) {
            nib = 1u;
        } else if (a < b) {
            nib = 8u;
        } else if (a > b) {
            nib = 4u;
        } else {
            nib = 2u;
        }
        set_cr_field(crf, nib);
        fpscr = (fpscr & ~0x0000F800u) | (nib << 12u);
    }

    inline void set_f_single(uint32_t frD, double val) noexcept {
        const float s = static_cast<float>(val);
        const double d = static_cast<double>(s);
        f[frD].ps0 = d;
        f[frD].ps1 = d;
    }

    inline void set_f_double(uint32_t frD, double val) noexcept {
        f[frD].ps0 = val;
    }

    inline void set_ps(uint32_t frD, double p0, double p1) noexcept {
        f[frD].ps0 = static_cast<double>(static_cast<float>(p0));
        f[frD].ps1 = static_cast<double>(static_cast<float>(p1));
    }

    [[nodiscard]] inline uint32_t read_spr(uint32_t spr) noexcept {
        switch (spr) {
            case 1: return xer;
            case 8: return lr;
            case 9: return ctr;
            case 26: return srr0;
            case 27: return srr1;
            case 268:
                timebase += 64ull;
                return static_cast<uint32_t>(timebase & 0xFFFFFFFFu);
            case 269: return static_cast<uint32_t>(timebase >> 32u);
            case 272: return sprg[0];
            case 273: return sprg[1];
            case 274: return sprg[2];
            case 275: return sprg[3];
            case 287: return 0x00087102u; // Broadway PVR
            case 912: case 913: case 914: case 915:
            case 916: case 917: case 918: case 919:
                return gqr[spr - 912];
            case 920: return hid2;
            case 921: return wpar;
            case 922: return dma_u;
            case 923: return dma_l;
            case 1008: return hid0;
            case 1011: return hid4;
            default: return 0;
        }
    }

    inline void write_spr(uint32_t spr, uint32_t val) noexcept {
        switch (spr) {
            case 1: xer = val; break;
            case 8: lr = val; break;
            case 9: ctr = val; break;
            case 26: srr0 = val; break;
            case 27: srr1 = val; break;
            case 272: sprg[0] = val; break;
            case 273: sprg[1] = val; break;
            case 274: sprg[2] = val; break;
            case 275: sprg[3] = val; break;
            case 284: timebase = (timebase & 0xFFFFFFFF00000000ull) | val; break;
            case 285: timebase = (timebase & 0x00000000FFFFFFFFull) | (static_cast<uint64_t>(val) << 32u); break;
            case 912: case 913: case 914: case 915:
            case 916: case 917: case 918: case 919:
                gqr[spr - 912] = val;
                break;
            case 920: hid2 = val; break;
            case 921: wpar = val; break;
            case 922: dma_u = val; break;
            case 923: dma_l = val; break;
            case 1008: hid0 = val; break;
            case 1011: hid4 = val; break;
            default: break;
        }
    }
};

[[nodiscard]] inline uint32_t rotl32(uint32_t v, uint32_t n) noexcept {
    return std::rotl(v, static_cast<int>(n & 31u));
}

[[nodiscard]] inline uint32_t ppc_mask(uint32_t mb, uint32_t me) noexcept {
    const uint32_t m_begin = 0xFFFFFFFFu >> (mb & 31u);
    const uint32_t m_end = 0xFFFFFFFFu << (31u - (me & 31u));
    return (mb <= me) ? (m_begin & m_end) : (m_begin | m_end);
}

[[nodiscard]] inline uint32_t clz32(uint32_t v) noexcept {
    return static_cast<uint32_t>(std::countl_zero(v));
}

[[nodiscard]] inline double ppc_fctiw(double x) noexcept {
    int32_t res = 0;
    if (std::isnan(x) || x <= -2147483648.0) {
        res = std::numeric_limits<int32_t>::min();
    } else if (x >= 2147483647.0) {
        res = std::numeric_limits<int32_t>::max();
    } else {
#if defined(CR_PLATFORM_PS3) || defined(__lv2ppu__)
        res = static_cast<int32_t>(::nearbyint(x));
#else
        res = static_cast<int32_t>(std::nearbyint(x));
#endif
    }
    const uint64_t bits = 0xFFF8000000000000ull | static_cast<uint32_t>(res);
    return std::bit_cast<double>(bits);
}

[[nodiscard]] inline double ppc_fctiwz(double x) noexcept {
    int32_t res = 0;
    if (std::isnan(x) || x <= -2147483648.0) {
        res = std::numeric_limits<int32_t>::min();
    } else if (x >= 2147483647.0) {
        res = std::numeric_limits<int32_t>::max();
    } else {
#if defined(CR_PLATFORM_PS3) || defined(__lv2ppu__)
        res = static_cast<int32_t>(::trunc(x));
#else
        res = static_cast<int32_t>(std::trunc(x));
#endif
    }
    const uint64_t bits = 0xFFF8000000000000ull | static_cast<uint32_t>(res);
    return std::bit_cast<double>(bits);
}

[[nodiscard]] inline double ppc_fres(double x) noexcept {
    return static_cast<double>(1.0f / static_cast<float>(x));
}

[[nodiscard]] inline double ppc_fma(double a, double b, double c) noexcept {
#if defined(CR_PLATFORM_PS3) || defined(__lv2ppu__)
    return ::fma(a, b, c);
#else
    return std::fma(a, b, c);
#endif
}

[[nodiscard]] inline double ppc_frsqrte(double x) noexcept {
    if (x < 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return 1.0 / std::sqrt(x);
}

[[nodiscard]] inline bool ppc_check_cond(const PpcContext& ctx, uint32_t bo, uint32_t bi) noexcept {
    const bool ctr_ok = ((bo & 4u) != 0u) || (((ctx.ctr != 0u) ^ ((bo & 2u) != 0u)));
    const bool cond_ok = ((bo & 16u) != 0u) || (ctx.cr_bit(bi) == ((bo >> 3u) & 1u));
    return ctr_ok && cond_ok;
}

} // namespace cr
