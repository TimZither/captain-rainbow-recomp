#include "cr/gx.hpp"

#include <algorithm>
#include <cstring>

namespace cr::gx {

namespace {

inline uint8_t expand_4_to_8(uint8_t v) noexcept {
    return static_cast<uint8_t>((v << 4u) | v);
}

inline uint8_t expand_5_to_8(uint8_t v) noexcept {
    return static_cast<uint8_t>((v << 3u) | (v >> 2u));
}

inline uint8_t expand_6_to_8(uint8_t v) noexcept {
    return static_cast<uint8_t>((v << 2u) | (v >> 4u));
}

inline uint8_t expand_3_to_8(uint8_t v) noexcept {
    return static_cast<uint8_t>((v << 5u) | (v << 2u) | (v >> 1u));
}

inline void decode_rgb565(uint16_t p, uint8_t& r, uint8_t& g, uint8_t& b, uint8_t& a) noexcept {
    r = expand_5_to_8(static_cast<uint8_t>((p >> 11u) & 0x1Fu));
    g = expand_6_to_8(static_cast<uint8_t>((p >> 5u) & 0x3Fu));
    b = expand_5_to_8(static_cast<uint8_t>(p & 0x1Fu));
    a = 255u;
}

inline void decode_rgb5a3(uint16_t p, uint8_t& r, uint8_t& g, uint8_t& b, uint8_t& a) noexcept {
    if (p & 0x8000u) {
        r = expand_5_to_8(static_cast<uint8_t>((p >> 10u) & 0x1Fu));
        g = expand_5_to_8(static_cast<uint8_t>((p >> 5u) & 0x1Fu));
        b = expand_5_to_8(static_cast<uint8_t>(p & 0x1Fu));
        a = 255u;
    } else {
        a = expand_3_to_8(static_cast<uint8_t>((p >> 12u) & 0x7u));
        r = expand_4_to_8(static_cast<uint8_t>((p >> 8u) & 0xFu));
        g = expand_4_to_8(static_cast<uint8_t>((p >> 4u) & 0xFu));
        b = expand_4_to_8(static_cast<uint8_t>(p & 0xFu));
    }
}

inline void decode_tlut_entry(const uint8_t* tmem, uint32_t tlut_off, uint8_t tlut_fmt, uint16_t idx,
                              uint8_t& r, uint8_t& g, uint8_t& b, uint8_t& a) noexcept {
    if (!tmem) {
        r = g = b = a = 255u;
        return;
    }
    const uint32_t off = (tlut_off + static_cast<uint32_t>(idx) * 2u) & 0xFFFFFu;
    const uint16_t raw = (static_cast<uint16_t>(tmem[off]) << 8u) | tmem[(off + 1u) & 0xFFFFFu];
    switch (tlut_fmt & 3u) {
        case 0u: { // IA8
            const uint8_t i = static_cast<uint8_t>(raw & 0xFFu);
            a = static_cast<uint8_t>(raw >> 8u);
            r = g = b = i;
            break;
        }
        case 1u: // RGB565
            decode_rgb565(raw, r, g, b, a);
            break;
        case 2u: // RGB5A3
        default:
            decode_rgb5a3(raw, r, g, b, a);
            break;
    }
}

inline void put_px(std::vector<uint8_t>& out, uint16_t w, uint16_t h, uint32_t x, uint32_t y,
                   uint8_t r, uint8_t g, uint8_t b, uint8_t a) noexcept {
    if (x < w && y < h) {
        const size_t i = (static_cast<size_t>(y) * w + x) * 4u;
        out[i + 0] = r;
        out[i + 1] = g;
        out[i + 2] = b;
        out[i + 3] = a;
    }
}

size_t gx_texture_byte_size(uint16_t width, uint16_t height, uint8_t format) noexcept {
    const auto tiles = [](uint32_t dim, uint32_t tile) -> size_t {
        return static_cast<size_t>((dim + tile - 1u) / tile);
    };
    switch (format) {
        case 0x0u: // I4: 8x8, 32 bytes/tile
        case 0x8u: // C4: 8x8, 32 bytes/tile
        case 0xEu: // CMPR: 8x8, 32 bytes/tile
            return tiles(width, 8u) * tiles(height, 8u) * 32u;
        case 0x1u: // I8: 8x4, 32 bytes/tile
        case 0x2u: // IA4: 8x4, 32 bytes/tile
        case 0x9u: // C8: 8x4, 32 bytes/tile
            return tiles(width, 8u) * tiles(height, 4u) * 32u;
        case 0x3u: // IA8: 4x4, 32 bytes/tile
        case 0x4u: // RGB565: 4x4, 32 bytes/tile
        case 0x5u: // RGB5A3: 4x4, 32 bytes/tile
        case 0xAu: // C14X2: 4x4, 32 bytes/tile
            return tiles(width, 4u) * tiles(height, 4u) * 32u;
        case 0x6u: // RGBA8: 4x4, 64 bytes/tile
            return tiles(width, 4u) * tiles(height, 4u) * 64u;
        default:
            return 0u;
    }
}

} // namespace

bool decode_gx_texture(const Memory& mem,
                       uint32_t guest_addr,
                       uint16_t width,
                       uint16_t height,
                       uint8_t format,
                       const uint8_t* tmem,
                       uint32_t tlut_tmem_off,
                       uint8_t tlut_fmt,
                       std::vector<uint8_t>& out_rgba8) {
    if (width == 0u || height == 0u || width > 2048u || height > 2048u) {
        return false;
    }
    const size_t req_bytes = gx_texture_byte_size(width, height, format);
    if (req_bytes == 0u) {
        return false;
    }
    const uint8_t* src = mem.translate_range(guest_addr, req_bytes);
    if (!src) {
        return false;
    }

    out_rgba8.assign(static_cast<size_t>(width) * height * 4u, 0xFFu);
    size_t pos = 0;

    switch (format) {
        case 0x0u: { // I4: 8x8 tiles, 4 bpp
            for (uint32_t by = 0; by < height; by += 8u) {
                for (uint32_t bx = 0; bx < width; bx += 8u) {
                    for (uint32_t y = 0; y < 8u; ++y) {
                        for (uint32_t x = 0; x < 8u; x += 2u) {
                            const uint8_t byte = src[pos++];
                            const uint8_t i0 = expand_4_to_8(byte >> 4u);
                            const uint8_t i1 = expand_4_to_8(byte & 0xFu);
                            put_px(out_rgba8, width, height, bx + x, by + y, i0, i0, i0, i0);
                            put_px(out_rgba8, width, height, bx + x + 1u, by + y, i1, i1, i1, i1);
                        }
                    }
                }
            }
            return true;
        }

        case 0x1u: { // I8: 8x4 tiles, 8 bpp
            for (uint32_t by = 0; by < height; by += 4u) {
                for (uint32_t bx = 0; bx < width; bx += 8u) {
                    for (uint32_t y = 0; y < 4u; ++y) {
                        for (uint32_t x = 0; x < 8u; ++x) {
                            const uint8_t v = src[pos++];
                            put_px(out_rgba8, width, height, bx + x, by + y, v, v, v, v);
                        }
                    }
                }
            }
            return true;
        }

        case 0x2u: { // IA4: 8x4 tiles, 8 bpp (high nibble alpha, low nibble intensity)
            for (uint32_t by = 0; by < height; by += 4u) {
                for (uint32_t bx = 0; bx < width; bx += 8u) {
                    for (uint32_t y = 0; y < 4u; ++y) {
                        for (uint32_t x = 0; x < 8u; ++x) {
                            const uint8_t b = src[pos++];
                            const uint8_t a = expand_4_to_8(b >> 4u);
                            const uint8_t i = expand_4_to_8(b & 0xFu);
                            put_px(out_rgba8, width, height, bx + x, by + y, i, i, i, a);
                        }
                    }
                }
            }
            return true;
        }

        case 0x3u: { // IA8: 4x4 tiles, 16 bpp (byte0=alpha, byte1=intensity)
            for (uint32_t by = 0; by < height; by += 4u) {
                for (uint32_t bx = 0; bx < width; bx += 4u) {
                    for (uint32_t y = 0; y < 4u; ++y) {
                        for (uint32_t x = 0; x < 4u; ++x) {
                            const uint8_t a = src[pos++];
                            const uint8_t i = src[pos++];
                            put_px(out_rgba8, width, height, bx + x, by + y, i, i, i, a);
                        }
                    }
                }
            }
            return true;
        }

        case 0x4u: { // RGB565: 4x4 tiles, 16 bpp
            for (uint32_t by = 0; by < height; by += 4u) {
                for (uint32_t bx = 0; bx < width; bx += 4u) {
                    for (uint32_t y = 0; y < 4u; ++y) {
                        for (uint32_t x = 0; x < 4u; ++x) {
                            const uint16_t raw = (static_cast<uint16_t>(src[pos]) << 8u) | src[pos + 1u];
                            pos += 2u;
                            uint8_t r, g, b, a;
                            decode_rgb565(raw, r, g, b, a);
                            put_px(out_rgba8, width, height, bx + x, by + y, r, g, b, a);
                        }
                    }
                }
            }
            return true;
        }

        case 0x5u: { // RGB5A3: 4x4 tiles, 16 bpp
            for (uint32_t by = 0; by < height; by += 4u) {
                for (uint32_t bx = 0; bx < width; bx += 4u) {
                    for (uint32_t y = 0; y < 4u; ++y) {
                        for (uint32_t x = 0; x < 4u; ++x) {
                            const uint16_t raw = (static_cast<uint16_t>(src[pos]) << 8u) | src[pos + 1u];
                            pos += 2u;
                            uint8_t r, g, b, a;
                            decode_rgb5a3(raw, r, g, b, a);
                            put_px(out_rgba8, width, height, bx + x, by + y, r, g, b, a);
                        }
                    }
                }
            }
            return true;
        }

        case 0x6u: { // RGBA8: 4x4 tiles, 32 bpp split into 32-byte AR block + 32-byte GB block
            for (uint32_t by = 0; by < height; by += 4u) {
                for (uint32_t bx = 0; bx < width; bx += 4u) {
                    const uint8_t* ar = src + pos;
                    const uint8_t* gb = src + pos + 32u;
                    pos += 64u;
                    for (uint32_t y = 0; y < 4u; ++y) {
                        for (uint32_t x = 0; x < 4u; ++x) {
                            const size_t k = (y * 4u + x) * 2u;
                            put_px(out_rgba8, width, height, bx + x, by + y,
                                   ar[k + 1u], gb[k + 0u], gb[k + 1u], ar[k + 0u]);
                        }
                    }
                }
            }
            return true;
        }

        case 0x8u: { // C4: 8x8 tiles, 4 bpp paletted
            for (uint32_t by = 0; by < height; by += 8u) {
                for (uint32_t bx = 0; bx < width; bx += 8u) {
                    for (uint32_t y = 0; y < 8u; ++y) {
                        for (uint32_t x = 0; x < 8u; x += 2u) {
                            const uint8_t byte = src[pos++];
                            uint8_t r, g, b, a;
                            decode_tlut_entry(tmem, tlut_tmem_off, tlut_fmt, byte >> 4u, r, g, b, a);
                            put_px(out_rgba8, width, height, bx + x, by + y, r, g, b, a);
                            decode_tlut_entry(tmem, tlut_tmem_off, tlut_fmt, byte & 0xFu, r, g, b, a);
                            put_px(out_rgba8, width, height, bx + x + 1u, by + y, r, g, b, a);
                        }
                    }
                }
            }
            return true;
        }

        case 0x9u: { // C8: 8x4 tiles, 8 bpp paletted
            for (uint32_t by = 0; by < height; by += 4u) {
                for (uint32_t bx = 0; bx < width; bx += 8u) {
                    for (uint32_t y = 0; y < 4u; ++y) {
                        for (uint32_t x = 0; x < 8u; ++x) {
                            const uint8_t idx = src[pos++];
                            uint8_t r, g, b, a;
                            decode_tlut_entry(tmem, tlut_tmem_off, tlut_fmt, idx, r, g, b, a);
                            put_px(out_rgba8, width, height, bx + x, by + y, r, g, b, a);
                        }
                    }
                }
            }
            return true;
        }

        case 0xAu: { // C14X2: 4x4 tiles, 14-bit paletted
            for (uint32_t by = 0; by < height; by += 4u) {
                for (uint32_t bx = 0; bx < width; bx += 4u) {
                    for (uint32_t y = 0; y < 4u; ++y) {
                        for (uint32_t x = 0; x < 4u; ++x) {
                            const uint16_t raw = ((static_cast<uint16_t>(src[pos]) << 8u) | src[pos + 1u]) & 0x3FFFu;
                            pos += 2u;
                            uint8_t r, g, b, a;
                            decode_tlut_entry(tmem, tlut_tmem_off, tlut_fmt, raw, r, g, b, a);
                            put_px(out_rgba8, width, height, bx + x, by + y, r, g, b, a);
                        }
                    }
                }
            }
            return true;
        }

        case 0xEu: { // CMPR (DXT1): 8x8 macro-tiles -> 2x2 sub-blocks of 4x4
            for (uint32_t by = 0; by < height; by += 8u) {
                for (uint32_t bx = 0; bx < width; bx += 8u) {
                    for (uint32_t sy = 0; sy < 8u; sy += 4u) {
                        for (uint32_t sx = 0; sx < 8u; sx += 4u) {
                            const uint16_t c0 = (static_cast<uint16_t>(src[pos + 0u]) << 8u) | src[pos + 1u];
                            const uint16_t c1 = (static_cast<uint16_t>(src[pos + 2u]) << 8u) | src[pos + 3u];
                            uint8_t pal[4][4];
                            decode_rgb565(c0, pal[0][0], pal[0][1], pal[0][2], pal[0][3]);
                            decode_rgb565(c1, pal[1][0], pal[1][1], pal[1][2], pal[1][3]);
                            if (c0 > c1) {
                                for (int k = 0; k < 3; ++k) {
                                    pal[2][k] = static_cast<uint8_t>((2u * pal[0][k] + pal[1][k]) / 3u);
                                    pal[3][k] = static_cast<uint8_t>((pal[0][k] + 2u * pal[1][k]) / 3u);
                                }
                                pal[2][3] = 255u;
                                pal[3][3] = 255u;
                            } else {
                                for (int k = 0; k < 3; ++k) {
                                    pal[2][k] = static_cast<uint8_t>((pal[0][k] + pal[1][k]) / 2u);
                                    pal[3][k] = 0u;
                                }
                                pal[2][3] = 255u;
                                pal[3][3] = 0u;
                            }
                            for (uint32_t y = 0; y < 4u; ++y) {
                                const uint8_t row = src[pos + 4u + y];
                                for (uint32_t x = 0; x < 4u; ++x) {
                                    const uint8_t ci = (row >> (6u - 2u * x)) & 3u;
                                    put_px(out_rgba8, width, height, bx + sx + x, by + sy + y,
                                           pal[ci][0], pal[ci][1], pal[ci][2], pal[ci][3]);
                                }
                            }
                            pos += 8u;
                        }
                    }
                }
            }
            return true;
        }

        default:
            return false;
    }
}

} // namespace cr::gx
