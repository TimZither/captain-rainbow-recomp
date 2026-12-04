#pragma once

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <vector>

#include "cr/ppc_context.hpp"

namespace cr {

class Memory {
public:
    static constexpr uint32_t kMem1Base = 0x80000000u;
    static constexpr uint32_t kMem1Size = 24u * 1024u * 1024u;
    static constexpr uint32_t kMem2Base = 0x90000000u;
    static constexpr uint32_t kMem2Size = 64u * 1024u * 1024u;
    static constexpr uint32_t kLockedCacheBase = 0xE0000000u;
    static constexpr uint32_t kLockedCacheSize = 16u * 1024u;
    static constexpr uint32_t kWgPipeAddr = 0xCC008000u;

    using MmioReadFn = std::function<uint32_t(uint32_t addr, uint32_t size)>;
    using MmioWriteFn = std::function<void(uint32_t addr, uint32_t size, uint64_t value)>;
    using WgPipeWriteFn = std::function<void(const void* data, size_t size)>;

    Memory();
    ~Memory();
    Memory(const Memory&) = delete;
    Memory& operator=(const Memory&) = delete;
    Memory(Memory&&) = delete;
    Memory& operator=(Memory&&) = delete;

    void reset();

    [[nodiscard]] inline uint8_t* translate_range(uint32_t addr, size_t len) noexcept {
        if (len == 0u) {
            return translate(addr);
        }
        // Fast path: cached (0x80../0x90..) and uncached (0xC0../0xD0..) mirrors of MEM1 & MEM2
        if ((addr & 0xBE000000u) == 0x80000000u) [[likely]] {
            const uint32_t off = addr & 0x01FFFFFFu;
            if (off < kMem1Size && len <= static_cast<size_t>(kMem1Size - off)) [[likely]] {
                return mem1_ptr_ + off;
            }
            return nullptr;
        }
        if ((addr & 0xBC000000u) == 0x90000000u) [[likely]] {
            const uint32_t off = addr & 0x03FFFFFFu;
            if (len <= static_cast<size_t>(kMem2Size - off)) [[likely]] {
                return mem2_ptr_ + off;
            }
            return nullptr;
        }
        if (addr >= kLockedCacheBase && addr < kLockedCacheBase + kLockedCacheSize) {
            const uint32_t off = addr - kLockedCacheBase;
            if (len <= static_cast<size_t>(kLockedCacheSize - off)) {
                return lc_ptr_ + off;
            }
        }
        return nullptr;
    }

    [[nodiscard]] inline const uint8_t* translate_range(uint32_t addr, size_t len) const noexcept {
        return const_cast<Memory*>(this)->translate_range(addr, len);
    }

    [[nodiscard]] inline uint8_t* translate(uint32_t addr) noexcept {
        // Fast path: cached (0x80../0x90..) and uncached (0xC0../0xD0..) mirrors of MEM1 & MEM2
        if ((addr & 0xBE000000u) == 0x80000000u) [[likely]] {
            const uint32_t off = addr & 0x01FFFFFFu;
            if (off < kMem1Size) [[likely]] {
                return mem1_ptr_ + off;
            }
            return nullptr;
        }
        if ((addr & 0xBC000000u) == 0x90000000u) [[likely]] {
            const uint32_t off = addr & 0x03FFFFFFu;
            return mem2_ptr_ + off;
        }
        if (addr >= kLockedCacheBase && addr < kLockedCacheBase + kLockedCacheSize) {
            return lc_ptr_ + (addr - kLockedCacheBase);
        }
        return nullptr;
    }

    [[nodiscard]] inline const uint8_t* translate(uint32_t addr) const noexcept {
        return const_cast<Memory*>(this)->translate(addr);
    }

    using WgPipeRawFn = void (*)(void* ctx, const void* data, size_t size);
    void set_mmio_handlers(MmioReadFn read_fn, MmioWriteFn write_fn);
    void set_wgpipe_handler(WgPipeWriteFn fn);
    void set_wgpipe_raw(WgPipeRawFn fn, void* ctx) noexcept { wgpipe_raw_ = fn; wgpipe_raw_ctx_ = ctx; }

    bool write_bytes(uint32_t addr, const void* src, size_t len);
    bool zero_bytes(uint32_t addr, size_t len);

    [[nodiscard]] inline uint8_t read8(uint32_t addr) const noexcept {
        if (const uint8_t* p = translate(addr)) {
            return *p;
        }
        return mmio_read_ ? static_cast<uint8_t>(mmio_read_(addr, 1)) : 0;
    }

    [[nodiscard]] inline uint16_t read16(uint32_t addr) const noexcept {
        if (const uint8_t* p = translate_range(addr, 2u)) [[likely]] {
            uint16_t v = 0;
            std::memcpy(&v, p, sizeof(v));
            return bswap16(v);
        }
        return mmio_read_ ? static_cast<uint16_t>(mmio_read_(addr, 2)) : 0;
    }

    [[nodiscard]] inline uint32_t read32(uint32_t addr) const noexcept {
        if (const uint8_t* p = translate_range(addr, 4u)) [[likely]] {
            uint32_t v = 0;
            std::memcpy(&v, p, sizeof(v));
            return bswap32(v);
        }
        return mmio_read_ ? mmio_read_(addr, 4) : 0;
    }

    [[nodiscard]] inline uint64_t read64(uint32_t addr) const noexcept {
        if (const uint8_t* p = translate_range(addr, 8u)) [[likely]] {
            uint64_t v = 0;
            std::memcpy(&v, p, sizeof(v));
            return bswap64(v);
        }
        const uint64_t hi = read32(addr);
        const uint64_t lo = read32(addr + 4u);
        return (hi << 32u) | lo;
    }

    [[nodiscard]] inline uint16_t read16_le(uint32_t addr) const noexcept {
        if (const uint8_t* p = translate_range(addr, 2u)) [[likely]] {
            uint16_t v = 0;
            std::memcpy(&v, p, sizeof(v));
            return bswap16_from_le(v);
        }
        return bswap16_any(read16(addr));
    }

    [[nodiscard]] inline uint32_t read32_le(uint32_t addr) const noexcept {
        if (const uint8_t* p = translate_range(addr, 4u)) [[likely]] {
            uint32_t v = 0;
            std::memcpy(&v, p, sizeof(v));
            return bswap32_from_le(v);
        }
        return bswap32_any(read32(addr));
    }

    [[nodiscard]] inline float read_f32(uint32_t addr) const noexcept {
        return std::bit_cast<float>(read32(addr));
    }

    [[nodiscard]] inline double read_f64(uint32_t addr) const noexcept {
        return std::bit_cast<double>(read64(addr));
    }

    inline void write8(uint32_t addr, uint8_t v) noexcept {
        if (uint8_t* p = translate(addr)) [[likely]] {
            *p = v;
            return;
        }
        if ((addr & 0xFFFFFFE0u) == kWgPipeAddr) {
            if (wgpipe_raw_) { wgpipe_raw_(wgpipe_raw_ctx_, &v, 1); return; }
            if (wgpipe_write_) { wgpipe_write_(&v, 1); return; }
        }
        if (mmio_write_) {
            mmio_write_(addr, 1, v);
        }
    }

    inline void write16(uint32_t addr, uint16_t v) noexcept {
        const uint16_t be = bswap16(v);
        if (uint8_t* p = translate_range(addr, 2u)) [[likely]] {
            std::memcpy(p, &be, sizeof(be));
            return;
        }
        if ((addr & 0xFFFFFFE0u) == kWgPipeAddr) {
            if (wgpipe_raw_) { wgpipe_raw_(wgpipe_raw_ctx_, &be, 2); return; }
            if (wgpipe_write_) { wgpipe_write_(&be, 2); return; }
        }
        if (mmio_write_) {
            mmio_write_(addr, 2, v);
        }
    }

    inline void write32(uint32_t addr, uint32_t v) noexcept {
        const uint32_t be = bswap32(v);
        if (uint8_t* p = translate_range(addr, 4u)) [[likely]] {
            std::memcpy(p, &be, sizeof(be));
            return;
        }
        if ((addr & 0xFFFFFFE0u) == kWgPipeAddr) {
            if (wgpipe_raw_) { wgpipe_raw_(wgpipe_raw_ctx_, &be, 4); return; }
            if (wgpipe_write_) { wgpipe_write_(&be, 4); return; }
        }
        if (mmio_write_) {
            mmio_write_(addr, 4, v);
        }
    }

    inline void write64(uint32_t addr, uint64_t v) noexcept {
        const uint64_t be = bswap64(v);
        if (uint8_t* p = translate_range(addr, 8u)) [[likely]] {
            std::memcpy(p, &be, sizeof(be));
            return;
        }
        if ((addr & 0xFFFFFFE0u) == kWgPipeAddr) {
            if (wgpipe_raw_) { wgpipe_raw_(wgpipe_raw_ctx_, &be, 8); return; }
            if (wgpipe_write_) { wgpipe_write_(&be, 8); return; }
        }
        if (mmio_write_) {
            mmio_write_(addr, 8, v);
        }
    }

    inline void write16_le(uint32_t addr, uint16_t v) noexcept {
        const uint16_t le = bswap16_from_le(v);
        if (uint8_t* p = translate_range(addr, 2u)) [[likely]] {
            std::memcpy(p, &le, sizeof(le));
            return;
        }
        write16(addr, bswap16_any(v));
    }

    inline void write32_le(uint32_t addr, uint32_t v) noexcept {
        const uint32_t le = bswap32_from_le(v);
        if (uint8_t* p = translate_range(addr, 4u)) [[likely]] {
            std::memcpy(p, &le, sizeof(le));
            return;
        }
        write32(addr, bswap32_any(v));
    }

    inline void write_f32(uint32_t addr, float v) noexcept {
        write32(addr, std::bit_cast<uint32_t>(v));
    }

    inline void write_f64(uint32_t addr, double v) noexcept {
        write64(addr, std::bit_cast<uint64_t>(v));
    }

    // PowerPC 750CL Paired-Singles quantized load/store
    void psq_load(PpcContext& ctx, uint32_t frD, uint32_t addr, uint32_t w, uint32_t i) const noexcept;
    void psq_store(const PpcContext& ctx, uint32_t frS, uint32_t addr, uint32_t w, uint32_t i) noexcept;

    [[nodiscard]] static inline uint16_t bswap16_any(uint16_t v) noexcept {
#if defined(__clang__) || defined(__GNUC__)
        return __builtin_bswap16(v);
#else
        return static_cast<uint16_t>((v << 8u) | (v >> 8u));
#endif
    }

    [[nodiscard]] static inline uint32_t bswap32_any(uint32_t v) noexcept {
#if defined(__clang__) || defined(__GNUC__)
        return __builtin_bswap32(v);
#else
        return ((v & 0x000000FFu) << 24u) |
               ((v & 0x0000FF00u) << 8u) |
               ((v & 0x00FF0000u) >> 8u) |
               ((v & 0xFF000000u) >> 24u);
#endif
    }

    [[nodiscard]] static inline uint16_t bswap16_from_le(uint16_t v) noexcept {
        if constexpr (std::endian::native == std::endian::big) {
            return bswap16_any(v);
        }
        return v;
    }

    [[nodiscard]] static inline uint32_t bswap32_from_le(uint32_t v) noexcept {
        if constexpr (std::endian::native == std::endian::big) {
            return bswap32_any(v);
        }
        return v;
    }

    [[nodiscard]] static inline uint16_t bswap16(uint16_t v) noexcept {
        if constexpr (std::endian::native == std::endian::little) {
            return bswap16_any(v);
        }
        return v;
    }

    [[nodiscard]] static inline uint32_t bswap32(uint32_t v) noexcept {
        if constexpr (std::endian::native == std::endian::little) {
            return bswap32_any(v);
        }
        return v;
    }

    [[nodiscard]] static inline uint64_t bswap64(uint64_t v) noexcept {
        if constexpr (std::endian::native == std::endian::little) {
#if defined(__clang__) || defined(__GNUC__)
            return __builtin_bswap64(v);
#else
            return (static_cast<uint64_t>(bswap32_any(static_cast<uint32_t>(v))) << 32u) |
                   static_cast<uint64_t>(bswap32_any(static_cast<uint32_t>(v >> 32u)));
#endif
        }
        return v;
    }

private:
    uint8_t* mem1_ptr_ = nullptr;
    uint8_t* mem2_ptr_ = nullptr;
    uint8_t* lc_ptr_ = nullptr;
    bool mem1_mapped_ = false;
    bool mem2_mapped_ = false;
    std::vector<uint8_t> mem1_fallback_;
    std::vector<uint8_t> mem2_fallback_;
    std::vector<uint8_t> locked_cache_;
    MmioReadFn mmio_read_;
    MmioWriteFn mmio_write_;
    WgPipeWriteFn wgpipe_write_;
    WgPipeRawFn wgpipe_raw_ = nullptr;
    void* wgpipe_raw_ctx_ = nullptr;
};

} // namespace cr
