#include "cr/memory.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif !defined(CR_PLATFORM_PS3) && !defined(__lv2ppu__)
#include <sys/mman.h>
#endif

namespace cr {

namespace {

inline int32_t sign_extend_6(uint32_t v) noexcept {
    const uint32_t m = v & 0x3Fu;
    return (m & 0x20u) ? static_cast<int32_t>(m | 0xFFFFFFC0u) : static_cast<int32_t>(m);
}

inline float dequantize(const Memory& mem, uint32_t addr, uint32_t type, int32_t scale, uint32_t& elem_size) noexcept {
    if (type == 0u || type < 4u) {
        elem_size = 4;
        return mem.read_f32(addr);
    }
    const float factor = std::ldexp(1.0f, -scale);
    switch (type) {
        case 4: // u8
            elem_size = 1;
            return static_cast<float>(mem.read8(addr)) * factor;
        case 5: // u16
            elem_size = 2;
            return static_cast<float>(mem.read16(addr)) * factor;
        case 6: // s8
            elem_size = 1;
            return static_cast<float>(static_cast<int8_t>(mem.read8(addr))) * factor;
        case 7: // s16
            elem_size = 2;
            return static_cast<float>(static_cast<int16_t>(mem.read16(addr))) * factor;
        default:
            elem_size = 4;
            return mem.read_f32(addr);
    }
}

inline void quantize_store(Memory& mem, uint32_t addr, float val, uint32_t type, int32_t scale, uint32_t& elem_size) noexcept {
    if (type == 0u || type < 4u) {
        elem_size = 4;
        mem.write_f32(addr, val);
        return;
    }
    const float raw_scaled = val * std::ldexp(1.0f, scale);
    const float scaled = std::isnan(raw_scaled) ? 0.0f : raw_scaled;
    switch (type) {
        case 4: { // u8
            elem_size = 1;
            const float c = std::clamp(scaled, 0.0f, 255.0f);
            mem.write8(addr, static_cast<uint8_t>(c));
            break;
        }
        case 5: { // u16
            elem_size = 2;
            const float c = std::clamp(scaled, 0.0f, 65535.0f);
            mem.write16(addr, static_cast<uint16_t>(c));
            break;
        }
        case 6: { // s8
            elem_size = 1;
            const float c = std::clamp(scaled, -128.0f, 127.0f);
            mem.write8(addr, static_cast<uint8_t>(static_cast<int8_t>(c)));
            break;
        }
        case 7: { // s16
            elem_size = 2;
            const float c = std::clamp(scaled, -32768.0f, 32767.0f);
            mem.write16(addr, static_cast<uint16_t>(static_cast<int16_t>(c)));
            break;
        }
        default:
            elem_size = 4;
            mem.write_f32(addr, val);
            break;
    }
}

uint8_t* alloc_demand_paged_zero(size_t size, bool& out_mapped, std::vector<uint8_t>& fallback) {
    out_mapped = false;
#if defined(_WIN32)
    if (void* p = VirtualAlloc(nullptr, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)) {
        out_mapped = true;
        return static_cast<uint8_t*>(p);
    }
#elif !defined(CR_PLATFORM_PS3) && !defined(__lv2ppu__)
    void* p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p != MAP_FAILED && p != nullptr) {
        out_mapped = true;
        return static_cast<uint8_t*>(p);
    }
#endif
    fallback.assign(size, 0u);
    return fallback.data();
}

void free_demand_paged(uint8_t* ptr, size_t size, bool mapped) noexcept {
    if (!mapped || !ptr) return;
#if defined(_WIN32)
    (void)size;
    VirtualFree(ptr, 0, MEM_RELEASE);
#elif !defined(CR_PLATFORM_PS3) && !defined(__lv2ppu__)
    munmap(ptr, size);
#else
    (void)ptr;
    (void)size;
#endif
}

void zero_demand_paged(uint8_t* ptr, size_t size, bool mapped) noexcept {
    if (!ptr) return;
    // MADV_DONTNEED guarantees zero-fill-on-fault only on Linux; on macOS/BSD it is a hint that leaves pages intact.
#if defined(__linux__) && defined(MADV_DONTNEED)
    if (mapped && madvise(ptr, size, MADV_DONTNEED) == 0) {
        return;
    }
#else
    (void)mapped;
#endif
    std::memset(ptr, 0, size);
}

} // namespace

Memory::Memory()
    : locked_cache_(kLockedCacheSize, 0) {
    mem1_ptr_ = alloc_demand_paged_zero(kMem1Size, mem1_mapped_, mem1_fallback_);
    mem2_ptr_ = alloc_demand_paged_zero(kMem2Size, mem2_mapped_, mem2_fallback_);
    lc_ptr_ = locked_cache_.data();
}

Memory::~Memory() {
    free_demand_paged(mem1_ptr_, kMem1Size, mem1_mapped_);
    free_demand_paged(mem2_ptr_, kMem2Size, mem2_mapped_);
}

void Memory::reset() {
    zero_demand_paged(mem1_ptr_, kMem1Size, mem1_mapped_);
    zero_demand_paged(mem2_ptr_, kMem2Size, mem2_mapped_);
    std::fill(locked_cache_.begin(), locked_cache_.end(), 0);
}

void Memory::set_mmio_handlers(MmioReadFn read_fn, MmioWriteFn write_fn) {
    mmio_read_ = std::move(read_fn);
    mmio_write_ = std::move(write_fn);
}

void Memory::set_wgpipe_handler(WgPipeWriteFn fn) {
    wgpipe_write_ = std::move(fn);
}

bool Memory::write_bytes(uint32_t addr, const void* src, size_t len) {
    if (len == 0) {
        return true;
    }
    uint8_t* dst = translate_range(addr, len);
    if (!dst || !src) {
        return false;
    }
    std::memcpy(dst, src, len);
    return true;
}

bool Memory::zero_bytes(uint32_t addr, size_t len) {
    if (len == 0) {
        return true;
    }
    uint8_t* dst = translate_range(addr, len);
    if (!dst) {
        return false;
    }
    std::memset(dst, 0, len);
    return true;
}

void Memory::psq_load(PpcContext& ctx, uint32_t frD, uint32_t addr, uint32_t w, uint32_t i) const noexcept {
    const uint32_t gqr = ctx.gqr[i & 7u];
    const uint32_t ld_type = (gqr >> 16u) & 7u;
    const int32_t ld_scale = sign_extend_6(gqr >> 24u);

    uint32_t elem_size = 4;
    const float v0 = dequantize(*this, addr, ld_type, ld_scale, elem_size);
    const float v1 = (w != 0u) ? 1.0f : dequantize(*this, addr + elem_size, ld_type, ld_scale, elem_size);
    ctx.f[frD].ps0 = static_cast<double>(v0);
    ctx.f[frD].ps1 = static_cast<double>(v1);
}

void Memory::psq_store(const PpcContext& ctx, uint32_t frS, uint32_t addr, uint32_t w, uint32_t i) noexcept {
    const uint32_t gqr = ctx.gqr[i & 7u];
    const uint32_t st_type = gqr & 7u;
    const int32_t st_scale = sign_extend_6(gqr >> 8u);

    uint32_t elem_size = 4;
    quantize_store(*this, addr, static_cast<float>(ctx.f[frS].ps0), st_type, st_scale, elem_size);
    if (w == 0u) {
        quantize_store(*this, addr + elem_size, static_cast<float>(ctx.f[frS].ps1), st_type, st_scale, elem_size);
    }
}

} // namespace cr
