#pragma once

#include <cstdint>
#include <functional>
#include <unordered_map>
#include <vector>

#include "cr/memory.hpp"
#include "cr/ppc_context.hpp"

namespace cr {

using RecompFn = void (*)(PpcContext&, Memory&);
using TraceFn = void (*)(uint32_t addr, const PpcContext& ctx);

class DispatchTable {
public:
    DispatchTable() = default;
    DispatchTable(const DispatchTable&) = delete;
    DispatchTable& operator=(const DispatchTable&) = delete;
    DispatchTable(DispatchTable&&) = delete;
    DispatchTable& operator=(DispatchTable&&) = delete;

    void configure_dense_range(uint32_t start_addr, uint32_t end_addr);
    void clear();
    void register_fn(uint32_t addr, RecompFn fn);
    void register_hle(uint32_t addr, RecompFn fn);
    void set_trace_callback(TraceFn fn) noexcept { trace_fn_ = fn; }

    [[nodiscard]] inline RecompFn lookup(uint32_t addr) const noexcept {
        const uint32_t off = addr - dense_start_;
        if (off < dense_len_ && (off & 3u) == 0u) [[likely]] {
            const size_t idx = off >> 2u;
            if (hle_bits_ptr_ && ((hle_bits_ptr_[idx >> 6u] >> (idx & 63u)) & 1ull) != 0ull) [[unlikely]] {
                if (RecompFn h = lookup_hle_sparse(addr)) {
                    return h;
                }
            }
            const uint16_t fid = dense_idx_ptr_[idx];
            if (fid != 0u) [[likely]] {
                return fn_table_ptr_[fid - 1u];
            }
        }
        return lookup_sparse(addr);
    }

    [[nodiscard]] inline RecompFn lookup_hle(uint32_t addr) const noexcept {
        if (hle_sparse_.empty()) [[likely]] {
            return nullptr;
        }
        const uint32_t off = addr - dense_start_;
        if (off < dense_len_ && (off & 3u) == 0u) [[likely]] {
            const size_t idx = off >> 2u;
            if (((hle_bits_ptr_[idx >> 6u] >> (idx & 63u)) & 1ull) == 0ull) [[likely]] {
                return nullptr;
            }
        }
        return lookup_hle_sparse(addr);
    }

    inline void trace_enter(uint32_t addr, const PpcContext& ctx) const noexcept {
        if (trace_fn_) [[unlikely]] {
            trace_fn_(addr, ctx);
        }
    }

    inline void call(PpcContext& ctx, Memory& mem, uint32_t addr) const {
        if (RecompFn fn = lookup(addr)) [[likely]] {
            fn(ctx, mem);
            return;
        }
        fatal_unresolved(addr, ctx.lr);
    }

    [[nodiscard]] size_t memory_bytes() const noexcept {
        return dense_idx_.capacity() * sizeof(uint16_t) +
               fn_table_.capacity() * sizeof(RecompFn) +
               hle_bits_.capacity() * sizeof(uint64_t);
    }

    static DispatchTable& global() noexcept;

private:
    [[nodiscard]] RecompFn lookup_sparse(uint32_t addr) const noexcept;
    [[nodiscard]] RecompFn lookup_hle_sparse(uint32_t addr) const noexcept;
    [[noreturn]] static void fatal_unresolved(uint32_t addr, uint32_t lr);

    uint32_t dense_start_ = 0;
    uint32_t dense_end_ = 0;
    uint32_t dense_len_ = 0;
    // Compact 16-bit function index table (2 B/slot instead of 16 B/slot -> ~7.6x smaller RSS!)
    std::vector<uint16_t> dense_idx_;
    std::vector<RecompFn> fn_table_;
    // 1-bit-per-slot HLE presence bitset (~120 KB vs 7.6 MB pointer array)
    std::vector<uint64_t> hle_bits_;
    const uint16_t* dense_idx_ptr_ = nullptr;
    const RecompFn* fn_table_ptr_ = nullptr;
    const uint64_t* hle_bits_ptr_ = nullptr;
    std::unordered_map<uint32_t, RecompFn> sparse_;
    std::unordered_map<uint32_t, RecompFn> hle_sparse_;
    TraceFn trace_fn_ = nullptr;
};

extern DispatchTable g_dispatch_table;

inline DispatchTable& DispatchTable::global() noexcept {
    return g_dispatch_table;
}

inline void dispatch_indirect(PpcContext& ctx, Memory& mem, uint32_t addr) {
    g_dispatch_table.call(ctx, mem, addr);
}

// Single-branch out-of-line function prologue combining optional call tracing and HLE hook interception.
// Kept out-of-line so 15,000+ lifted functions emit a single compact call instead of duplicating checks.
bool dispatch_prologue(uint32_t addr, PpcContext& ctx, Memory& mem);

} // namespace cr
