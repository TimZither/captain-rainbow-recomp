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
    void register_fn(uint32_t addr, RecompFn fn);
    void register_hle(uint32_t addr, RecompFn fn);
    void set_trace_callback(TraceFn fn) noexcept { trace_fn_ = fn; }

    [[nodiscard]] inline RecompFn lookup(uint32_t addr) const noexcept {
        const uint32_t off = addr - dense_start_;
        if (off < dense_len_ && (off & 3u) == 0u) [[likely]] {
            const size_t idx = off >> 2u;
            if (RecompFn h = hle_dense_ptr_[idx]) {
                return h;
            }
            if (RecompFn fn = dense_ptr_[idx]) {
                return fn;
            }
        }
        return lookup_sparse(addr);
    }

    [[nodiscard]] inline RecompFn lookup_hle(uint32_t addr) const noexcept {
        const uint32_t off = addr - dense_start_;
        if (off < dense_len_ && (off & 3u) == 0u) [[likely]] {
            return hle_dense_ptr_[off >> 2u];
        }
        if (hle_sparse_.empty()) [[likely]] {
            return nullptr;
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

    static inline DispatchTable& global() noexcept;

private:
    [[nodiscard]] RecompFn lookup_sparse(uint32_t addr) const noexcept;
    [[nodiscard]] RecompFn lookup_hle_sparse(uint32_t addr) const noexcept;
    [[noreturn]] static void fatal_unresolved(uint32_t addr, uint32_t lr);

    uint32_t dense_start_ = 0;
    uint32_t dense_end_ = 0;
    uint32_t dense_len_ = 0;
    RecompFn* dense_ptr_ = nullptr;
    RecompFn* hle_dense_ptr_ = nullptr;
    std::vector<RecompFn> dense_;
    std::vector<RecompFn> hle_dense_;
    std::unordered_map<uint32_t, RecompFn> sparse_;
    std::unordered_map<uint32_t, RecompFn> hle_sparse_;
    TraceFn trace_fn_ = nullptr;
};

extern DispatchTable g_dispatch_table;

inline DispatchTable& DispatchTable::global() noexcept {
    return g_dispatch_table;
}

inline void dispatch_indirect(PpcContext& ctx, Memory& mem, uint32_t addr) {
    DispatchTable::global().call(ctx, mem, addr);
}

} // namespace cr
