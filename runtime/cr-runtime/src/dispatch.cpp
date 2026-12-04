#include "cr/dispatch.hpp"

#include <cstdio>
#include <cstdlib>

namespace cr {

DispatchTable g_dispatch_table;

void DispatchTable::configure_dense_range(uint32_t start_addr, uint32_t end_addr) {
    dense_start_ = start_addr;
    if (end_addr > start_addr) {
        dense_len_ = (end_addr - start_addr) & ~3u;
        dense_end_ = dense_start_ + dense_len_;
        const size_t count = dense_len_ >> 2u;
        dense_idx_.assign(count, 0u);
        fn_table_.clear();
        fn_table_.reserve(16384u);
        hle_bits_.assign((count + 63u) >> 6u, 0ull);
        dense_idx_ptr_ = dense_idx_.data();
        fn_table_ptr_ = fn_table_.data();
        hle_bits_ptr_ = hle_bits_.data();
        for (const auto& [addr, fn] : hle_sparse_) {
            if (addr >= dense_start_ && addr < dense_end_ && ((addr - dense_start_) & 3u) == 0u) {
                const size_t idx = (addr - dense_start_) >> 2u;
                hle_bits_[idx >> 6u] |= (1ull << (idx & 63u));
                if (dense_idx_[idx] != 0u) {
                    fn_table_[dense_idx_[idx] - 1u] = fn;
                } else if (fn_table_.size() < 65535u) {
                    fn_table_.push_back(fn);
                    fn_table_ptr_ = fn_table_.data();
                    dense_idx_[idx] = static_cast<uint16_t>(fn_table_.size());
                }
            }
        }
    } else {
        dense_end_ = start_addr;
        dense_len_ = 0;
        dense_idx_.clear();
        fn_table_.clear();
        hle_bits_.clear();
        dense_idx_ptr_ = nullptr;
        fn_table_ptr_ = nullptr;
        hle_bits_ptr_ = nullptr;
    }
}

void DispatchTable::register_fn(uint32_t addr, RecompFn fn) {
    if (!fn) {
        return;
    }
    if (addr >= dense_start_ && addr < dense_end_ && ((addr - dense_start_) & 3u) == 0u) {
        const size_t idx = (addr - dense_start_) >> 2u;
        if (dense_idx_[idx] == 0u && fn_table_.size() < 65535u) {
            fn_table_.push_back(fn);
            fn_table_ptr_ = fn_table_.data();
            dense_idx_[idx] = static_cast<uint16_t>(fn_table_.size());
            return;
        }
        if (dense_idx_[idx] != 0u) {
            return;
        }
    }
    sparse_.try_emplace(addr, fn);
}

void DispatchTable::clear() {
    configure_dense_range(0u, 0u);
    sparse_.clear();
    hle_sparse_.clear();
    trace_fn_ = nullptr;
}

void DispatchTable::register_hle(uint32_t addr, RecompFn fn) {
    if (!fn) {
        return;
    }
    hle_sparse_[addr] = fn;
    if (addr >= dense_start_ && addr < dense_end_ && ((addr - dense_start_) & 3u) == 0u) {
        const size_t idx = (addr - dense_start_) >> 2u;
        hle_bits_[idx >> 6u] |= (1ull << (idx & 63u));
        if (dense_idx_[idx] != 0u) {
            fn_table_[dense_idx_[idx] - 1u] = fn;
        } else if (fn_table_.size() < 65535u) {
            fn_table_.push_back(fn);
            fn_table_ptr_ = fn_table_.data();
            dense_idx_[idx] = static_cast<uint16_t>(fn_table_.size());
        } else {
            sparse_[addr] = fn;
        }
    } else {
        sparse_[addr] = fn;
    }
}

RecompFn DispatchTable::lookup_sparse(uint32_t addr) const noexcept {
    if (!hle_sparse_.empty()) {
        if (const auto hit = hle_sparse_.find(addr); hit != hle_sparse_.end()) {
            return hit->second;
        }
    }
    if (!sparse_.empty()) {
        if (const auto it = sparse_.find(addr); it != sparse_.end()) {
            return it->second;
        }
    }
    return nullptr;
}

RecompFn DispatchTable::lookup_hle_sparse(uint32_t addr) const noexcept {
    const auto it = hle_sparse_.find(addr);
    return (it != hle_sparse_.end()) ? it->second : nullptr;
}

void DispatchTable::fatal_unresolved(uint32_t addr, uint32_t lr) {
    std::fprintf(stderr, "[cr-runtime] FATAL: unresolved indirect call to 0x%08X (LR=0x%08X)\n", addr, lr);
    std::abort();
}

bool dispatch_prologue(uint32_t addr, PpcContext& ctx, Memory& mem) {
    g_dispatch_table.trace_enter(addr, ctx);
    if (RecompFn hle = g_dispatch_table.lookup_hle(addr)) [[unlikely]] {
        hle(ctx, mem);
        return true;
    }
    return false;
}

} // namespace cr
