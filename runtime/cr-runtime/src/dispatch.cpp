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
        dense_.assign(count, nullptr);
        hle_dense_.assign(count, nullptr);
        dense_ptr_ = dense_.data();
        hle_dense_ptr_ = hle_dense_.data();
    } else {
        dense_end_ = start_addr;
        dense_len_ = 0;
        dense_.clear();
        hle_dense_.clear();
        dense_ptr_ = nullptr;
        hle_dense_ptr_ = nullptr;
    }
}

void DispatchTable::register_fn(uint32_t addr, RecompFn fn) {
    if (addr >= dense_start_ && addr < dense_end_ && ((addr - dense_start_) & 3u) == 0u) {
        const size_t idx = (addr - dense_start_) >> 2u;
        if (!dense_[idx]) {
            dense_[idx] = fn;
        }
    } else {
        sparse_.try_emplace(addr, fn);
    }
}

void DispatchTable::register_hle(uint32_t addr, RecompFn fn) {
    if (addr >= dense_start_ && addr < dense_end_ && ((addr - dense_start_) & 3u) == 0u) {
        const size_t idx = (addr - dense_start_) >> 2u;
        hle_dense_[idx] = fn;
        dense_[idx] = fn;
    } else {
        hle_sparse_[addr] = fn;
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

} // namespace cr
