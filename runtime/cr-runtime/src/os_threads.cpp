#include "cr/os_threads.hpp"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <vector>

#include "cr/dispatch.hpp"

namespace cr::hle {

namespace {

thread_local uint32_t tls_thread_addr = 0;

constexpr uint16_t kOsStateReady = 1u;
constexpr uint16_t kOsStateRunning = 2u;
constexpr uint16_t kOsStateWaiting = 4u;
constexpr uint16_t kOsStateMoribund = 8u;

} // namespace

OsThreadScheduler::~OsThreadScheduler() {
    shutdown();
}

void OsThreadScheduler::init(Memory& mem, uint32_t main_thread_addr) {
    shutdown();
    std::lock_guard<std::mutex> lk(mtx_);
    mem_ = &mem;
    main_thread_addr_ = main_thread_addr;
    active_thread_addr_.store(main_thread_addr, std::memory_order_release);
    tls_thread_addr = main_thread_addr;
    shutting_down_.store(false);
    threads_.clear();

    auto main_t = std::make_unique<GuestThread>();
    main_t->addr = main_thread_addr;
    main_t->priority = 16;
    main_t->suspend_count = 0;
    main_t->state = State::Running;
    main_t->is_main = true;
    main_t->host_started = true;
    threads_[main_thread_addr] = std::move(main_t);

    sync_current_thread_mem_locked();
    initialized_ = true;
}

void OsThreadScheduler::shutdown() {
    std::vector<std::thread> to_join;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        if (!initialized_) {
            return;
        }
        shutting_down_.store(true);
        cv_.notify_all();
        for (auto& [addr, gt] : threads_) {
            if (gt && gt->host_thread.joinable()) {
                to_join.push_back(std::move(gt->host_thread));
            }
        }
        initialized_ = false;
    }
    for (auto& t : to_join) {
        if (t.joinable()) {
            t.detach(); // Avoid hanging on exit if a guest worker is mid-compute
        }
    }
}

void OsThreadScheduler::sync_current_thread_mem_locked() {
    const uint32_t active = active_thread_addr_.load(std::memory_order_relaxed);
    if (mem_ && active != 0u) {
        mem_->write32(0x800000E4u, active);
    }
}

void OsThreadScheduler::wake_joiners_locked(uint32_t thread_addr) {
    const uint32_t join_q = thread_addr + 0x2F0u;
    for (auto& [a, other] : threads_) {
        if (other && other->state == State::Sleeping && other->sleep_queue == join_q) {
            other->sleep_queue = 0;
            other->state = (other->suspend_count > 0) ? State::Suspended : State::Ready;
            other->ready_seq = ++seq_counter_;
            if (other->state == State::Ready && mem_) {
                mem_->write16(a + 0x2C8u, kOsStateReady);
            }
        }
    }
}

void OsThreadScheduler::pick_next_locked(uint32_t exclude_addr) {
    GuestThread* best = nullptr;
    for (auto& [addr, gt] : threads_) {
        if (!gt || gt->state == State::Dead || gt->state == State::Suspended || gt->state == State::Sleeping) {
            continue;
        }
        if (addr == exclude_addr) {
            continue;
        }
        if (!best || gt->priority < best->priority ||
            (gt->priority == best->priority && gt->ready_seq < best->ready_seq)) {
            best = gt.get();
        }
    }

    if (!best && exclude_addr != 0u) {
        auto it = threads_.find(exclude_addr);
        if (it != threads_.end() && it->second->state != State::Dead &&
            it->second->state != State::Suspended && it->second->state != State::Sleeping) {
            best = it->second.get();
        }
    }

    // Fallback to main thread if nothing else is runnable (prevents deadlock on unhooked interrupts)
    if (!best) {
        auto mit = threads_.find(main_thread_addr_);
        if (mit != threads_.end() && mit->second->state != State::Dead) {
            mit->second->state = State::Ready;
            mit->second->sleep_queue = 0;
            best = mit->second.get();
        }
    }

    if (best) {
        const uint32_t cur_active = active_thread_addr_.load(std::memory_order_relaxed);
        if (cur_active != best->addr) {
            auto prev = threads_.find(cur_active);
            if (prev != threads_.end() && prev->second->state == State::Running) {
                prev->second->state = State::Ready;
                prev->second->ready_seq = ++seq_counter_;
                if (mem_) mem_->write16(prev->second->addr + 0x2C8u, kOsStateReady);
            }
            active_thread_addr_.store(best->addr, std::memory_order_release);
        }
        best->state = State::Running;
        if (mem_) mem_->write16(best->addr + 0x2C8u, kOsStateRunning);
        sync_current_thread_mem_locked();
    }
    cv_.notify_all();
}

void OsThreadScheduler::wait_until_active_locked(std::unique_lock<std::mutex>& lk, uint32_t my_addr) {
    cv_.wait(lk, [&] {
        return shutting_down_.load() || active_thread_addr_.load(std::memory_order_acquire) == my_addr;
    });
    if (shutting_down_.load()) {
        throw ThreadExitSignal{0};
    }
    sync_current_thread_mem_locked();
}

bool OsThreadScheduler::create_thread(uint32_t thread_addr,
                                      uint32_t func_addr,
                                      uint32_t param,
                                      uint32_t stack_top,
                                      uint32_t stack_size,
                                      int32_t priority,
                                      uint16_t attr) {
    std::thread dead_host_thread;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        if (!mem_ || thread_addr == 0u || func_addr == 0u) {
            return false;
        }
        // Clean up any prior dead thread reusing this same guest OSThread struct
        if (auto prev = threads_.find(thread_addr); prev != threads_.end()) {
            if (prev->second->host_thread.joinable()) {
                if (prev->second->state == State::Dead) {
                    dead_host_thread = std::move(prev->second->host_thread);
                } else {
                    prev->second->host_thread.detach();
                }
            }
            threads_.erase(prev);
        }
    }
    if (dead_host_thread.joinable()) {
        dead_host_thread.join();
    }

    std::lock_guard<std::mutex> lk(mtx_);
    if (!mem_) {
        return false;
    }

    mem_->zero_bytes(thread_addr, 0x318u);
    mem_->write16(thread_addr + 0x2C8u, kOsStateReady);
    mem_->write16(thread_addr + 0x2CAu, attr);
    mem_->write32(thread_addr + 0x2CCu, 1u); // suspend = 1
    mem_->write32(thread_addr + 0x2D0u, static_cast<uint32_t>(priority));
    mem_->write32(thread_addr + 0x2D4u, static_cast<uint32_t>(priority));
    mem_->write32(thread_addr + 0x304u, stack_top);
    mem_->write32(thread_addr + 0x308u, stack_top - stack_size);

    auto gt = std::make_unique<GuestThread>();
    gt->addr = thread_addr;
    gt->func = func_addr;
    gt->param = param;
    gt->stack_top = stack_top;
    gt->stack_size = stack_size;
    gt->priority = priority;
    gt->suspend_count = 1;
    gt->state = State::Suspended;
    threads_[thread_addr] = std::move(gt);
    return true;
}

void OsThreadScheduler::worker_entry(GuestThread* gt) {
    const uint32_t my_addr = gt->addr;
    tls_thread_addr = my_addr;

    {
        std::unique_lock<std::mutex> lk(mtx_);
        try {
            wait_until_active_locked(lk, my_addr);
        } catch (const ThreadExitSignal&) {
            return;
        }
    }

    PpcContext ctx;
    ctx.r[1] = (gt->stack_top - 16u) & ~15u;
    ctx.r[2] = 0x8062D240u;  // _SDA2_BASE_
    ctx.r[13] = 0x8062AE60u; // _SDA_BASE_
    ctx.r[3] = gt->param;
    ctx.lr = 0x80258270u;    // OSExitThread

    uint32_t retval = 0;
    try {
        DispatchTable::global().call(ctx, *mem_, gt->func);
        retval = ctx.r[3];
    } catch (const ThreadExitSignal& sig) {
        retval = sig.exit_val;
    }

    std::lock_guard<std::mutex> lk(mtx_);
    if (shutting_down_.load()) {
        return;
    }
    gt->exit_val = retval;
    gt->state = State::Dead;
    if (mem_) {
        mem_->write16(my_addr + 0x2C8u, kOsStateMoribund);
        mem_->write32(my_addr + 0x30Cu, retval);
    }
    // Wake any thread joining on this thread (queueJoin at +0x2F0)
    wake_joiners_locked(my_addr);
    pick_next_locked(my_addr);
}

int32_t OsThreadScheduler::resume_thread(uint32_t thread_addr) {
    std::unique_lock<std::mutex> lk(mtx_);
    auto it = threads_.find(thread_addr);
    if (it == threads_.end()) {
        return 0;
    }
    GuestThread* gt = it->second.get();
    const int32_t prev_suspend = gt->suspend_count;
    if (gt->suspend_count > 0) {
        --gt->suspend_count;
        if (mem_) mem_->write32(thread_addr + 0x2CCu, static_cast<uint32_t>(gt->suspend_count));
    }
    if (gt->suspend_count == 0 && gt->state == State::Suspended) {
        gt->state = State::Ready;
        gt->ready_seq = ++seq_counter_;
        if (mem_) mem_->write16(thread_addr + 0x2C8u, kOsStateReady);
        if (!gt->host_started && !gt->is_main) {
            gt->host_started = true;
            gt->host_thread = std::thread(&OsThreadScheduler::worker_entry, this, gt);
        }
        // Preempt if resumed thread has strictly higher priority than current
        const uint32_t my_addr = tls_thread_addr ? tls_thread_addr : active_thread_addr_.load(std::memory_order_relaxed);
        auto cur_it = threads_.find(my_addr);
        if (cur_it != threads_.end() && gt->priority < cur_it->second->priority) {
            pick_next_locked(0u);
            if (active_thread_addr_.load(std::memory_order_relaxed) != my_addr) {
                wait_until_active_locked(lk, my_addr);
            }
        }
    }
    return prev_suspend;
}

int32_t OsThreadScheduler::suspend_thread(uint32_t thread_addr) {
    std::unique_lock<std::mutex> lk(mtx_);
    auto it = threads_.find(thread_addr);
    if (it == threads_.end()) {
        return 0;
    }
    GuestThread* gt = it->second.get();
    const int32_t prev = gt->suspend_count;
    ++gt->suspend_count;
    if (mem_) mem_->write32(thread_addr + 0x2CCu, static_cast<uint32_t>(gt->suspend_count));
    if (gt->state == State::Running || gt->state == State::Ready) {
        gt->state = State::Suspended;
    }
    const uint32_t my_addr = tls_thread_addr ? tls_thread_addr : active_thread_addr_.load(std::memory_order_relaxed);
    if (thread_addr == my_addr) {
        pick_next_locked(my_addr);
        wait_until_active_locked(lk, my_addr);
    }
    return prev;
}

void OsThreadScheduler::sleep_thread(uint32_t queue_addr) {
    std::unique_lock<std::mutex> lk(mtx_);
    const uint32_t my_addr = tls_thread_addr ? tls_thread_addr : active_thread_addr_.load(std::memory_order_relaxed);
    auto it = threads_.find(my_addr);
    if (it == threads_.end()) {
        return;
    }
    GuestThread* gt = it->second.get();
    gt->state = State::Sleeping;
    gt->sleep_queue = queue_addr;
    if (mem_) mem_->write16(my_addr + 0x2C8u, kOsStateWaiting);

    pick_next_locked(my_addr);
    wait_until_active_locked(lk, my_addr);
}

void OsThreadScheduler::wakeup_thread(uint32_t queue_addr) {
    std::unique_lock<std::mutex> lk(mtx_);
    bool woke_higher = false;
    const uint32_t my_addr = tls_thread_addr ? tls_thread_addr : active_thread_addr_.load(std::memory_order_relaxed);
    int32_t my_prio = 16;
    if (auto cur = threads_.find(my_addr); cur != threads_.end()) {
        my_prio = cur->second->priority;
    }

    for (auto& [addr, gt] : threads_) {
        if (gt && gt->state == State::Sleeping && gt->sleep_queue == queue_addr) {
            gt->sleep_queue = 0;
            gt->state = (gt->suspend_count > 0) ? State::Suspended : State::Ready;
            gt->ready_seq = ++seq_counter_;
            if (gt->state == State::Ready) {
                if (mem_) mem_->write16(addr + 0x2C8u, kOsStateReady);
                if (gt->priority < my_prio) {
                    woke_higher = true;
                }
            }
        }
    }

    if (woke_higher) {
        pick_next_locked(0u);
        if (active_thread_addr_.load(std::memory_order_relaxed) != my_addr) {
            wait_until_active_locked(lk, my_addr);
        }
    }
}

void OsThreadScheduler::yield_thread() {
    std::unique_lock<std::mutex> lk(mtx_);
    const uint32_t my_addr = tls_thread_addr ? tls_thread_addr : active_thread_addr_.load(std::memory_order_relaxed);
    auto it = threads_.find(my_addr);
    if (it == threads_.end()) {
        return;
    }
    it->second->state = State::Ready;
    it->second->ready_seq = ++seq_counter_;
    pick_next_locked(my_addr);
    if (active_thread_addr_.load(std::memory_order_relaxed) != my_addr) {
        wait_until_active_locked(lk, my_addr);
    }
}

void OsThreadScheduler::yield_from_vblank() {
    std::unique_lock<std::mutex> lk(mtx_);
    const uint32_t my_addr = tls_thread_addr ? tls_thread_addr : active_thread_addr_.load(std::memory_order_relaxed);
    auto it = threads_.find(my_addr);
    if (it == threads_.end()) {
        return;
    }

    // Wake any thread sleeping on VI retrace queue (0x80624A68)
    for (auto& [addr, gt] : threads_) {
        if (gt && gt->state == State::Sleeping && gt->sleep_queue == 0x80624A68u) {
            gt->sleep_queue = 0;
            gt->state = (gt->suspend_count > 0) ? State::Suspended : State::Ready;
            gt->ready_seq = ++seq_counter_;
            if (gt->state == State::Ready && mem_) {
                mem_->write16(addr + 0x2C8u, kOsStateReady);
            }
        }
    }

    // Give ready background worker threads (e.g. loader thread prio 16..19) a slice on VBlank!
    bool any_other_ready = false;
    for (auto& [addr, gt] : threads_) {
        if (addr != my_addr && gt && gt->state == State::Ready) {
            any_other_ready = true;
            break;
        }
    }
    if (!any_other_ready) {
        return;
    }

    it->second->state = State::Ready;
    it->second->ready_seq = ++seq_counter_;
    pick_next_locked(my_addr);
    if (active_thread_addr_.load(std::memory_order_relaxed) != my_addr) {
        wait_until_active_locked(lk, my_addr);
    }
}

void OsThreadScheduler::dump_states() const {
    std::lock_guard<std::mutex> lk(mtx_);
    std::printf("[THREADS] active=0x%08X total=%zu:\n", active_thread_addr_.load(std::memory_order_relaxed), threads_.size());
    for (const auto& [addr, gt] : threads_) {
        if (!gt) continue;
        if (gt->func == 0x800B7524u || gt->func == 0x80146460u) continue; // skip 50 idle actor pool slots
        const char* sn = "UNK";
        switch (gt->state) {
            case State::Ready: sn = "READY"; break;
            case State::Running: sn = "RUN"; break;
            case State::Suspended: sn = "SUSP"; break;
            case State::Sleeping: sn = "SLEEP"; break;
            case State::Dead: sn = "DEAD"; break;
        }
        std::printf("  thread=0x%08X func=0x%08X prio=%2d state=%-5s susp=%d sleep_q=0x%08X\n",
                    addr, gt->func, gt->priority, sn, gt->suspend_count, gt->sleep_queue);
    }
}

bool OsThreadScheduler::set_priority(uint32_t thread_addr, int32_t prio) {
    if (prio < 0 || prio > 31) {
        return false;
    }
    std::unique_lock<std::mutex> lk(mtx_);
    auto it = threads_.find(thread_addr);
    if (it == threads_.end()) {
        return true;
    }
    it->second->priority = prio;
    if (mem_) {
        mem_->write32(thread_addr + 0x2D0u, static_cast<uint32_t>(prio));
        mem_->write32(thread_addr + 0x2D4u, static_cast<uint32_t>(prio));
    }
    const uint32_t my_addr = tls_thread_addr ? tls_thread_addr : active_thread_addr_.load(std::memory_order_relaxed);
    pick_next_locked(0u);
    if (active_thread_addr_.load(std::memory_order_relaxed) != my_addr) {
        wait_until_active_locked(lk, my_addr);
    }
    return true;
}

void OsThreadScheduler::exit_thread(uint32_t val) {
    const uint32_t my_addr = tls_thread_addr ? tls_thread_addr : active_thread_addr_.load(std::memory_order_relaxed);
    if (my_addr != main_thread_addr_) {
        throw ThreadExitSignal{val};
    }
}

void OsThreadScheduler::cancel_thread(uint32_t thread_addr) {
    std::unique_lock<std::mutex> lk(mtx_);
    auto it = threads_.find(thread_addr);
    if (it != threads_.end() && !it->second->is_main) {
        it->second->state = State::Dead;
        it->second->sleep_queue = 0;
        if (mem_) mem_->write16(thread_addr + 0x2C8u, kOsStateMoribund);
        wake_joiners_locked(thread_addr);
        const uint32_t my_addr = tls_thread_addr ? tls_thread_addr : active_thread_addr_.load(std::memory_order_relaxed);
        if (thread_addr == my_addr) {
            pick_next_locked(my_addr);
            lk.unlock();
            throw ThreadExitSignal{0};
        }
        cv_.notify_all();
    }
}

bool OsThreadScheduler::join_thread(uint32_t thread_addr, uint32_t* val_out) {
    std::unique_lock<std::mutex> lk(mtx_);
    auto it = threads_.find(thread_addr);
    if (it == threads_.end()) {
        if (val_out) *val_out = 0;
        return true;
    }
    while (it->second->state != State::Dead && !shutting_down_.load()) {
        const uint32_t my_addr = tls_thread_addr ? tls_thread_addr : active_thread_addr_.load(std::memory_order_relaxed);
        auto cur = threads_.find(my_addr);
        if (cur != threads_.end()) {
            cur->second->state = State::Sleeping;
            cur->second->sleep_queue = thread_addr + 0x2F0u;
            if (mem_) mem_->write16(my_addr + 0x2C8u, kOsStateWaiting);
            pick_next_locked(my_addr);
            wait_until_active_locked(lk, my_addr);
        } else {
            break;
        }
        it = threads_.find(thread_addr);
        if (it == threads_.end()) break;
    }
    if (val_out && it != threads_.end()) {
        *val_out = it->second->exit_val;
    }
    return true;
}

} // namespace cr::hle
