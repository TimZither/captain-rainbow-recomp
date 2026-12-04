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

OsThreadScheduler::OsThreadScheduler()
    : state_(std::make_shared<SchedulerState>()) {}

OsThreadScheduler::~OsThreadScheduler() {
    shutdown();
}

uint32_t OsThreadScheduler::current_thread_addr() const noexcept {
    return state_ ? state_->active_thread_addr.load(std::memory_order_acquire) : 0u;
}

void OsThreadScheduler::init(Memory& mem, uint32_t main_thread_addr) {
    shutdown();
    state_ = std::make_shared<SchedulerState>();
    auto& st = *state_;
    detail::HostLockGuard lk(st.mtx);
    st.mem = &mem;
    st.main_thread_addr = main_thread_addr;
    st.active_thread_addr.store(main_thread_addr, std::memory_order_release);
    tls_thread_addr = main_thread_addr;
    st.shutting_down.store(false, std::memory_order_release);
    st.threads.clear();

    auto main_t = std::make_shared<GuestThread>();
    main_t->addr = main_thread_addr;
    main_t->priority = 16;
    main_t->suspend_count = 0;
    main_t->state = State::Running;
    main_t->is_main = true;
    main_t->host_started = true;
    st.threads[main_thread_addr] = std::move(main_t);

    sync_current_thread_mem_locked(st);
    st.initialized = true;
}

void OsThreadScheduler::shutdown() {
    if (!state_) {
        return;
    }
    auto st_ptr = state_;
    auto& st = *st_ptr;
    std::vector<detail::HostThread> to_join;
    {
        detail::HostLockGuard lk(st.mtx);
        if (!st.initialized) {
            return;
        }
        st.shutting_down.store(true, std::memory_order_release);
        for (auto& [addr, gt] : st.threads) {
            if (gt && !gt->is_main) {
                gt->cancelled = true;
                gt->state = State::Dead;
                if (gt->host_thread.joinable()) {
                    to_join.push_back(std::move(gt->host_thread));
                }
            }
        }
        st.initialized = false;
        st.cv.notify_all();
    }
    const auto self_id = detail::HostThread::current_id();
    for (auto& t : to_join) {
        if (t.joinable()) {
            if (t.get_id() == self_id) {
                t.detach();
            } else {
                t.join();
            }
        }
    }
    {
        detail::HostLockGuard lk(st.mtx);
        st.threads.clear();
        st.mem = nullptr;
    }
}

void OsThreadScheduler::sync_current_thread_mem_locked(SchedulerState& st) {
    const uint32_t active = st.active_thread_addr.load(std::memory_order_relaxed);
    if (st.mem && active != 0u) {
        st.mem->write32(0x800000E4u, active);
    }
}

void OsThreadScheduler::wake_joiners_locked(SchedulerState& st, uint32_t thread_addr) {
    const uint32_t join_q = thread_addr + 0x2F0u;
    for (auto& [a, other] : st.threads) {
        if (other && other->state == State::Sleeping && other->sleep_queue == join_q) {
            other->sleep_queue = 0;
            other->state = (other->suspend_count > 0) ? State::Suspended : State::Ready;
            other->ready_seq = ++st.seq_counter;
            if (other->state == State::Ready && st.mem) {
                st.mem->write16(a + 0x2C8u, kOsStateReady);
            }
        }
    }
}

void OsThreadScheduler::pick_next_locked(SchedulerState& st, uint32_t exclude_addr) {
    GuestThread* best = nullptr;
    for (auto& [addr, gt] : st.threads) {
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
        auto it = st.threads.find(exclude_addr);
        if (it != st.threads.end() && it->second->state != State::Dead &&
            it->second->state != State::Suspended && it->second->state != State::Sleeping) {
            best = it->second.get();
        }
    }

    // Fallback to main thread if nothing else is runnable (prevents deadlock on unhooked interrupts)
    if (!best) {
        auto mit = st.threads.find(st.main_thread_addr);
        if (mit != st.threads.end() && mit->second->state != State::Dead) {
            mit->second->state = State::Ready;
            mit->second->sleep_queue = 0;
            best = mit->second.get();
        }
    }

    if (best) {
        const uint32_t cur_active = st.active_thread_addr.load(std::memory_order_relaxed);
        if (cur_active != best->addr) {
            auto prev = st.threads.find(cur_active);
            if (prev != st.threads.end() && prev->second->state == State::Running) {
                prev->second->state = State::Ready;
                prev->second->ready_seq = ++st.seq_counter;
                if (st.mem) st.mem->write16(prev->second->addr + 0x2C8u, kOsStateReady);
            }
            st.active_thread_addr.store(best->addr, std::memory_order_release);
        }
        best->state = State::Running;
        if (st.mem) st.mem->write16(best->addr + 0x2C8u, kOsStateRunning);
        sync_current_thread_mem_locked(st);
    }
    st.cv.notify_all();
}

void OsThreadScheduler::wait_until_active_locked(SchedulerState& st,
                                                 detail::HostUniqueLock& lk,
                                                 const std::shared_ptr<GuestThread>& self) {
    const uint32_t my_addr = self->addr;
    st.cv.wait(lk, [&] {
        return st.shutting_down.load(std::memory_order_acquire) ||
               self->cancelled ||
               self->state == State::Dead ||
               st.active_thread_addr.load(std::memory_order_acquire) == my_addr;
    });
    if (st.shutting_down.load(std::memory_order_acquire) || self->cancelled || self->state == State::Dead) {
        throw ThreadExitSignal{0};
    }
    sync_current_thread_mem_locked(st);
}

bool OsThreadScheduler::create_thread(uint32_t thread_addr,
                                      uint32_t func_addr,
                                      uint32_t param,
                                      uint32_t stack_top,
                                      uint32_t stack_size,
                                      int32_t priority,
                                      uint16_t attr) {
    auto& st = *state_;
    detail::HostThread old_host_thread;
    {
        detail::HostLockGuard lk(st.mtx);
        if (!st.mem || thread_addr == 0u || func_addr == 0u) {
            return false;
        }
        // Cleanly cancel, wake, and reclaim any prior thread reusing this same guest OSThread struct
        if (auto prev = st.threads.find(thread_addr); prev != st.threads.end()) {
            prev->second->cancelled = true;
            prev->second->state = State::Dead;
            prev->second->sleep_queue = 0;
            if (prev->second->host_thread.joinable()) {
                old_host_thread = std::move(prev->second->host_thread);
            }
            st.threads.erase(prev);
            st.cv.notify_all();
        }
    }
    if (old_host_thread.joinable()) {
        if (old_host_thread.get_id() == detail::HostThread::current_id()) {
            old_host_thread.detach();
        } else {
            old_host_thread.join();
        }
    }

    detail::HostLockGuard lk(st.mtx);
    if (!st.mem || st.shutting_down.load(std::memory_order_acquire)) {
        return false;
    }

    st.mem->zero_bytes(thread_addr, 0x318u);
    st.mem->write16(thread_addr + 0x2C8u, kOsStateReady);
    st.mem->write16(thread_addr + 0x2CAu, attr);
    st.mem->write32(thread_addr + 0x2CCu, 1u); // suspend = 1
    st.mem->write32(thread_addr + 0x2D0u, static_cast<uint32_t>(priority));
    st.mem->write32(thread_addr + 0x2D4u, static_cast<uint32_t>(priority));
    st.mem->write32(thread_addr + 0x304u, stack_top);
    st.mem->write32(thread_addr + 0x308u, stack_top - stack_size);

    auto gt = std::make_shared<GuestThread>();
    gt->addr = thread_addr;
    gt->func = func_addr;
    gt->param = param;
    gt->stack_top = stack_top;
    gt->stack_size = stack_size;
    gt->priority = priority;
    gt->suspend_count = 1;
    gt->state = State::Suspended;
    st.threads[thread_addr] = std::move(gt);
    return true;
}

void OsThreadScheduler::worker_entry(std::shared_ptr<SchedulerState> state, std::shared_ptr<GuestThread> gt) {
    auto& st = *state;
    const uint32_t my_addr = gt->addr;
    tls_thread_addr = my_addr;

    {
        detail::HostUniqueLock lk(st.mtx);
        try {
            wait_until_active_locked(st, lk, gt);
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
        DispatchTable::global().call(ctx, *st.mem, gt->func);
        retval = ctx.r[3];
    } catch (const ThreadExitSignal& sig) {
        retval = sig.exit_val;
    }

    detail::HostLockGuard lk(st.mtx);
    if (st.shutting_down.load(std::memory_order_acquire) || gt->cancelled) {
        // Already cancelled/shutdown by another thread; do not clobber active_thread_addr or guest RAM.
        return;
    }
    gt->exit_val = retval;
    gt->state = State::Dead;
    if (st.mem) {
        st.mem->write16(my_addr + 0x2C8u, kOsStateMoribund);
        st.mem->write32(my_addr + 0x30Cu, retval);
    }
    // Wake any thread joining on this thread (queueJoin at +0x2F0)
    wake_joiners_locked(st, my_addr);
    pick_next_locked(st, my_addr);
}

int32_t OsThreadScheduler::resume_thread(uint32_t thread_addr) {
    auto& st = *state_;
    detail::HostUniqueLock lk(st.mtx);
    auto it = st.threads.find(thread_addr);
    if (it == st.threads.end()) {
        return 0;
    }
    auto gt = it->second;
    const int32_t prev_suspend = gt->suspend_count;
    if (gt->suspend_count > 0) {
        --gt->suspend_count;
        if (st.mem) st.mem->write32(thread_addr + 0x2CCu, static_cast<uint32_t>(gt->suspend_count));
    }
    if (gt->suspend_count == 0 && gt->state == State::Suspended) {
        if (!gt->host_started && !gt->is_main) {
            auto started = detail::HostThread::start(&OsThreadScheduler::worker_entry, state_, gt);
            if (!started.joinable()) {
                // Host thread creation failed (e.g. PS3 PPU thread exhaustion); avoid deadlocking scheduler
                ++gt->suspend_count;
                if (st.mem) st.mem->write32(thread_addr + 0x2CCu, static_cast<uint32_t>(gt->suspend_count));
                std::fprintf(stderr, "[OSThread] Failed to spawn host thread for 0x%08X\n", thread_addr);
                return prev_suspend;
            }
            gt->host_started = true;
            gt->host_thread = std::move(started);
        }
        gt->state = State::Ready;
        gt->ready_seq = ++st.seq_counter;
        if (st.mem) st.mem->write16(thread_addr + 0x2C8u, kOsStateReady);
        // Preempt if resumed thread has strictly higher priority than current
        const uint32_t my_addr = tls_thread_addr ? tls_thread_addr : st.active_thread_addr.load(std::memory_order_relaxed);
        auto cur_it = st.threads.find(my_addr);
        if (cur_it != st.threads.end() && gt->priority < cur_it->second->priority) {
            auto self = cur_it->second;
            pick_next_locked(st, 0u);
            if (st.active_thread_addr.load(std::memory_order_relaxed) != my_addr) {
                wait_until_active_locked(st, lk, self);
            }
        }
    }
    return prev_suspend;
}

int32_t OsThreadScheduler::suspend_thread(uint32_t thread_addr) {
    auto& st = *state_;
    detail::HostUniqueLock lk(st.mtx);
    auto it = st.threads.find(thread_addr);
    if (it == st.threads.end()) {
        return 0;
    }
    auto gt = it->second;
    const int32_t prev = gt->suspend_count;
    ++gt->suspend_count;
    if (st.mem) st.mem->write32(thread_addr + 0x2CCu, static_cast<uint32_t>(gt->suspend_count));
    if (gt->state == State::Running || gt->state == State::Ready) {
        gt->state = State::Suspended;
    }
    const uint32_t my_addr = tls_thread_addr ? tls_thread_addr : st.active_thread_addr.load(std::memory_order_relaxed);
    if (thread_addr == my_addr) {
        pick_next_locked(st, my_addr);
        wait_until_active_locked(st, lk, gt);
    }
    return prev;
}

void OsThreadScheduler::sleep_thread(uint32_t queue_addr) {
    auto& st = *state_;
    detail::HostUniqueLock lk(st.mtx);
    const uint32_t my_addr = tls_thread_addr ? tls_thread_addr : st.active_thread_addr.load(std::memory_order_relaxed);
    auto it = st.threads.find(my_addr);
    if (it == st.threads.end()) {
        return;
    }
    auto gt = it->second;
    gt->state = State::Sleeping;
    gt->sleep_queue = queue_addr;
    if (st.mem) st.mem->write16(my_addr + 0x2C8u, kOsStateWaiting);

    pick_next_locked(st, my_addr);
    wait_until_active_locked(st, lk, gt);
}

void OsThreadScheduler::wakeup_thread(uint32_t queue_addr) {
    auto& st = *state_;
    detail::HostUniqueLock lk(st.mtx);
    bool woke_higher = false;
    const uint32_t my_addr = tls_thread_addr ? tls_thread_addr : st.active_thread_addr.load(std::memory_order_relaxed);
    int32_t my_prio = 16;
    std::shared_ptr<GuestThread> self;
    if (auto cur = st.threads.find(my_addr); cur != st.threads.end()) {
        my_prio = cur->second->priority;
        self = cur->second;
    }

    for (auto& [addr, gt] : st.threads) {
        if (gt && gt->state == State::Sleeping && gt->sleep_queue == queue_addr) {
            gt->sleep_queue = 0;
            gt->state = (gt->suspend_count > 0) ? State::Suspended : State::Ready;
            gt->ready_seq = ++st.seq_counter;
            if (gt->state == State::Ready) {
                if (st.mem) st.mem->write16(addr + 0x2C8u, kOsStateReady);
                if (gt->priority < my_prio) {
                    woke_higher = true;
                }
            }
        }
    }

    if (woke_higher && self) {
        pick_next_locked(st, 0u);
        if (st.active_thread_addr.load(std::memory_order_relaxed) != my_addr) {
            wait_until_active_locked(st, lk, self);
        }
    }
}

void OsThreadScheduler::yield_thread() {
    auto& st = *state_;
    detail::HostUniqueLock lk(st.mtx);
    const uint32_t my_addr = tls_thread_addr ? tls_thread_addr : st.active_thread_addr.load(std::memory_order_relaxed);
    auto it = st.threads.find(my_addr);
    if (it == st.threads.end()) {
        return;
    }
    auto self = it->second;
    self->state = State::Ready;
    self->ready_seq = ++st.seq_counter;
    pick_next_locked(st, my_addr);
    if (st.active_thread_addr.load(std::memory_order_relaxed) != my_addr) {
        wait_until_active_locked(st, lk, self);
    }
}

void OsThreadScheduler::yield_from_vblank() {
    auto& st = *state_;
    detail::HostUniqueLock lk(st.mtx);
    const uint32_t my_addr = tls_thread_addr ? tls_thread_addr : st.active_thread_addr.load(std::memory_order_relaxed);
    auto it = st.threads.find(my_addr);
    if (it == st.threads.end()) {
        return;
    }

    // Wake any thread sleeping on VI retrace queue (0x80624A68)
    for (auto& [addr, gt] : st.threads) {
        if (gt && gt->state == State::Sleeping && gt->sleep_queue == 0x80624A68u) {
            gt->sleep_queue = 0;
            gt->state = (gt->suspend_count > 0) ? State::Suspended : State::Ready;
            gt->ready_seq = ++st.seq_counter;
            if (gt->state == State::Ready && st.mem) {
                st.mem->write16(addr + 0x2C8u, kOsStateReady);
            }
        }
    }

    // Give ready background worker threads (e.g. loader thread prio 16..19) a slice on VBlank!
    bool any_other_ready = false;
    for (auto& [addr, gt] : st.threads) {
        if (addr != my_addr && gt && gt->state == State::Ready) {
            any_other_ready = true;
            break;
        }
    }
    if (!any_other_ready) {
        return;
    }

    auto self = it->second;
    self->state = State::Ready;
    self->ready_seq = ++st.seq_counter;
    pick_next_locked(st, my_addr);
    if (st.active_thread_addr.load(std::memory_order_relaxed) != my_addr) {
        wait_until_active_locked(st, lk, self);
    }
}

void OsThreadScheduler::dump_states() const {
    const auto& st = *state_;
    detail::HostLockGuard lk(st.mtx);
    std::printf("[THREADS] active=0x%08X total=%zu:\n", st.active_thread_addr.load(std::memory_order_relaxed), st.threads.size());
    for (const auto& [addr, gt] : st.threads) {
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
    auto& st = *state_;
    detail::HostUniqueLock lk(st.mtx);
    auto it = st.threads.find(thread_addr);
    if (it == st.threads.end()) {
        return true;
    }
    it->second->priority = prio;
    if (st.mem) {
        st.mem->write32(thread_addr + 0x2D0u, static_cast<uint32_t>(prio));
        st.mem->write32(thread_addr + 0x2D4u, static_cast<uint32_t>(prio));
    }
    const uint32_t my_addr = tls_thread_addr ? tls_thread_addr : st.active_thread_addr.load(std::memory_order_relaxed);
    auto self_it = st.threads.find(my_addr);
    auto self = (self_it != st.threads.end()) ? self_it->second : nullptr;
    pick_next_locked(st, 0u);
    if (self && st.active_thread_addr.load(std::memory_order_relaxed) != my_addr) {
        wait_until_active_locked(st, lk, self);
    }
    return true;
}

void OsThreadScheduler::exit_thread(uint32_t val) {
    const auto& st = *state_;
    const uint32_t my_addr = tls_thread_addr ? tls_thread_addr : st.active_thread_addr.load(std::memory_order_relaxed);
    if (my_addr != st.main_thread_addr) {
        throw ThreadExitSignal{val};
    }
}

void OsThreadScheduler::cancel_thread(uint32_t thread_addr) {
    auto& st = *state_;
    detail::HostUniqueLock lk(st.mtx);
    auto it = st.threads.find(thread_addr);
    if (it != st.threads.end() && !it->second->is_main) {
        const uint32_t my_addr = tls_thread_addr ? tls_thread_addr : st.active_thread_addr.load(std::memory_order_relaxed);
        if (thread_addr == my_addr) {
            // Self-cancel: let worker_entry() perform the single atomic finalization & hand-off
            // so two guest threads can never run concurrently.
            lk.unlock();
            throw ThreadExitSignal{0};
        }
        it->second->cancelled = true;
        it->second->state = State::Dead;
        it->second->sleep_queue = 0;
        if (st.mem) st.mem->write16(thread_addr + 0x2C8u, kOsStateMoribund);
        wake_joiners_locked(st, thread_addr);
        st.cv.notify_all();
    }
}

bool OsThreadScheduler::join_thread(uint32_t thread_addr, uint32_t* val_out) {
    auto& st = *state_;
    detail::HostUniqueLock lk(st.mtx);
    const uint32_t my_addr = tls_thread_addr ? tls_thread_addr : st.active_thread_addr.load(std::memory_order_relaxed);
    if (thread_addr == my_addr) {
        return false;
    }
    auto it = st.threads.find(thread_addr);
    if (it == st.threads.end()) {
        if (val_out) *val_out = 0;
        return true;
    }
    auto target = it->second;
    while (target->state != State::Dead && !st.shutting_down.load(std::memory_order_acquire)) {
        auto cur = st.threads.find(my_addr);
        if (cur == st.threads.end()) {
            break;
        }
        auto self = cur->second;
        self->state = State::Sleeping;
        self->sleep_queue = thread_addr + 0x2F0u;
        if (st.mem) st.mem->write16(my_addr + 0x2C8u, kOsStateWaiting);
        pick_next_locked(st, my_addr);
        if (st.active_thread_addr.load(std::memory_order_relaxed) == my_addr && target->state != State::Dead) {
            // No other thread is runnable (e.g., target is permanently suspended); avoid infinite busy spin.
            return false;
        }
        wait_until_active_locked(st, lk, self);
    }
    if (val_out) {
        *val_out = target->exit_val;
    }
    return target->state == State::Dead;
}

} // namespace cr::hle
