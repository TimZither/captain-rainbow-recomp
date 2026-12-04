#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <unordered_map>

#if defined(CR_PLATFORM_PS3) || defined(__lv2ppu__)
#include <tuple>
#include <type_traits>
#include <ppu-lv2.h>
#include <sys/mutex.h>
#include <sys/cond.h>
#include <sys/thread.h>
#else
#include <condition_variable>
#include <mutex>
#include <thread>
#endif

#include "cr/memory.hpp"
#include "cr/ppc_context.hpp"

namespace cr::hle {

namespace detail {
#if defined(CR_PLATFORM_PS3) || defined(__lv2ppu__)
class HostMutex {
public:
    HostMutex() {
        sys_mutex_attr_t attr{};
        sysMutexAttrInitialize(attr);
        sysMutexCreate(&handle_, &attr);
    }
    ~HostMutex() { sysMutexDestroy(handle_); }
    HostMutex(const HostMutex&) = delete;
    HostMutex& operator=(const HostMutex&) = delete;
    void lock() { sysMutexLock(handle_, 0); }
    void unlock() { sysMutexUnlock(handle_); }
    sys_mutex_t native_handle() const noexcept { return handle_; }
private:
    sys_mutex_t handle_{};
};

class HostLockGuard {
public:
    explicit HostLockGuard(HostMutex& m) : m_(m) { m_.lock(); }
    ~HostLockGuard() { m_.unlock(); }
    HostLockGuard(const HostLockGuard&) = delete;
    HostLockGuard& operator=(const HostLockGuard&) = delete;
private:
    HostMutex& m_;
};

class HostUniqueLock {
public:
    explicit HostUniqueLock(HostMutex& m) : m_(&m), locked_(true) { m_->lock(); }
    ~HostUniqueLock() { if (locked_) m_->unlock(); }
    HostUniqueLock(const HostUniqueLock&) = delete;
    HostUniqueLock& operator=(const HostUniqueLock&) = delete;
    void unlock() {
        if (locked_) {
            m_->unlock();
            locked_ = false;
        }
    }
private:
    HostMutex* m_ = nullptr;
    bool locked_ = false;
};

class HostCondVar {
public:
    explicit HostCondVar(HostMutex& m) {
        sys_cond_attr_t attr{};
        sysCondAttrInitialize(attr);
        sysCondCreate(&handle_, m.native_handle(), &attr);
    }
    ~HostCondVar() { sysCondDestroy(handle_); }
    HostCondVar(const HostCondVar&) = delete;
    HostCondVar& operator=(const HostCondVar&) = delete;
    template <typename Pred>
    void wait(HostUniqueLock&, Pred pred) {
        while (!pred()) {
            sysCondWait(handle_, 0);
        }
    }
    void notify_all() { sysCondBroadcast(handle_); }
private:
    sys_cond_t handle_{};
};

class HostThread {
public:
    using Id = sys_ppu_thread_t;
    HostThread() = default;
    ~HostThread() {
        if (joinable_) {
            detach();
        }
    }
    HostThread(const HostThread&) = delete;
    HostThread& operator=(const HostThread&) = delete;
    HostThread(HostThread&& o) noexcept : tid_(o.tid_), joinable_(o.joinable_) {
        o.tid_ = 0;
        o.joinable_ = false;
    }
    HostThread& operator=(HostThread&& o) noexcept {
        if (this != &o) {
            if (joinable_) detach();
            tid_ = o.tid_;
            joinable_ = o.joinable_;
            o.tid_ = 0;
            o.joinable_ = false;
        }
        return *this;
    }
    template <typename Fn, typename... Args>
    static HostThread start(Fn fn, Args&&... args) {
        struct Payload {
            Fn fn;
            std::tuple<std::decay_t<Args>...> args;
        };
        auto* p = new Payload{std::move(fn), std::make_tuple(std::forward<Args>(args)...)};
        auto entry = [](void* raw) {
            {
                // Destroy Payload before sysThreadExit(0), which terminates without running stack destructors
                std::unique_ptr<Payload> up(static_cast<Payload*>(raw));
                std::apply(up->fn, std::move(up->args));
            }
            sysThreadExit(0);
        };
        HostThread t;
        char thread_name[] = "cr_guest";
        if (sysThreadCreate(&t.tid_, entry, p, 1500, 0x20000, THREAD_JOINABLE, thread_name) == 0) {
            t.joinable_ = true;
        } else {
            delete p;
        }
        return t;
    }
    [[nodiscard]] bool joinable() const noexcept { return joinable_; }
    [[nodiscard]] Id get_id() const noexcept { return tid_; }
    void join() {
        if (joinable_) {
            u64 ret = 0;
            sysThreadJoin(tid_, &ret);
            joinable_ = false;
        }
    }
    void detach() {
        if (joinable_) {
            sysThreadDetach(tid_);
            joinable_ = false;
        }
    }
    static Id current_id() noexcept {
        sys_ppu_thread_t id = 0;
        sysThreadGetId(&id);
        return id;
    }
private:
    sys_ppu_thread_t tid_ = 0;
    bool joinable_ = false;
};
#else
using HostMutex = std::mutex;
using HostLockGuard = std::lock_guard<std::mutex>;
using HostUniqueLock = std::unique_lock<std::mutex>;

class HostCondVar {
public:
    explicit HostCondVar(HostMutex&) {}
    template <typename Pred>
    void wait(HostUniqueLock& lk, Pred pred) {
        cv_.wait(lk, std::move(pred));
    }
    void notify_all() { cv_.notify_all(); }
private:
    std::condition_variable cv_;
};

class HostThread {
public:
    using Id = std::thread::id;
    HostThread() = default;
    HostThread(HostThread&&) noexcept = default;
    HostThread& operator=(HostThread&&) noexcept = default;
    HostThread(const HostThread&) = delete;
    HostThread& operator=(const HostThread&) = delete;
    template <typename Fn, typename... Args>
    static HostThread start(Fn&& fn, Args&&... args) {
        HostThread t;
        t.t_ = std::thread(std::forward<Fn>(fn), std::forward<Args>(args)...);
        return t;
    }
    [[nodiscard]] bool joinable() const noexcept { return t_.joinable(); }
    [[nodiscard]] Id get_id() const noexcept { return t_.get_id(); }
    void join() { t_.join(); }
    void detach() { t_.detach(); }
    static Id current_id() noexcept { return std::this_thread::get_id(); }
private:
    std::thread t_;
};
#endif
} // namespace detail

struct ThreadExitSignal {
    uint32_t exit_val = 0;
};

class OsThreadScheduler {
public:
    OsThreadScheduler();
    ~OsThreadScheduler();
    OsThreadScheduler(const OsThreadScheduler&) = delete;
    OsThreadScheduler& operator=(const OsThreadScheduler&) = delete;

    void init(Memory& mem, uint32_t main_thread_addr);
    void shutdown();

    bool create_thread(uint32_t thread_addr,
                       uint32_t func_addr,
                       uint32_t param,
                       uint32_t stack_top,
                       uint32_t stack_size,
                       int32_t priority,
                       uint16_t attr);

    int32_t resume_thread(uint32_t thread_addr);
    int32_t suspend_thread(uint32_t thread_addr);
    void sleep_thread(uint32_t queue_addr);
    void wakeup_thread(uint32_t queue_addr);
    void yield_thread();
    void yield_from_vblank();
    void dump_states() const;
    bool set_priority(uint32_t thread_addr, int32_t prio);
    void exit_thread(uint32_t val);
    void cancel_thread(uint32_t thread_addr);
    bool join_thread(uint32_t thread_addr, uint32_t* val_out);

    [[nodiscard]] uint32_t current_thread_addr() const noexcept;

private:
    enum class State {
        Ready,
        Running,
        Suspended,
        Sleeping,
        Dead
    };

    struct GuestThread {
        uint32_t addr = 0;
        uint32_t func = 0;
        uint32_t param = 0;
        uint32_t stack_top = 0;
        uint32_t stack_size = 0;
        int32_t priority = 16;
        int32_t suspend_count = 1;
        State state = State::Suspended;
        uint32_t sleep_queue = 0;
        uint32_t exit_val = 0;
        bool is_main = false;
        bool host_started = false;
        bool cancelled = false;
        uint64_t ready_seq = 0;
        detail::HostThread host_thread;
    };

    struct SchedulerState {
        Memory* mem = nullptr;
        uint32_t main_thread_addr = 0;
        std::atomic<uint32_t> active_thread_addr{0};
        uint64_t seq_counter = 0;
        bool initialized = false;
        std::atomic<bool> shutting_down{false};

        mutable detail::HostMutex mtx;
        detail::HostCondVar cv{mtx};
        std::unordered_map<uint32_t, std::shared_ptr<GuestThread>> threads;
    };

    static void worker_entry(std::shared_ptr<SchedulerState> state, std::shared_ptr<GuestThread> gt);
    static void pick_next_locked(SchedulerState& st, uint32_t exclude_addr);
    static void wait_until_active_locked(SchedulerState& st,
                                         detail::HostUniqueLock& lk,
                                         const std::shared_ptr<GuestThread>& self);
    static void sync_current_thread_mem_locked(SchedulerState& st);
    static void wake_joiners_locked(SchedulerState& st, uint32_t thread_addr);

    std::shared_ptr<SchedulerState> state_;
};

} // namespace cr::hle
