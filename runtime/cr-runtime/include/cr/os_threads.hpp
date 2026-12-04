#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>

#include "cr/memory.hpp"
#include "cr/ppc_context.hpp"

namespace cr::hle {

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
        std::thread host_thread;
    };

    struct SchedulerState {
        Memory* mem = nullptr;
        uint32_t main_thread_addr = 0;
        std::atomic<uint32_t> active_thread_addr{0};
        uint64_t seq_counter = 0;
        bool initialized = false;
        std::atomic<bool> shutting_down{false};

        mutable std::mutex mtx;
        std::condition_variable cv;
        std::unordered_map<uint32_t, std::shared_ptr<GuestThread>> threads;
    };

    static void worker_entry(std::shared_ptr<SchedulerState> state, std::shared_ptr<GuestThread> gt);
    static void pick_next_locked(SchedulerState& st, uint32_t exclude_addr);
    static void wait_until_active_locked(SchedulerState& st,
                                         std::unique_lock<std::mutex>& lk,
                                         const std::shared_ptr<GuestThread>& self);
    static void sync_current_thread_mem_locked(SchedulerState& st);
    static void wake_joiners_locked(SchedulerState& st, uint32_t thread_addr);

    std::shared_ptr<SchedulerState> state_;
};

} // namespace cr::hle
