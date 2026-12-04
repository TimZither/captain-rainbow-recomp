#include "cr/hle.hpp"
#include "cr/hle_nand.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <thread>
#include <unordered_set>
#include <vector>

namespace cr::hle {

namespace {

uint64_t steady_now_ns() noexcept {
    using namespace std::chrono;
    return static_cast<uint64_t>(duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count());
}

// Wii Timebase ticks at BusClock / 4 = 60.75 MHz (~1,012,500 ticks per 60Hz VBlank)
uint64_t current_wii_ticks() noexcept {
    const auto& st = RuntimeState::instance();
    const uint64_t elapsed_ns = steady_now_ns() - st.boot_time_ns;
    const uint64_t wall_ticks = (elapsed_ns * 243ull) / 4000ull;
    const uint64_t retrace_ticks = static_cast<uint64_t>(st.retrace_count) * 1012500ull;
    return std::max(wall_ticks, retrace_ticks);
}

void hle_noop_ret0(PpcContext& ctx, Memory&) {
    ctx.r[3] = 0u;
}

void hle_noop_ret1(PpcContext& ctx, Memory&) {
    ctx.r[3] = 1u;
}

void hle_os_disable_interrupts(PpcContext& ctx, Memory&) {
    auto& st = RuntimeState::instance();
    ctx.r[3] = st.interrupts_enabled ? 1u : 0u;
    st.interrupts_enabled = false;
}

void hle_os_restore_interrupts(PpcContext& ctx, Memory&) {
    auto& st = RuntimeState::instance();
    const uint32_t prev = st.interrupts_enabled ? 1u : 0u;
    st.interrupts_enabled = (ctx.r[3] != 0u);
    ctx.r[3] = prev;
}

void hle_os_get_time(PpcContext& ctx, Memory&) {
    const uint64_t t = current_wii_ticks();
    ctx.r[3] = static_cast<uint32_t>(t >> 32u);
    ctx.r[4] = static_cast<uint32_t>(t & 0xFFFFFFFFu);
}

void hle_os_get_tick(PpcContext& ctx, Memory&) {
    ctx.r[3] = static_cast<uint32_t>(current_wii_ticks() & 0xFFFFFFFFu);
}

void hle_vi_set_black(PpcContext& ctx, Memory&) {
    std::printf("[HLE] VISetBlack(%u)\n", ctx.r[3]);
}

struct PendingDvdRead {
    uint32_t file_info = 0;
    uint32_t dst = 0;
    int32_t len = 0;
    int32_t off = 0;
    uint32_t cb = 0;
};

struct HleSession {
    uint32_t main_thread_addr = 0x8054E458u;
    uint32_t retrace_poll_streak = 0u;
    uint32_t dvd_poll_self = 0u;
    uint32_t dvd_poll_count = 0u;
    uint32_t dvd_isr_depth = 0u;
    uint32_t audio_isr_depth = 0u;
    uint16_t dsp_mmio[32] = {};
    uint32_t ax_sample_accum = 0u;
    uint32_t wpad_connect_cbs[4] = {};
    uint32_t kpad_prev_buttons = 0u;
    InputState last_input{};
    bool kpad_logged = false;
    std::chrono::steady_clock::time_point next_vblank{};
    uint64_t last_60_ns = 0u;
    double render_ms_accum = 0.0;
    std::vector<PendingDvdRead> pending_dvd_reads;
    std::unordered_set<uint32_t> trace_seen;
    std::unordered_set<uint32_t> mmio_read_logged;
    std::unordered_set<uint32_t> mmio_write_logged;
};

HleSession g_session;

int32_t dvd_read_host_file(Memory& mem, uint32_t file_info_ptr, uint32_t dst_addr, int32_t length, int32_t offset);

void check_stop_and_exit() {
    auto& st = RuntimeState::instance();
    if (!st.stop_requested && (st.config.max_frames == 0u || st.frame_count < st.config.max_frames)) {
        return;
    }
    std::printf("[HLE] Stopping at frame %u (draws=%llu, tris=%llu, efb_copies=%u)\n",
                st.frame_count,
                st.gx ? static_cast<unsigned long long>(st.gx->total_draw_calls()) : 0ull,
                st.gx ? static_cast<unsigned long long>(st.gx->total_triangles()) : 0ull,
                st.gx ? st.gx->efb_copy_count() : 0u);
    st.shutdown();
    std::fflush(stdout);
    std::fflush(stderr);
    std::_Exit(0);
}

void flush_pending_dvd_reads(Memory& mem) {
    if (g_session.pending_dvd_reads.empty()) {
        return;
    }
    std::vector<PendingDvdRead> batch;
    batch.swap(g_session.pending_dvd_reads);
    const auto& st = RuntimeState::instance();
    const uint32_t stack_top = st.boot.dvd_isr_stack_top ? st.boot.dvd_isr_stack_top : 0x817EEFF0u;
    const uint32_t depth = g_session.dvd_isr_depth++;
    PpcContext dctx;
    dctx.r[1] = stack_top - (depth * 0x1000u);
    dctx.r[2] = 0x8062D240u;
    dctx.r[13] = 0x8062AE60u;
    for (const auto& r : batch) {
        const int32_t res = dvd_read_host_file(mem, r.file_info, r.dst, r.len, r.off);
        if (r.cb != 0u) {
            dctx.r[3] = static_cast<uint32_t>(res);
            dctx.r[4] = r.file_info;
            DispatchTable::global().call(dctx, mem, r.cb);
        }
    }
    --g_session.dvd_isr_depth;
}

void pace_vblank_60hz() {
    const auto& st = RuntimeState::instance();
    if (st.config.renderer.headless) {
        return;
    }
    using clock = std::chrono::steady_clock;
    constexpr auto kVblankDur = std::chrono::nanoseconds(16666667); // 60.0 Hz VBlank
    auto& next_vb = g_session.next_vblank;
    const auto now = clock::now();
    if (next_vb.time_since_epoch().count() == 0 || now > next_vb + std::chrono::milliseconds(60)) {
        next_vb = now + kVblankDur;
    } else {
        if (now < next_vb) {
            std::this_thread::sleep_until(next_vb);
        }
        next_vb += kVblankDur;
    }
}

void tick_audio_frame(Memory& mem) {
    // Run exact 32,000 Hz audio ticks across 60 Hz VBlanks (5.5556 x 96-sample ticks/frame)
    const uint32_t ai_cb = mem.read32(0x80624B18u); // __AID_Callback (AIRegisterDMACallback)
    if (ai_cb == 0u) {
        return;
    }
    auto& st = RuntimeState::instance();
    const uint32_t stack_top = st.boot.audio_isr_stack_top ? st.boot.audio_isr_stack_top : 0x817F2FF0u;
    const uint32_t depth = g_session.audio_isr_depth++;
    PpcContext actx;
    actx.r[1] = stack_top - (depth * 0x1000u);
    actx.r[2] = 0x8062D240u;
    actx.r[13] = 0x8062AE60u;

    g_session.ax_sample_accum += 32000u;
    constexpr uint32_t kTickThreshold = 60u * 96u; // 5760
    while (g_session.ax_sample_accum >= kTickThreshold) {
        g_session.ax_sample_accum -= kTickThreshold;
        const bool dma_enabled = (g_session.dsp_mmio[0x1B] & 0x8000u) != 0u;
        const uint32_t dma_phys = ((static_cast<uint32_t>(g_session.dsp_mmio[0x18]) & 0x1FFFu) << 16u) |
                                  (static_cast<uint32_t>(g_session.dsp_mmio[0x19]) & 0xFFE0u);
        const uint32_t dma_len = (static_cast<uint32_t>(g_session.dsp_mmio[0x1B]) & 0x7FFFu) << 5u;
        const uint32_t dma_va = (dma_enabled && dma_phys != 0u) ? (0x80000000u | dma_phys) : 0u;
        if (dma_va != 0u && dma_len > 0u && dma_len <= 0x4000u) {
            if (st.audio) {
                st.audio->mix_ax_to_guest_dma(mem, dma_va, dma_len);
            } else {
                mem.zero_bytes(dma_va, dma_len);
            }
        }
        const uint32_t cur_cb = mem.read32(0x80624B18u);
        if (cur_cb != 0u) {
            DispatchTable::global().call(actx, mem, cur_cb);
        }
        // After THP MixAudio runs inside cur_cb, submit final stereo PCM to SDL3 Audio
        if (st.audio && dma_va != 0u && dma_len > 0u && dma_len <= 0x4000u) {
            st.audio->submit_guest_dma(mem, dma_va, dma_len);
        }
        // Trigger __AXOutDspCallback (0x8026EB70) so __AXOutNewFrame + __AXUserCallback run
        DispatchTable::global().call(actx, mem, 0x8026EB70u);
    }
    --g_session.audio_isr_depth;
}

bool is_main_guest_thread(const Memory& mem) noexcept {
    const uint32_t cur = mem.read32(0x800000E4u);
    return (cur == 0u || cur == g_session.main_thread_addr);
}

void run_vblank_services(Memory& mem) {
    auto& st = RuntimeState::instance();
    g_session.retrace_poll_streak = 0u;
    g_session.dvd_poll_self = 0u;
    g_session.dvd_poll_count = 0u;
    ++st.retrace_count;
    // Mirror into RVL SDK's retraceCount global at -0x63D4(r13) = 0x80624A8C
    mem.write32(0x80624A8Cu, st.retrace_count);
    flush_pending_dvd_reads(mem);
    tick_audio_frame(mem);
    if (st.threads) {
        st.threads->yield_from_vblank();
    }
    pace_vblank_60hz();
}

void hle_vi_get_retrace_count(PpcContext& ctx, Memory& mem) {
    auto& st = RuntimeState::instance();
    if (is_main_guest_thread(mem)) {
        ++g_session.retrace_poll_streak;
        if (g_session.retrace_poll_streak >= 4u) {
            // Guest main loop is spinning on VIGetRetraceCount() to wait for the next 60 Hz VBlank
            // (e.g. 30 FPS cutscenes & gameplay waiting for divider=2 VBlanks). Perform a real VBlank!
            run_vblank_services(mem);
            check_stop_and_exit();
        }
    }
    ctx.r[3] = st.retrace_count;
}

void hle_vi_wait_for_retrace(PpcContext& ctx, Memory& mem) {
    (void)ctx;
    auto& st = RuntimeState::instance();
    if (!is_main_guest_thread(mem) && st.threads) {
        st.threads->sleep_thread(0x80624A68u);
        return;
    }
    ++st.frame_count;
    if (st.gx && st.gx->efb_copy_count() < st.frame_count) {
        st.gx->present_frame();
    }
    run_vblank_services(mem);

    if (st.renderer) {
        g_session.render_ms_accum += st.renderer->last_render_ms();
    }
    if (st.frame_count <= 5u || (st.frame_count % 60u) == 0u) {
        const uint64_t now_ns = steady_now_ns();
        double avg_total_ms = 0.0;
        double avg_render_ms = 0.0;
        if (st.frame_count >= 60u && g_session.last_60_ns != 0u) {
            avg_total_ms = static_cast<double>(now_ns - g_session.last_60_ns) / (60.0 * 1e6);
            avg_render_ms = g_session.render_ms_accum / 60.0;
        }
        if ((st.frame_count % 60u) == 0u) {
            g_session.last_60_ns = now_ns;
            g_session.render_ms_accum = 0.0;
        }
        std::printf("[HLE] VIWaitForRetrace() -> frame %u (draws=%llu, tris=%llu, ax=%u | %.2f ms/f: cpu=%.2f render=%.2f, %.1f fps)\n",
                    st.frame_count,
                    st.gx ? static_cast<unsigned long long>(st.gx->total_draw_calls()) : 0ull,
                    st.gx ? static_cast<unsigned long long>(st.gx->total_triangles()) : 0ull,
                    st.audio ? st.audio->last_active_voices() : 0u,
                    avg_total_ms,
                    std::max(0.0, avg_total_ms - avg_render_ms),
                    avg_render_ms,
                    (avg_total_ms > 0.001) ? (1000.0 / avg_total_ms) : 0.0);
    }
    check_stop_and_exit();
}

int32_t dvd_read_host_file(Memory& mem, uint32_t file_info_ptr, uint32_t dst_addr, int32_t length, int32_t offset) {
    if (file_info_ptr == 0u || offset < 0 || length < 0) {
        return -1;
    }
    const uint32_t start_addr = mem.read32(file_info_ptr + 0x30u);
    const uint32_t file_len = mem.read32(file_info_ptr + 0x34u);
    const auto* entry = RuntimeState::instance().boot.lookup_by_fst_offset(start_addr);
    if (!entry) {
        std::printf("[HLE] DVDRead ERROR: unknown FST startAddr=0x%08X (len=%u)\n", start_addr, file_len);
        return -1;
    }
    std::ifstream ifs(entry->host_path, std::ios::binary);
    if (!ifs) {
        std::printf("[HLE] DVDRead ERROR: failed to open %s\n", entry->host_path.c_str());
        return -1;
    }
    const uint32_t to_read = std::min<uint32_t>(static_cast<uint32_t>(length),
                                                (static_cast<uint32_t>(offset) < entry->file_size)
                                                    ? (entry->file_size - static_cast<uint32_t>(offset))
                                                    : 0u);
    if (to_read > 0u && !mem.translate_range(dst_addr, to_read)) {
        std::printf("[HLE] DVDRead ERROR: destination 0x%08X (len=0x%X) out of bounds\n", dst_addr, to_read);
        return -1;
    }
    std::vector<uint8_t> buf(to_read);
    ifs.seekg(offset, std::ios::beg);
    ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(to_read));
    const auto actual = static_cast<uint32_t>(ifs.gcount());
    if (actual > 0u && !mem.write_bytes(dst_addr, buf.data(), actual)) {
        return -1;
    }
    // Update DVDCommandBlock state = 0 (DVD_STATE_END), transferredSize = actual
    mem.write32(file_info_ptr + 0x0Cu, 0u);
    mem.write32(file_info_ptr + 0x18u, actual);
    return static_cast<int32_t>(actual);
}

void hle_dvd_read_prio(PpcContext& ctx, Memory& mem) {
    // s32 DVDReadPrio(DVDFileInfo* fileInfo, void* addr, s32 length, s32 offset, s32 prio)
    const int32_t res = dvd_read_host_file(mem, ctx.r[3], ctx.r[4],
                                           static_cast<int32_t>(ctx.r[5]),
                                           static_cast<int32_t>(ctx.r[6]));
    ctx.r[3] = static_cast<uint32_t>(res);
}

void hle_dvd_read_async_prio(PpcContext& ctx, Memory& mem) {
    // BOOL DVDReadAsyncPrio(DVDFileInfo* fileInfo, void* addr, s32 length, s32 offset, DVDCallback cb, s32 prio)
    const uint32_t file_info = ctx.r[3];
    const uint32_t dst = ctx.r[4];
    const int32_t len = static_cast<int32_t>(ctx.r[5]);
    const int32_t off = static_cast<int32_t>(ctx.r[6]);
    const uint32_t cb = ctx.r[7];
    if (file_info == 0u) {
        ctx.r[3] = 0u;
        return;
    }
    // Mark command block BUSY (DVD_STATE_BUSY=1) and complete asynchronously on the next VBlank,
    // matching real Wii DVD semantics so async boot/loading state machines never re-enter prematurely.
    mem.write32(file_info + 0x0Cu, 1u);
    mem.write32(file_info + 0x18u, 0u);
    g_session.pending_dvd_reads.push_back({file_info, dst, len, off, cb});
    ctx.r[3] = 1u;
}

void hle_file_loader_poll(PpcContext& ctx, Memory& mem) {
    // s32 FileLoader::PollStatus(FileLoader* self) at 0x8038EB38
    // Async state machines poll once per frame (seeing BUSY=1 until VBlank completes the read).
    // Synchronous LoadSync (0x8038EB9C) spins in a tight loop polling the same object without
    // yielding to VIWaitForRetrace; on the 2nd consecutive poll, flush pending DVD reads so the
    // background DMA completion callback fires cleanly.
    const uint32_t self = ctx.r[3];
    int32_t status = static_cast<int32_t>(mem.read32(self + 208u));
    if (status == 1 && !g_session.pending_dvd_reads.empty()) {
        if (g_session.dvd_poll_self == self) {
            ++g_session.dvd_poll_count;
        } else {
            g_session.dvd_poll_self = self;
            g_session.dvd_poll_count = 1u;
        }
        if (g_session.dvd_poll_count >= 2u) {
            g_session.dvd_poll_count = 0u;
            flush_pending_dvd_reads(mem);
            status = static_cast<int32_t>(mem.read32(self + 208u));
        }
    }
    if (status == 0) {
        mem.write32(self + 228u, 0u);
    } else if (status == -2) {
        const uint32_t vtbl = mem.read32(self + 232u);
        const uint32_t fn = mem.read32(vtbl + 32u);
        const uint32_t saved_lr = ctx.lr;
        ctx.r[3] = self;
        DispatchTable::global().call(ctx, mem, fn);
        ctx.lr = saved_lr;
        mem.write32(self + 228u, 0u);
        status = static_cast<int32_t>(mem.read32(self + 208u));
    }
    ctx.r[3] = static_cast<uint32_t>(status);
}

void hle_dsp_init(PpcContext&, Memory&) {
    std::printf("[HLE] DSPInit()\n");
}

void hle_os_panic(PpcContext& ctx, Memory& mem) {
    const std::string file = read_guest_cstring(mem, ctx.r[3]);
    const uint32_t line = ctx.r[4];
    const std::string fmt = read_guest_cstring(mem, ctx.r[5]);
    std::printf("[HLE] OSPanic(%s:%u): %s\n", file.c_str(), line, fmt.c_str());
    RuntimeState::instance().shutdown();
    std::fflush(stdout);
    std::fflush(stderr);
    std::_Exit(3);
}

// Compact public-domain 5x7 ASCII bitmap font (0x20..0x7E) for clean OSInitFont/RomFont fallback
static constexpr uint8_t kAscii5x7[95][7] = {
    {0x00,0x00,0x00,0x00,0x00,0x00,0x00}, // ' '
    {0x04,0x04,0x04,0x04,0x04,0x00,0x04}, // '!'
    {0x0A,0x0A,0x00,0x00,0x00,0x00,0x00}, // '"'
    {0x0A,0x1F,0x0A,0x0A,0x1F,0x0A,0x00}, // '#'
    {0x04,0x0F,0x14,0x0E,0x05,0x1E,0x04}, // '$'
    {0x18,0x19,0x02,0x04,0x08,0x13,0x03}, // '%'
    {0x08,0x14,0x14,0x08,0x15,0x12,0x0D}, // '&'
    {0x04,0x04,0x00,0x00,0x00,0x00,0x00}, // '''
    {0x02,0x04,0x08,0x08,0x08,0x04,0x02}, // '('
    {0x08,0x04,0x02,0x02,0x02,0x04,0x08}, // ')'
    {0x00,0x0A,0x04,0x1F,0x04,0x0A,0x00}, // '*'
    {0x00,0x04,0x04,0x1F,0x04,0x04,0x00}, // '+'
    {0x00,0x00,0x00,0x00,0x00,0x04,0x08}, // ','
    {0x00,0x00,0x00,0x1F,0x00,0x00,0x00}, // '-'
    {0x00,0x00,0x00,0x00,0x00,0x00,0x04}, // '.'
    {0x01,0x02,0x02,0x04,0x08,0x08,0x10}, // '/'
    {0x0E,0x11,0x13,0x15,0x19,0x11,0x0E}, // '0'
    {0x04,0x0C,0x04,0x04,0x04,0x04,0x0E}, // '1'
    {0x0E,0x11,0x01,0x02,0x04,0x08,0x1F}, // '2'
    {0x1F,0x02,0x04,0x02,0x01,0x11,0x0E}, // '3'
    {0x02,0x06,0x0A,0x12,0x1F,0x02,0x02}, // '4'
    {0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E}, // '5'
    {0x06,0x08,0x10,0x1E,0x11,0x11,0x0E}, // '6'
    {0x1F,0x01,0x02,0x04,0x08,0x08,0x08}, // '7'
    {0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E}, // '8'
    {0x0E,0x11,0x11,0x0F,0x01,0x02,0x0C}, // '9'
    {0x00,0x04,0x00,0x00,0x00,0x04,0x00}, // ':'
    {0x00,0x04,0x00,0x00,0x00,0x04,0x08}, // ';'
    {0x02,0x04,0x08,0x10,0x08,0x04,0x02}, // '<'
    {0x00,0x00,0x1F,0x00,0x1F,0x00,0x00}, // '='
    {0x08,0x04,0x02,0x01,0x02,0x04,0x08}, // '>'
    {0x0E,0x11,0x01,0x02,0x04,0x00,0x04}, // '?'
    {0x0E,0x11,0x17,0x15,0x17,0x10,0x0E}, // '@'
    {0x0E,0x11,0x11,0x1F,0x11,0x11,0x11}, // 'A'
    {0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E}, // 'B'
    {0x0E,0x11,0x10,0x10,0x10,0x11,0x0E}, // 'C'
    {0x1C,0x12,0x11,0x11,0x11,0x12,0x1C}, // 'D'
    {0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F}, // 'E'
    {0x1F,0x10,0x10,0x1E,0x10,0x10,0x10}, // 'F'
    {0x0E,0x11,0x10,0x17,0x11,0x11,0x0F}, // 'G'
    {0x11,0x11,0x11,0x1F,0x11,0x11,0x11}, // 'H'
    {0x0E,0x04,0x04,0x04,0x04,0x04,0x0E}, // 'I'
    {0x07,0x02,0x02,0x02,0x02,0x12,0x0C}, // 'J'
    {0x11,0x12,0x14,0x18,0x14,0x12,0x11}, // 'K'
    {0x10,0x10,0x10,0x10,0x10,0x10,0x1F}, // 'L'
    {0x11,0x1B,0x15,0x15,0x11,0x11,0x11}, // 'M'
    {0x11,0x19,0x15,0x13,0x11,0x11,0x11}, // 'N'
    {0x0E,0x11,0x11,0x11,0x11,0x11,0x0E}, // 'O'
    {0x1E,0x11,0x11,0x1E,0x10,0x10,0x10}, // 'P'
    {0x0E,0x11,0x11,0x11,0x15,0x12,0x0D}, // 'Q'
    {0x1E,0x11,0x11,0x1E,0x14,0x12,0x11}, // 'R'
    {0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E}, // 'S'
    {0x1F,0x04,0x04,0x04,0x04,0x04,0x04}, // 'T'
    {0x11,0x11,0x11,0x11,0x11,0x11,0x0E}, // 'U'
    {0x11,0x11,0x11,0x11,0x11,0x0A,0x04}, // 'V'
    {0x11,0x11,0x11,0x15,0x15,0x1B,0x11}, // 'W'
    {0x11,0x11,0x0A,0x04,0x0A,0x11,0x11}, // 'X'
    {0x11,0x11,0x0A,0x04,0x04,0x04,0x04}, // 'Y'
    {0x1F,0x01,0x02,0x04,0x08,0x10,0x1F}, // 'Z'
    {0x0E,0x08,0x08,0x08,0x08,0x08,0x0E}, // '['
    {0x10,0x08,0x08,0x04,0x02,0x02,0x01}, // '\'
    {0x0E,0x02,0x02,0x02,0x02,0x02,0x0E}, // ']'
    {0x04,0x0A,0x11,0x00,0x00,0x00,0x00}, // '^'
    {0x00,0x00,0x00,0x00,0x00,0x00,0x1F}, // '_'
    {0x08,0x04,0x00,0x00,0x00,0x00,0x00}, // '`'
    {0x00,0x00,0x0E,0x01,0x0F,0x11,0x0F}, // 'a'
    {0x10,0x10,0x1E,0x11,0x11,0x11,0x1E}, // 'b'
    {0x00,0x00,0x0E,0x10,0x10,0x11,0x0E}, // 'c'
    {0x01,0x01,0x0F,0x11,0x11,0x11,0x0F}, // 'd'
    {0x00,0x00,0x0E,0x11,0x1F,0x10,0x0E}, // 'e'
    {0x06,0x08,0x1E,0x08,0x08,0x08,0x08}, // 'f'
    {0x00,0x00,0x0F,0x11,0x0F,0x01,0x0E}, // 'g'
    {0x10,0x10,0x1E,0x11,0x11,0x11,0x11}, // 'h'
    {0x04,0x00,0x0C,0x04,0x04,0x04,0x0E}, // 'i'
    {0x02,0x00,0x06,0x02,0x02,0x12,0x0C}, // 'j'
    {0x10,0x10,0x12,0x14,0x18,0x14,0x12}, // 'k'
    {0x0C,0x04,0x04,0x04,0x04,0x04,0x0E}, // 'l'
    {0x00,0x00,0x1A,0x15,0x15,0x11,0x11}, // 'm'
    {0x00,0x00,0x1E,0x11,0x11,0x11,0x11}, // 'n'
    {0x00,0x00,0x0E,0x11,0x11,0x11,0x0E}, // 'o'
    {0x00,0x00,0x1E,0x11,0x1E,0x10,0x10}, // 'p'
    {0x00,0x00,0x0F,0x11,0x0F,0x01,0x01}, // 'q'
    {0x00,0x00,0x16,0x19,0x10,0x10,0x10}, // 'r'
    {0x00,0x00,0x0F,0x10,0x0E,0x01,0x1E}, // 's'
    {0x08,0x08,0x1E,0x08,0x08,0x09,0x06}, // 't'
    {0x00,0x00,0x11,0x11,0x11,0x13,0x0D}, // 'u'
    {0x00,0x00,0x11,0x11,0x11,0x0A,0x04}, // 'v'
    {0x00,0x00,0x11,0x11,0x15,0x15,0x0A}, // 'w'
    {0x00,0x00,0x11,0x0A,0x04,0x0A,0x11}, // 'x'
    {0x00,0x00,0x11,0x11,0x0F,0x01,0x0E}, // 'y'
    {0x00,0x00,0x1F,0x02,0x04,0x08,0x1F}, // 'z'
    {0x02,0x04,0x04,0x08,0x04,0x04,0x02}, // '{'
    {0x04,0x04,0x04,0x04,0x04,0x04,0x04}, // '|'
    {0x08,0x04,0x04,0x02,0x04,0x04,0x08}, // '}'
    {0x00,0x08,0x15,0x02,0x00,0x00,0x00}, // '~'
};

void hle_os_init_font(PpcContext& ctx, Memory& mem) {
    // BOOL OSInitFont(OSFontHeader* fontData)
    const uint32_t hdr = ctx.r[3];
    if (hdr != 0u) {
        constexpr uint32_t kCols = 16u;
        constexpr uint32_t kRows = 8u;
        constexpr uint32_t kCellW = 16u;
        constexpr uint32_t kCellH = 24u;
        constexpr uint32_t kSheetW = kCols * kCellW; // 256
        constexpr uint32_t kSheetH = kRows * kCellH; // 192
        constexpr uint32_t kSheetBytes = (kSheetW * kSheetH) / 2u; // 0x6000 (I4)
        constexpr uint32_t kWidthOff = 0x40u;
        constexpr uint32_t kSheetOff = 0x200u;

        if (!mem.zero_bytes(hdr, kSheetOff + kSheetBytes)) {
            ctx.r[3] = 0u;
            return;
        }
        mem.write16(hdr + 0x00u, 0u);          // fontType = OS_FONT_ENCODE_ANSI
        mem.write16(hdr + 0x02u, 0x20u);       // firstChar
        mem.write16(hdr + 0x04u, 0x7Eu);       // lastChar
        mem.write16(hdr + 0x06u, 0x3Fu);       // invalChar ('?')
        mem.write16(hdr + 0x08u, 18u);         // ascent
        mem.write16(hdr + 0x0Au, 6u);          // descent
        mem.write16(hdr + 0x0Cu, 12u);         // width
        mem.write16(hdr + 0x0Eu, 24u);         // leading
        mem.write16(hdr + 0x10u, kCellW);      // cellWidth
        mem.write16(hdr + 0x12u, kCellH);      // cellHeight
        mem.write32(hdr + 0x14u, kSheetBytes); // sheetSize
        mem.write16(hdr + 0x18u, 0u);          // sheetFormat (GX_TF_I4)
        mem.write16(hdr + 0x1Au, kCols);       // sheetColumn
        mem.write16(hdr + 0x1Cu, kRows);       // sheetRow
        mem.write16(hdr + 0x1Eu, kSheetW);     // sheetWidth
        mem.write16(hdr + 0x20u, kSheetH);     // sheetHeight
        mem.write16(hdr + 0x22u, kWidthOff);   // widthTable offset
        mem.write32(hdr + 0x24u, kSheetOff);   // sheetImage offset
        mem.write32(hdr + 0x28u, kSheetBytes); // sheetFullSize

        // Populate character width table (12px proportional width)
        for (uint32_t c = 0; c < 95u; ++c) {
            mem.write8(hdr + kWidthOff + c, (c == 0u) ? 8u : 12u);
        }

        // Rasterize 5x7 glyphs scaled 2x into GX_TF_I4 (8x8 tiled) sheet
        std::vector<uint8_t> linear(kSheetW * kSheetH, 0u);
        for (uint32_t idx = 0; idx < 95u; ++idx) {
            const uint32_t cx = (idx % kCols) * kCellW;
            const uint32_t cy = (idx / kCols) * kCellH;
            for (uint32_t r = 0; r < 7u; ++r) {
                const uint8_t bits = kAscii5x7[idx][r];
                for (uint32_t b = 0; b < 5u; ++b) {
                    if (bits & (0x10u >> b)) {
                        for (uint32_t dy = 0; dy < 2u; ++dy) {
                            for (uint32_t dx = 0; dx < 2u; ++dx) {
                                const uint32_t px = cx + 2u + b * 2u + dx;
                                const uint32_t py = cy + 4u + r * 2u + dy;
                                if (px < kSheetW && py < kSheetH) {
                                    linear[py * kSheetW + px] = 0xFu;
                                }
                            }
                        }
                    }
                }
            }
        }
        // Swizzle into 8x8 I4 tiles at hdr + kSheetOff
        uint32_t out_off = hdr + kSheetOff;
        for (uint32_t by = 0; by < kSheetH; by += 8u) {
            for (uint32_t bx = 0; bx < kSheetW; bx += 8u) {
                for (uint32_t y = 0; y < 8u; ++y) {
                    for (uint32_t x = 0; x < 8u; x += 2u) {
                        const uint8_t p0 = linear[(by + y) * kSheetW + (bx + x)];
                        const uint8_t p1 = linear[(by + y) * kSheetW + (bx + x + 1u)];
                        mem.write8(out_off++, static_cast<uint8_t>((p0 << 4u) | p1));
                    }
                }
            }
        }

        // Set RVL SDK OSFont globals so OSGetFontTexture / RomFont resolve the sheet!
        mem.write16(ctx.r[13] - 29160u, 0u);          // FontEncode = ANSI
        mem.write32(ctx.r[13] - 26216u, 0x802536B8u); // Default char map fn
        mem.write32(ctx.r[13] - 26204u, hdr);         // FontDataANSI
        mem.write32(ctx.r[13] - 26208u, hdr);         // FontDataSJIS
    }
    std::printf("[HLE] OSInitFont(hdr=0x%08X) -> TRUE (256x192 I4 ASCII font)\n", hdr);
    ctx.r[3] = 1u;
}

void ensure_scheduler(Memory& mem) {
    auto& st = RuntimeState::instance();
    if (!st.threads) {
        st.threads = std::make_unique<OsThreadScheduler>();
        const uint32_t main_t = mem.read32(0x800000E4u);
        g_session.main_thread_addr = main_t ? main_t : 0x8054E458u;
        st.threads->init(mem, g_session.main_thread_addr);
    }
}

void hle_os_create_thread(PpcContext& ctx, Memory& mem) {
    ensure_scheduler(mem);
    const uint32_t thread = ctx.r[3];
    const uint32_t func = ctx.r[4];
    const uint32_t param = ctx.r[5];
    const uint32_t stack = ctx.r[6];
    const uint32_t stack_sz = ctx.r[7];
    const int32_t prio = static_cast<int32_t>(ctx.r[8]);
    const uint16_t attr = static_cast<uint16_t>(ctx.r[9]);
    const bool ok = RuntimeState::instance().threads->create_thread(thread, func, param, stack, stack_sz, prio, attr);
    ctx.r[3] = ok ? 1u : 0u;
}

void hle_os_resume_thread(PpcContext& ctx, Memory& mem) {
    ensure_scheduler(mem);
    ctx.r[3] = static_cast<uint32_t>(RuntimeState::instance().threads->resume_thread(ctx.r[3]));
}

void hle_os_suspend_thread(PpcContext& ctx, Memory& mem) {
    ensure_scheduler(mem);
    ctx.r[3] = static_cast<uint32_t>(RuntimeState::instance().threads->suspend_thread(ctx.r[3]));
}

void hle_os_sleep_thread(PpcContext& ctx, Memory& mem) {
    ensure_scheduler(mem);
    RuntimeState::instance().threads->sleep_thread(ctx.r[3]);
}

void hle_os_wakeup_thread(PpcContext& ctx, Memory& mem) {
    ensure_scheduler(mem);
    RuntimeState::instance().threads->wakeup_thread(ctx.r[3]);
}

void hle_os_yield_thread(PpcContext&, Memory& mem) {
    ensure_scheduler(mem);
    RuntimeState::instance().threads->yield_thread();
}

void hle_os_set_thread_priority(PpcContext& ctx, Memory& mem) {
    ensure_scheduler(mem);
    ctx.r[3] = RuntimeState::instance().threads->set_priority(ctx.r[3], static_cast<int32_t>(ctx.r[4])) ? 1u : 0u;
}

void hle_os_exit_thread(PpcContext& ctx, Memory& mem) {
    ensure_scheduler(mem);
    RuntimeState::instance().threads->exit_thread(ctx.r[3]);
}

void hle_os_cancel_thread(PpcContext& ctx, Memory& mem) {
    ensure_scheduler(mem);
    RuntimeState::instance().threads->cancel_thread(ctx.r[3]);
}

void hle_os_join_thread(PpcContext& ctx, Memory& mem) {
    ensure_scheduler(mem);
    uint32_t val = 0;
    const bool ok = RuntimeState::instance().threads->join_thread(ctx.r[3], &val);
    if (ok && ctx.r[4] != 0u) {
        mem.write32(ctx.r[4], val);
    }
    ctx.r[3] = ok ? 1u : 0u;
}

void hle_ax_out_init_dsp(PpcContext&, Memory&) {
    std::printf("[HLE] __AXOutInitDSP() (AX audio ready)\n");
}

void hle_sc_init(PpcContext&, Memory&) {
    std::printf("[HLE] SCInit()\n");
}

void hle_sc_get_aspect_ratio(PpcContext& ctx, Memory&) {
    ctx.r[3] = RuntimeState::instance().config.renderer.widescreen ? 1u : 0u; // 0=4:3, 1=16:9
}

void hle_sc_get_language(PpcContext& ctx, Memory&) {
    ctx.r[3] = 0u; // SC_LANG_JAPANESE (R7CJ01 native region)
}

void hle_sc_get_progressive_mode(PpcContext& ctx, Memory&) {
    ctx.r[3] = 1u; // SC_PROGRESSIVE (480p)
}

void hle_sc_get_sound_mode(PpcContext& ctx, Memory&) {
    ctx.r[3] = 1u; // SC_SOUND_MODE_STEREO
}

void hle_wpad_init(PpcContext&, Memory&) {
    std::printf("[HLE] WPADInit()\n");
}

void hle_kpad_init(PpcContext&, Memory&) {
    std::printf("[HLE] KPADInit()\n");
}

void hle_wpad_get_status(PpcContext& ctx, Memory&) {
    ctx.r[3] = 3u; // WPAD_STATE_SETUP
}

void hle_wpad_set_connect_callback(PpcContext& ctx, Memory& mem) {
    // WPADConnectCallback WPADSetConnectCallback(s32 chan, WPADConnectCallback cb)
    const uint32_t chan = ctx.r[3];
    const uint32_t cb = ctx.r[4];
    uint32_t prev = 0u;
    if (chan < 4u) {
        prev = g_session.wpad_connect_cbs[chan];
        g_session.wpad_connect_cbs[chan] = cb;
        if (chan == 0u && cb != 0u) {
            std::printf("[HLE] WPADSetConnectCallback(chan=0, cb=0x%08X) -> firing connect\n", cb);
            const uint32_t saved_lr = ctx.lr;
            ctx.r[3] = 0u;
            ctx.r[4] = 0u; // WPAD_ERR_NONE (connected)
            DispatchTable::global().call(ctx, mem, cb);
            ctx.lr = saved_lr;
        }
    }
    ctx.r[3] = prev;
}

void hle_wpad_control_speaker(PpcContext& ctx, Memory& mem) {
    // s32 WPADControlSpeaker(s32 chan, u32 command, WPADCallback cb)
    const uint32_t chan = ctx.r[3];
    const uint32_t cb = ctx.r[5];
    if (cb != 0u) {
        const uint32_t saved_lr = ctx.lr;
        ctx.r[3] = chan;
        ctx.r[4] = 0u; // WPAD_ERR_NONE
        DispatchTable::global().call(ctx, mem, cb);
        ctx.lr = saved_lr;
    }
    ctx.r[3] = 0u; // WPAD_ERR_NONE
}

void hle_remote_speaker_setup(PpcContext& ctx, Memory& mem) {
    // bool nw4r::snd::detail::RemoteSpeaker::Setup(RemoteSpeakerCallback cb)
    const uint32_t self = ctx.r[3];
    const uint32_t cb = ctx.r[4];
    const uint32_t chan = mem.read32(self + 52u);
    mem.write8(self + 0u, 1u);   // mInitFlag = true
    mem.write8(self + 1u, 1u);   // mPlayFlag = true
    mem.write8(self + 2u, 1u);   // mSetupFlag = true
    mem.write8(self + 4u, 0u);   // mFirstEncodeFlag = false
    mem.write8(self + 5u, 0u);   // mForceResumeFlag = false
    mem.write32(self + 8u, 4u);  // mState = STATE_ENABLE (4)
    mem.write32(self + 12u, 0u); // mSetupCommand = 0
    mem.write32(self + 16u, 0u); // mPlayCommand = 0
    mem.write32(self + 56u, 0u); // mSetupCallback = nullptr
    if (cb != 0u) {
        const uint32_t saved_lr = ctx.lr;
        ctx.r[3] = chan;
        ctx.r[4] = 0u; // WPAD_ERR_NONE
        DispatchTable::global().call(ctx, mem, cb);
        ctx.lr = saved_lr;
    }
    ctx.r[3] = 1u; // true
}

void hle_wpad_probe(PpcContext& ctx, Memory& mem) {
    // s32 WPADProbe(s32 chan, u32* devType)
    const int32_t chan = static_cast<int32_t>(ctx.r[3]);
    const uint32_t dev_type_ptr = ctx.r[4];
    if (chan == 0) {
        if (dev_type_ptr != 0u) {
            mem.write32(dev_type_ptr, 1u); // WPAD_DEV_FREESTYLE (Wiimote + Nunchuk)
        }
        ctx.r[3] = 0u; // WPAD_ERR_NONE
    } else {
        if (dev_type_ptr != 0u) {
            mem.write32(dev_type_ptr, 253u); // WPAD_DEV_NOT_FOUND
        }
        ctx.r[3] = static_cast<uint32_t>(-1); // WPAD_ERR_NO_CONTROLLER
    }
}

void hle_kpad_read(PpcContext& ctx, Memory& mem) {
    // s32 KPADRead(s32 chan, KPADStatus* bufs, u32 length)
    const int32_t chan = static_cast<int32_t>(ctx.r[3]);
    const uint32_t buf = ctx.r[4];
    const uint32_t len = ctx.r[5];
    if (buf == 0u || len == 0u) {
        ctx.r[3] = 0u;
        return;
    }
    if (chan != 0) {
        mem.zero_bytes(buf, 0x84u);
        mem.write8(buf + 0x5Cu, 253u); // WPAD_DEV_NOT_FOUND
        mem.write8(buf + 0x5Du, static_cast<uint8_t>(-1)); // WPAD_ERR_NO_CONTROLLER
        ctx.r[3] = 0u;
        return;
    }

    if (!g_session.kpad_logged) {
        g_session.kpad_logged = true;
        std::printf("[HLE] First KPADRead(chan=%d, buf=0x%08X, len=%u)\n", chan, buf, len);
    }
    auto& st = RuntimeState::instance();
    InputState in = st.renderer ? st.renderer->poll_input() : InputState{};
    if (st.config.auto_press_a) {
        if (st.frame_count >= 460u && st.frame_count < 640u) {
            // Aim IR pointer at the left "New Game" TV knob on the title screen
            in.ir_x = -0.30f;
            in.ir_y = 0.62f;
            in.ir_valid = true;
        } else if (st.frame_count >= 640u && st.frame_count < 900u) {
            // Aim IR pointer at Save Slot 1 on the Save Select screen
            in.ir_x = 0.0f;
            in.ir_y = -0.35f;
            in.ir_valid = true;
        }
        if (st.frame_count >= 180u && ((st.frame_count % 30u) < 4u)) {
            in.buttons |= 0x0800u; // Pulse A button periodically in headless auto-test mode
        }
    }

    const uint32_t hold = in.buttons;
    g_session.last_input = in;
    const uint32_t trig = hold & ~g_session.kpad_prev_buttons;
    const uint32_t release = ~hold & g_session.kpad_prev_buttons;
    g_session.kpad_prev_buttons = hold;

    mem.zero_bytes(buf, 0x84u);
    mem.write32(buf + 0x00u, hold);
    mem.write32(buf + 0x04u, trig);
    mem.write32(buf + 0x08u, release);
    // Accelerometer (rest = 0, -1, 0; shake spikes to 3.5g)
    mem.write_f32(buf + 0x0Cu, in.shake ? 2.5f : 0.0f);
    mem.write_f32(buf + 0x10u, in.shake ? -3.0f : -1.0f);
    mem.write_f32(buf + 0x14u, 0.0f);
    mem.write_f32(buf + 0x18u, in.shake ? 3.5f : 1.0f);
    mem.write_f32(buf + 0x1Cu, in.shake ? 2.5f : 0.0f);
    // IR pointer
    mem.write_f32(buf + 0x20u, in.ir_x);
    mem.write_f32(buf + 0x24u, in.ir_y);
    // Horizon (level)
    mem.write_f32(buf + 0x34u, 1.0f);
    mem.write_f32(buf + 0x38u, 0.0f);
    // Distance
    mem.write_f32(buf + 0x48u, 2.0f);
    // Vertical acc
    mem.write_f32(buf + 0x54u, 0.0f);
    mem.write_f32(buf + 0x58u, -1.0f);
    // Device metadata
    mem.write8(buf + 0x5Cu, 1u); // WPAD_DEV_FREESTYLE (Nunchuk attached)
    mem.write8(buf + 0x5Du, 0u); // WPAD_ERR_NONE
    mem.write8(buf + 0x5Eu, in.ir_valid ? 2u : 0u); // 2 IR dots valid
    mem.write8(buf + 0x5Fu, 3u); // WPAD_FMT_FREESTYLE_ACC_DPD
    // Nunchuk stick & acc
    mem.write_f32(buf + 0x60u, in.stick_x);
    mem.write_f32(buf + 0x64u, in.stick_y);
    mem.write_f32(buf + 0x68u, 0.0f);
    mem.write_f32(buf + 0x6Cu, -1.0f);
    mem.write_f32(buf + 0x70u, 0.0f);
    mem.write_f32(buf + 0x74u, 1.0f);
    mem.write_f32(buf + 0x78u, 0.0f);

    ctx.r[3] = 1u; // 1 sample returned
}

void hle_kpad_get_unified_wpad_status(PpcContext& ctx, Memory& mem) {
    // void KPADGetUnifiedWpadStatus(s32 chan, KPADUnifiedWpadStatus* uwpad, u32 count)
    // EGG::CoreController reads raw Nunchuk fsStickX/fsStickY (+0x30/+0x31) from this buffer
    // and overwrites KPADStatus.ex_status.fs.stick with its own clamped vector.
    const int32_t chan = static_cast<int32_t>(ctx.r[3]);
    const uint32_t uwpad = ctx.r[4];
    const uint32_t count = std::min<uint32_t>(ctx.r[5], 16u);
    if (uwpad == 0u || count == 0u) {
        return;
    }
    const uint32_t total_bytes = count * 0x38u;
    if (!mem.translate_range(uwpad, total_bytes)) {
        return;
    }
    mem.zero_bytes(uwpad, total_bytes);

    const InputState& in = g_session.last_input;
    const int8_t sx = static_cast<int8_t>(std::clamp<long>(
        std::lround(std::clamp(in.stick_x, -1.0f, 1.0f) * 100.0f), -127L, 127L));
    const int8_t sy = static_cast<int8_t>(std::clamp<long>(
        std::lround(std::clamp(in.stick_y, -1.0f, 1.0f) * 100.0f), -127L, 127L));
    const uint16_t btns = static_cast<uint16_t>(in.buttons & 0xFFFFu);
    const uint16_t acc_x = static_cast<uint16_t>(static_cast<int16_t>(in.shake ? 250 : 0));
    const uint16_t acc_y = static_cast<uint16_t>(static_cast<int16_t>(in.shake ? -300 : -100));
    const uint16_t fs_acc_y = static_cast<uint16_t>(static_cast<int16_t>(-100));

    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t base = uwpad + i * 0x38u;
        if (chan == 0) {
            mem.write16(base + 0x00u, btns);
            mem.write16(base + 0x02u, acc_x);
            mem.write16(base + 0x04u, acc_y);
            mem.write8(base + 0x28u, 1u); // WPAD_DEV_FREESTYLE
            mem.write8(base + 0x29u, 0u); // WPAD_ERR_NONE
            mem.write16(base + 0x2Cu, fs_acc_y);
            mem.write8(base + 0x30u, static_cast<uint8_t>(sx)); // fsStickX
            mem.write8(base + 0x31u, static_cast<uint8_t>(sy)); // fsStickY
            mem.write8(base + 0x34u, 3u); // WPAD_FMT_FREESTYLE_ACC_DPD
        } else {
            mem.write8(base + 0x28u, 253u); // WPAD_DEV_NOT_FOUND
            mem.write8(base + 0x29u, static_cast<uint8_t>(-1)); // WPAD_ERR_NO_CONTROLLER
        }
    }
}

void hle_write_uart_n(PpcContext& ctx, Memory& mem) {
    const uint32_t buf = ctx.r[3];
    const uint32_t n = std::min<uint32_t>(ctx.r[4], 4096u);
    std::string msg;
    msg.reserve(n);
    for (uint32_t i = 0; i < n; ++i) {
        const char ch = static_cast<char>(mem.read8(buf + i));
        msg.push_back(ch == '\r' ? '\n' : ch);
    }
    std::printf("[OSReport] %s", msg.c_str());
    std::fflush(stdout);
    ctx.r[3] = 0u; // kUARTNoError
}

void hle_ios_open(PpcContext& ctx, Memory& mem) {
    const std::string path = read_guest_cstring(mem, ctx.r[3]);
    std::printf("[HLE] IOS_Open('%s', mode=%u) -> fd=1\n", path.c_str(), ctx.r[4]);
    ctx.r[3] = 1u;
}

void hle_os_exit(PpcContext& ctx, Memory&) {
    const int code = static_cast<int>(static_cast<int32_t>(ctx.r[3]));
    std::printf("[HLE] exit(%d)\n", code);
    RuntimeState::instance().shutdown();
    std::fflush(stdout);
    std::fflush(stderr);
    std::_Exit(code);
}

void sdk_trace_callback(uint32_t addr, const PpcContext& ctx) {
    if (g_session.trace_seen.insert(addr).second) {
        std::printf("[TRACE f=%u] 0x%08X (LR=0x%08X r3=0x%08X r4=0x%08X)\n",
                    RuntimeState::instance().frame_count, addr, ctx.lr, ctx.r[3], ctx.r[4]);
    }
}

} // namespace

void RuntimeState::shutdown() {
    if (threads) {
        threads->shutdown();
    }
    if (audio) {
        audio->shutdown();
    }
    if (renderer) {
        renderer->shutdown();
    }
    shutdown_nand();
}

RuntimeState& RuntimeState::instance() noexcept {
    static RuntimeState s;
    return s;
}

std::string read_guest_cstring(const Memory& mem, uint32_t addr, size_t max_len) {
    std::string out;
    if (addr == 0u) {
        return out;
    }
    for (size_t i = 0; i < max_len; ++i) {
        const uint8_t ch = mem.read8(addr + static_cast<uint32_t>(i));
        if (ch == 0u) {
            break;
        }
        out.push_back(static_cast<char>(ch));
    }
    return out;
}

void install_r7cj01_hooks(DispatchTable& table, Memory& mem, const WiiBootImage& boot, const RuntimeConfig& cfg) {
    auto& st = RuntimeState::instance();
    st.shutdown();
    g_session = HleSession{};
    st.threads.reset();
    st.boot = boot;
    st.config = cfg;
    st.frame_count = 0;
    st.retrace_count = 0;
    st.interrupts_enabled = true;
    st.stop_requested = false;
    st.boot_time_ns = steady_now_ns();

    // Verified R7CJ01 RVL SDK hooks
    table.register_hle(0x8024ADD8u, &hle_noop_ret0);            // EXIInit
    table.register_hle(0x8024C298u, &hle_noop_ret0);            // SIInit
    table.register_hle(0x8024D1B8u, &hle_noop_ret0);            // DBInit
    table.register_hle(0x8024D6B8u, &hle_noop_ret0);            // __OSInitSTM / PlayTime
    table.register_hle(0x8024F448u, &hle_noop_ret0);            // __OSInitAudioSystem (DSP boot poll)
    table.register_hle(0x80250598u, &hle_os_panic);             // OSPanic
    table.register_hle(0x80253E6Cu, &hle_os_init_font);         // OSInitFont
    table.register_hle(0x802541ACu, &hle_os_disable_interrupts);// OSDisableInterrupts
    table.register_hle(0x802541D4u, &hle_os_restore_interrupts);// OSRestoreInterrupts
    table.register_hle(0x80257D88u, &hle_noop_ret0);            // SelectThread
    table.register_hle(0x80257FB0u, &hle_noop_ret0);            // __OSReschedule
    table.register_hle(0x80257FC8u, &hle_os_yield_thread);      // OSYieldThread
    table.register_hle(0x80258004u, &hle_os_create_thread);     // OSCreateThread
    table.register_hle(0x80258270u, &hle_os_exit_thread);       // OSExitThread
    table.register_hle(0x80258354u, &hle_os_cancel_thread);     // OSCancelThread
    table.register_hle(0x8025852Cu, &hle_os_join_thread);       // OSJoinThread
    table.register_hle(0x8025866Cu, &hle_os_resume_thread);     // OSResumeThread
    table.register_hle(0x80258904u, &hle_os_suspend_thread);    // OSSuspendThread
    table.register_hle(0x80258A98u, &hle_os_sleep_thread);      // OSSleepThread
    table.register_hle(0x80258B84u, &hle_os_wakeup_thread);     // OSWakeupThread
    table.register_hle(0x80258C78u, &hle_os_set_thread_priority);// OSSetThreadPriority
    table.register_hle(0x80258D6Cu, &hle_os_get_time);          // OSGetTime
    table.register_hle(0x80258D84u, &hle_os_get_tick);          // OSGetTick
    table.register_hle(0x802593C8u, &hle_noop_ret0);            // IPCCltInit
    table.register_hle(0x8025957Cu, &hle_noop_ret1);            // __OSInitSTM
    table.register_hle(0x8025A35Cu, &hle_noop_ret0);            // __OSInitNet / NWC24
    table.register_hle(0x8025B208u, &hle_noop_ret0);            // __OSInitPlayTime (ES ticket check)
    table.register_hle(0x80262514u, &hle_noop_ret1);            // DVDReadDiskID / DVDInit check
    table.register_hle(0x802640D8u, &hle_noop_ret1);            // DVDLowWaitCoverClose / disc check
    table.register_hle(0x8027EF0Cu, &hle_ios_open);             // IOS_Open
    table.register_hle(0x8027F76Cu, &hle_noop_ret0);            // IOS_IoctlAsync
    table.register_hle(0x8027F8A4u, &hle_noop_ret0);            // IOS_Ioctl
    table.register_hle(0x8027FBF4u, &hle_noop_ret0);            // IOS_Ioctlv
    table.register_hle(0x80283B44u, &hle_noop_ret0);            // SCCheckStatus -> SC_STATUS_OK (0)
    table.register_hle(0x8025C188u, &hle_os_exit);              // exit
    table.register_hle(0x8025E2B0u, &hle_dvd_read_async_prio);  // DVDReadAsyncPrio
    table.register_hle(0x8025E398u, &hle_dvd_read_prio);        // DVDReadPrio
    table.register_hle(0x8038EB38u, &hle_file_loader_poll);     // FileLoader::PollStatus (sync spin-wait DMA completion)
    table.register_hle(0x80267A48u, &hle_vi_wait_for_retrace);  // VIWaitForRetrace
    table.register_hle(0x8026AD8Cu, &hle_noop_ret0);            // __VIInitAVE (I2C TV encoder bit-bang)
    table.register_hle(0x80268B80u, &hle_vi_set_black);         // VISetBlack
    table.register_hle(0x80268BF8u, &hle_vi_get_retrace_count); // VIGetRetraceCount
    table.register_hle(0x8026CDC8u, &hle_noop_ret0);            // AI/AX DSP audio init poll
    table.register_hle(0x8026EBD8u, &hle_ax_out_init_dsp);      // __AXOutInitDSP (skip DSP microcode boot wait)
    table.register_hle(0x8027246Cu, &hle_dsp_init);             // DSPInit
    table.register_hle(0x802725E4u, &hle_noop_ret0);            // DSPAssertTask
    table.register_hle(0x80272CC8u, &hle_noop_ret0);            // __DSP_boot_task (skip physical DSP ucode boot)
    table.register_hle(0x8027CE60u, &hle_write_uart_n);         // WriteUARTN (OSReport/OSPanic console!)
    install_nand_hooks(table, cfg.nand_dir.empty() ? "saves/R7CJ01" : cfg.nand_dir); // Host-filesystem NAND save persistence
    table.register_hle(0x80283C60u, &hle_sc_init);                 // SCInit
    table.register_hle(0x80285408u, &hle_sc_get_aspect_ratio);     // SCGetAspectRatio
    table.register_hle(0x802854DCu, &hle_sc_get_language);         // SCGetLanguage
    table.register_hle(0x80285548u, &hle_sc_get_progressive_mode); // SCGetProgressiveMode
    table.register_hle(0x802855F0u, &hle_sc_get_sound_mode);       // SCGetSoundMode
    table.register_hle(0x802B6050u, &hle_wpad_init);            // WPADInit internal
    table.register_hle(0x802B6260u, &hle_wpad_init);            // WPADInit (skips Broadcom BT WUDInit)
    table.register_hle(0x802B759Cu, &hle_wpad_probe);                // WPADProbe
    table.register_hle(0x802B7690u, &hle_wpad_set_connect_callback); // WPADSetConnectCallback
    table.register_hle(0x802B7BD0u, &hle_wpad_get_status);           // WPADGetStatus
    table.register_hle(0x802B843Cu, &hle_wpad_control_speaker); // WPADControlSpeaker
    table.register_hle(0x802C950Cu, &hle_kpad_read);            // KPADRead
    table.register_hle(0x802C9C38u, &hle_kpad_init);            // KPADInit
    table.register_hle(0x802CA320u, &hle_kpad_get_unified_wpad_status); // KPADGetUnifiedWpadStatus
    table.register_hle(0x8036AD0Cu, &hle_remote_speaker_setup); // nw4r::snd::detail::RemoteSpeaker::Setup

    if (cfg.trace_calls) {
        table.set_trace_callback(&sdk_trace_callback);
    }

    mem.set_mmio_handlers(
        [](uint32_t addr, uint32_t size) -> uint32_t {
            if (RuntimeState::instance().config.trace_mmio) {
                if (g_session.mmio_read_logged.insert(addr).second) {
                    std::printf("[MMIO-R] addr=0x%08X size=%u\n", addr, size);
                }
            }
            if (addr == 0xCC00202Cu) {
                return static_cast<uint32_t>((current_wii_ticks() >> 8u) & 0x1FFu);
            }
            if (addr == 0xCC00500Au) {
                return 0x0000u;
            }
            // Expose AI/DSP DMA registers (0xCC005030..0xCC00503E); DSP mailbox (0xCC005000) returns 0 (ready)
            if (addr >= 0xCC005030u && addr < 0xCC005040u) {
                const uint32_t idx = (addr - 0xCC005000u) >> 1u;
                if (size == 4u && idx + 1u < 32u) {
                    return (static_cast<uint32_t>(g_session.dsp_mmio[idx]) << 16u) |
                           static_cast<uint32_t>(g_session.dsp_mmio[idx + 1u]);
                }
                return g_session.dsp_mmio[idx];
            }
            return 0u;
        },
        [](uint32_t addr, uint32_t size, uint64_t val) {
            if (addr >= 0xCC005000u && addr < 0xCC005040u) {
                const uint32_t idx = (addr - 0xCC005000u) >> 1u;
                if (size == 4u && idx + 1u < 32u) {
                    g_session.dsp_mmio[idx] = static_cast<uint16_t>((val >> 16u) & 0xFFFFu);
                    g_session.dsp_mmio[idx + 1u] = static_cast<uint16_t>(val & 0xFFFFu);
                } else {
                    g_session.dsp_mmio[idx] = static_cast<uint16_t>(val & 0xFFFFu);
                }
            }
            if (RuntimeState::instance().config.trace_mmio) {
                if (g_session.mmio_write_logged.insert(addr).second) {
                    std::printf("[MMIO-W] addr=0x%08X size=%u val=0x%llX\n",
                                addr, size, static_cast<unsigned long long>(val));
                }
            }
        });

    st.gx = std::make_unique<gx::GxFifoProcessor>(mem);
    st.renderer = std::make_unique<GxRenderer>();
    st.audio = std::make_unique<AudioEngine>();
    std::string aerr;
    if (!st.audio->init(cfg.renderer.headless, aerr)) {
        std::fprintf(stderr, "[HLE] Warning: audio init failed (%s), continuing muted\n", aerr.c_str());
    }
    std::string rerr;
    if (!st.renderer->init(cfg.renderer, rerr)) {
        std::fprintf(stderr, "[HLE] Warning: renderer init failed (%s), falling back to headless\n", rerr.c_str());
        RendererConfig fallback = cfg.renderer;
        fallback.headless = true;
        st.renderer->init(fallback, rerr);
    }
    st.gx->set_frame_callback([](const gx::FramePacket& fp, const gx::GxFifoProcessor& gx_ref) {
        auto& s = RuntimeState::instance();
        if (s.renderer && !s.renderer->render_and_present(fp, gx_ref)) {
            s.stop_requested = true;
        }
    });

    mem.set_wgpipe_raw([](void* ctx, const void* data, size_t sz) {
        static_cast<gx::GxFifoProcessor*>(ctx)->write_wgpipe(data, sz);
    }, st.gx.get());
}

} // namespace cr::hle
