#pragma once

#include <array>
#include <cstdint>
#include <string>

#include "cr/memory.hpp"

#if !defined(CR_PLATFORM_PS3) && !defined(__lv2ppu__)
struct SDL_AudioStream;
#endif

namespace cr {

// Software Wii AX (DSP-ADPCM / PCM16 / PCM8) + AI DMA audio mixer driving SDL3 Audio.
class AudioEngine {
public:
    AudioEngine() = default;
    ~AudioEngine();

    AudioEngine(const AudioEngine&) = delete;
    AudioEngine& operator=(const AudioEngine&) = delete;

    bool init(bool headless, std::string& error_out);
    void shutdown();

    // Mix one 3ms Wii AX frame (96 stereo samples @ 32 kHz) from guest AXPB voice table
    // and write big-endian S16 stereo samples into guest AI DMA buffer (before THP MixAudio).
    void mix_ax_to_guest_dma(Memory& mem, uint32_t dma_va, uint32_t dma_bytes);

    // Submit the completed guest AI DMA buffer (big-endian S16 stereo, after THP MixAudio) to SDL3.
    void submit_guest_dma(const Memory& mem, uint32_t dma_va, uint32_t dma_bytes);

    [[nodiscard]] uint64_t total_frames_mixed() const noexcept { return total_frames_; }
    [[nodiscard]] uint32_t last_active_voices() const noexcept { return last_active_voices_; }

private:
    bool headless_ = true;
    bool initialized_ = false;
#if defined(CR_PLATFORM_PS3) || defined(__lv2ppu__)
    uint32_t ps3_port_ = 0;
    bool ps3_port_open_ = false;
    float* ps3_ring_base_ = nullptr;
    volatile uint64_t* ps3_read_idx_ = nullptr;
    uint32_t ps3_num_blocks_ = 8;
    uint32_t ps3_write_block_ = 0;
    std::array<float, 256u * 2u> ps3_stage_{};
    uint32_t ps3_stage_frames_ = 0;
    float ps3_prev_l_ = 0.0f;
    float ps3_prev_r_ = 0.0f;
    double ps3_phase_ = 0.0;
#else
    SDL_AudioStream* stream_ = nullptr;
#endif
    float drc_ratio_ = 1.0f;
    uint64_t total_frames_ = 0;
    uint32_t last_active_voices_ = 0;
};

} // namespace cr
