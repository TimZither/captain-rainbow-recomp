#pragma once

#include <cstdint>
#include <string>

#include "cr/memory.hpp"

struct SDL_AudioStream;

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
    SDL_AudioStream* stream_ = nullptr;
    float drc_ratio_ = 1.0f;
    uint64_t total_frames_ = 0;
    uint32_t last_active_voices_ = 0;
};

} // namespace cr
