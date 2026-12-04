#include "cr/audio.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>

#if defined(CR_PLATFORM_PS3) || defined(__lv2ppu__)
#include <audio/audio.h>
#include <sys/systime.h>
#else
#include <SDL3/SDL.h>
#endif

namespace cr {

namespace {

constexpr uint32_t kSamplesPerTick = 96u; // 3ms @ 32 kHz
constexpr uint32_t kAxPbStride = 320u;    // sizeof(AXPBWii) = 0x140

inline int16_t clamp_s16(int64_t v) noexcept {
    return static_cast<int16_t>(std::clamp<int64_t>(v, -32768, 32767));
}

inline uint32_t phys_to_va(uint32_t phys) noexcept {
    return 0x80000000u | (phys & 0x1FFFFFFFu);
}

// Decode a single GC/Wii 4-bit DSP-ADPCM data nibble (nibble index 2..15 within an 8-byte frame).
inline int16_t decode_adpcm_nibble(const Memory& mem,
                                   uint32_t nibble_addr,
                                   const int16_t coefs[16],
                                   uint16_t pred_scale,
                                   int16_t& yn1,
                                   int16_t& yn2) noexcept {
    const uint8_t byte = mem.read8(phys_to_va(nibble_addr >> 1u));
    int64_t nib = (nibble_addr & 1u) ? (byte & 0xFu) : (byte >> 4u);
    if (nib >= 8) nib -= 16;

    const int64_t scale = int64_t{1} << (pred_scale & 0xFu);
    const uint32_t pred_idx = (pred_scale >> 4u) & 7u;
    const int64_t c1 = coefs[pred_idx * 2u];
    const int64_t c2 = coefs[pred_idx * 2u + 1u];

    const int64_t val = (((nib * scale) << 11) + 1024 + (c1 * yn1 + c2 * yn2)) >> 11;
    const int16_t s = clamp_s16(val);
    yn2 = yn1;
    yn1 = s;
    return s;
}

} // namespace

AudioEngine::~AudioEngine() {
    shutdown();
}

bool AudioEngine::init(bool headless, std::string& error_out) {
    shutdown();
    headless_ = headless;
    if (headless_) {
        initialized_ = true;
        return true;
    }

#if defined(CR_PLATFORM_PS3) || defined(__lv2ppu__)
    if (audioInit() != 0) {
        error_out = "PS3 audioInit() failed";
        return false;
    }
    audioPortParam params{};
    params.numChannels = AUDIO_PORT_2CH;
    params.numBlocks = AUDIO_BLOCK_8;
    params.attrib = 0;
    params.level = 1.0f;

    u32 port_num = 0;
    if (audioPortOpen(&params, &port_num) != 0) {
        audioQuit();
        error_out = "PS3 audioPortOpen() failed";
        return false;
    }
    audioPortConfig config{};
    if (audioGetPortConfig(port_num, &config) != 0) {
        audioPortClose(port_num);
        audioQuit();
        error_out = "PS3 audioGetPortConfig() failed";
        return false;
    }
    static_assert(AUDIO_BLOCK_SAMPLES == 256u, "PS3 staging buffer assumes 256-sample libaudio blocks");
    ps3_port_ = port_num;
    ps3_port_open_ = true;
    ps3_ring_base_ = reinterpret_cast<float*>(static_cast<uintptr_t>(config.audioDataStart));
    // PS3 libaudio config.readIndex points to a 64-bit big-endian block counter (u64*)
    ps3_read_idx_ = reinterpret_cast<volatile uint64_t*>(static_cast<uintptr_t>(config.readIndex));
    ps3_num_blocks_ = (config.numBlocks > 0u) ? config.numBlocks : 8u;
    ps3_write_block_ = 0;
    ps3_stage_frames_ = 0;
    ps3_prev_l_ = 0.0f;
    ps3_prev_r_ = 0.0f;
    ps3_phase_ = 0.0;
    if (ps3_ring_base_) {
        std::memset(ps3_ring_base_, 0, static_cast<size_t>(ps3_num_blocks_) * AUDIO_BLOCK_SAMPLES * 2u * sizeof(float));
    }
    if (audioPortStart(ps3_port_) != 0) {
        audioPortClose(ps3_port_);
        ps3_port_open_ = false;
        audioQuit();
        error_out = "PS3 audioPortStart() failed";
        return false;
    }
    std::printf("[Audio] PS3 libaudio initialized (48000 Hz stereo float, 32->48 kHz resampler, %u blocks)\n",
                ps3_num_blocks_);
    initialized_ = true;
    return true;
#else
    if (!SDL_WasInit(SDL_INIT_AUDIO)) {
        if (!SDL_InitSubSystem(SDL_INIT_AUDIO)) {
            error_out = std::string("SDL_InitSubSystem(AUDIO) failed: ") + SDL_GetError();
            return false;
        }
    }

    SDL_AudioSpec spec{};
    spec.format = SDL_AUDIO_S16;
    spec.channels = 2;
    spec.freq = 32000;

    stream_ = SDL_OpenAudioDeviceStream(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &spec, nullptr, nullptr);
    if (!stream_) {
        error_out = std::string("SDL_OpenAudioDeviceStream failed: ") + SDL_GetError();
        return false;
    }

    // Pre-prime 50ms of silence (1600 stereo frames) as a jitter cushion for Dynamic Rate Control
    std::array<int16_t, 1600u * 2u> silence{};
    SDL_PutAudioStreamData(stream_, silence.data(), static_cast<int>(silence.size() * sizeof(int16_t)));

    SDL_ResumeAudioStreamDevice(stream_);
    std::printf("[Audio] SDL3 audio stream initialized (32000 Hz stereo S16)\n");
    initialized_ = true;
    return true;
#endif
}

void AudioEngine::shutdown() {
#if defined(CR_PLATFORM_PS3) || defined(__lv2ppu__)
    if (ps3_port_open_) {
        audioPortStop(ps3_port_);
        audioPortClose(ps3_port_);
        audioQuit();
        ps3_port_open_ = false;
    }
    ps3_ring_base_ = nullptr;
    ps3_read_idx_ = nullptr;
    ps3_write_block_ = 0;
    ps3_stage_frames_ = 0;
#else
    if (stream_) {
        SDL_DestroyAudioStream(stream_);
        stream_ = nullptr;
    }
#endif
    initialized_ = false;
    headless_ = true;
    drc_ratio_ = 1.0f;
    last_active_voices_ = 0;
    total_frames_ = 0;
}

void AudioEngine::mix_ax_to_guest_dma(Memory& mem, uint32_t dma_va, uint32_t dma_bytes) {
    const uint32_t total_frames = dma_bytes / 4u;
    if (total_frames == 0u || !mem.translate_range(dma_va, static_cast<size_t>(total_frames) * 4u)) {
        return;
    }

    // Read RVL SDK AXPB array pointer (r13 - 25144 = 0x80624C28) & voice count (r13 - 25132 = 0x80624C34)
    const uint32_t pb_base = mem.read32(0x80624C28u);
    const uint32_t max_voices = std::min<uint32_t>(mem.read32(0x80624C34u), 96u);
    const bool valid_pbs = (max_voices > 0u) &&
                           (mem.translate_range(pb_base, static_cast<size_t>(max_voices) * kAxPbStride) != nullptr);

    std::array<int32_t, kSamplesPerTick> mix_l{};
    std::array<int32_t, kSamplesPerTick> mix_r{};
    uint32_t peak_active = 0u;

    for (uint32_t frame_off = 0u; frame_off < total_frames; frame_off += kSamplesPerTick) {
        const uint32_t frames = std::min<uint32_t>(total_frames - frame_off, kSamplesPerTick);
        const bool apply_ramp = (frame_off == 0u);
        mix_l.fill(0);
        mix_r.fill(0);
        uint32_t active = 0u;

        if (valid_pbs) {
            for (uint32_t v = 0; v < max_voices; ++v) {
                const uint32_t pb = pb_base + v * kAxPbStride;
                const uint16_t running = mem.read16(pb + 0x10u);
                if (running != 1u) {
                    continue;
                }
                ++active;

                // Volume mix gains & per-sample deltas (Wii AXPB: mix @ +0x14, ve @ +0x6A; 0x8000 = 1.0)
                int32_t v_l = std::clamp<int32_t>(static_cast<int32_t>(mem.read16(pb + 0x14u)), 0, 0x8000);
                const int32_t v_dl = apply_ramp ? static_cast<int16_t>(mem.read16(pb + 0x16u)) : 0;
                int32_t v_r = std::clamp<int32_t>(static_cast<int32_t>(mem.read16(pb + 0x18u)), 0, 0x8000);
                const int32_t v_dr = apply_ramp ? static_cast<int16_t>(mem.read16(pb + 0x1Au)) : 0;

                int32_t ve_cur = std::clamp<int32_t>(static_cast<int32_t>(mem.read16(pb + 0x6Au)), 0, 0x8000);
                const int32_t ve_delta = apply_ramp ? static_cast<int16_t>(mem.read16(pb + 0x6Cu)) : 0;

                // Address block @ +0x6E (verified from __AXSyncPBs at 0x8026F4E0)
                const uint16_t loop_flag = mem.read16(pb + 0x6Eu);
                const uint16_t format = mem.read16(pb + 0x70u);
                const uint32_t loop_addr = mem.read32(pb + 0x72u);
                const uint32_t end_addr = mem.read32(pb + 0x76u);
                uint32_t cur_addr = mem.read32(pb + 0x7Au);

                // ADPCM state @ +0x7E
                int16_t coefs[16] = {};
                if (format == 0u) {
                    for (int c = 0; c < 16; ++c) {
                        coefs[c] = static_cast<int16_t>(mem.read16(pb + 0x7Eu + static_cast<uint32_t>(c) * 2u));
                    }
                }
                uint16_t pred_scale = mem.read16(pb + 0xA0u);
                int16_t yn1 = static_cast<int16_t>(mem.read16(pb + 0xA2u));
                int16_t yn2 = static_cast<int16_t>(mem.read16(pb + 0xA4u));

                // SRC ratio (16.16 fixed-point) @ +0xA6, frac @ +0xAA, history @ +0xAC/+0xAE
                const uint32_t ratio = mem.read32(pb + 0xA6u);
                uint32_t frac = mem.read16(pb + 0xAAu);
                int16_t prev_sample = static_cast<int16_t>(mem.read16(pb + 0xACu));
                int16_t cur_sample = static_cast<int16_t>(mem.read16(pb + 0xAEu));
                // Clamp step to <= 16x speed; ratio == 0 pauses playback cleanly
                const uint32_t step = std::min<uint32_t>(ratio, 16u << 16u);

                bool stopped = false;
                bool end_reached = (loop_flag == 0u && cur_addr > end_addr);

                for (uint32_t s = 0; s < frames; ++s) {
                    const uint64_t next_frac = static_cast<uint64_t>(frac) + step;
                    uint32_t adv = static_cast<uint32_t>(next_frac >> 16u);
                    frac = static_cast<uint32_t>(next_frac & 0xFFFFu);

                    bool stop_after_mix = false;
                    while (adv > 0u && !stopped) {
                        prev_sample = cur_sample;
                        if (end_reached) {
                            // Drain the final decoded sample (now in prev_sample), then stop after mixing
                            cur_sample = 0;
                            stop_after_mix = true;
                            break;
                        }
                        if (format == 0u) { // 4-bit DSP-ADPCM (addresses are in nibbles, end_addr inclusive)
                            const uint32_t nib_in_frame = cur_addr & 15u;
                            if (nib_in_frame < 2u) {
                                pred_scale = mem.read8(phys_to_va((cur_addr & ~15u) >> 1u));
                                const uint32_t skip = 2u - nib_in_frame;
                                if (cur_addr + skip > end_addr) {
                                    const uint32_t loop_nib = loop_addr & 15u;
                                    const uint32_t loop_skip = (loop_nib < 2u) ? (2u - loop_nib) : 0u;
                                    if (loop_flag != 0u && static_cast<uint64_t>(loop_addr) + loop_skip <= end_addr) {
                                        cur_addr = loop_addr;
                                        if (loop_nib >= 2u) {
                                            pred_scale = mem.read16(pb + 0xB4u);
                                        }
                                        yn1 = static_cast<int16_t>(mem.read16(pb + 0xB6u));
                                        yn2 = static_cast<int16_t>(mem.read16(pb + 0xB8u));
                                        continue;
                                    }
                                    cur_sample = 0;
                                    stop_after_mix = true;
                                    break;
                                }
                                cur_addr += skip;
                            }
                            cur_sample = decode_adpcm_nibble(mem, cur_addr, coefs, pred_scale, yn1, yn2);
                        } else if (format == 10u) { // PCM16 (addresses in 16-bit samples, end_addr inclusive)
                            cur_sample = static_cast<int16_t>(mem.read16(phys_to_va(cur_addr * 2u)));
                        } else if (format == 25u) { // PCM8 (addresses in bytes, end_addr inclusive)
                            cur_sample = static_cast<int16_t>(static_cast<int8_t>(mem.read8(phys_to_va(cur_addr))) << 8);
                        } else {
                            stopped = true;
                            break;
                        }

                        if (cur_addr >= end_addr) {
                            if (loop_flag != 0u && loop_addr <= end_addr) {
                                cur_addr = loop_addr;
                                if (format == 0u) {
                                    if ((loop_addr & 15u) >= 2u) {
                                        pred_scale = mem.read16(pb + 0xB4u);
                                    }
                                    yn1 = static_cast<int16_t>(mem.read16(pb + 0xB6u));
                                    yn2 = static_cast<int16_t>(mem.read16(pb + 0xB8u));
                                }
                            } else {
                                if (end_addr != 0xFFFFFFFFu) {
                                    cur_addr = end_addr + 1u;
                                }
                                end_reached = true;
                            }
                        } else {
                            ++cur_addr;
                        }
                        --adv;
                    }

                    if (!stopped && ve_cur > 0) {
                        // Linear interpolation between prev_sample and cur_sample
                        const int64_t interp = static_cast<int64_t>(prev_sample) +
                                               (((static_cast<int64_t>(cur_sample) - static_cast<int64_t>(prev_sample)) *
                                                 static_cast<int64_t>(frac)) >> 16);
                        const int64_t g_l = (static_cast<int64_t>(v_l) * ve_cur) >> 15;
                        const int64_t g_r = (static_cast<int64_t>(v_r) * ve_cur) >> 15;
                        mix_l[s] += static_cast<int32_t>((interp * g_l) >> 15);
                        mix_r[s] += static_cast<int32_t>((interp * g_r) >> 15);
                    }

                    if (stop_after_mix) {
                        stopped = true;
                    }

                    ve_cur = std::clamp(ve_cur + ve_delta, 0, 0x8000);
                    v_l = std::clamp(v_l + v_dl, 0, 0x8000);
                    v_r = std::clamp(v_r + v_dr, 0, 0x8000);
                }

                // Write updated playback cursor, envelopes & SRC state back to guest AXPB
                mem.write16(pb + 0x14u, static_cast<uint16_t>(v_l));
                mem.write16(pb + 0x18u, static_cast<uint16_t>(v_r));
                mem.write16(pb + 0x6Au, static_cast<uint16_t>(ve_cur));
                mem.write32(pb + 0x7Au, cur_addr);
                mem.write16(pb + 0xA0u, pred_scale);
                mem.write16(pb + 0xA2u, static_cast<uint16_t>(yn1));
                mem.write16(pb + 0xA4u, static_cast<uint16_t>(yn2));
                mem.write16(pb + 0xAAu, static_cast<uint16_t>(frac));
                mem.write16(pb + 0xACu, static_cast<uint16_t>(prev_sample));
                mem.write16(pb + 0xAEu, static_cast<uint16_t>(cur_sample));
                if (stopped) {
                    mem.write16(pb + 0x10u, 0u); // Stop voice
                }
            }
        }
        if (active > peak_active) {
            peak_active = active;
        }

        // Write big-endian S16 stereo samples into guest AI DMA buffer
        const uint32_t out_va = dma_va + frame_off * 4u;
        for (uint32_t s = 0; s < frames; ++s) {
            mem.write16(out_va + s * 4u + 0u, static_cast<uint16_t>(clamp_s16(mix_l[s])));
            mem.write16(out_va + s * 4u + 2u, static_cast<uint16_t>(clamp_s16(mix_r[s])));
        }
    }

    last_active_voices_ = peak_active;
    ++total_frames_;
}

void AudioEngine::submit_guest_dma(const Memory& mem, uint32_t dma_va, uint32_t dma_bytes) {
#if defined(CR_PLATFORM_PS3) || defined(__lv2ppu__)
    if (!initialized_ || headless_ || !ps3_port_open_ || !ps3_ring_base_) {
        return;
    }
    const uint32_t total_frames = dma_bytes / 4u;
    if (total_frames == 0u || !mem.translate_range(dma_va, static_cast<size_t>(total_frames) * 4u)) {
        return;
    }

    // Exact 32 kHz -> 48 kHz (step = 2/3 input frame per output frame) linear stereo resampler
    constexpr double kInvS16 = 1.0 / 32768.0;
    constexpr double kStep = 32000.0 / 48000.0;
    auto flush_block = [&]() {
        if (ps3_read_idx_) {
            const uint32_t cur_read = static_cast<uint32_t>((*ps3_read_idx_) % static_cast<uint64_t>(ps3_num_blocks_));
            if (ps3_write_block_ == cur_read) {
                ps3_write_block_ = (cur_read + 1u) % ps3_num_blocks_;
            }
        }
        float* dst = ps3_ring_base_ + static_cast<size_t>(ps3_write_block_) * AUDIO_BLOCK_SAMPLES * 2u;
        std::memcpy(dst, ps3_stage_.data(), AUDIO_BLOCK_SAMPLES * 2u * sizeof(float));
        ps3_write_block_ = (ps3_write_block_ + 1u) % ps3_num_blocks_;
        ps3_stage_frames_ = 0;
    };

    for (uint32_t i = 0; i < total_frames; ++i) {
        const float cur_l = static_cast<float>(static_cast<int16_t>(mem.read16(dma_va + i * 4u + 0u)) * kInvS16);
        const float cur_r = static_cast<float>(static_cast<int16_t>(mem.read16(dma_va + i * 4u + 2u)) * kInvS16);
        while (ps3_phase_ < 1.0) {
            const float t = static_cast<float>(ps3_phase_);
            ps3_stage_[ps3_stage_frames_ * 2u + 0u] = ps3_prev_l_ + (cur_l - ps3_prev_l_) * t;
            ps3_stage_[ps3_stage_frames_ * 2u + 1u] = ps3_prev_r_ + (cur_r - ps3_prev_r_) * t;
            ++ps3_stage_frames_;
            if (ps3_stage_frames_ >= AUDIO_BLOCK_SAMPLES) {
                flush_block();
            }
            ps3_phase_ += kStep;
        }
        ps3_phase_ -= 1.0;
        ps3_prev_l_ = cur_l;
        ps3_prev_r_ = cur_r;
    }
#else
    if (!initialized_ || headless_ || !stream_) {
        return;
    }
    const uint32_t total_samples = (dma_bytes / 4u) * 2u;
    if (total_samples == 0u || !mem.translate_range(dma_va, static_cast<size_t>(total_samples) * 2u)) {
        return;
    }

    const int queued = SDL_GetAudioStreamQueued(stream_);
    if (queued < 0) {
        return;
    }
    // Guard against unbounded latency if the OS paused the app (e.g. window drag)
    if (queued > 32000) { // > 250ms queued @ 32 kHz stereo S16 (128 KB/s)
        return;
    }
    // Smoothed Dynamic Rate Control (DRC): EMA-filtered ratio keeps ~50ms queued without pitch warble
    constexpr float kTargetBytes = 6400.0f; // 50ms @ 32 kHz stereo S16
    const float err = std::clamp((static_cast<float>(queued) - kTargetBytes) / kTargetBytes, -2.0f, 2.0f);
    const float target_ratio = std::clamp(1.0f + err * 0.02f, 0.96f, 1.04f);
    drc_ratio_ = drc_ratio_ * 0.90f + target_ratio * 0.10f;
    SDL_SetAudioStreamFrequencyRatio(stream_, drc_ratio_);

    std::array<int16_t, kSamplesPerTick * 2u> host_pcm{};
    for (uint32_t off = 0u; off < total_samples; off += kSamplesPerTick * 2u) {
        const uint32_t count = std::min<uint32_t>(total_samples - off, kSamplesPerTick * 2u);
        for (uint32_t i = 0; i < count; ++i) {
            host_pcm[i] = static_cast<int16_t>(mem.read16(dma_va + (off + i) * 2u));
        }
        SDL_PutAudioStreamData(stream_, host_pcm.data(), static_cast<int>(count * sizeof(int16_t)));
    }
#endif
}

} // namespace cr
