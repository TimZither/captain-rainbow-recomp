#include "cr/input_ps3.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>

#if defined(CR_PLATFORM_PS3) || defined(__lv2ppu__)
#include <io/pad.h>
#include <sysutil/sysutil.h>
#endif

namespace cr {

namespace {

#if defined(CR_PLATFORM_PS3) || defined(__lv2ppu__)
std::atomic<bool> g_ps3_exit_requested{false};

void ps3_sysutil_callback(u64 status, u64 /*param*/, void* /*userdata*/) {
    if (status == SYSUTIL_EXIT_GAME) {
        g_ps3_exit_requested.store(true, std::memory_order_release);
    }
}

inline float normalize_u8_axis(u16 raw, float deadzone = 0.15f) noexcept {
    const float v = (static_cast<float>(raw) - 127.5f) / 127.5f;
    return (std::fabs(v) > deadzone) ? std::clamp(v, -1.0f, 1.0f) : 0.0f;
}
#endif

} // namespace

Ps3Input::~Ps3Input() {
    shutdown();
}

bool Ps3Input::init() {
#if defined(CR_PLATFORM_PS3) || defined(__lv2ppu__)
    if (initialized_) {
        return true;
    }
    g_ps3_exit_requested.store(false, std::memory_order_release);
    sysUtilRegisterCallback(0, ps3_sysutil_callback, nullptr);
    if (ioPadInit(7) != 0) {
        std::fprintf(stderr, "[Ps3Input] ioPadInit failed\n");
        return false;
    }
    initialized_ = true;
    return true;
#else
    return false;
#endif
}

void Ps3Input::shutdown() {
#if defined(CR_PLATFORM_PS3) || defined(__lv2ppu__)
    if (initialized_) {
        ioPadEnd();
        sysUtilUnregisterCallback(0);
        initialized_ = false;
    }
#endif
}

bool Ps3Input::poll(InputState& out) {
    InputState st{};
#if defined(CR_PLATFORM_PS3) || defined(__lv2ppu__)
    sysUtilCheckCallback();
    if (g_ps3_exit_requested.load(std::memory_order_acquire)) {
        return false;
    }
    if (!initialized_) {
        out = st;
        return true;
    }

    padInfo2 info{};
    ioPadGetInfo2(&info);
    if (info.port_status[0] & 1u) {
        if (!sensor_enabled_) {
            // Enable Sixaxis accelerometer reporting so SENSOR_X/Y/Z are populated instead of staying 0
            ioPadSetPortSetting(0, PAD_SETTINGS_SENSOR_ON);
            sensor_enabled_ = true;
        }
        padData pad{};
        if (ioPadGetData(0, &pad) == 0 && pad.len > 0) {
            // Left stick -> Wii Nunchuk stick (Y inverted so up = +1.0)
            st.stick_x = normalize_u8_axis(pad.ANA_L_H);
            st.stick_y = -normalize_u8_axis(pad.ANA_L_V);

            // Right stick -> virtual Wii Remote IR pointer
            const float rx = normalize_u8_axis(pad.ANA_R_H);
            const float ry = normalize_u8_axis(pad.ANA_R_V);
            if (rx != 0.0f || ry != 0.0f) {
                ir_x_ = std::clamp(ir_x_ + rx * 0.04f, -1.0f, 1.0f);
                ir_y_ = std::clamp(ir_y_ + ry * 0.04f, -1.0f, 1.0f);
            }
            if (pad.BTN_R3) {
                ir_x_ = 0.0f;
                ir_y_ = 0.0f;
            }
            st.ir_x = ir_x_;
            st.ir_y = ir_y_;
            st.ir_valid = true;

            // Face / shoulder / system buttons -> WPAD bitmask
            if (pad.BTN_CROSS)                  st.buttons |= 0x0800u; // A
            if (pad.BTN_CIRCLE || pad.BTN_R1 || pad.BTN_R2) st.buttons |= 0x0400u; // B
            if (pad.BTN_SQUARE)                 st.buttons |= 0x4000u; // C (Nunchuk)
            if (pad.BTN_L1 || pad.BTN_L2)       st.buttons |= 0x2000u; // Z (Nunchuk)
            if (pad.BTN_START)                  st.buttons |= 0x0010u; // +
            if (pad.BTN_SELECT)                 st.buttons |= 0x1000u; // -
            if (pad.BTN_L3)                     st.buttons |= 0x8000u; // Home
            if (pad.BTN_UP)                     st.buttons |= 0x0008u; // D-Up
            if (pad.BTN_DOWN)                   st.buttons |= 0x0004u; // D-Down
            if (pad.BTN_LEFT)                   st.buttons |= 0x0001u; // D-Left
            if (pad.BTN_RIGHT)                  st.buttons |= 0x0002u; // D-Right

            // Triangle or live Sixaxis accelerometer spike -> Wii Remote shake
            const bool has_sensor = sensor_enabled_ && pad.len >= 24 &&
                                    (pad.SENSOR_X != 0 || pad.SENSOR_Y != 0 || pad.SENSOR_Z != 0);
            float accel_mag = 0.0f;
            if (has_sensor) {
                const float ax = (static_cast<float>(pad.SENSOR_X) - 512.0f) / 128.0f;
                const float ay = (static_cast<float>(pad.SENSOR_Y) - 512.0f) / 128.0f;
                const float az = (static_cast<float>(pad.SENSOR_Z) - 512.0f) / 128.0f;
                accel_mag = std::sqrt(ax * ax + ay * ay + az * az);
            }
            if (pad.BTN_TRIANGLE || (has_sensor && accel_mag > 1.85f)) {
                st.shake = true;
            }
            last_state_ = st;
        } else {
            // PSL1GHT returns pad.len == 0 when no new BT/USB report arrived since last poll; preserve held inputs
            st = last_state_;
        }
    } else {
        sensor_enabled_ = false;
        last_state_ = InputState{};
    }
    out = st;
    return true;
#else
    out = st;
    return true;
#endif
}

} // namespace cr
