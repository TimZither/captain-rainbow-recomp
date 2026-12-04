#pragma once

#include "cr/renderer.hpp"

namespace cr {

// PlayStation 3 DualShock 3 / Sixaxis input driver via PSL1GHT <io/pad.h> + XMB exit hook.
class Ps3Input {
public:
    Ps3Input() = default;
    ~Ps3Input();

    Ps3Input(const Ps3Input&) = delete;
    Ps3Input& operator=(const Ps3Input&) = delete;

    bool init();
    void shutdown();

    // Polls pad 0 and sysutil callbacks; returns false if the user requested XMB exit.
    bool poll(InputState& out);

private:
    bool initialized_ = false;
    bool sensor_enabled_ = false;
    float ir_x_ = 0.0f;
    float ir_y_ = 0.0f;
    InputState last_state_{};
};

} // namespace cr
