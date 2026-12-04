#version 450

layout(location = 0) in vec4 in_pos;
layout(location = 1) in vec4 in_col;
layout(location = 2) in vec4 in_uv_u;
layout(location = 3) in vec4 in_uv_v;

layout(location = 0) out vec4 v_col;
layout(location = 1) out vec4 v_uv_u;
layout(location = 2) out vec4 v_uv_v;

void main() {
    // Map Wii GX NDC Z [-1 near .. 0 far] -> Vulkan/SDL3 GPU NDC Z [0 near .. 1 far] via (w + z) / w
    // SDL3 GPU normalizes Vulkan clip space to Y-up (matching Metal & D3D12) via negative viewport height.
    gl_Position = vec4(in_pos.x, in_pos.y, in_pos.w + in_pos.z, in_pos.w);
    v_col = in_col;
    v_uv_u = in_uv_u;
    v_uv_v = in_uv_v;
}
