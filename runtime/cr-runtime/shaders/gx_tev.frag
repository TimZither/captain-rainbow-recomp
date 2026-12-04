#version 450

layout(location = 0) in vec4 v_col;
layout(location = 1) in vec4 v_uv_u0;
layout(location = 2) in vec4 v_uv_u1;
layout(location = 3) in vec4 v_uv_v0;
layout(location = 4) in vec4 v_uv_v1;

layout(location = 0) out vec4 out_color;

layout(set = 2, binding = 0) uniform sampler2D tex0;
layout(set = 2, binding = 1) uniform sampler2D tex1;
layout(set = 2, binding = 2) uniform sampler2D tex2;
layout(set = 2, binding = 3) uniform sampler2D tex3;
layout(set = 2, binding = 4) uniform sampler2D tex4;
layout(set = 2, binding = 5) uniform sampler2D tex5;
layout(set = 2, binding = 6) uniform sampler2D tex6;
layout(set = 2, binding = 7) uniform sampler2D tex7;

struct TevStage {
    uvec4 a; // x=color_env, y=alpha_env, z=tex_map, w=tex_coord
    uvec4 b; // x=tex_enable, y=ras_chan, z=kcolor_sel, w=kalpha_sel
};

layout(std140, set = 3, binding = 0) uniform TevUniforms {
    uvec4 header;       // x=num_stages, y=alpha_cmp, z=tex_bound_mask, w=fog_mode
    uvec4 swap_tables;  // packed 8-bit swap tables [0..3]
    vec4 fog_params;    // x=fog_a, y=fog_b_mag, z=fog_b_scale, w=fog_c
    vec4 fog_color;     // rgb=fog_color
    vec4 tev_reg[4];
    vec4 konst_reg[4];
    TevStage stages[16];
} u;

vec2 get_uv(uint tc) {
    uint i = tc & 7u;
    return (i < 4u) ? vec2(v_uv_u0[i], v_uv_v0[i]) : vec2(v_uv_u1[i - 4u], v_uv_v1[i - 4u]);
}

vec4 apply_swap(vec4 c, uint tbl_idx) {
    uint sw = u.swap_tables[tbl_idx & 3u];
    if (sw == 0xE4u) return c;
    return vec4(c[sw & 3u], c[(sw >> 2u) & 3u], c[(sw >> 4u) & 3u], c[(sw >> 6u) & 3u]);
}

vec3 get_konst_color(uint sel) {
    if (sel <= 7u) {
        return vec3(float(8u - sel) * 0.125);
    } else if (sel >= 12u && sel <= 15u) {
        return u.konst_reg[sel - 12u].rgb;
    } else if (sel >= 16u && sel <= 31u) {
        uint comp = (sel - 16u) >> 2u;
        uint idx = (sel - 16u) & 3u;
        vec4 kv = u.konst_reg[idx];
        float v = (comp == 0u) ? kv.r : ((comp == 1u) ? kv.g : ((comp == 2u) ? kv.b : kv.a));
        return vec3(v);
    }
    return vec3(1.0);
}

float get_konst_alpha(uint sel) {
    if (sel <= 7u) {
        return float(8u - sel) * 0.125;
    } else if (sel >= 16u && sel <= 31u) {
        uint comp = (sel - 16u) >> 2u;
        uint idx = (sel - 16u) & 3u;
        vec4 kv = u.konst_reg[idx];
        return (comp == 0u) ? kv.r : ((comp == 1u) ? kv.g : ((comp == 2u) ? kv.b : kv.a));
    }
    return 1.0;
}

vec3 get_tev_color_in(uint sel, vec4 reg[4], vec4 texc, vec4 rasc, vec3 kc) {
    switch (sel & 15u) {
        case 0u:  return reg[0].rgb;
        case 1u:  return vec3(reg[0].a);
        case 2u:  return reg[1].rgb;
        case 3u:  return vec3(reg[1].a);
        case 4u:  return reg[2].rgb;
        case 5u:  return vec3(reg[2].a);
        case 6u:  return reg[3].rgb;
        case 7u:  return vec3(reg[3].a);
        case 8u:  return texc.rgb;
        case 9u:  return vec3(texc.a);
        case 10u: return rasc.rgb;
        case 11u: return vec3(rasc.a);
        case 12u: return vec3(1.0);
        case 13u: return vec3(0.5);
        case 14u: return kc;
        default:  return vec3(0.0);
    }
}

float get_tev_alpha_in(uint sel, vec4 reg[4], vec4 texc, vec4 rasc, float ka) {
    switch (sel & 7u) {
        case 0u: return reg[0].a;
        case 1u: return reg[1].a;
        case 2u: return reg[2].a;
        case 3u: return reg[3].a;
        case 4u: return texc.a;
        case 5u: return rasc.a;
        case 6u: return ka;
        default: return 0.0;
    }
}

bool alpha_cmp_op(uint op, uint a, uint refv) {
    switch (op & 7u) {
        case 0u: return false;
        case 1u: return a < refv;
        case 2u: return a == refv;
        case 3u: return a <= refv;
        case 4u: return a > refv;
        case 5u: return a != refv;
        case 6u: return a >= refv;
        default: return true;
    }
}

vec4 sample_slot(uint slot, vec2 uv) {
    switch (slot & 7u) {
        case 0u: return texture(tex0, uv);
        case 1u: return texture(tex1, uv);
        case 2u: return texture(tex2, uv);
        case 3u: return texture(tex3, uv);
        case 4u: return texture(tex4, uv);
        case 5u: return texture(tex5, uv);
        case 6u: return texture(tex6, uv);
        default: return texture(tex7, uv);
    }
}

void main() {
    uint num_stages = min(u.header.x, 16u);
    uint alpha_cmp = u.header.y;
    uint tex_bound_mask = u.header.z;
    uint fog_mode = u.header.w;

    vec4 out_col;
    TevStage s0 = u.stages[0];

    // Fast path 1: 1-stage modulate (TEX0 * RASC)
    if (num_stages == 1u && s0.a.x == 0x08F8AFu && s0.a.y == 0x08F2F0u && u.swap_tables.x == 0xE4u &&
        s0.b.y != 7u && (s0.b.x == 0u || s0.a.z == 0u)) {
        vec4 texc = (s0.b.x != 0u && ((tex_bound_mask & 1u) != 0u))
                        ? texture(tex0, get_uv(s0.a.w))
                        : vec4(1.0);
        out_col = clamp(texc * v_col, 0.0, 1.0);
    }
    // Fast path 2: 2-stage NW4R::g3d (s0=TEX0*RASC, s1=KONST + CPREV*C1)
    else if (num_stages == 2u && s0.a.x == 0x08F8AFu && s0.a.y == 0x08F2F0u && u.swap_tables.x == 0xE4u &&
             s0.b.y != 7u && (s0.b.x == 0u || s0.a.z == 0u) &&
             u.stages[1].b.x == 0u && u.stages[1].a.x == 0x08F40Eu && u.stages[1].a.y == 0x08FF80u) {
        vec4 texc = (s0.b.x != 0u && ((tex_bound_mask & 1u) != 0u))
                        ? texture(tex0, get_uv(s0.a.w))
                        : vec4(1.0);
        vec4 p = clamp(texc * v_col, 0.0, 1.0);
        vec3 kc = get_konst_color(u.stages[1].b.z);
        out_col = vec4(clamp(kc + p.rgb * u.tev_reg[2].rgb, 0.0, 1.0), p.a);
    }
    // Fast path 3: 1-stage pass color (RASC)
    else if (num_stages == 1u && s0.b.x == 0u && s0.a.x == 0x08FFFAu && s0.a.y == 0x08FFD0u &&
             u.swap_tables.x == 0xE4u && s0.b.y != 7u) {
        out_col = clamp(v_col, 0.0, 1.0);
    }
    // General full 16-stage Wii GX TEV evaluator
    else {
        vec4 reg[4];
        reg[0] = u.tev_reg[0];
        reg[1] = u.tev_reg[1];
        reg[2] = u.tev_reg[2];
        reg[3] = u.tev_reg[3];

        const float kBias[4] = float[4](0.0, 0.5, -0.5, 0.0);
        const float kScale[4] = float[4](1.0, 2.0, 4.0, 0.5);

        for (uint s = 0u; s < num_stages; ++s) {
            TevStage stg = u.stages[s];
            uint ae = stg.a.y;
            vec4 texc = vec4(1.0);
            if (stg.b.x != 0u && ((tex_bound_mask & (1u << stg.a.z)) != 0u)) {
                texc = apply_swap(sample_slot(stg.a.z, get_uv(stg.a.w)), (ae >> 2u) & 3u);
            }
            vec4 rasc = (stg.b.y == 7u) ? vec4(0.0) : apply_swap(v_col, ae & 3u);
            vec3 kc = get_konst_color(stg.b.z);
            float ka = get_konst_alpha(stg.b.w);

            uint ce = stg.a.x;
            vec3 ca = get_tev_color_in((ce >> 12u) & 15u, reg, texc, rasc, kc);
            vec3 cb = get_tev_color_in((ce >> 8u)  & 15u, reg, texc, rasc, kc);
            vec3 cc = get_tev_color_in((ce >> 4u)  & 15u, reg, texc, rasc, kc);
            vec3 cd = get_tev_color_in((ce >> 0u)  & 15u, reg, texc, rasc, kc);
            uint cbias = (ce >> 16u) & 3u;
            bool csub = ((ce >> 18u) & 1u) != 0u;
            bool cclamp = ((ce >> 19u) & 1u) != 0u;
            uint cscale_bits = (ce >> 20u) & 3u;
            uint cdest = (ce >> 22u) & 3u;

            vec3 out_rgb;
            if (cbias == 3u) {
                uvec3 ia = uvec3(clamp(ca, 0.0, 1.0) * 255.0 + 0.5);
                uvec3 ib = uvec3(clamp(cb, 0.0, 1.0) * 255.0 + 0.5);
                if (cscale_bits == 3u) {
                    bvec3 cmp = csub ? equal(ia, ib) : greaterThan(ia, ib);
                    out_rgb = cd + mix(vec3(0.0), cc, cmp);
                } else {
                    uint va = ia.r, vb = ib.r;
                    if (cscale_bits == 1u) { va |= (ia.g << 8u); vb |= (ib.g << 8u); }
                    else if (cscale_bits == 2u) { va |= (ia.g << 8u) | (ia.b << 16u); vb |= (ib.g << 8u) | (ib.b << 16u); }
                    bool cmp = csub ? (va == vb) : (va > vb);
                    out_rgb = cd + (cmp ? cc : vec3(0.0));
                }
            } else {
                vec3 mixv = mix(ca, cb, cc);
                out_rgb = (cd + (csub ? -mixv : mixv) + kBias[cbias]) * kScale[cscale_bits];
            }
            if (cclamp) out_rgb = clamp(out_rgb, 0.0, 1.0);

            float aa = get_tev_alpha_in((ae >> 13u) & 7u, reg, texc, rasc, ka);
            float ab = get_tev_alpha_in((ae >> 10u) & 7u, reg, texc, rasc, ka);
            float ac = get_tev_alpha_in((ae >> 7u)  & 7u, reg, texc, rasc, ka);
            float ad = get_tev_alpha_in((ae >> 4u)  & 7u, reg, texc, rasc, ka);
            uint abias = (ae >> 16u) & 3u;
            bool asub = ((ae >> 18u) & 1u) != 0u;
            bool aclamp = ((ae >> 19u) & 1u) != 0u;
            uint ascale_bits = (ae >> 20u) & 3u;
            uint adest = (ae >> 22u) & 3u;

            float out_a;
            if (abias == 3u) {
                uvec3 ia = uvec3(clamp(ca, 0.0, 1.0) * 255.0 + 0.5);
                uvec3 ib = uvec3(clamp(cb, 0.0, 1.0) * 255.0 + 0.5);
                uint va, vb;
                if (ascale_bits == 3u) {
                    va = uint(clamp(aa, 0.0, 1.0) * 255.0 + 0.5);
                    vb = uint(clamp(ab, 0.0, 1.0) * 255.0 + 0.5);
                } else if (ascale_bits == 0u) {
                    va = ia.r; vb = ib.r;
                } else if (ascale_bits == 1u) {
                    va = ia.r | (ia.g << 8u); vb = ib.r | (ib.g << 8u);
                } else {
                    va = ia.r | (ia.g << 8u) | (ia.b << 16u); vb = ib.r | (ib.g << 8u) | (ib.b << 16u);
                }
                bool cmp = asub ? (va == vb) : (va > vb);
                out_a = ad + (cmp ? ac : 0.0);
            } else {
                float amix = mix(aa, ab, ac);
                out_a = (ad + (asub ? -amix : amix) + kBias[abias]) * kScale[ascale_bits];
            }
            if (aclamp) out_a = clamp(out_a, 0.0, 1.0);

            reg[cdest].rgb = out_rgb;
            reg[adest].a = out_a;
        }
        out_col = clamp(reg[0], 0.0, 1.0);
    }

    // GX Alpha Compare
    uint comp0 = (alpha_cmp >> 16u) & 7u;
    uint comp1 = (alpha_cmp >> 19u) & 7u;
    uint logic = (alpha_cmp >> 22u) & 3u;
    if (!(comp0 == 7u && comp1 == 7u && logic == 0u)) {
        uint a8 = uint(clamp(out_col.a, 0.0, 1.0) * 255.0 + 0.5);
        uint ref0 = alpha_cmp & 255u;
        uint ref1 = (alpha_cmp >> 8u) & 255u;
        bool r0 = alpha_cmp_op(comp0, a8, ref0);
        bool r1 = alpha_cmp_op(comp1, a8, ref1);
        bool pass = (logic == 0u) ? (r0 && r1) : ((logic == 1u) ? (r0 || r1) : ((logic == 2u) ? (r0 != r1) : (r0 == r1)));
        if (!pass) {
            discard;
        }
    }

    // GX Fog (applied after TEV & alpha compare, before blending)
    uint fog_type = fog_mode & 7u;
    if (fog_type != 0u) {
        bool fog_ortho = (fog_mode & 8u) != 0u;
        float z_hw = clamp(gl_FragCoord.z, 0.0, 1.0);
        float ze;
        if (fog_ortho) {
            ze = u.fog_params.x * z_hw;
        } else {
            float denom = u.fog_params.y - z_hw * u.fog_params.z;
            ze = (abs(denom) > 1e-6) ? (u.fog_params.x / denom) : 1.0;
        }
        float t = clamp(ze - u.fog_params.w, 0.0, 1.0);
        float f = 0.0;
        if (fog_type == 2u) {
            f = t;
        } else if (fog_type == 4u) {
            f = 1.0 - exp2(-8.0 * t);
        } else if (fog_type == 5u) {
            f = 1.0 - exp2(-8.0 * t * t);
        } else if (fog_type == 6u) {
            float it = 1.0 - t;
            f = exp2(-8.0 * it);
        } else if (fog_type == 7u) {
            float it = 1.0 - t;
            f = exp2(-8.0 * it * it);
        }
        out_col.rgb = mix(out_col.rgb, u.fog_color.rgb, clamp(f, 0.0, 1.0));
    }

    out_color = out_col;
}
