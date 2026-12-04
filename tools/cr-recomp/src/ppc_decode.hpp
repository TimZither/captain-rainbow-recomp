#pragma once

#include <cstdint>

namespace cr::recomp {

struct PpcInsn {
    uint32_t raw = 0;

    [[nodiscard]] constexpr uint32_t op() const noexcept { return (raw >> 26u) & 0x3Fu; }
    [[nodiscard]] constexpr uint32_t rD() const noexcept { return (raw >> 21u) & 0x1Fu; }
    [[nodiscard]] constexpr uint32_t rS() const noexcept { return (raw >> 21u) & 0x1Fu; }
    [[nodiscard]] constexpr uint32_t rA() const noexcept { return (raw >> 16u) & 0x1Fu; }
    [[nodiscard]] constexpr uint32_t rB() const noexcept { return (raw >> 11u) & 0x1Fu; }
    [[nodiscard]] constexpr uint32_t rC() const noexcept { return (raw >> 6u) & 0x1Fu; }
    [[nodiscard]] constexpr uint32_t bo() const noexcept { return (raw >> 21u) & 0x1Fu; }
    [[nodiscard]] constexpr uint32_t bi() const noexcept { return (raw >> 16u) & 0x1Fu; }
    [[nodiscard]] constexpr uint32_t crfD() const noexcept { return (raw >> 23u) & 0x7u; }
    [[nodiscard]] constexpr uint32_t crfS() const noexcept { return (raw >> 18u) & 0x7u; }
    [[nodiscard]] constexpr uint32_t crbD() const noexcept { return (raw >> 21u) & 0x1Fu; }
    [[nodiscard]] constexpr uint32_t crbA() const noexcept { return (raw >> 16u) & 0x1Fu; }
    [[nodiscard]] constexpr uint32_t crbB() const noexcept { return (raw >> 11u) & 0x1Fu; }
    [[nodiscard]] constexpr uint32_t crm() const noexcept { return (raw >> 12u) & 0xFFu; }
    [[nodiscard]] constexpr uint32_t fm() const noexcept { return (raw >> 17u) & 0xFFu; }
    [[nodiscard]] constexpr uint32_t imm4() const noexcept { return (raw >> 12u) & 0xFu; }
    [[nodiscard]] constexpr uint32_t sh() const noexcept { return (raw >> 11u) & 0x1Fu; }
    [[nodiscard]] constexpr uint32_t mb() const noexcept { return (raw >> 6u) & 0x1Fu; }
    [[nodiscard]] constexpr uint32_t me() const noexcept { return (raw >> 1u) & 0x1Fu; }
    [[nodiscard]] constexpr uint32_t xo10() const noexcept { return (raw >> 1u) & 0x3FFu; }
    [[nodiscard]] constexpr uint32_t xo9() const noexcept { return (raw >> 1u) & 0x1FFu; }
    [[nodiscard]] constexpr uint32_t xo6() const noexcept { return (raw >> 1u) & 0x3Fu; }
    [[nodiscard]] constexpr uint32_t xo5() const noexcept { return (raw >> 1u) & 0x1Fu; }
    [[nodiscard]] constexpr bool rc() const noexcept { return (raw & 1u) != 0u; }
    [[nodiscard]] constexpr bool lk() const noexcept { return (raw & 1u) != 0u; }
    [[nodiscard]] constexpr bool aa() const noexcept { return ((raw >> 1u) & 1u) != 0u; }
    [[nodiscard]] constexpr bool oe() const noexcept { return ((raw >> 10u) & 1u) != 0u; }

    [[nodiscard]] constexpr uint16_t uimm() const noexcept { return static_cast<uint16_t>(raw & 0xFFFFu); }
    [[nodiscard]] constexpr int16_t simm() const noexcept { return static_cast<int16_t>(raw & 0xFFFFu); }

    [[nodiscard]] constexpr uint32_t spr() const noexcept {
        return (((raw >> 11u) & 0x1Fu) << 5u) | ((raw >> 16u) & 0x1Fu);
    }

    // Paired-Singles quantized load/store fields
    [[nodiscard]] constexpr uint32_t psq_w() const noexcept { return (raw >> 15u) & 1u; }
    [[nodiscard]] constexpr uint32_t psq_i() const noexcept { return (raw >> 12u) & 7u; }
    [[nodiscard]] constexpr int32_t psq_d() const noexcept {
        const uint32_t d = raw & 0xFFFu;
        return (d & 0x800u) ? static_cast<int32_t>(d | 0xFFFFF000u) : static_cast<int32_t>(d);
    }
    [[nodiscard]] constexpr uint32_t psqx_w() const noexcept { return (raw >> 10u) & 1u; }
    [[nodiscard]] constexpr uint32_t psqx_i() const noexcept { return (raw >> 7u) & 7u; }

    [[nodiscard]] constexpr uint32_t branch_target_i(uint32_t pc) const noexcept {
        uint32_t li = raw & 0x03FFFFFCu;
        if (li & 0x02000000u) {
            li |= 0xFC000000u;
        }
        return aa() ? li : (pc + li);
    }

    [[nodiscard]] constexpr uint32_t branch_target_b(uint32_t pc) const noexcept {
        uint32_t bd = raw & 0xFFFCu;
        if (bd & 0x8000u) {
            bd |= 0xFFFF0000u;
        }
        return aa() ? bd : (pc + bd);
    }
};

} // namespace cr::recomp
