#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cr::recomp {

struct DolSection {
    uint32_t file_offset = 0;
    uint32_t address = 0;
    uint32_t size = 0;
    bool is_text = false;
    uint32_t index = 0;
    std::vector<uint8_t> bytes;

    [[nodiscard]] uint32_t end() const noexcept { return address + size; }
    [[nodiscard]] bool contains(uint32_t va) const noexcept { return va >= address && va < end(); }
};

class DolImage {
public:
    bool load_from_file(const std::string& path, std::string& error_out);
    bool load_from_bytes(const std::vector<uint8_t>& raw, std::string& error_out);

    [[nodiscard]] uint32_t entry_point() const noexcept { return entry_point_; }
    [[nodiscard]] uint32_t bss_address() const noexcept { return bss_address_; }
    [[nodiscard]] uint32_t bss_size() const noexcept { return bss_size_; }

    [[nodiscard]] const std::vector<DolSection>& text_sections() const noexcept { return text_sections_; }
    [[nodiscard]] const std::vector<DolSection>& data_sections() const noexcept { return data_sections_; }

    [[nodiscard]] const DolSection* find_text_section(uint32_t va) const noexcept;
    [[nodiscard]] const DolSection* find_data_section(uint32_t va) const noexcept;
    [[nodiscard]] const DolSection* find_section(uint32_t va) const noexcept;

    [[nodiscard]] bool is_code(uint32_t va) const noexcept { return find_text_section(va) != nullptr; }
    [[nodiscard]] std::optional<uint32_t> read32(uint32_t va) const noexcept;
    [[nodiscard]] std::optional<uint8_t> read8(uint32_t va) const noexcept;

    [[nodiscard]] uint32_t min_text_addr() const noexcept { return min_text_addr_; }
    [[nodiscard]] uint32_t max_text_addr() const noexcept { return max_text_addr_; }

private:
    std::vector<DolSection> text_sections_;
    std::vector<DolSection> data_sections_;
    uint32_t bss_address_ = 0;
    uint32_t bss_size_ = 0;
    uint32_t entry_point_ = 0;
    uint32_t min_text_addr_ = 0;
    uint32_t max_text_addr_ = 0;
};

} // namespace cr::recomp
