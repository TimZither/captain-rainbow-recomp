#include "dol.hpp"

#include <algorithm>
#include <fstream>
#include <limits>

namespace cr::recomp {

namespace {

inline uint32_t read_be32(const uint8_t* p) noexcept {
    return (static_cast<uint32_t>(p[0]) << 24u) |
           (static_cast<uint32_t>(p[1]) << 16u) |
           (static_cast<uint32_t>(p[2]) << 8u) |
           static_cast<uint32_t>(p[3]);
}

} // namespace

bool DolImage::load_from_file(const std::string& path, std::string& error_out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        error_out = "Failed to open DOL file: " + path;
        return false;
    }
    const std::streamsize sz = ifs.tellg();
    if (sz < 0x100) {
        error_out = "DOL file too small (< 0x100 bytes)";
        return false;
    }
    std::vector<uint8_t> raw(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(raw.data()), sz)) {
        error_out = "Failed to read DOL file";
        return false;
    }
    return load_from_bytes(raw, error_out);
}

bool DolImage::load_from_bytes(const std::vector<uint8_t>& raw, std::string& error_out) {
    if (raw.size() < 0x100) {
        error_out = "DOL buffer too small";
        return false;
    }

    text_sections_.clear();
    data_sections_.clear();

    uint32_t text_off[7], data_off[11];
    uint32_t text_addr[7], data_addr[11];
    uint32_t text_size[7], data_size[11];

    for (int i = 0; i < 7; ++i) {
        text_off[i] = read_be32(raw.data() + 0x00 + i * 4);
        text_addr[i] = read_be32(raw.data() + 0x48 + i * 4);
        text_size[i] = read_be32(raw.data() + 0x90 + i * 4);
    }
    for (int i = 0; i < 11; ++i) {
        data_off[i] = read_be32(raw.data() + 0x1C + i * 4);
        data_addr[i] = read_be32(raw.data() + 0x64 + i * 4);
        data_size[i] = read_be32(raw.data() + 0xAC + i * 4);
    }
    bss_address_ = read_be32(raw.data() + 0xD8);
    bss_size_ = read_be32(raw.data() + 0xDC);
    entry_point_ = read_be32(raw.data() + 0xE0);

    min_text_addr_ = std::numeric_limits<uint32_t>::max();
    max_text_addr_ = 0;

    for (uint32_t i = 0; i < 7; ++i) {
        if (text_size[i] == 0) {
            continue;
        }
        if (static_cast<uint64_t>(text_addr[i]) + text_size[i] >= 0x100000000ull) {
            text_sections_.clear();
            data_sections_.clear();
            error_out = "Text section " + std::to_string(i) + " virtual address wraps 32-bit space";
            return false;
        }
        if (static_cast<uint64_t>(text_off[i]) + text_size[i] > raw.size()) {
            text_sections_.clear();
            data_sections_.clear();
            error_out = "Text section " + std::to_string(i) + " exceeds file size";
            return false;
        }
        DolSection sec;
        sec.file_offset = text_off[i];
        sec.address = text_addr[i];
        sec.size = text_size[i];
        sec.is_text = true;
        sec.index = i;
        sec.bytes.assign(raw.begin() + sec.file_offset, raw.begin() + sec.file_offset + sec.size);
        min_text_addr_ = std::min(min_text_addr_, sec.address);
        max_text_addr_ = std::max(max_text_addr_, sec.end());
        text_sections_.push_back(std::move(sec));
    }

    for (uint32_t i = 0; i < 11; ++i) {
        if (data_size[i] == 0) {
            continue;
        }
        if (static_cast<uint64_t>(data_addr[i]) + data_size[i] >= 0x100000000ull) {
            text_sections_.clear();
            data_sections_.clear();
            error_out = "Data section " + std::to_string(i) + " virtual address wraps 32-bit space";
            return false;
        }
        if (static_cast<uint64_t>(data_off[i]) + data_size[i] > raw.size()) {
            text_sections_.clear();
            data_sections_.clear();
            error_out = "Data section " + std::to_string(i) + " exceeds file size";
            return false;
        }
        DolSection sec;
        sec.file_offset = data_off[i];
        sec.address = data_addr[i];
        sec.size = data_size[i];
        sec.is_text = false;
        sec.index = i;
        sec.bytes.assign(raw.begin() + sec.file_offset, raw.begin() + sec.file_offset + sec.size);
        data_sections_.push_back(std::move(sec));
    }

    if (text_sections_.empty()) {
        error_out = "DOL contains no text sections";
        return false;
    }
    return true;
}

const DolSection* DolImage::find_text_section(uint32_t va) const noexcept {
    for (const auto& s : text_sections_) {
        if (s.contains(va)) {
            return &s;
        }
    }
    return nullptr;
}

const DolSection* DolImage::find_data_section(uint32_t va) const noexcept {
    for (const auto& s : data_sections_) {
        if (s.contains(va)) {
            return &s;
        }
    }
    return nullptr;
}

const DolSection* DolImage::find_section(uint32_t va) const noexcept {
    if (const auto* t = find_text_section(va)) {
        return t;
    }
    return find_data_section(va);
}

std::optional<uint32_t> DolImage::read32(uint32_t va) const noexcept {
    const auto* s = find_section(va);
    if (!s) {
        return std::nullopt;
    }
    const uint32_t off = va - s->address;
    if (s->size < 4u || off > s->size - 4u) {
        return std::nullopt;
    }
    return read_be32(s->bytes.data() + off);
}

std::optional<uint8_t> DolImage::read8(uint32_t va) const noexcept {
    const auto* s = find_section(va);
    if (!s) {
        return std::nullopt;
    }
    return s->bytes[va - s->address];
}

} // namespace cr::recomp
