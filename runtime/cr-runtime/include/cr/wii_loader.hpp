#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "cr/memory.hpp"

namespace cr {

struct FstEntry {
    int32_t entry_num = -1;
    bool is_dir = false;
    std::string path;      // Normalized Wii path, e.g. "/snd/captain.brsar"
    std::string host_path; // Full host path under DATA/files/
    uint32_t fst_offset = 0; // Raw FST offset field (Wii: disc_offset >> 2)
    uint32_t file_size = 0;
};

struct WiiBootImage {
    uint32_t entry_point = 0;
    uint32_t bss_addr = 0;
    uint32_t bss_size = 0;
    uint32_t mem1_arena_lo = 0;
    uint32_t mem1_arena_hi = 0;
    uint32_t mem2_arena_lo = 0x90000800u;
    uint32_t mem2_arena_hi = 0x933E0000u;
    uint32_t fst_addr = 0;
    uint32_t fst_size = 0;
    uint32_t audio_isr_stack_top = 0;
    uint32_t dvd_isr_stack_top = 0;
    std::string data_dir;
    std::vector<FstEntry> fst_entries;
    std::unordered_map<std::string, int32_t> path_to_entry; // lowercase normalized path -> entry_num
    std::unordered_map<uint32_t, int32_t> offset_to_entry;  // FST startAddr -> entry_num

    [[nodiscard]] int32_t lookup_path(const std::string& wii_path) const;
    [[nodiscard]] const FstEntry* lookup_by_fst_offset(uint32_t fst_offset) const;
    [[nodiscard]] const FstEntry* get_entry(int32_t entry_num) const;
};

// Loads DATA/sys/{main.dol, boot.bin, bi2.bin, fst.bin} into guest Memory and indexes DATA/files/.
bool load_wii_data_dir(const std::string& data_dir, Memory& mem, WiiBootImage& out, std::string& error_out);

} // namespace cr
