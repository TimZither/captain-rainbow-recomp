#include "cr/wii_loader.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <fstream>

namespace cr {

namespace {

bool read_file_bytes(const std::filesystem::path& p, std::vector<uint8_t>& out) {
    std::ifstream ifs(p, std::ios::binary | std::ios::ate);
    if (!ifs) {
        return false;
    }
    const std::streamsize sz = ifs.tellg();
    if (sz < 0) {
        return false;
    }
    out.resize(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    return sz == 0 || static_cast<bool>(ifs.read(reinterpret_cast<char*>(out.data()), sz));
}

inline uint32_t be32(const uint8_t* p) noexcept {
    return (static_cast<uint32_t>(p[0]) << 24u) |
           (static_cast<uint32_t>(p[1]) << 16u) |
           (static_cast<uint32_t>(p[2]) << 8u) |
           static_cast<uint32_t>(p[3]);
}

std::string normalize_wii_path(const std::string& raw) {
    std::string s;
    s.reserve(raw.size() + 1);
    for (char c : raw) {
        char lc = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (lc == '\\') {
            lc = '/';
        }
        if (lc == '/' && !s.empty() && s.back() == '/') {
            continue;
        }
        s.push_back(lc);
    }
    if (s.empty() || s[0] != '/') {
        s.insert(s.begin(), '/');
    }
    while (s.size() > 1 && s.back() == '/') {
        s.pop_back();
    }
    return s;
}

bool is_safe_fst_name(const std::string& name) noexcept {
    if (name.empty() || name == "." || name == "..") {
        return false;
    }
    for (char c : name) {
        if (c == '/' || c == '\\' || c == '\0') {
            return false;
        }
    }
    return true;
}

std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

class HostPathResolver {
public:
    std::filesystem::path resolve_child(const std::filesystem::path& dir, const std::string& name) {
        std::error_code ec;
        std::filesystem::path exact = dir / name;
        if (std::filesystem::exists(exact, ec)) {
            return exact;
        }
        const auto& entries = get_dir_entries(dir);
        const auto it = entries.find(to_lower_ascii(name));
        if (it != entries.end()) {
            return dir / it->second;
        }
        return exact;
    }

    std::filesystem::path resolve_rel(const std::filesystem::path& root, const std::string& rel_posix) {
        std::error_code ec;
        std::filesystem::path exact = root / rel_posix;
        if (std::filesystem::exists(exact, ec)) {
            return exact;
        }
        std::filesystem::path cur = root;
        size_t pos = 0;
        while (pos < rel_posix.size()) {
            while (pos < rel_posix.size() && (rel_posix[pos] == '/' || rel_posix[pos] == '\\')) {
                ++pos;
            }
            if (pos >= rel_posix.size()) {
                break;
            }
            size_t next = pos;
            while (next < rel_posix.size() && rel_posix[next] != '/' && rel_posix[next] != '\\') {
                ++next;
            }
            const std::string comp = rel_posix.substr(pos, next - pos);
            cur = resolve_child(cur, comp);
            pos = next;
        }
        return cur;
    }

private:
    const std::unordered_map<std::string, std::string>& get_dir_entries(const std::filesystem::path& dir) {
        const std::string key = dir.string();
        if (const auto it = cache_.find(key); it != cache_.end()) {
            return it->second;
        }
        auto& map = cache_[key];
        std::error_code ec;
        for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
            const std::string fname = entry.path().filename().string();
            map.try_emplace(to_lower_ascii(fname), fname);
        }
        return map;
    }

    std::unordered_map<std::string, std::unordered_map<std::string, std::string>> cache_;
};

void parse_fst(const std::vector<uint8_t>& fst,
               const std::filesystem::path& files_root,
               HostPathResolver& resolver,
               WiiBootImage& out) {
    if (fst.size() < 12u) {
        return;
    }
    const uint32_t total_entries = be32(fst.data() + 8u);
    if (total_entries == 0u || static_cast<size_t>(total_entries) * 12u > fst.size()) {
        return;
    }
    const size_t str_table_off = static_cast<size_t>(total_entries) * 12u;
    out.fst_entries.resize(total_entries);

    // Track directory nesting stack: (end_entry_index, dir_path)
    struct DirFrame {
        uint32_t end_idx;
        std::string path;
    };
    std::vector<DirFrame> stack;
    stack.push_back({total_entries, ""});

    for (uint32_t i = 0; i < total_entries; ++i) {
        while (stack.size() > 1u && i >= stack.back().end_idx) {
            stack.pop_back();
        }
        const uint8_t* e = fst.data() + i * 12u;
        const bool is_dir = (e[0] != 0u);
        const uint32_t name_off = (static_cast<uint32_t>(e[1]) << 16u) |
                                  (static_cast<uint32_t>(e[2]) << 8u) |
                                  static_cast<uint32_t>(e[3]);
        const uint32_t file_offset_or_parent = be32(e + 4u);
        const uint32_t length_or_next = be32(e + 8u);

        std::string name;
        if (i > 0u && str_table_off + name_off < fst.size()) {
            const char* cstr = reinterpret_cast<const char*>(fst.data() + str_table_off + name_off);
            const size_t max_len = fst.size() - (str_table_off + name_off);
            size_t len = 0;
            while (len < max_len && cstr[len] != '\0') {
                ++len;
            }
            name.assign(cstr, len);
        }

        if (i > 0u && !is_safe_fst_name(name)) {
            continue;
        }
        std::string full_wii = (i == 0u) ? "/" : (stack.back().path + "/" + name);
        FstEntry entry;
        entry.entry_num = static_cast<int32_t>(i);
        entry.is_dir = is_dir;
        entry.path = full_wii;
        if (!is_dir) {
            const std::filesystem::path host_p = resolver.resolve_rel(files_root, full_wii.substr(1));
            entry.host_path = host_p.string();
            entry.fst_offset = file_offset_or_parent;
            std::error_code ec;
            const auto fsz = std::filesystem::file_size(host_p, ec);
            entry.file_size = ec ? length_or_next : static_cast<uint32_t>(fsz);
            if (entry.file_size > 0u || !out.offset_to_entry.contains(file_offset_or_parent)) {
                out.offset_to_entry[file_offset_or_parent] = static_cast<int32_t>(i);
            }
        } else if (i > 0u) {
            stack.push_back({length_or_next, full_wii});
        }

        out.path_to_entry[normalize_wii_path(full_wii)] = static_cast<int32_t>(i);
        out.fst_entries[i] = std::move(entry);
    }
}

} // namespace

int32_t WiiBootImage::lookup_path(const std::string& wii_path) const {
    const auto it = path_to_entry.find(normalize_wii_path(wii_path));
    return (it != path_to_entry.end()) ? it->second : -1;
}

const FstEntry* WiiBootImage::lookup_by_fst_offset(uint32_t fst_offset) const {
    const auto it = offset_to_entry.find(fst_offset);
    return (it != offset_to_entry.end()) ? get_entry(it->second) : nullptr;
}

const FstEntry* WiiBootImage::get_entry(int32_t entry_num) const {
    if (entry_num < 0 || static_cast<size_t>(entry_num) >= fst_entries.size()) {
        return nullptr;
    }
    return &fst_entries[static_cast<size_t>(entry_num)];
}

bool load_wii_data_dir(const std::string& data_dir, Memory& mem, WiiBootImage& out, std::string& error_out) {
    namespace fs = std::filesystem;
    HostPathResolver resolver;
    const fs::path root(data_dir);
    const fs::path sys_dir = resolver.resolve_child(root, "sys");
    const fs::path files_dir = resolver.resolve_child(root, "files");

    std::vector<uint8_t> dol;
    const fs::path main_dol_path = resolver.resolve_child(sys_dir, "main.dol");
    if (!read_file_bytes(main_dol_path, dol) || dol.size() < 0x100) {
        error_out = "Failed to load " + main_dol_path.string();
        return false;
    }

    mem.reset();
    out = WiiBootImage{};
    out.data_dir = data_dir;

    // 1. Zero BSS FIRST (CodeWarrior BSS span covers .bss/.sbss/.sbss2 and overlaps .sdata/.sdata2),
    //    then load all DOL text & data sections on top so initialized .sdata/.sdata2 are preserved!
    out.bss_addr = be32(dol.data() + 0xD8);
    out.bss_size = be32(dol.data() + 0xDC);
    out.entry_point = be32(dol.data() + 0xE0);
    uint32_t max_dol_end = 0x80004000u;
    if (out.bss_size > 0u) {
        if (!mem.zero_bytes(out.bss_addr, out.bss_size)) {
            error_out = "Failed to zero DOL BSS region";
            return false;
        }
        max_dol_end = std::max(max_dol_end, out.bss_addr + out.bss_size);
    }

    for (int i = 0; i < 7; ++i) {
        const uint32_t off = be32(dol.data() + 0x00 + i * 4);
        const uint32_t addr = be32(dol.data() + 0x48 + i * 4);
        const uint32_t sz = be32(dol.data() + 0x90 + i * 4);
        if (sz == 0u) continue;
        if (static_cast<size_t>(off) + sz > dol.size() || !mem.write_bytes(addr, dol.data() + off, sz)) {
            error_out = "Failed to load DOL .text" + std::to_string(i);
            return false;
        }
        max_dol_end = std::max(max_dol_end, addr + sz);
    }
    for (int i = 0; i < 11; ++i) {
        const uint32_t off = be32(dol.data() + 0x1C + i * 4);
        const uint32_t addr = be32(dol.data() + 0x64 + i * 4);
        const uint32_t sz = be32(dol.data() + 0xAC + i * 4);
        if (sz == 0u) continue;
        if (static_cast<size_t>(off) + sz > dol.size() || !mem.write_bytes(addr, dol.data() + off, sz)) {
            error_out = "Failed to load DOL .data" + std::to_string(i);
            return false;
        }
        max_dol_end = std::max(max_dol_end, addr + sz);
    }

    // 2. Load boot.bin at 0x80000000 (first 0x440 bytes, preserving game ID / magic)
    std::vector<uint8_t> boot_bin;
    uint32_t game_code = 0x5237434Au; // Default 'R7CJ'
    if (read_file_bytes(resolver.resolve_child(sys_dir, "boot.bin"), boot_bin) && !boot_bin.empty()) {
        const size_t n = std::min<size_t>(boot_bin.size(), 0x440u);
        if (!mem.write_bytes(0x80000000u, boot_bin.data(), n)) {
            error_out = "Failed to write boot.bin into MEM1";
            return false;
        }
        if (boot_bin.size() >= 4u) {
            game_code = be32(boot_bin.data());
        }
    }

    // 3. Load bi2.bin at top of MEM1 (0x817FE000), fst.bin directly below it,
    //    and reserve dedicated 16 KB ISR stacks below FST so interrupts never collide with main's stack.
    uint32_t top_mem1 = Memory::kMem1Base + Memory::kMem1Size; // 0x81800000
    auto reserve_top_mem1 = [&](size_t bytes, uint32_t& out_addr) -> bool {
        const size_t avail = static_cast<size_t>(top_mem1 - Memory::kMem1Base);
        if (bytes > avail) {
            return false;
        }
        top_mem1 = (top_mem1 - static_cast<uint32_t>(bytes)) & ~31u;
        out_addr = top_mem1;
        return true;
    };

    uint32_t bi2_addr = 0;
    std::vector<uint8_t> bi2_bin;
    if (read_file_bytes(resolver.resolve_child(sys_dir, "bi2.bin"), bi2_bin) && !bi2_bin.empty()) {
        if (!reserve_top_mem1(bi2_bin.size(), bi2_addr) || !mem.write_bytes(bi2_addr, bi2_bin.data(), bi2_bin.size())) {
            error_out = "Failed to load bi2.bin into MEM1";
            return false;
        }
    }

    std::vector<uint8_t> fst_bin;
    if (read_file_bytes(resolver.resolve_child(sys_dir, "fst.bin"), fst_bin) && !fst_bin.empty()) {
        if (!reserve_top_mem1(fst_bin.size(), out.fst_addr) ||
            !mem.write_bytes(out.fst_addr, fst_bin.data(), fst_bin.size())) {
            error_out = "Failed to load fst.bin into MEM1";
            return false;
        }
        out.fst_size = static_cast<uint32_t>(fst_bin.size());
        parse_fst(fst_bin, files_dir, resolver, out);
    }

    constexpr uint32_t kIsrStackSize = 0x4000u; // 16 KB each (grows downward)
    uint32_t audio_stack_base = 0;
    uint32_t dvd_stack_base = 0;
    if (!reserve_top_mem1(kIsrStackSize, audio_stack_base) || !reserve_top_mem1(kIsrStackSize, dvd_stack_base)) {
        error_out = "Insufficient MEM1 for runtime ISR stacks";
        return false;
    }
    out.audio_isr_stack_top = audio_stack_base + kIsrStackSize - 16u;
    out.dvd_isr_stack_top = dvd_stack_base + kIsrStackSize - 16u;

    // Leave 64KB stack space above DOL/BSS before MEM1 ArenaLo
    out.mem1_arena_lo = (max_dol_end + 0x10000u + 31u) & ~31u;
    out.mem1_arena_hi = top_mem1 & ~31u;
    if (out.mem1_arena_lo >= out.mem1_arena_hi) {
        error_out = "Invalid MEM1 arena bounds (DOL/FST exceeds MEM1)";
        return false;
    }

    // 4. Populate Wii OS Low-Memory globals (0x80000000..0x80003188)
    mem.write32(0x80000028u, Memory::kMem1Size);     // MEM1 physical size (24 MB)
    mem.write32(0x8000002Cu, 0x00000023u);           // Console type: Retail Wii (Hollywood)
    mem.write32(0x80000030u, out.mem1_arena_lo);     // ArenaLo
    mem.write32(0x80000034u, out.mem1_arena_hi);     // ArenaHi
    mem.write32(0x80000038u, out.fst_addr);          // FST location
    mem.write32(0x8000003Cu, out.fst_size);          // FST max length
    mem.write32(0x800000CCu, 0u);                    // VI TV mode: NTSC (0)
    mem.write32(0x800000ECu, 0x81800000u);           // Devkit / sim mem end
    mem.write32(0x800000F0u, Memory::kMem1Size);     // Simulated MEM1 size
    mem.write32(0x800000F4u, bi2_addr);              // BI2 pointer
    mem.write32(0x800000F8u, 243000000u);            // Bus clock speed (243 MHz)
    mem.write32(0x800000FCu, 729000000u);            // CPU clock speed (729 MHz)

    // Wii-specific extended low-memory region (0x80003100+)
    mem.write32(0x80003100u, Memory::kMem1Size);     // Physical MEM1 size
    mem.write32(0x80003104u, Memory::kMem1Size);     // Simulated MEM1 size
    mem.write32(0x80003108u, 0x81800000u);           // MEM1 end
    mem.write32(0x8000310Cu, out.mem1_arena_lo);     // MEM1 ArenaLo
    mem.write32(0x80003110u, out.mem1_arena_hi);     // MEM1 ArenaHi
    mem.write32(0x80003118u, Memory::kMem2Size);     // Physical MEM2 size (64 MB)
    mem.write32(0x8000311Cu, Memory::kMem2Size);     // Simulated MEM2 size (64 MB)
    mem.write32(0x80003120u, 0x93400000u);           // MEM2 end accessible to PPC
    mem.write32(0x80003124u, out.mem2_arena_lo);     // MEM2 ArenaLo
    mem.write32(0x80003128u, out.mem2_arena_hi);     // MEM2 ArenaHi
    mem.write32(0x80003130u, 0x933E0000u);           // IPC buffer start
    mem.write32(0x80003134u, 0x93400000u);           // IPC buffer end
    mem.write32(0x80003140u, 0x00240000u);           // IOS36 version
    mem.write32(0x80003144u, 0x00000000u);           // IOS build date
    mem.write32(0x80003180u, game_code);             // Game code from boot.bin
    mem.write32(0x80003184u, 0x80000000u);           // Legacy app type
    mem.write32(0x80003188u, 0x00240000u);           // Min IOS version

    return true;
}

} // namespace cr
