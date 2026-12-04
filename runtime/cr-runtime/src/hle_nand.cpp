#include "cr/hle_nand.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <unordered_map>
#include <vector>

#include "cr/hle.hpp"
#include "cr/os_threads.hpp"

namespace cr::hle {

namespace {

namespace fs = std::filesystem;

constexpr int32_t kNandResultOk = 0;
constexpr int32_t kNandResultExists = -6;
constexpr int32_t kNandResultInvalid = -8;
constexpr int32_t kNandResultNoExists = -12;
constexpr int32_t kNandResultAccess = -1;

constexpr const char* kWiiHomeDir = "/title/00010000/5237434a/data";

struct OpenNandFile {
    fs::path host_path;
    fs::path active_path; // staged temp path for safe-write, or host_path for read-only
    std::fstream stream;
    uint8_t mode = 0; // 1=R, 2=W, 3=RW
    bool staged = false;
    enum class LastOp { None, Read, Write } last_op = LastOp::None;
};

struct NandState {
    detail::HostMutex mtx;
    fs::path save_root;
    std::string cwd = kWiiHomeDir;
    int32_t next_fd = 1;
    std::unordered_map<int32_t, std::unique_ptr<OpenNandFile>> files;
};

NandState& nand_state() {
    static NandState st;
    return st;
}

bool copy_file_bytes(const fs::path& src, const fs::path& dst) {
    std::ifstream in(src, std::ios::binary);
    if (!in.is_open()) {
        return false;
    }
    std::ofstream out(dst, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        return false;
    }
    char buf[4096];
    while (in.read(buf, sizeof(buf)) || in.gcount() > 0) {
        out.write(buf, in.gcount());
        if (!out) {
            return false;
        }
    }
    return !in.bad() && out.good();
}

// Resolve a Wii NAND path relative to st.cwd into a clean path strictly inside st.save_root.
// Returns empty path if the resolved target would be empty or point at save_root itself.
fs::path resolve_nand_path_locked(const NandState& st, const std::string& raw_path) {
    if (raw_path.empty()) {
        return {};
    }
    std::string combined = raw_path;
    if (combined.front() != '/') {
        combined = st.cwd + "/" + combined;
    }

    // Strip Wii home dir prefix only at a full path component boundary
    const size_t home_len = std::strlen(kWiiHomeDir);
    if (combined.rfind(kWiiHomeDir, 0) == 0 &&
        (combined.size() == home_len || combined[home_len] == '/')) {
        combined = combined.substr(home_len);
    }

    // Normalize components cleanly (resolve "." and ".." without escaping root)
    std::vector<std::string> parts;
    for (const auto& part : fs::path(combined)) {
        const std::string s = part.string();
        if (s.empty() || s == "/" || s == ".") {
            continue;
        }
        if (s == "..") {
            if (parts.empty()) {
                return {}; // Reject path traversal escaping save_root
            }
            parts.pop_back();
            continue;
        }
        parts.push_back(s);
    }
    if (parts.empty()) {
        return {};
    }
    fs::path clean;
    for (const auto& p : parts) {
        clean /= p;
    }
    return st.save_root / clean;
}

void write_guest_cstring(Memory& mem, uint32_t dst, const std::string& s) {
    for (size_t i = 0; i < s.size(); ++i) {
        mem.write8(dst + static_cast<uint32_t>(i), static_cast<uint8_t>(s[i]));
    }
    mem.write8(dst + static_cast<uint32_t>(s.size()), 0u);
}

void hle_nand_init(PpcContext& ctx, Memory& mem) {
    auto& st = nand_state();
    detail::HostLockGuard lk(st.mtx);
    std::error_code ec;
    fs::create_directories(st.save_root, ec);
    // Mark NAND initialized in RVL SDK state globals
    mem.write32(ctx.r[13] - 24864u, 2u); // NAND_STATE_INITIALIZED
    write_guest_cstring(mem, 0x8056AA20u, kWiiHomeDir);
    std::printf("[NAND] NANDInit() -> root='%s'\n", st.save_root.string().c_str());
    ctx.r[3] = static_cast<uint32_t>(kNandResultOk);
}

void hle_nand_get_home_dir(PpcContext& ctx, Memory& mem) {
    const uint32_t dst = ctx.r[3];
    if (dst != 0u) {
        write_guest_cstring(mem, dst, kWiiHomeDir);
    }
    ctx.r[3] = static_cast<uint32_t>(kNandResultOk);
}

void hle_nand_change_dir(PpcContext& ctx, Memory& mem) {
    auto& st = nand_state();
    detail::HostLockGuard lk(st.mtx);
    const std::string raw = read_guest_cstring(mem, ctx.r[3]);
    if (raw.empty()) {
        ctx.r[3] = static_cast<uint32_t>(kNandResultInvalid);
        return;
    }
    std::string combined = (raw.front() == '/') ? raw : (st.cwd + "/" + raw);
    const size_t home_len = std::strlen(kWiiHomeDir);
    if (combined.rfind(kWiiHomeDir, 0) == 0 &&
        (combined.size() == home_len || combined[home_len] == '/')) {
        combined = combined.substr(home_len);
    }
    std::vector<std::string> parts;
    for (const auto& part : fs::path(combined)) {
        const std::string s = part.string();
        if (s.empty() || s == "/" || s == ".") {
            continue;
        }
        if (s == "..") {
            if (parts.empty()) {
                ctx.r[3] = static_cast<uint32_t>(kNandResultInvalid);
                return;
            }
            parts.pop_back();
            continue;
        }
        parts.push_back(s);
    }
    std::string normalized = kWiiHomeDir;
    for (const auto& p : parts) {
        normalized += "/";
        normalized += p;
    }
    st.cwd = std::move(normalized);
    ctx.r[3] = static_cast<uint32_t>(kNandResultOk);
}

void hle_nand_check(PpcContext& ctx, Memory& mem) {
    // s32 NANDCheck(u32 fsblock, u32 inode, u32* answer)
    const uint32_t answer_ptr = ctx.r[5];
    if (answer_ptr != 0u) {
        mem.write32(answer_ptr, 0u); // 0 = sufficient blocks & inodes
    }
    ctx.r[3] = static_cast<uint32_t>(kNandResultOk);
}

void hle_nand_get_available_area(PpcContext& ctx, Memory& mem) {
    // s32 NANDGetAvailableArea(u32* fsblocks, u32* inodes)
    if (ctx.r[3] != 0u) mem.write32(ctx.r[3], 4096u);
    if (ctx.r[4] != 0u) mem.write32(ctx.r[4], 256u);
    ctx.r[3] = static_cast<uint32_t>(kNandResultOk);
}

void hle_nand_create(PpcContext& ctx, Memory& mem) {
    // s32 NANDCreate(const char* path, u8 perm, u8 attr)
    auto& st = nand_state();
    detail::HostLockGuard lk(st.mtx);
    const std::string path = read_guest_cstring(mem, ctx.r[3]);
    const fs::path hp = resolve_nand_path_locked(st, path);
    if (hp.empty()) {
        ctx.r[3] = static_cast<uint32_t>(kNandResultInvalid);
        return;
    }
    std::error_code ec;
    if (fs::exists(hp, ec)) {
        ctx.r[3] = static_cast<uint32_t>(kNandResultExists);
        return;
    }
    fs::create_directories(hp.parent_path(), ec);
    if (ec) {
        ctx.r[3] = static_cast<uint32_t>(kNandResultAccess);
        return;
    }
    std::ofstream ofs(hp, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        ctx.r[3] = static_cast<uint32_t>(kNandResultAccess);
        return;
    }
    ctx.r[3] = static_cast<uint32_t>(kNandResultOk);
}

void hle_nand_delete(PpcContext& ctx, Memory& mem) {
    // s32 NANDDelete(const char* path)
    auto& st = nand_state();
    detail::HostLockGuard lk(st.mtx);
    const std::string path = read_guest_cstring(mem, ctx.r[3]);
    const fs::path hp = resolve_nand_path_locked(st, path);
    if (hp.empty()) {
        ctx.r[3] = static_cast<uint32_t>(kNandResultInvalid);
        return;
    }
    std::error_code ec;
    if (!fs::exists(hp, ec)) {
        ctx.r[3] = static_cast<uint32_t>(kNandResultNoExists);
        return;
    }
    if (!fs::remove(hp, ec) || ec) {
        ctx.r[3] = static_cast<uint32_t>(kNandResultAccess);
        return;
    }
    ctx.r[3] = static_cast<uint32_t>(kNandResultOk);
}

void hle_nand_safe_open(PpcContext& ctx, Memory& mem) {
    // s32 NANDSafeOpen(const char* path, NANDFileInfo* info, u8 accType, void* buf, u32 length)
    auto& st = nand_state();
    detail::HostLockGuard lk(st.mtx);
    const std::string path = read_guest_cstring(mem, ctx.r[3]);
    const uint32_t info_ptr = ctx.r[4];
    const uint8_t acc = static_cast<uint8_t>(ctx.r[5] & 0xFFu);
    if (info_ptr == 0u || !mem.translate_range(info_ptr, 0x8Cu) || (acc != 1u && acc != 2u && acc != 3u)) {
        ctx.r[3] = static_cast<uint32_t>(kNandResultInvalid);
        return;
    }
    const fs::path hp = resolve_nand_path_locked(st, path);
    if (hp.empty()) {
        ctx.r[3] = static_cast<uint32_t>(kNandResultInvalid);
        return;
    }
    std::error_code ec;
    if (!fs::exists(hp, ec)) {
        ctx.r[3] = static_cast<uint32_t>(kNandResultNoExists);
        return;
    }

    auto f = std::make_unique<OpenNandFile>();
    f->host_path = hp;
    f->mode = acc;
    if (acc == 1u) {
        f->active_path = hp;
        f->staged = false;
        f->stream.open(f->active_path, std::ios::binary | std::ios::in);
    } else {
        // Stage safe-write in a sibling temp file so NANDSafeCancel discards uncommitted writes
        const int32_t tmp_id = st.next_fd;
        f->active_path = hp;
        f->active_path += ".tmp_" + std::to_string(tmp_id);
        f->staged = true;
        if (!copy_file_bytes(hp, f->active_path)) {
            fs::remove(f->active_path, ec);
            ctx.r[3] = static_cast<uint32_t>(kNandResultAccess);
            return;
        }
        // Wii NANDSafeOpen(NAND_ACCESS_WRITE) opens at offset 0 for in-place overwrite without truncating
        const std::ios::openmode om = std::ios::binary | std::ios::in | std::ios::out;
        f->stream.open(f->active_path, om);
        if (!f->stream.is_open()) {
            fs::remove(f->active_path, ec);
        }
    }
    if (!f->stream.is_open()) {
        ctx.r[3] = static_cast<uint32_t>(kNandResultAccess);
        return;
    }

    const int32_t fd = st.next_fd++;
    st.files[fd] = std::move(f);
    mem.zero_bytes(info_ptr, 0x8Cu);
    mem.write32(info_ptr + 0x00u, static_cast<uint32_t>(fd));
    mem.write8(info_ptr + 0x8Au, acc);
    mem.write8(info_ptr + 0x8Bu, 2u); // stage = OPENED
    ctx.r[3] = static_cast<uint32_t>(kNandResultOk);
}

void hle_nand_read(PpcContext& ctx, Memory& mem) {
    // s32 NANDRead(NANDFileInfo* info, void* buf, u32 length)
    auto& st = nand_state();
    detail::HostLockGuard lk(st.mtx);
    const uint32_t info_ptr = ctx.r[3];
    const uint32_t buf_ptr = ctx.r[4];
    const uint32_t len = ctx.r[5];
    if (info_ptr == 0u || (len > 0u && !mem.translate_range(buf_ptr, len))) {
        ctx.r[3] = static_cast<uint32_t>(kNandResultInvalid);
        return;
    }
    const int32_t fd = static_cast<int32_t>(mem.read32(info_ptr));
    auto it = st.files.find(fd);
    if (it == st.files.end()) {
        ctx.r[3] = static_cast<uint32_t>(kNandResultInvalid);
        return;
    }
    OpenNandFile& file = *it->second;
    if ((file.mode & 1u) == 0u) {
        ctx.r[3] = static_cast<uint32_t>(kNandResultAccess);
        return;
    }
    if (file.last_op == OpenNandFile::LastOp::Write) {
        file.stream.seekg(file.stream.tellp());
    }
    file.last_op = OpenNandFile::LastOp::Read;

    constexpr uint32_t kChunk = 65536u;
    std::vector<uint8_t> tmp(std::min(len, kChunk));
    uint32_t total_read = 0u;
    while (total_read < len) {
        const uint32_t want = std::min(len - total_read, kChunk);
        file.stream.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(want));
        const auto got = static_cast<uint32_t>(file.stream.gcount());
        if (got > 0u) {
            if (!mem.write_bytes(buf_ptr + total_read, tmp.data(), got)) {
                ctx.r[3] = static_cast<uint32_t>(kNandResultInvalid);
                return;
            }
            total_read += got;
        }
        if (got < want) {
            file.stream.clear();
            break;
        }
    }
    ctx.r[3] = total_read;
}

void hle_nand_write(PpcContext& ctx, Memory& mem) {
    // s32 NANDWrite(NANDFileInfo* info, const void* buf, u32 length)
    auto& st = nand_state();
    detail::HostLockGuard lk(st.mtx);
    const uint32_t info_ptr = ctx.r[3];
    const uint32_t buf_ptr = ctx.r[4];
    const uint32_t len = ctx.r[5];
    if (info_ptr == 0u) {
        ctx.r[3] = static_cast<uint32_t>(kNandResultInvalid);
        return;
    }
    const uint8_t* src = (len > 0u) ? mem.translate_range(buf_ptr, len) : nullptr;
    if (len > 0u && !src) {
        ctx.r[3] = static_cast<uint32_t>(kNandResultInvalid);
        return;
    }
    const int32_t fd = static_cast<int32_t>(mem.read32(info_ptr));
    auto it = st.files.find(fd);
    if (it == st.files.end()) {
        ctx.r[3] = static_cast<uint32_t>(kNandResultInvalid);
        return;
    }
    OpenNandFile& file = *it->second;
    if ((file.mode & 2u) == 0u) {
        ctx.r[3] = static_cast<uint32_t>(kNandResultAccess);
        return;
    }
    if (file.last_op == OpenNandFile::LastOp::Read) {
        file.stream.seekp(file.stream.tellg());
    }
    file.last_op = OpenNandFile::LastOp::Write;

    if (len > 0u) {
        file.stream.write(reinterpret_cast<const char*>(src), static_cast<std::streamsize>(len));
        file.stream.flush();
        if (!file.stream) {
            ctx.r[3] = static_cast<uint32_t>(kNandResultAccess);
            return;
        }
    }
    ctx.r[3] = len;
}

void hle_nand_get_length(PpcContext& ctx, Memory& mem) {
    // s32 NANDGetLength(NANDFileInfo* info, u32* length)
    auto& st = nand_state();
    detail::HostLockGuard lk(st.mtx);
    const uint32_t info_ptr = ctx.r[3];
    const uint32_t out_ptr = ctx.r[4];
    if (info_ptr == 0u) {
        ctx.r[3] = static_cast<uint32_t>(kNandResultInvalid);
        return;
    }
    const int32_t fd = static_cast<int32_t>(mem.read32(info_ptr));
    auto it = st.files.find(fd);
    if (it == st.files.end()) {
        ctx.r[3] = static_cast<uint32_t>(kNandResultInvalid);
        return;
    }
    it->second->stream.flush();
    std::error_code ec;
    const auto fsz = fs::file_size(it->second->active_path, ec);
    if (ec) {
        ctx.r[3] = static_cast<uint32_t>(kNandResultAccess);
        return;
    }
    if (out_ptr != 0u) {
        mem.write32(out_ptr, static_cast<uint32_t>(fsz));
    }
    ctx.r[3] = static_cast<uint32_t>(kNandResultOk);
}

void close_nand_file(PpcContext& ctx, Memory& mem, bool commit) {
    auto& st = nand_state();
    detail::HostLockGuard lk(st.mtx);
    const uint32_t info_ptr = ctx.r[3];
    if (info_ptr == 0u) {
        ctx.r[3] = static_cast<uint32_t>(kNandResultInvalid);
        return;
    }
    const int32_t fd = static_cast<int32_t>(mem.read32(info_ptr));
    auto it = st.files.find(fd);
    if (it == st.files.end()) {
        ctx.r[3] = static_cast<uint32_t>(kNandResultInvalid);
        return;
    }
    int32_t res = kNandResultOk;
    {
        OpenNandFile& file = *it->second;
        file.stream.flush();
        file.stream.close();
        if (file.staged) {
            std::error_code ec;
            if (commit) {
                fs::rename(file.active_path, file.host_path, ec);
                if (ec) {
                    // Fallback copy+remove across filesystems if rename fails
                    const bool copied = copy_file_bytes(file.active_path, file.host_path);
                    std::error_code rm_ec;
                    fs::remove(file.active_path, rm_ec);
                    if (!copied) {
                        res = kNandResultAccess;
                    }
                }
            } else {
                fs::remove(file.active_path, ec);
            }
        }
        st.files.erase(it);
    }
    mem.write32(info_ptr, 0xFFFFFFFFu);
    ctx.r[3] = static_cast<uint32_t>(res);
}

void hle_nand_safe_close(PpcContext& ctx, Memory& mem) {
    close_nand_file(ctx, mem, true);
}

void hle_nand_safe_cancel(PpcContext& ctx, Memory& mem) {
    close_nand_file(ctx, mem, false);
}

} // namespace

void shutdown_nand() {
    auto& st = nand_state();
    detail::HostLockGuard lk(st.mtx);
    for (auto& [fd, file] : st.files) {
        if (!file) continue;
        file->stream.flush();
        file->stream.close();
        if (file->staged) {
            std::error_code ec;
            fs::remove(file->active_path, ec);
        }
    }
    st.files.clear();
}

void install_nand_hooks(DispatchTable& table, const std::string& save_root) {
    shutdown_nand();
    auto& st = nand_state();
    detail::HostLockGuard lk(st.mtx);
    st.save_root = save_root.empty() ? fs::path("saves/R7CJ01") : fs::path(save_root);
    st.cwd = kWiiHomeDir;
    st.next_fd = 1;

    table.register_hle(0x802826E0u, &hle_nand_init);
    table.register_hle(0x80282C38u, &hle_nand_get_home_dir);
    table.register_hle(0x80282B78u, &hle_nand_change_dir);
    table.register_hle(0x802832B8u, &hle_nand_check);
    table.register_hle(0x802833C0u, &hle_nand_get_available_area);
    table.register_hle(0x802807DCu, &hle_nand_create);
    table.register_hle(0x8028093Cu, &hle_nand_delete);
    table.register_hle(0x8028185Cu, &hle_nand_safe_open);
    table.register_hle(0x80280B44u, &hle_nand_read);
    table.register_hle(0x80280C24u, &hle_nand_write);
    table.register_hle(0x80280F58u, &hle_nand_get_length);
    table.register_hle(0x80281C10u, &hle_nand_safe_close);
    table.register_hle(0x80281E48u, &hle_nand_safe_cancel);
}

} // namespace cr::hle
