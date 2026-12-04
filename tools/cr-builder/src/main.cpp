#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace fs = std::filesystem;

namespace {

#ifdef _WIN32
std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    int needed = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    UINT cp = CP_UTF8;
    if (needed <= 0) {
        cp = CP_ACP;
        needed = MultiByteToWideChar(cp, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
        if (needed <= 0) return {};
    }
    std::wstring w(static_cast<size_t>(needed), L'\0');
    MultiByteToWideChar(cp, 0, s.data(), static_cast<int>(s.size()), w.data(), needed);
    return w;
}
#endif

std::string quote_arg(const std::string& s) {
#ifdef _WIN32
    // Standard Windows CommandLineToArgvW escaping rules
    const bool needs_quotes = s.empty() || s.find_first_of(" \t\n\v\"") != std::string::npos;
    if (!needs_quotes) {
        return s;
    }
    std::string out = "\"";
    size_t backslashes = 0;
    for (char c : s) {
        if (c == '\\') {
            ++backslashes;
        } else if (c == '"') {
            out.append(backslashes * 2u + 1u, '\\');
            out.push_back('"');
            backslashes = 0;
        } else {
            if (backslashes > 0) {
                out.append(backslashes, '\\');
                backslashes = 0;
            }
            out.push_back(c);
        }
    }
    if (backslashes > 0) {
        out.append(backslashes * 2u, '\\');
    }
    out.push_back('"');
    return out;
#else
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out.push_back(c);
    }
    out.push_back('\'');
    return out;
#endif
}

int run_cmd(const std::vector<std::string>& args) {
    if (args.empty()) return 1;
    std::ostringstream oss;
    for (size_t i = 0; i < args.size(); ++i) {
        if (i > 0) oss << ' ';
        oss << quote_arg(args[i]);
    }
    const std::string cmd = oss.str();
    std::printf("[cr-builder] $ %s\n", cmd.c_str());
    std::fflush(stdout);
#ifdef _WIN32
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    std::wstring mutable_cmd = utf8_to_wide(cmd);
    if (!CreateProcessW(nullptr, mutable_cmd.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi)) {
        const DWORD err = GetLastError();
        std::cerr << "[cr-builder] Error: CreateProcessW failed for '" << args[0]
                  << "' (Win32 error " << err << ")\n";
        return 1;
    }
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD exit_code = 1;
    GetExitCodeProcess(pi.hProcess, &exit_code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return static_cast<int>(exit_code);
#else
    return std::system(cmd.c_str());
#endif
}

void print_usage(const char* argv0) {
    std::cerr
        << "Captain Rainbow Static Recompilation Importer & Builder\n"
        << "Usage:\n"
        << "  " << argv0 << " --data <extracted/DATA> --out <output_dir> [options]\n\n"
        << "Options:\n"
        << "  --data <dir>         Path to user-extracted decrypted Wii DATA/ directory\n"
        << "                       (must contain sys/boot.bin, sys/bi2.bin, sys/fst.bin, sys/main.dol, files/)\n"
        << "  --out <dir>          Output directory for generated sources, build tree, and dist/ package\n"
        << "  --build-type <type>  CMake build type: Release (default), RelWithDebInfo, Debug\n"
        << "  --generator <gen>    CMake generator override (default: Ninja if available)\n"
        << "  --cc <path>          Explicit C compiler path for CMake\n"
        << "  --cxx <path>         Explicit C++ compiler path for CMake\n"
        << "  --sdl3-src <dir>     Pre-fetched SDL3 source directory (skips FetchContent download)\n"
        << "  --jobs <N>           Parallel compile jobs (default: up to 6)\n"
        << "  --scale <1..4>       Default internal render scale in launcher (default: 2 = 1280x960)\n"
        << "  --recomp <path>      Explicit path to cr-recomp executable\n"
        << "  --source <dir>       Explicit path to captain-rainbow-recomp source root\n"
        << "  --recomp-only        Only generate C++ sources (skip CMake build & packaging)\n"
        << "  -h, --help           Show this help message\n";
}

bool read_boot_header(const fs::path& boot_bin, std::string& game_id, std::string& title) {
    std::ifstream ifs(boot_bin, std::ios::binary);
    if (!ifs) return false;
    std::array<char, 0x60> hdr{};
    ifs.read(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    if (ifs.gcount() < 0x40) return false;
    game_id.assign(hdr.data(), 6u);
    const char* title_ptr = hdr.data() + 0x20;
    size_t len = 0;
    while (len < 0x40 && title_ptr[len] != '\0') ++len;
    title.assign(title_ptr, len);
    return true;
}

std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

fs::path resolve_child_ci(const fs::path& dir, const std::string& name) {
    std::error_code ec;
    fs::path exact = dir / name;
    if (fs::exists(exact, ec)) {
        return exact;
    }
    const std::string want = to_lower_ascii(name);
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (to_lower_ascii(entry.path().filename().string()) == want) {
            return entry.path();
        }
    }
    return exact;
}

fs::path find_self_exe(const fs::path& argv0) {
    std::error_code ec;
#if defined(__linux__)
    const fs::path proc_exe = fs::read_symlink("/proc/self/exe", ec);
    if (!ec && !proc_exe.empty()) {
        return proc_exe;
    }
    ec.clear();
#endif
    return fs::weakly_canonical(argv0, ec);
}

fs::path find_recomp_binary(const fs::path& argv0, const fs::path& explicit_path) {
    if (!explicit_path.empty() && fs::exists(explicit_path)) {
        return fs::canonical(explicit_path);
    }
#ifdef _WIN32
    const std::string exe_name = "cr-recomp.exe";
#else
    const std::string exe_name = "cr-recomp";
#endif
    std::error_code ec;
    const fs::path self_dir = find_self_exe(argv0).parent_path();
    const std::vector<fs::path> candidates = {
        self_dir / exe_name,
        self_dir.parent_path() / "cr-recomp" / exe_name,
        self_dir.parent_path().parent_path() / "cr-recomp" / exe_name,
    };
    for (const auto& c : candidates) {
        if (fs::exists(c, ec)) {
            return fs::canonical(c, ec);
        }
    }
    return {};
}

fs::path find_cached_sdl3_src(const fs::path& argv0, const fs::path& source_dir, const fs::path& explicit_path) {
    std::error_code ec;
    if (!explicit_path.empty() && fs::exists(explicit_path / "CMakeLists.txt", ec)) {
        return fs::canonical(explicit_path, ec);
    }
    if (const char* env_sdl = std::getenv("FETCHCONTENT_SOURCE_DIR_SDL3"); env_sdl && env_sdl[0] != '\0') {
        const fs::path env_path(env_sdl);
        if (fs::exists(env_path / "CMakeLists.txt", ec)) {
            return fs::canonical(env_path, ec);
        }
    }
    std::vector<fs::path> candidates;
#ifdef CR_DEFAULT_BUILD_DIR
    candidates.push_back(fs::path(CR_DEFAULT_BUILD_DIR) / "_deps" / "sdl3-src");
#endif
    const fs::path self_dir = find_self_exe(argv0).parent_path();
    if (!self_dir.empty()) {
        candidates.push_back(self_dir.parent_path().parent_path() / "_deps" / "sdl3-src");
        candidates.push_back(self_dir.parent_path().parent_path().parent_path() / "_deps" / "sdl3-src");
    }
    if (!source_dir.empty()) {
        candidates.push_back(source_dir / "build" / "_deps" / "sdl3-src");
    }
    for (const auto& c : candidates) {
        if (fs::exists(c / "CMakeLists.txt", ec)) {
            return fs::canonical(c, ec);
        }
    }
    return {};
}

bool has_exe_in_path(const char* name) {
#ifdef _WIN32
    const std::wstring wname = utf8_to_wide(name);
    return !wname.empty() && SearchPathW(nullptr, wname.c_str(), L".exe", 0, nullptr, nullptr) != 0;
#else
    std::string check = std::string("command -v ") + name + " >/dev/null 2>&1";
    return std::system(check.c_str()) == 0;
#endif
}

bool has_ninja_in_path() {
    return has_exe_in_path("ninja");
}

bool has_cli_cxx_compiler(const fs::path& explicit_cxx) {
    std::error_code ec;
    if (!explicit_cxx.empty() && fs::exists(explicit_cxx, ec)) {
        return true;
    }
    if (const char* env_cxx = std::getenv("CXX"); env_cxx && env_cxx[0] != '\0') {
        return true;
    }
    return has_exe_in_path("clang++") || has_exe_in_path("g++") || has_exe_in_path("cl");
}

bool is_visual_studio_generator(const std::string& gen) {
    return gen.rfind("Visual Studio", 0) == 0;
}

} // namespace

int main(int argc, char** argv) {
    fs::path data_dir;
    fs::path out_dir;
    fs::path recomp_bin;
    fs::path source_dir;
    fs::path sdl3_src_dir;
    fs::path c_compiler;
    fs::path cxx_compiler;
    std::error_code init_ec;
#ifdef CR_DEFAULT_SOURCE_DIR
    source_dir = CR_DEFAULT_SOURCE_DIR;
#endif
#ifdef CR_DEFAULT_C_COMPILER
    if (!std::getenv("CC") && fs::exists(CR_DEFAULT_C_COMPILER, init_ec)) {
        c_compiler = CR_DEFAULT_C_COMPILER;
    }
#endif
#ifdef CR_DEFAULT_CXX_COMPILER
    if (!std::getenv("CXX") && fs::exists(CR_DEFAULT_CXX_COMPILER, init_ec)) {
        cxx_compiler = CR_DEFAULT_CXX_COMPILER;
    }
#endif
    std::string build_type = "Release";
    std::string generator;
    uint32_t jobs = std::clamp(std::thread::hardware_concurrency(), 1u, 6u);
    uint32_t default_scale = 2u;
    bool recomp_only = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--data" && i + 1 < argc) {
            data_dir = argv[++i];
        } else if (arg == "--out" && i + 1 < argc) {
            out_dir = argv[++i];
        } else if (arg == "--build-type" && i + 1 < argc) {
            build_type = argv[++i];
        } else if (arg == "--generator" && i + 1 < argc) {
            generator = argv[++i];
        } else if (arg == "--cc" && i + 1 < argc) {
            c_compiler = argv[++i];
        } else if (arg == "--cxx" && i + 1 < argc) {
            cxx_compiler = argv[++i];
        } else if (arg == "--sdl3-src" && i + 1 < argc) {
            sdl3_src_dir = argv[++i];
        } else if (arg == "--jobs" && i + 1 < argc) {
            jobs = std::max(1u, static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10)));
        } else if (arg == "--scale" && i + 1 < argc) {
            default_scale = std::clamp(static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10)), 1u, 4u);
        } else if (arg == "--recomp" && i + 1 < argc) {
            recomp_bin = argv[++i];
        } else if (arg == "--source" && i + 1 < argc) {
            source_dir = argv[++i];
        } else if (arg == "--recomp-only") {
            recomp_only = true;
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "[cr-builder] Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (data_dir.empty() || out_dir.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    // Convenience: if user pointed at parent folder containing DATA/ (case-insensitive on Linux), accept it
    auto has_main_dol = [](const fs::path& base) {
        std::error_code e;
        const fs::path sdir = resolve_child_ci(base, "sys");
        return fs::exists(resolve_child_ci(sdir, "main.dol"), e);
    };
    if (!has_main_dol(data_dir)) {
        const fs::path nested_data = resolve_child_ci(data_dir, "DATA");
        if (has_main_dol(nested_data)) {
            data_dir = nested_data;
        }
    }

    std::error_code ec;
    data_dir = fs::canonical(data_dir, ec);
    if (ec) {
        std::cerr << "[cr-builder] Error: DATA directory does not exist: " << data_dir << "\n";
        return 1;
    }

    // 1. Validate required decrypted Wii disc files (key-free, case-insensitive for Linux FS)
    const fs::path sys_dir = resolve_child_ci(data_dir, "sys");
    const fs::path boot_bin = resolve_child_ci(sys_dir, "boot.bin");
    const fs::path bi2_bin = resolve_child_ci(sys_dir, "bi2.bin");
    const fs::path fst_bin = resolve_child_ci(sys_dir, "fst.bin");
    const fs::path main_dol = resolve_child_ci(sys_dir, "main.dol");
    const fs::path files_dir = resolve_child_ci(data_dir, "files");

    for (const auto& req : {boot_bin, bi2_bin, fst_bin, main_dol, files_dir}) {
        if (!fs::exists(req)) {
            std::cerr << "[cr-builder] Error: Missing required extracted Wii file/directory: " << req << "\n"
                      << "  Please extract your legally acquired Captain Rainbow Wii disc using Dolphin\n"
                      << "  (Right-click game -> Properties -> Filesystem -> Extract Entire Disc) and pass the DATA/ folder.\n";
            return 1;
        }
    }

    std::string game_id, title;
    if (!read_boot_header(boot_bin, game_id, title)) {
        std::cerr << "[cr-builder] Error: Failed to read " << boot_bin << "\n";
        return 1;
    }

    std::printf("[cr-builder] Verified extracted Wii dump:\n");
    std::printf("  DATA dir : %s\n", data_dir.string().c_str());
    std::printf("  Game ID  : %s\n", game_id.c_str());
    std::printf("  Title    : %s\n", title.c_str());
    std::printf("  main.dol : %llu bytes\n", static_cast<unsigned long long>(fs::file_size(main_dol)));

    if (game_id != "R7CJ01") {
        std::cerr << "[cr-builder] Warning: Expected Game ID 'R7CJ01' (Captain Rainbow), found '"
                  << game_id << "'. Continuing anyway, but SDK hook addresses target R7CJ01.\n";
    }

    // 2. Locate cr-recomp and source tree
    recomp_bin = find_recomp_binary(argv[0], recomp_bin);
    if (recomp_bin.empty()) {
        std::cerr << "[cr-builder] Error: Could not locate cr-recomp executable. Pass --recomp <path>.\n";
        return 1;
    }
    if (source_dir.empty() || !fs::exists(source_dir / "CMakeLists.txt")) {
        std::cerr << "[cr-builder] Error: Could not locate captain-rainbow-recomp source root. Pass --source <dir>.\n";
        return 1;
    }

    fs::create_directories(out_dir, ec);
    if (ec) {
        std::cerr << "[cr-builder] Error: Failed to create output directory " << out_dir << ": " << ec.message() << "\n";
        return 1;
    }
    out_dir = fs::canonical(out_dir, ec);
    if (ec) {
        std::cerr << "[cr-builder] Error: Failed to resolve output directory " << out_dir << ": " << ec.message() << "\n";
        return 1;
    }
    const fs::path gen_dir = out_dir / "generated";
    const fs::path build_dir = out_dir / "build";
    const fs::path dist_dir = out_dir / "dist";

    // 3. Run static recompiler (cr-recomp)
    std::printf("\n[cr-builder] Step 1/3: Statically recompiling PowerPC main.dol -> C++20...\n");
    if (run_cmd({recomp_bin.string(), "--dol", main_dol.string(), "--out", gen_dir.string()}) != 0) {
        std::cerr << "[cr-builder] Error: cr-recomp failed.\n";
        return 1;
    }

    if (recomp_only) {
        std::printf("[cr-builder] Done (--recomp-only). Generated C++20 project in: %s\n", gen_dir.string().c_str());
        return 0;
    }

    // 4. Configure and compile native cr-player executable via CMake
    std::printf("\n[cr-builder] Step 2/3: Configuring and building native cr-player (%s)...\n", build_type.c_str());
    std::vector<std::string> cfg_cmd = {
        "cmake",
        "-S", source_dir.generic_string(),
        "-B", build_dir.generic_string(),
        "-DCR_RECOMP_GENERATED_DIR=" + gen_dir.generic_string(),
        "-DCR_BUILD_TESTS=OFF",
        "-DCMAKE_BUILD_TYPE=" + build_type,
    };

    const fs::path cached_sdl3 = find_cached_sdl3_src(argv[0], source_dir, sdl3_src_dir);
    if (!cached_sdl3.empty()) {
        std::printf("[cr-builder] Reusing cached SDL3 source: %s\n", cached_sdl3.string().c_str());
        cfg_cmd.push_back("-DFETCHCONTENT_SOURCE_DIR_SDL3=" + cached_sdl3.generic_string());
    }

    std::string chosen_gen = generator;
    if (chosen_gen.empty() && has_ninja_in_path() && has_cli_cxx_compiler(cxx_compiler)) {
        chosen_gen = "Ninja";
    }
    if (!chosen_gen.empty()) {
        cfg_cmd.push_back("-G");
        cfg_cmd.push_back(chosen_gen);
    }

    if (!is_visual_studio_generator(chosen_gen)) {
        if (!c_compiler.empty() && fs::exists(c_compiler, ec)) {
            cfg_cmd.push_back("-DCMAKE_C_COMPILER=" + c_compiler.generic_string());
        }
        if (!cxx_compiler.empty() && fs::exists(cxx_compiler, ec)) {
            cfg_cmd.push_back("-DCMAKE_CXX_COMPILER=" + cxx_compiler.generic_string());
        }
    }

    if (run_cmd(cfg_cmd) != 0) {
        std::cerr << "[cr-builder] Error: CMake configure failed.\n";
        return 1;
    }

    std::vector<std::string> build_cmd = {
        "cmake",
        "--build", build_dir.string(),
        "--target", "cr-player",
        "--config", build_type,
        "--parallel", std::to_string(jobs),
    };
    if (run_cmd(build_cmd) != 0) {
        std::cerr << "[cr-builder] Error: CMake build failed.\n";
        return 1;
    }

    // 5. Stage finished native player and launcher script in dist/
    std::printf("\n[cr-builder] Step 3/3: Packaging native player into %s...\n", dist_dir.string().c_str());
    fs::create_directories(dist_dir / "saves", ec);

#ifdef _WIN32
    const std::string player_name = "cr-player.exe";
#else
    const std::string player_name = "cr-player";
#endif
    const std::vector<fs::path> built_candidates = {
        build_dir / "tools" / "cr-player" / player_name,
        build_dir / "tools" / "cr-player" / build_type / player_name,
    };
    fs::path built_player;
    for (const auto& c : built_candidates) {
        if (fs::exists(c)) {
            built_player = c;
            break;
        }
    }
    if (built_player.empty()) {
        std::cerr << "[cr-builder] Error: Built cr-player binary not found in " << build_dir << "\n";
        return 1;
    }

    const fs::path dst_player = dist_dir / player_name;
    fs::copy_file(built_player, dst_player, fs::copy_options::overwrite_existing, ec);
    if (ec) {
        std::cerr << "[cr-builder] Error: Failed to copy cr-player: " << ec.message() << "\n";
        return 1;
    }
#ifndef _WIN32
    fs::permissions(dst_player,
                    fs::perms::owner_read | fs::perms::owner_write | fs::perms::owner_exec |
                        fs::perms::group_read | fs::perms::group_exec |
                        fs::perms::others_read | fs::perms::others_exec,
                    fs::perm_options::replace, ec);
#endif

#ifdef _WIN32
    // Copy SDL3.dll alongside cr-player.exe if dynamically linked
    const fs::path sdl_dll = built_player.parent_path() / "SDL3.dll";
    if (fs::exists(sdl_dll)) {
        fs::copy_file(sdl_dll, dist_dir / "SDL3.dll", fs::copy_options::overwrite_existing, ec);
    }
    const fs::path launcher = dist_dir / "play.bat";
    {
        std::ofstream ofs(launcher);
        ofs << "@echo off\r\n"
            << "chcp 65001 >nul\r\n"
            << "setlocal\r\n"
            << "set DIR=%~dp0\r\n"
            << "\"%DIR%cr-player.exe\" --data \"" << data_dir.string()
            << "\" --save-dir \"%DIR%saves\\R7CJ01\" --scale " << default_scale << " --no-mmio-log %*\r\n";
        if (!ofs) {
            std::cerr << "[cr-builder] Error: Failed to write launcher script: " << launcher << "\n";
            return 1;
        }
    }
#else
    const fs::path launcher = dist_dir / "play.sh";
    {
        std::ofstream ofs(launcher);
        ofs << "#!/usr/bin/env bash\n"
            << "set -euo pipefail\n"
            << "DIR=\"$(cd \"$(dirname \"${BASH_SOURCE[0]}\")\" && pwd)\"\n"
            << "exec \"$DIR/cr-player\" --data " << quote_arg(data_dir.string())
            << " --save-dir \"$DIR/saves/R7CJ01\" --scale " << default_scale
            << " --no-mmio-log \"$@\"\n";
        if (!ofs) {
            std::cerr << "[cr-builder] Error: Failed to write launcher script: " << launcher << "\n";
            return 1;
        }
    }
    fs::permissions(launcher,
                    fs::perms::owner_read | fs::perms::owner_write | fs::perms::owner_exec |
                        fs::perms::group_read | fs::perms::group_exec |
                        fs::perms::others_read | fs::perms::others_exec,
                    fs::perm_options::replace, ec);
#endif

    std::printf("\n[cr-builder] SUCCESS! Native Captain Rainbow build is ready:\n");
    std::printf("  Executable : %s\n", dst_player.string().c_str());
    std::printf("  Launcher   : %s\n", launcher.string().c_str());
    std::printf("  Saves dir  : %s\n", (dist_dir / "saves" / "R7CJ01").string().c_str());
    return 0;
}
