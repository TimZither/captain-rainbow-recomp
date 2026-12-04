#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>

#include "analyzer.hpp"
#include "dol.hpp"
#include "lifter.hpp"

namespace {

void print_usage(const char* argv0) {
    std::cerr << "Usage: " << argv0 << " --dol <path/to/main.dol> --out <output_dir> [--shard-size N] [--comments]\n";
}

} // namespace

int main(int argc, char** argv) {
    std::string dol_path;
    std::string out_dir;
    cr::recomp::EmitOptions opts;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--dol" && i + 1 < argc) {
            dol_path = argv[++i];
        } else if (arg == "--out" && i + 1 < argc) {
            out_dir = argv[++i];
        } else if (arg == "--shard-size" && i + 1 < argc) {
            opts.functions_per_shard = static_cast<size_t>(std::strtoull(argv[++i], nullptr, 10));
        } else if (arg == "--comments") {
            opts.emit_pc_comments = true;
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (dol_path.empty() || out_dir.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    cr::recomp::DolImage dol;
    std::string err;
    if (!dol.load_from_file(dol_path, err)) {
        std::cerr << "[cr-recomp] Error: " << err << "\n";
        return 1;
    }

    std::printf("[cr-recomp] Loaded DOL: entry=0x%08X, text_sections=%zu, data_sections=%zu, bss=0x%08X (0x%X bytes)\n",
                dol.entry_point(), dol.text_sections().size(), dol.data_sections().size(),
                dol.bss_address(), dol.bss_size());

    cr::recomp::Analyzer analyzer;
    const auto analysis = analyzer.analyze(dol);
    std::printf("[cr-recomp] Analysis: %zu functions (%zu from extabindex, %zu direct bl, %zu vtable/data ptrs, %zu jump tables)\n",
                analysis.functions.size(), analysis.extab_count,
                analysis.all_direct_call_targets.size(), analysis.vtable_entry_count,
                analysis.jump_table_count);

    cr::recomp::Lifter lifter;
    cr::recomp::LiftStats stats;
    if (!lifter.emit_project(dol, analysis, out_dir, stats, err, opts)) {
        std::cerr << "[cr-recomp] Emit error: " << err << "\n";
        return 1;
    }

    std::printf("[cr-recomp] Emitted %zu functions (%zu instructions, %zu unhandled)\n",
                stats.functions_lifted, stats.instructions_lifted, stats.unknown_instructions);
    if (!stats.unknown_opcodes.empty()) {
        std::printf("[cr-recomp] Unhandled primary opcode breakdown:\n");
        for (const auto& [op, cnt] : stats.unknown_opcodes) {
            std::printf("  op=%2u : %zu\n", op, cnt);
        }
    }
    return 0;
}
