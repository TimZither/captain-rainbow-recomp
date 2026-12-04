#pragma once

#include <cstdint>
#include <ostream>
#include <string>
#include <unordered_map>

#include "analyzer.hpp"
#include "dol.hpp"

namespace cr::recomp {

struct LiftStats {
    size_t functions_lifted = 0;
    size_t instructions_lifted = 0;
    size_t unknown_instructions = 0;
    std::unordered_map<uint32_t, size_t> unknown_opcodes;
};

struct EmitOptions {
    size_t functions_per_shard = 250;
    bool emit_pc_comments = false;
};

class Lifter {
public:
    // Lift a single instruction to C++ statements (also usable directly by unit tests).
    bool lift_instruction(uint32_t pc,
                          uint32_t raw_insn,
                          const FunctionInfo& fn,
                          const AnalysisResult& analysis,
                          std::ostream& out,
                          LiftStats& stats) const;

    // Emit a complete C++ function body.
    void emit_function(const DolImage& dol,
                       const FunctionInfo& fn,
                       const AnalysisResult& analysis,
                       std::ostream& out,
                       LiftStats& stats,
                       const EmitOptions& opts = {}) const;

    // Emit sharded C++20 files + header + registration unit + generated CMakeLists.txt
    bool emit_project(const DolImage& dol,
                      const AnalysisResult& analysis,
                      const std::string& output_dir,
                      LiftStats& stats,
                      std::string& error_out,
                      const EmitOptions& opts = {}) const;
};

} // namespace cr::recomp
