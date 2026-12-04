#pragma once

#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "dol.hpp"

namespace cr::recomp {

struct JumpTable {
    uint32_t bctr_addr = 0;
    uint32_t table_addr = 0;
    std::vector<uint32_t> targets;
};

struct FunctionInfo {
    uint32_t start = 0;
    uint32_t end = 0; // exclusive
    std::string name;
    bool from_extab = false;
    bool is_hle = false;
    std::string hle_symbol;
    std::set<uint32_t> local_labels;
    std::unordered_map<uint32_t, JumpTable> jump_tables; // keyed by bctr_addr
};

struct AnalysisResult {
    std::vector<FunctionInfo> functions;
    std::unordered_map<uint32_t, size_t> func_by_start;
    std::unordered_set<uint32_t> all_direct_call_targets;
    size_t extab_count = 0;
    size_t jump_table_count = 0;
    size_t vtable_entry_count = 0;
};

class Analyzer {
public:
    AnalysisResult analyze(const DolImage& dol) const;
};

} // namespace cr::recomp
