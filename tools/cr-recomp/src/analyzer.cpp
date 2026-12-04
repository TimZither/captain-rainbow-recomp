#include "analyzer.hpp"

#include <algorithm>
#include <cstdio>
#include <map>

#include "ppc_decode.hpp"

namespace cr::recomp {

namespace {

bool is_valid_insn_word(uint32_t w) noexcept {
    if (w == 0) {
        return false;
    }
    const uint32_t op = (w >> 26u) & 0x3Fu;
    return op != 0u && op != 1u && op != 5u && op != 6u && op != 9u && op != 22u && op != 58u && op != 62u;
}

bool looks_like_prologue_or_fn_start(const DolImage& dol, uint32_t va) noexcept {
    const auto w = dol.read32(va);
    if (!w || !is_valid_insn_word(*w)) {
        return false;
    }
    // Check if previous word is padding (0), blr (0x4E800020), bctr (0x4E800420), or unconditional b
    if (const auto prev = dol.read32(va - 4u)) {
        if (*prev == 0u || *prev == 0x4E800020u || *prev == 0x4E800420u) {
            return true;
        }
        const PpcInsn pi{*prev};
        if (pi.op() == 18u && !pi.lk()) {
            return true;
        }
    } else {
        // Start of section
        return true;
    }

    // Or check common CodeWarrior prologue opcodes: stwu r1, mflr r0, mr, lis, li, lwz, b, blr
    const PpcInsn insn{*w};
    if (insn.op() == 37u && insn.rS() == 1u && insn.rA() == 1u && insn.simm() < 0) {
        return true; // stwu r1, -N(r1)
    }
    if (*w == 0x7C0802A6u) {
        return true; // mflr r0
    }
    if (*w == 0x4E800020u) {
        return true; // empty stub: blr
    }
    if (insn.op() == 18u && !insn.lk()) {
        return true; // thunk: b target
    }
    return false;
}

// Try to recognize CodeWarrior switch jump table feeding `bctr` at bctr_va.
// Typical pattern:
//   lis   rBase, hi(table)       (op=15, rA=0)
//   addi  rBase, rBase, lo(table) (op=14) or ori (op=24)
//   lwzx  rTmp, rBase, rIdx      (op=31, xo=23)
//   mtctr rTmp                   (op=31, xo=467, spr=9)
//   bctr                         (0x4E800420)
std::optional<uint32_t> detect_jump_table_addr(const DolImage& dol, uint32_t func_start, uint32_t bctr_va) {
    // Track simple constant materialization per register in a small window before bctr
    const uint32_t window_start = (bctr_va > func_start + 64u) ? (bctr_va - 64u) : func_start;

    int ctr_reg = -1;
    int base_reg = -1;
    bool saw_lwzx = false;
    uint32_t lwzx_va = 0;

    // Scan backward from bctr-4 to find mtctr and lwzx
    for (uint32_t pc = bctr_va; pc > window_start;) {
        pc -= 4u;
        const auto w = dol.read32(pc);
        if (!w) {
            break;
        }
        const PpcInsn insn{*w};
        if (ctr_reg < 0) {
            if (insn.op() == 31u && insn.xo10() == 467u && insn.spr() == 9u) {
                ctr_reg = static_cast<int>(insn.rS());
            }
            continue;
        }
        if (!saw_lwzx) {
            if (insn.op() == 31u && insn.xo10() == 23u && static_cast<int>(insn.rD()) == ctr_reg) {
                saw_lwzx = true;
                lwzx_va = pc;
                // Either rA or rB holds the table base pointer; we'll check both
                break;
            }
            // If ctr_reg is overwritten by lwz (vtable call), it's NOT a jump table
            if (insn.op() == 32u && static_cast<int>(insn.rD()) == ctr_reg) {
                return std::nullopt;
            }
        }
    }

    if (!saw_lwzx) {
        return std::nullopt;
    }

    const PpcInsn lwzx{*dol.read32(lwzx_va)};
    const uint32_t cand_regs[2] = {lwzx.rA(), lwzx.rB()};

    // Forward-simulate lis + addi/ori/mr from func_start to lwzx_va so hoisted prologue base regs (e.g. r28) are caught!
    uint32_t reg_val[32] = {};
    bool reg_hi[32] = {};
    bool reg_known[32] = {};

    auto clear_reg = [&](uint32_t r) {
        reg_hi[r] = false;
        reg_known[r] = false;
    };

    for (uint32_t pc = func_start; pc < lwzx_va; pc += 4u) {
        const auto w = dol.read32(pc);
        if (!w) {
            continue;
        }
        const PpcInsn insn{*w};
        const uint32_t op = insn.op();
        if (op == 15u && insn.rA() == 0u) {
            // lis rD, imm
            reg_val[insn.rD()] = static_cast<uint32_t>(insn.uimm()) << 16u;
            reg_hi[insn.rD()] = true;
            reg_known[insn.rD()] = false;
        } else if (op == 14u && insn.rA() != 0u && reg_hi[insn.rA()]) {
            // addi rD, rA, simm
            const uint32_t v = reg_val[insn.rA()] + static_cast<uint32_t>(static_cast<int32_t>(insn.simm()));
            reg_val[insn.rD()] = v;
            reg_known[insn.rD()] = true;
            reg_hi[insn.rD()] = false;
        } else if (op == 24u && reg_hi[insn.rS()]) {
            // ori rA, rS, uimm
            const uint32_t v = reg_val[insn.rS()] | insn.uimm();
            reg_val[insn.rA()] = v;
            reg_known[insn.rA()] = true;
            reg_hi[insn.rA()] = false;
        } else if (op == 31u && insn.xo10() == 444u && insn.rS() == insn.rB()) {
            // mr rA, rS
            reg_val[insn.rA()] = reg_val[insn.rS()];
            reg_hi[insn.rA()] = reg_hi[insn.rS()];
            reg_known[insn.rA()] = reg_known[insn.rS()];
        } else if ((op == 18u && insn.lk()) || (op == 19u && insn.lk() && (insn.xo10() == 16u || insn.xo10() == 528u))) {
            // Function call (bl / blrl / bctrl): volatile GPRs r0, r3..r12 are clobbered
            clear_reg(0u);
            for (uint32_t r = 3u; r <= 12u; ++r) {
                clear_reg(r);
            }
        } else if (op == 7u || op == 8u || op == 12u || op == 13u || op == 14u || op == 15u ||
                   op == 32u || op == 33u || op == 34u || op == 35u || op == 40u || op == 41u || op == 42u || op == 43u) {
            // Arithmetic/load immediates clobber rD (preserve callee-saved regs only if restored in epilogue? safe to clear <14 or non-load)
            if (op < 32u || insn.rD() < 14u) {
                clear_reg(insn.rD());
            }
            if ((op == 33u || op == 35u || op == 41u || op == 43u) && insn.rA() != 0u) {
                clear_reg(insn.rA());
            }
        } else if (op == 37u || op == 39u || op == 45u || op == 49u || op == 51u || op == 53u || op == 55u) {
            // Store/float with update clobbers rA
            if (insn.rA() != 0u) {
                clear_reg(insn.rA());
            }
        } else if (op == 46u) {
            // lmw clobbers rD..r31
            for (uint32_t r = insn.rD(); r < 32u; ++r) {
                clear_reg(r);
            }
        } else if (op == 20u || op == 21u || op == 23u || (op >= 24u && op <= 29u)) {
            // Rotate / shift / logical immediates write rA
            clear_reg(insn.rA());
        } else if (op == 31u) {
            const uint32_t xo10 = insn.xo10();
            const uint32_t xo9 = insn.xo9();
            // Logical / shift X-form ops write rA
            if (xo10 == 24u || xo10 == 26u || xo10 == 28u || xo10 == 60u || xo10 == 124u ||
                xo10 == 284u || xo10 == 316u || xo10 == 412u || xo10 == 444u || xo10 == 476u ||
                xo10 == 536u || xo10 == 792u || xo10 == 824u || xo10 == 922u || xo10 == 954u) {
                clear_reg(insn.rA());
            } else if (xo9 == 8u || xo9 == 10u || xo9 == 40u || xo9 == 104u || xo9 == 136u ||
                       xo9 == 138u || xo9 == 200u || xo9 == 202u || xo9 == 232u || xo9 == 234u ||
                       xo9 == 235u || xo9 == 266u || xo9 == 459u || xo9 == 491u ||
                       xo10 == 11u || xo10 == 19u || xo10 == 20u || xo10 == 23u || xo10 == 55u ||
                       xo10 == 75u || xo10 == 83u || xo10 == 87u || xo10 == 119u || xo10 == 279u ||
                       xo10 == 311u || xo10 == 339u || xo10 == 343u || xo10 == 371u || xo10 == 375u ||
                       xo10 == 534u || xo10 == 790u) {
                clear_reg(insn.rD());
            }
            if ((xo10 == 55u || xo10 == 119u || xo10 == 183u || xo10 == 247u || xo10 == 311u ||
                 xo10 == 375u || xo10 == 439u || xo10 == 567u || xo10 == 631u || xo10 == 695u || xo10 == 759u) &&
                insn.rA() != 0u) {
                clear_reg(insn.rA()); // Indexed load/store-with-update clobbers rA
            }
        }
    }

    const auto* ts = dol.find_text_section(lwzx_va);
    for (uint32_t r : cand_regs) {
        if (r != 0u && reg_known[r] && dol.find_data_section(reg_val[r]) != nullptr) {
            // Validate that the candidate table's first entry actually points into the same text section near this switch
            const auto first_target = dol.read32(reg_val[r]);
            if (ts && first_target && (*first_target & 3u) == 0u && ts->contains(*first_target) &&
                *first_target >= func_start &&
                static_cast<uint64_t>(*first_target) <= static_cast<uint64_t>(lwzx_va) + 0x10000ull) {
                base_reg = static_cast<int>(r);
                return reg_val[base_reg];
            }
        }
    }
    return std::nullopt;
}

} // namespace

AnalysisResult Analyzer::analyze(const DolImage& dol) const {
    AnalysisResult res;

    // 1. Discover CodeWarrior extabindex entries (exact start + size)
    std::map<uint32_t, uint32_t> extab_funcs; // start -> end
    for (const auto& ds : dol.data_sections()) {
        if (ds.size < 24u || (ds.size % 12u) != 0u) {
            continue;
        }
        size_t valid = 0;
        const size_t n = ds.size / 12u;
        for (size_t i = 0; i < n; ++i) {
            const uint32_t va = ds.address + static_cast<uint32_t>(i * 12u);
            const auto faddr = dol.read32(va);
            const auto fsize = dol.read32(va + 4u);
            if (faddr && fsize && *fsize > 0u && (*fsize & 3u) == 0u && *fsize < 0x40000u &&
                dol.is_code(*faddr) && dol.is_code(*faddr + *fsize - 4u)) {
                ++valid;
            }
        }
        if (valid >= 32u && valid * 2u >= n) {
            for (size_t i = 0; i < n; ++i) {
                const uint32_t va = ds.address + static_cast<uint32_t>(i * 12u);
                const auto faddr = dol.read32(va);
                const auto fsize = dol.read32(va + 4u);
                if (faddr && fsize && *fsize > 0u && (*fsize & 3u) == 0u && *fsize < 0x40000u &&
                    dol.is_code(*faddr) && dol.is_code(*faddr + *fsize - 4u)) {
                    extab_funcs[*faddr] = *faddr + *fsize;
                }
            }
        }
    }
    res.extab_count = extab_funcs.size();

    auto inside_extab_body = [&](uint32_t va) -> bool {
        auto it = extab_funcs.upper_bound(va);
        if (it == extab_funcs.begin()) {
            return false;
        }
        --it;
        return va > it->first && va < it->second;
    };

    // 2. Collect authoritative function starts (entry point, extabindex, direct bl targets)
    std::set<uint32_t> auth_starts;
    if (dol.is_code(dol.entry_point())) {
        auth_starts.insert(dol.entry_point());
    }
    for (const auto& [s, e] : extab_funcs) {
        auth_starts.insert(s);
    }

    // 2a. Scan all .text sections for direct `bl` targets (op 18, LK=1)
    for (const auto& ts : dol.text_sections()) {
        for (uint32_t off = 0; off + 4u <= ts.size; off += 4u) {
            const uint32_t pc = ts.address + off;
            const uint32_t w = *dol.read32(pc);
            const PpcInsn insn{w};
            if (insn.op() == 18u && insn.lk()) {
                const uint32_t tgt = insn.branch_target_i(pc);
                if ((tgt & 3u) == 0u && dol.is_code(tgt) && !inside_extab_body(tgt)) {
                    const auto tw = dol.read32(tgt);
                    if (tw && is_valid_insn_word(*tw)) {
                        auth_starts.insert(tgt);
                        res.all_direct_call_targets.insert(tgt);
                    }
                }
            }
        }
    }

    // 2a-bis. Compute interior branch spans for all conditional branches (bc, LK=0).
    // Note: unconditional `b` (op 18) can be a cross-function tail-call, so only `bc` defines strict intra-function spans.
    std::unordered_set<uint32_t> interior_addrs;
    for (const auto& ts : dol.text_sections()) {
        const size_t n_insns = ts.size / 4u;
        std::vector<int32_t> span_diff(n_insns + 1u, 0);
        for (uint32_t off = 0; off + 4u <= ts.size; off += 4u) {
            const uint32_t pc = ts.address + off;
            const uint32_t w = *dol.read32(pc);
            const PpcInsn insn{w};
            if (insn.op() == 16u && !insn.lk()) {
                const uint32_t tgt = insn.branch_target_b(pc);
                if (ts.contains(tgt) && ((tgt - ts.address) & 3u) == 0u && tgt != pc && !auth_starts.count(tgt)) {
                    const uint32_t lo = std::min(pc, tgt);
                    const uint32_t hi = std::max(pc, tgt);
                    const size_t i_lo = (lo - ts.address) / 4u + 1u;
                    const size_t i_hi = (hi - ts.address) / 4u;
                    if (i_lo <= i_hi && i_hi < n_insns) {
                        span_diff[i_lo] += 1;
                        span_diff[i_hi + 1u] -= 1;
                    }
                }
            }
        }
        int32_t depth = 0;
        for (size_t k = 0; k < n_insns; ++k) {
            depth += span_diff[k];
            if (depth > 0) {
                interior_addrs.insert(ts.address + static_cast<uint32_t>(k * 4u));
            }
        }
    }

    std::set<uint32_t> starts = auth_starts;
    auto can_add_heuristic = [&](uint32_t va) -> bool {
        return !inside_extab_body(va) && !interior_addrs.count(va);
    };

    // 2b. Pre-identify jump tables in .data* so we don't confuse case labels with functions.
    // First collect every detected jump-table start address so adjacent tables in .rodata never bleed into each other.
    struct PendingJumpTable {
        uint32_t pc = 0;
        uint32_t fstart = 0;
        uint32_t fmax = 0;
        uint32_t table_addr = 0;
        const DolSection* ts = nullptr;
    };
    std::vector<PendingJumpTable> pending_jtables;
    std::unordered_set<uint32_t> jump_table_starts;
    for (const auto& ts : dol.text_sections()) {
        for (uint32_t off = 0; off + 4u <= ts.size; off += 4u) {
            const uint32_t pc = ts.address + off;
            if (*dol.read32(pc) == 0x4E800420u) { // bctr
                auto it = starts.upper_bound(pc);
                const uint32_t fstart = (it != starts.begin()) ? *std::prev(it) : ts.address;
                const uint32_t next_auth = (it != starts.end()) ? *it : ts.end();
                const auto eti = extab_funcs.find(fstart);
                const uint32_t fmax = (eti != extab_funcs.end()) ? std::min(eti->second, next_auth) : next_auth;
                if (auto tbl = detect_jump_table_addr(dol, fstart, pc)) {
                    jump_table_starts.insert(*tbl);
                    pending_jtables.push_back(PendingJumpTable{pc, fstart, fmax, *tbl, &ts});
                }
            }
        }
    }

    auto has_stack_prologue = [&](uint32_t va) -> bool {
        const auto w = dol.read32(va);
        if (!w) return false;
        const PpcInsn insn{*w};
        // stwu r1, -N(r1) or mflr r0
        return (insn.op() == 37u && insn.rS() == 1u && insn.rA() == 1u && insn.simm() < 0) ||
               (*w == 0x7C0802A6u);
    };

    std::unordered_set<uint32_t> jump_table_data_words;
    for (const auto& pj : pending_jtables) {
        const auto* ds = dol.find_data_section(pj.table_addr);
        if (!ds) continue;
        uint32_t cur = pj.table_addr;
        while (cur + 4u <= ds->end()) {
            if (cur > pj.table_addr && jump_table_starts.count(cur)) {
                break; // Hit the start of an adjacent switch's jump table in .rodata
            }
            const auto target = dol.read32(cur);
            if (!target || (*target & 3u) != 0u || !pj.ts->contains(*target)) {
                break;
            }
            if (*target < pj.fstart || *target >= pj.fmax ||
                static_cast<uint64_t>(*target) > static_cast<uint64_t>(pj.pc) + 0x10000ull) {
                break;
            }
            if (*target != pj.fstart && has_stack_prologue(*target)) {
                break; // Hit a vtable/function-pointer entry immediately following the jump table
            }
            jump_table_data_words.insert(cur);
            // Mark switch case target span as interior so non-extabindex switches aren't split across blr
            const uint32_t lo = std::min(pj.pc, *target) + 4u;
            const uint32_t hi = std::max(pj.pc, *target);
            for (uint32_t a = lo; a <= hi; a += 4u) {
                interior_addrs.insert(a);
            }
            cur += 4u;
        }
    }

    // 2c. Scan .data* for code pointers (_ctors, _dtors, vtables, callbacks, .text2 hooks)
    for (const auto& ds : dol.data_sections()) {
        if (ds.size >= 24u && (ds.size % 12u) == 0u) {
            size_t valid_eti = 0;
            for (size_t i = 0; i < std::min<size_t>(ds.size / 12u, 16u); ++i) {
                const auto fa = dol.read32(ds.address + static_cast<uint32_t>(i * 12u));
                if (fa && extab_funcs.count(*fa)) {
                    ++valid_eti;
                }
            }
            if (valid_eti >= 8u) {
                continue;
            }
        }

        for (uint32_t off = 0; off + 4u <= ds.size; off += 4u) {
            const uint32_t va = ds.address + off;
            if (jump_table_data_words.count(va)) {
                continue;
            }
            const auto ptr = dol.read32(va);
            if (!ptr || (*ptr & 3u) != 0u || !dol.is_code(*ptr)) {
                continue;
            }
            if (!can_add_heuristic(*ptr)) {
                continue;
            }
            if (looks_like_prologue_or_fn_start(dol, *ptr)) {
                if (starts.insert(*ptr).second) {
                    ++res.vtable_entry_count;
                }
            }
        }
    }

    // 2d. Scan .text* for code-materialized function pointers (lis + addi/ori)
    for (const auto& ts : dol.text_sections()) {
        uint32_t hi_val[32] = {};
        bool hi_set[32] = {};
        uint32_t hi_pc[32] = {};
        for (uint32_t off = 0; off + 4u <= ts.size; off += 4u) {
            const uint32_t pc = ts.address + off;
            const uint32_t w = *dol.read32(pc);
            const PpcInsn insn{w};
            if (insn.op() == 15u && insn.rA() == 0u) { // lis rD, imm
                hi_val[insn.rD()] = static_cast<uint32_t>(insn.uimm()) << 16u;
                hi_set[insn.rD()] = true;
                hi_pc[insn.rD()] = pc;
            } else if (insn.op() == 14u && insn.rA() != 0u && hi_set[insn.rA()] && (pc - hi_pc[insn.rA()]) <= 64u) {
                const uint32_t va = hi_val[insn.rA()] + static_cast<uint32_t>(static_cast<int32_t>(insn.simm()));
                hi_set[insn.rD()] = false;
                if ((va & 3u) == 0u && dol.is_code(va) && can_add_heuristic(va) &&
                    looks_like_prologue_or_fn_start(dol, va)) {
                    starts.insert(va);
                }
            } else if (insn.op() == 24u && hi_set[insn.rS()] && (pc - hi_pc[insn.rS()]) <= 64u) {
                const uint32_t va = hi_val[insn.rS()] | insn.uimm();
                hi_set[insn.rA()] = false;
                if ((va & 3u) == 0u && dol.is_code(va) && can_add_heuristic(va) &&
                    looks_like_prologue_or_fn_start(dol, va)) {
                    starts.insert(va);
                }
            } else if (w == 0x4E800020u || insn.op() == 18u) {
                for (bool& b : hi_set) b = false;
            }
        }
    }

    // 2e. Function immediately following an extabindex function end (after zero padding)
    for (const auto& [s, e] : extab_funcs) {
        (void)s;
        uint32_t next_va = e;
        while (dol.is_code(next_va)) {
            const auto nw = dol.read32(next_va);
            if (!nw) break;
            if (*nw == 0u) {
                next_va += 4u;
                continue;
            }
            if (can_add_heuristic(next_va) && is_valid_insn_word(*nw)) {
                starts.insert(next_va);
            }
            break;
        }
    }

    // 2f. Linear sweep after `blr` / `bctr` / zero-padding: any valid non-zero instruction
    //     that is NOT inside an extabindex body and NOT spanned by a conditional branch `bc`
    //     cannot be reached by fallthrough, so it must be a function entry (catches leaf functions
    //     and 2-instruction C++ virtual thunks like `addi r3, r3, -N; b target`).
    for (const auto& ts : dol.text_sections()) {
        bool after_end = true;
        for (uint32_t off = 0; off + 4u <= ts.size; off += 4u) {
            const uint32_t pc = ts.address + off;
            const uint32_t w = *dol.read32(pc);
            if (w == 0u) {
                after_end = true;
                continue;
            }
            if (after_end && can_add_heuristic(pc) && is_valid_insn_word(w)) {
                starts.insert(pc);
            }
            after_end = (w == 0x4E800020u || w == 0x4E800420u);
        }
    }

    // 2g. Unconditional tail-call targets: any `b target` (op 18, LK=0) whose target sits at a
    //     function boundary (stwu r1 / mflr r0 / preceded by blr or zero-padding) or is called from a 1-insn thunk.
    for (const auto& ts : dol.text_sections()) {
        for (uint32_t off = 0; off + 4u <= ts.size; off += 4u) {
            const uint32_t pc = ts.address + off;
            const uint32_t w = *dol.read32(pc);
            const PpcInsn insn{w};
            if (insn.op() == 18u && !insn.lk()) {
                const uint32_t tgt = insn.branch_target_i(pc);
                if ((tgt & 3u) == 0u && dol.is_code(tgt) && can_add_heuristic(tgt)) {
                    const auto tw = dol.read32(tgt);
                    if (!tw || !is_valid_insn_word(*tw)) continue;
                    const PpcInsn ti{*tw};
                    const bool is_stwu_sp = (ti.op() == 37u && ti.rS() == 1u && ti.rA() == 1u && ti.simm() < 0);
                    const bool is_mflr_r0 = (*tw == 0x7C0802A6u);
                    const bool src_is_thunk = starts.count(pc) > 0;
                    const uint32_t dist = (tgt > pc) ? (tgt - pc) : (pc - tgt);
                    if (is_stwu_sp || is_mflr_r0 ||
                        ((src_is_thunk || dist > 0x1000u) && looks_like_prologue_or_fn_start(dol, tgt))) {
                        starts.insert(tgt);
                    }
                }
            }
        }
    }

    // 3. Build function intervals within each .text section
    for (const auto& ts : dol.text_sections()) {
        std::vector<uint32_t> sec_starts;
        for (uint32_t s : starts) {
            if (ts.contains(s)) {
                sec_starts.push_back(s);
            }
        }
        std::sort(sec_starts.begin(), sec_starts.end());

        for (size_t i = 0; i < sec_starts.size(); ++i) {
            const uint32_t fstart = sec_starts[i];
            const uint32_t next_start = (i + 1u < sec_starts.size()) ? sec_starts[i + 1u] : ts.end();

            uint32_t fend = next_start;
            const auto eti = extab_funcs.find(fstart);
            bool from_extab = false;
            if (eti != extab_funcs.end()) {
                from_extab = true;
                fend = std::min(eti->second, next_start);
            } else {
                // Trim trailing zero padding before next_start
                while (fend > fstart + 4u) {
                    const auto prev_w = dol.read32(fend - 4u);
                    if (prev_w && *prev_w == 0u) {
                        fend -= 4u;
                    } else {
                        break;
                    }
                }
            }

            if (fend <= fstart) {
                continue;
            }

            FunctionInfo fn;
            fn.start = fstart;
            fn.end = fend;
            fn.from_extab = from_extab;
            char name_buf[32];
            std::snprintf(name_buf, sizeof(name_buf), "sub_%08X", fstart);
            fn.name = name_buf;

            res.func_by_start[fstart] = res.functions.size();
            res.functions.push_back(std::move(fn));
        }
    }

    // 4. For each function, collect local branch labels and resolve bctr jump tables
    for (auto& fn : res.functions) {
        const auto* ts = dol.find_text_section(fn.start);
        if (!ts) {
            continue;
        }
        for (uint32_t pc = fn.start; pc < fn.end; pc += 4u) {
            const auto w = dol.read32(pc);
            if (!w) {
                continue;
            }
            const PpcInsn insn{*w};
            if (insn.op() == 16u && !insn.lk()) {
                const uint32_t tgt = insn.branch_target_b(pc);
                if (tgt >= fn.start && tgt < fn.end && ((tgt - fn.start) & 3u) == 0u) {
                    fn.local_labels.insert(tgt);
                }
            } else if (insn.op() == 18u && !insn.lk()) {
                const uint32_t tgt = insn.branch_target_i(pc);
                if (tgt >= fn.start && tgt < fn.end && ((tgt - fn.start) & 3u) == 0u) {
                    fn.local_labels.insert(tgt);
                }
            } else if (*w == 0x4E800420u) { // bctr
                if (auto tbl = detect_jump_table_addr(dol, fn.start, pc)) {
                    const auto* ds = dol.find_data_section(*tbl);
                    if (ds) {
                        JumpTable jt;
                        jt.bctr_addr = pc;
                        jt.table_addr = *tbl;
                        std::set<uint32_t> uniq;
                        for (uint32_t cur = *tbl; cur + 4u <= ds->end(); cur += 4u) {
                            if (cur > *tbl && jump_table_starts.count(cur)) {
                                break;
                            }
                            const auto target = dol.read32(cur);
                            if (!target || (*target & 3u) != 0u) {
                                break;
                            }
                            if (*target < fn.start || *target >= fn.end) {
                                break;
                            }
                            uniq.insert(*target);
                        }
                        if (uniq.size() >= 2u) {
                            jt.targets.assign(uniq.begin(), uniq.end());
                            for (uint32_t t : jt.targets) {
                                fn.local_labels.insert(t);
                            }
                            fn.jump_tables[pc] = std::move(jt);
                            ++res.jump_table_count;
                        }
                    }
                }
            }
        }
    }

    return res;
}

} // namespace cr::recomp
