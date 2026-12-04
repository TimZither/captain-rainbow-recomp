#include "lifter.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

#include "ppc_decode.hpp"

namespace cr::recomp {

namespace {

std::string hex32(uint32_t v) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "0x%08Xu", v);
    return buf;
}

std::string label_name(uint32_t addr) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "L_%08X", addr);
    return buf;
}

std::string ea_disp(uint32_t rA, int32_t disp) {
    if (rA == 0u) {
        return hex32(static_cast<uint32_t>(disp));
    }
    if (disp == 0) {
        return "ctx.r[" + std::to_string(rA) + "]";
    }
    if (disp > 0) {
        return "(ctx.r[" + std::to_string(rA) + "] + " + std::to_string(disp) + "u)";
    }
    return "(ctx.r[" + std::to_string(rA) + "] - " + std::to_string(-disp) + "u)";
}

std::string ea_idx(uint32_t rA, uint32_t rB) {
    if (rA == 0u) {
        return "ctx.r[" + std::to_string(rB) + "]";
    }
    return "(ctx.r[" + std::to_string(rA) + "] + ctx.r[" + std::to_string(rB) + "])";
}

void emit_cr0_if(std::ostream& out, uint32_t reg, bool rc) {
    if (rc) {
        out << "    ctx.update_cr0(static_cast<int32_t>(ctx.r[" << reg << "]));\n";
    }
}

void emit_cr1_if(std::ostream& out, bool rc) {
    if (rc) {
        out << "    ctx.update_cr1();\n";
    }
}

std::string branch_cond_expr(uint32_t bo, uint32_t bi) {
    const bool no_ctr = (bo & 4u) != 0u;
    const bool ctr_zero = (bo & 2u) != 0u;
    const bool no_cond = (bo & 16u) != 0u;
    const bool cond_true = (bo & 8u) != 0u;

    std::string ctr_part;
    if (!no_ctr) {
        ctr_part = ctr_zero ? "(ctx.ctr == 0u)" : "(ctx.ctr != 0u)";
    }
    std::string cr_part;
    if (!no_cond) {
        cr_part = cond_true ? ("(ctx.cr_bit(" + std::to_string(bi) + "u) != 0u)")
                            : ("(ctx.cr_bit(" + std::to_string(bi) + "u) == 0u)");
    }

    if (ctr_part.empty() && cr_part.empty()) {
        return "true";
    }
    if (ctr_part.empty()) {
        return cr_part.substr(1, cr_part.size() - 2);
    }
    if (cr_part.empty()) {
        return ctr_part.substr(1, ctr_part.size() - 2);
    }
    return ctr_part + " && " + cr_part;
}

void emit_call_or_tail(std::ostream& out,
                       uint32_t target,
                       bool is_tail,
                       const AnalysisResult& analysis) {
    const auto it = analysis.func_by_start.find(target);
    if (it != analysis.func_by_start.end()) {
        out << analysis.functions[it->second].name << "(ctx, mem);";
    } else {
        out << "cr::dispatch_indirect(ctx, mem, " << hex32(target) << ");";
    }
    if (is_tail) {
        out << " return;";
    }
}

} // namespace

bool Lifter::lift_instruction(uint32_t pc,
                              uint32_t raw_insn,
                              const FunctionInfo& fn,
                              const AnalysisResult& analysis,
                              std::ostream& out,
                              LiftStats& stats) const {
    const PpcInsn i{raw_insn};
    ++stats.instructions_lifted;

    // Fast path for canonical NOP (ori r0, r0, 0)
    if (raw_insn == 0x60000000u) {
        return true;
    }

    switch (i.op()) {
        case 4u: { // Paired-Singles & dcbz_l
            const uint32_t xo5 = i.xo5();
            const uint32_t xo6 = i.xo6();
            const uint32_t xo10 = i.xo10();

            if (xo6 == 6u || xo6 == 38u) { // psq_lx / psq_lux
                out << "    { const uint32_t ea = " << ea_idx(i.rA(), i.rB()) << "; ";
                out << "mem.psq_load(ctx, " << i.rD() << "u, ea, " << i.psqx_w() << "u, " << i.psqx_i() << "u);";
                if (xo6 == 38u && i.rA() != 0u) {
                    out << " ctx.r[" << i.rA() << "] = ea;";
                }
                out << " }\n";
                return true;
            }
            if (xo6 == 7u || xo6 == 39u) { // psq_stx / psq_stux
                out << "    { const uint32_t ea = " << ea_idx(i.rA(), i.rB()) << "; ";
                out << "mem.psq_store(ctx, " << i.rS() << "u, ea, " << i.psqx_w() << "u, " << i.psqx_i() << "u);";
                if (xo6 == 39u && i.rA() != 0u) {
                    out << " ctx.r[" << i.rA() << "] = ea;";
                }
                out << " }\n";
                return true;
            }

            switch (xo5) {
                case 10u: // ps_sum0
                    out << "    ctx.set_ps(" << i.rD() << "u, ctx.f[" << i.rA() << "].ps0 + ctx.f[" << i.rB()
                        << "].ps1, ctx.f[" << i.rC() << "].ps1);\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 11u: // ps_sum1
                    out << "    ctx.set_ps(" << i.rD() << "u, ctx.f[" << i.rC() << "].ps0, ctx.f[" << i.rA()
                        << "].ps0 + ctx.f[" << i.rB() << "].ps1);\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 12u: // ps_muls0
                    out << "    { const double c0 = static_cast<double>(static_cast<float>(ctx.f[" << i.rC()
                        << "].ps0)); ctx.set_ps(" << i.rD() << "u, ctx.f[" << i.rA() << "].ps0 * c0, ctx.f["
                        << i.rA() << "].ps1 * c0); }\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 13u: // ps_muls1
                    out << "    { const double c1 = static_cast<double>(static_cast<float>(ctx.f[" << i.rC()
                        << "].ps1)); ctx.set_ps(" << i.rD() << "u, ctx.f[" << i.rA() << "].ps0 * c1, ctx.f["
                        << i.rA() << "].ps1 * c1); }\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 14u: // ps_madds0
                    out << "    { const double c0 = static_cast<double>(static_cast<float>(ctx.f[" << i.rC()
                        << "].ps0)); ctx.set_ps(" << i.rD() << "u, cr::ppc_fma(ctx.f[" << i.rA() << "].ps0, c0, ctx.f["
                        << i.rB() << "].ps0), cr::ppc_fma(ctx.f[" << i.rA() << "].ps1, c0, ctx.f[" << i.rB()
                        << "].ps1)); }\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 15u: // ps_madds1
                    out << "    { const double c1 = static_cast<double>(static_cast<float>(ctx.f[" << i.rC()
                        << "].ps1)); ctx.set_ps(" << i.rD() << "u, cr::ppc_fma(ctx.f[" << i.rA() << "].ps0, c1, ctx.f["
                        << i.rB() << "].ps0), cr::ppc_fma(ctx.f[" << i.rA() << "].ps1, c1, ctx.f[" << i.rB()
                        << "].ps1)); }\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 18u: // ps_div
                    out << "    ctx.set_ps(" << i.rD() << "u, ctx.f[" << i.rA() << "].ps0 / ctx.f[" << i.rB()
                        << "].ps0, ctx.f[" << i.rA() << "].ps1 / ctx.f[" << i.rB() << "].ps1);\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 20u: // ps_sub
                    out << "    ctx.set_ps(" << i.rD() << "u, ctx.f[" << i.rA() << "].ps0 - ctx.f[" << i.rB()
                        << "].ps0, ctx.f[" << i.rA() << "].ps1 - ctx.f[" << i.rB() << "].ps1);\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 21u: // ps_add
                    out << "    ctx.set_ps(" << i.rD() << "u, ctx.f[" << i.rA() << "].ps0 + ctx.f[" << i.rB()
                        << "].ps0, ctx.f[" << i.rA() << "].ps1 + ctx.f[" << i.rB() << "].ps1);\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 23u: // ps_sel
                    out << "    { const double p0 = (ctx.f[" << i.rA() << "].ps0 >= 0.0) ? ctx.f[" << i.rC()
                        << "].ps0 : ctx.f[" << i.rB() << "].ps0; const double p1 = (ctx.f[" << i.rA()
                        << "].ps1 >= 0.0) ? ctx.f[" << i.rC() << "].ps1 : ctx.f[" << i.rB()
                        << "].ps1; ctx.f[" << i.rD() << "] = {p0, p1}; }\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 24u: // ps_res
                    out << "    ctx.set_ps(" << i.rD() << "u, cr::ppc_fres(ctx.f[" << i.rB()
                        << "].ps0), cr::ppc_fres(ctx.f[" << i.rB() << "].ps1));\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 25u: // ps_mul
                    out << "    ctx.set_ps(" << i.rD() << "u, ctx.f[" << i.rA() << "].ps0 * static_cast<double>(static_cast<float>(ctx.f["
                        << i.rC() << "].ps0)), ctx.f[" << i.rA() << "].ps1 * static_cast<double>(static_cast<float>(ctx.f["
                        << i.rC() << "].ps1)));\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 26u: // ps_rsqrte
                    out << "    ctx.set_ps(" << i.rD() << "u, cr::ppc_frsqrte(ctx.f[" << i.rB()
                        << "].ps0), cr::ppc_frsqrte(ctx.f[" << i.rB() << "].ps1));\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 28u: // ps_msub
                    out << "    ctx.set_ps(" << i.rD() << "u, cr::ppc_fma(ctx.f[" << i.rA()
                        << "].ps0, static_cast<double>(static_cast<float>(ctx.f[" << i.rC() << "].ps0)), -ctx.f["
                        << i.rB() << "].ps0), cr::ppc_fma(ctx.f[" << i.rA()
                        << "].ps1, static_cast<double>(static_cast<float>(ctx.f[" << i.rC() << "].ps1)), -ctx.f["
                        << i.rB() << "].ps1));\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 29u: // ps_madd
                    out << "    ctx.set_ps(" << i.rD() << "u, cr::ppc_fma(ctx.f[" << i.rA()
                        << "].ps0, static_cast<double>(static_cast<float>(ctx.f[" << i.rC() << "].ps0)), ctx.f["
                        << i.rB() << "].ps0), cr::ppc_fma(ctx.f[" << i.rA()
                        << "].ps1, static_cast<double>(static_cast<float>(ctx.f[" << i.rC() << "].ps1)), ctx.f["
                        << i.rB() << "].ps1));\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 30u: // ps_nmsub
                    out << "    ctx.set_ps(" << i.rD() << "u, -cr::ppc_fma(ctx.f[" << i.rA()
                        << "].ps0, static_cast<double>(static_cast<float>(ctx.f[" << i.rC() << "].ps0)), -ctx.f["
                        << i.rB() << "].ps0), -cr::ppc_fma(ctx.f[" << i.rA()
                        << "].ps1, static_cast<double>(static_cast<float>(ctx.f[" << i.rC() << "].ps1)), -ctx.f["
                        << i.rB() << "].ps1));\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 31u: // ps_nmadd
                    out << "    ctx.set_ps(" << i.rD() << "u, -cr::ppc_fma(ctx.f[" << i.rA()
                        << "].ps0, static_cast<double>(static_cast<float>(ctx.f[" << i.rC() << "].ps0)), ctx.f["
                        << i.rB() << "].ps0), -cr::ppc_fma(ctx.f[" << i.rA()
                        << "].ps1, static_cast<double>(static_cast<float>(ctx.f[" << i.rC() << "].ps1)), ctx.f["
                        << i.rB() << "].ps1));\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                default:
                    break;
            }

            switch (xo10) {
                case 0u: // ps_cmpu0
                case 32u: // ps_cmpo0
                    out << "    ctx.cmp_float(" << i.crfD() << "u, ctx.f[" << i.rA() << "].ps0, ctx.f[" << i.rB() << "].ps0);\n";
                    return true;
                case 64u: // ps_cmpu1
                case 96u: // ps_cmpo1
                    out << "    ctx.cmp_float(" << i.crfD() << "u, ctx.f[" << i.rA() << "].ps1, ctx.f[" << i.rB() << "].ps1);\n";
                    return true;
                case 40u: // ps_neg
                    out << "    ctx.f[" << i.rD() << "] = {-ctx.f[" << i.rB() << "].ps0, -ctx.f[" << i.rB() << "].ps1};\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 72u: // ps_mr
                    out << "    ctx.f[" << i.rD() << "] = ctx.f[" << i.rB() << "];\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 136u: // ps_nabs
                    out << "    ctx.f[" << i.rD() << "] = {-std::fabs(ctx.f[" << i.rB() << "].ps0), -std::fabs(ctx.f[" << i.rB() << "].ps1)};\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 264u: // ps_abs
                    out << "    ctx.f[" << i.rD() << "] = {std::fabs(ctx.f[" << i.rB() << "].ps0), std::fabs(ctx.f[" << i.rB() << "].ps1)};\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 528u: // ps_merge00
                    out << "    ctx.f[" << i.rD() << "] = {ctx.f[" << i.rA() << "].ps0, ctx.f[" << i.rB() << "].ps0};\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 560u: // ps_merge01
                    out << "    ctx.f[" << i.rD() << "] = {ctx.f[" << i.rA() << "].ps0, ctx.f[" << i.rB() << "].ps1};\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 592u: // ps_merge10
                    out << "    ctx.f[" << i.rD() << "] = {ctx.f[" << i.rA() << "].ps1, ctx.f[" << i.rB() << "].ps0};\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 624u: // ps_merge11
                    out << "    ctx.f[" << i.rD() << "] = {ctx.f[" << i.rA() << "].ps1, ctx.f[" << i.rB() << "].ps1};\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 1014u: // dcbz_l
                    out << "    mem.zero_bytes(" << ea_idx(i.rA(), i.rB()) << " & ~31u, 32u);\n";
                    return true;
                default:
                    break;
            }
            break;
        }

        case 7u: // mulli (unsigned wraparound avoids C++ signed overflow UB)
            out << "    ctx.r[" << i.rD() << "] = ctx.r[" << i.rA()
                << "] * " << hex32(static_cast<uint32_t>(static_cast<int32_t>(i.simm()))) << ";\n";
            return true;

        case 8u: // subfic
            out << "    { const uint64_t s = static_cast<uint64_t>(~ctx.r[" << i.rA() << "]) + static_cast<uint64_t>("
                << hex32(static_cast<uint32_t>(static_cast<int32_t>(i.simm())))
                << ") + 1ull; ctx.r[" << i.rD() << "] = static_cast<uint32_t>(s); ctx.set_ca((s >> 32u) != 0ull); }\n";
            return true;

        case 10u: // cmpli
            out << "    ctx.cmp_unsigned(" << i.crfD() << "u, ctx.r[" << i.rA() << "], " << i.uimm() << "u);\n";
            return true;

        case 11u: // cmpi
            out << "    ctx.cmp_signed(" << i.crfD() << "u, static_cast<int32_t>(ctx.r[" << i.rA() << "]), "
                << static_cast<int32_t>(i.simm()) << ");\n";
            return true;

        case 12u: // addic
        case 13u: // addic.
            out << "    { const uint64_t s = static_cast<uint64_t>(ctx.r[" << i.rA() << "]) + static_cast<uint64_t>("
                << hex32(static_cast<uint32_t>(static_cast<int32_t>(i.simm())))
                << "); ctx.r[" << i.rD() << "] = static_cast<uint32_t>(s); ctx.set_ca((s >> 32u) != 0ull); }\n";
            if (i.op() == 13u) {
                emit_cr0_if(out, i.rD(), true);
            }
            return true;

        case 14u: // addi / li
            if (i.rA() == 0u) {
                out << "    ctx.r[" << i.rD() << "] = " << hex32(static_cast<uint32_t>(static_cast<int32_t>(i.simm()))) << ";\n";
            } else {
                out << "    ctx.r[" << i.rD() << "] = ctx.r[" << i.rA() << "] + "
                    << hex32(static_cast<uint32_t>(static_cast<int32_t>(i.simm()))) << ";\n";
            }
            return true;

        case 15u: { // addis / lis
            const uint32_t hi = static_cast<uint32_t>(i.uimm()) << 16u;
            if (i.rA() == 0u) {
                out << "    ctx.r[" << i.rD() << "] = " << hex32(hi) << ";\n";
            } else {
                out << "    ctx.r[" << i.rD() << "] = ctx.r[" << i.rA() << "] + " << hex32(hi) << ";\n";
            }
            return true;
        }

        case 16u: { // bc / bcl / bca / bcla
            const uint32_t bo = i.bo();
            const uint32_t bi = i.bi();
            const uint32_t target = i.branch_target_b(pc);
            if ((bo & 4u) == 0u) {
                out << "    --ctx.ctr;\n";
            }
            const std::string cond = branch_cond_expr(bo, bi);
            out << "    if (" << cond << ") { ";
            if (i.lk()) {
                out << "ctx.lr = " << hex32(pc + 4u) << "; ";
                if (target == pc + 4u) {
                    // PIC idiom: bcl 20, 31, $+4 (sets LR to PC+4 and continues)
                } else {
                    emit_call_or_tail(out, target, false, analysis);
                }
            } else if (target >= fn.start && target < fn.end && fn.local_labels.count(target)) {
                out << "goto " << label_name(target) << ";";
            } else {
                emit_call_or_tail(out, target, true, analysis);
            }
            out << " }\n";
            return true;
        }

        case 17u: // sc (syscall)
            out << "    /* sc at " << hex32(pc) << " (handled via RVL SDK OS HLE) */\n";
            return true;

        case 18u: { // b / bl / ba / bla
            const uint32_t target = i.branch_target_i(pc);
            if (i.lk()) {
                out << "    ctx.lr = " << hex32(pc + 4u) << "; ";
                emit_call_or_tail(out, target, false, analysis);
                out << "\n";
            } else if (target >= fn.start && target < fn.end && fn.local_labels.count(target)) {
                out << "    goto " << label_name(target) << ";\n";
            } else {
                out << "    ";
                emit_call_or_tail(out, target, true, analysis);
                out << "\n";
            }
            return true;
        }

        case 19u: { // CR ops & bclr/bcctr
            switch (i.xo10()) {
                case 0u: // mcrf
                    out << "    ctx.set_cr_field(" << i.crfD() << "u, ctx.cr_field(" << i.crfS() << "u));\n";
                    return true;
                case 16u: { // bclr / bclrl
                    const uint32_t bo = i.bo();
                    const uint32_t bi = i.bi();
                    if ((bo & 4u) == 0u) {
                        out << "    --ctx.ctr;\n";
                    }
                    const std::string cond = branch_cond_expr(bo, bi);
                    if (!i.lk()) {
                        if (cond == "true") {
                            out << "    return;\n";
                        } else {
                            out << "    if (" << cond << ") { return; }\n";
                        }
                    } else {
                        out << "    if (" << cond << ") { const uint32_t tgt = ctx.lr; ctx.lr = "
                            << hex32(pc + 4u) << "; cr::dispatch_indirect(ctx, mem, tgt); }\n";
                    }
                    return true;
                }
                case 33u: // crnor
                    out << "    ctx.set_cr_bit(" << i.crbD() << "u, !(ctx.cr_bit(" << i.crbA() << "u) || ctx.cr_bit(" << i.crbB() << "u)));\n";
                    return true;
                case 50u: // rfi
                    out << "    return; /* rfi */\n";
                    return true;
                case 129u: // crandc
                    out << "    ctx.set_cr_bit(" << i.crbD() << "u, ctx.cr_bit(" << i.crbA() << "u) && !ctx.cr_bit(" << i.crbB() << "u));\n";
                    return true;
                case 150u: // isync
                    return true;
                case 193u: // crxor
                    out << "    ctx.set_cr_bit(" << i.crbD() << "u, ctx.cr_bit(" << i.crbA() << "u) != ctx.cr_bit(" << i.crbB() << "u));\n";
                    return true;
                case 225u: // crnand
                    out << "    ctx.set_cr_bit(" << i.crbD() << "u, !(ctx.cr_bit(" << i.crbA() << "u) && ctx.cr_bit(" << i.crbB() << "u)));\n";
                    return true;
                case 257u: // crand
                    out << "    ctx.set_cr_bit(" << i.crbD() << "u, ctx.cr_bit(" << i.crbA() << "u) && ctx.cr_bit(" << i.crbB() << "u));\n";
                    return true;
                case 289u: // creqv
                    out << "    ctx.set_cr_bit(" << i.crbD() << "u, ctx.cr_bit(" << i.crbA() << "u) == ctx.cr_bit(" << i.crbB() << "u));\n";
                    return true;
                case 417u: // crorc
                    out << "    ctx.set_cr_bit(" << i.crbD() << "u, ctx.cr_bit(" << i.crbA() << "u) || !ctx.cr_bit(" << i.crbB() << "u));\n";
                    return true;
                case 449u: // cror
                    out << "    ctx.set_cr_bit(" << i.crbD() << "u, ctx.cr_bit(" << i.crbA() << "u) || ctx.cr_bit(" << i.crbB() << "u));\n";
                    return true;
                case 528u: { // bcctr / bcctrl
                    const uint32_t bo = i.bo();
                    const uint32_t bi = i.bi();
                    const std::string cond = branch_cond_expr(bo | 4u, bi); // bcctr ignores CTR decrement
                    if (i.lk()) {
                        out << "    if (" << cond << ") { ctx.lr = " << hex32(pc + 4u)
                            << "; cr::dispatch_indirect(ctx, mem, ctx.ctr); }\n";
                    } else {
                        const auto jt = fn.jump_tables.find(pc);
                        if (jt != fn.jump_tables.end()) {
                            out << "    if (" << cond << ") {\n";
                            out << "        switch (ctx.ctr) {\n";
                            for (uint32_t t : jt->second.targets) {
                                out << "            case " << hex32(t) << ": goto " << label_name(t) << ";\n";
                            }
                            out << "            default: cr::dispatch_indirect(ctx, mem, ctx.ctr); return;\n";
                            out << "        }\n";
                            out << "    }\n";
                        } else if (cond == "true") {
                            out << "    cr::dispatch_indirect(ctx, mem, ctx.ctr); return;\n";
                        } else {
                            out << "    if (" << cond << ") { cr::dispatch_indirect(ctx, mem, ctx.ctr); return; }\n";
                        }
                    }
                    return true;
                }
                default:
                    break;
            }
            break;
        }

        case 20u: { // rlwimi
            const uint32_t m_begin = 0xFFFFFFFFu >> i.mb();
            const uint32_t m_end = 0xFFFFFFFFu << (31u - i.me());
            const uint32_t mask = (i.mb() <= i.me()) ? (m_begin & m_end) : (m_begin | m_end);
            out << "    ctx.r[" << i.rA() << "] = (cr::rotl32(ctx.r[" << i.rS() << "], " << i.sh() << "u) & "
                << hex32(mask) << ") | (ctx.r[" << i.rA() << "] & " << hex32(~mask) << ");\n";
            emit_cr0_if(out, i.rA(), i.rc());
            return true;
        }

        case 21u: { // rlwinm
            const uint32_t m_begin = 0xFFFFFFFFu >> i.mb();
            const uint32_t m_end = 0xFFFFFFFFu << (31u - i.me());
            const uint32_t mask = (i.mb() <= i.me()) ? (m_begin & m_end) : (m_begin | m_end);
            out << "    ctx.r[" << i.rA() << "] = cr::rotl32(ctx.r[" << i.rS() << "], " << i.sh() << "u) & "
                << hex32(mask) << ";\n";
            emit_cr0_if(out, i.rA(), i.rc());
            return true;
        }

        case 23u: { // rlwnm
            const uint32_t m_begin = 0xFFFFFFFFu >> i.mb();
            const uint32_t m_end = 0xFFFFFFFFu << (31u - i.me());
            const uint32_t mask = (i.mb() <= i.me()) ? (m_begin & m_end) : (m_begin | m_end);
            out << "    ctx.r[" << i.rA() << "] = cr::rotl32(ctx.r[" << i.rS() << "], ctx.r[" << i.rB() << "] & 31u) & "
                << hex32(mask) << ";\n";
            emit_cr0_if(out, i.rA(), i.rc());
            return true;
        }

        case 24u: // ori
            out << "    ctx.r[" << i.rA() << "] = ctx.r[" << i.rS() << "] | " << hex32(i.uimm()) << ";\n";
            return true;

        case 25u: // oris
            out << "    ctx.r[" << i.rA() << "] = ctx.r[" << i.rS() << "] | " << hex32(static_cast<uint32_t>(i.uimm()) << 16u) << ";\n";
            return true;

        case 26u: // xori
            out << "    ctx.r[" << i.rA() << "] = ctx.r[" << i.rS() << "] ^ " << hex32(i.uimm()) << ";\n";
            return true;

        case 27u: // xoris
            out << "    ctx.r[" << i.rA() << "] = ctx.r[" << i.rS() << "] ^ " << hex32(static_cast<uint32_t>(i.uimm()) << 16u) << ";\n";
            return true;

        case 28u: // andi.
            out << "    ctx.r[" << i.rA() << "] = ctx.r[" << i.rS() << "] & " << hex32(i.uimm()) << ";\n";
            emit_cr0_if(out, i.rA(), true);
            return true;

        case 29u: // andis.
            out << "    ctx.r[" << i.rA() << "] = ctx.r[" << i.rS() << "] & " << hex32(static_cast<uint32_t>(i.uimm()) << 16u) << ";\n";
            emit_cr0_if(out, i.rA(), true);
            return true;

        case 31u: {
            const uint32_t xo10 = i.xo10();
            const uint32_t xo9 = i.xo9();

            // First check exact 10-bit X-form opcodes
            switch (xo10) {
                case 0u: // cmp
                    out << "    ctx.cmp_signed(" << i.crfD() << "u, static_cast<int32_t>(ctx.r[" << i.rA()
                        << "]), static_cast<int32_t>(ctx.r[" << i.rB() << "]));\n";
                    return true;
                case 11u: // mulhwu
                    out << "    ctx.r[" << i.rD() << "] = static_cast<uint32_t>((static_cast<uint64_t>(ctx.r["
                        << i.rA() << "]) * static_cast<uint64_t>(ctx.r[" << i.rB() << "])) >> 32u);\n";
                    emit_cr0_if(out, i.rD(), i.rc());
                    return true;
                case 19u: // mfcr
                    out << "    ctx.r[" << i.rD() << "] = ctx.cr;\n";
                    return true;
                case 20u: // lwarx
                    out << "    { const uint32_t ea = " << ea_idx(i.rA(), i.rB())
                        << "; ctx.r[" << i.rD() << "] = mem.read32(ea); ctx.reserve_addr = ea; ctx.reserve_valid = true; }\n";
                    return true;
                case 23u: // lwzx
                    out << "    ctx.r[" << i.rD() << "] = mem.read32(" << ea_idx(i.rA(), i.rB()) << ");\n";
                    return true;
                case 24u: // slw
                    out << "    { const uint32_t sh = ctx.r[" << i.rB() << "] & 63u; ctx.r[" << i.rA()
                        << "] = (sh < 32u) ? (ctx.r[" << i.rS() << "] << sh) : 0u; }\n";
                    emit_cr0_if(out, i.rA(), i.rc());
                    return true;
                case 26u: // cntlzw
                    out << "    ctx.r[" << i.rA() << "] = cr::clz32(ctx.r[" << i.rS() << "]);\n";
                    emit_cr0_if(out, i.rA(), i.rc());
                    return true;
                case 28u: // and
                    out << "    ctx.r[" << i.rA() << "] = ctx.r[" << i.rS() << "] & ctx.r[" << i.rB() << "];\n";
                    emit_cr0_if(out, i.rA(), i.rc());
                    return true;
                case 32u: // cmpl
                    out << "    ctx.cmp_unsigned(" << i.crfD() << "u, ctx.r[" << i.rA() << "], ctx.r[" << i.rB() << "]);\n";
                    return true;
                case 55u: // lwzux
                    out << "    { const uint32_t ea = ctx.r[" << i.rA() << "] + ctx.r[" << i.rB()
                        << "]; ctx.r[" << i.rD() << "] = mem.read32(ea); ctx.r[" << i.rA() << "] = ea; }\n";
                    return true;
                case 60u: // andc
                    out << "    ctx.r[" << i.rA() << "] = ctx.r[" << i.rS() << "] & ~ctx.r[" << i.rB() << "];\n";
                    emit_cr0_if(out, i.rA(), i.rc());
                    return true;
                case 75u: // mulhw
                    out << "    ctx.r[" << i.rD() << "] = static_cast<uint32_t>((static_cast<int64_t>(static_cast<int32_t>(ctx.r["
                        << i.rA() << "])) * static_cast<int64_t>(static_cast<int32_t>(ctx.r[" << i.rB() << "]))) >> 32);\n";
                    emit_cr0_if(out, i.rD(), i.rc());
                    return true;
                case 83u: // mfmsr
                    out << "    ctx.r[" << i.rD() << "] = ctx.msr;\n";
                    return true;
                case 87u: // lbzx
                    out << "    ctx.r[" << i.rD() << "] = mem.read8(" << ea_idx(i.rA(), i.rB()) << ");\n";
                    return true;
                case 119u: // lbzux
                    out << "    { const uint32_t ea = ctx.r[" << i.rA() << "] + ctx.r[" << i.rB()
                        << "]; ctx.r[" << i.rD() << "] = mem.read8(ea); ctx.r[" << i.rA() << "] = ea; }\n";
                    return true;
                case 124u: // nor
                    out << "    ctx.r[" << i.rA() << "] = ~(ctx.r[" << i.rS() << "] | ctx.r[" << i.rB() << "]);\n";
                    emit_cr0_if(out, i.rA(), i.rc());
                    return true;
                case 144u: { // mtcrf
                    uint32_t mask = 0;
                    const uint32_t crm = i.crm();
                    for (uint32_t f = 0; f < 8u; ++f) {
                        if (crm & (0x80u >> f)) {
                            mask |= (0xFu << (28u - 4u * f));
                        }
                    }
                    out << "    ctx.cr = (ctx.cr & " << hex32(~mask) << ") | (ctx.r[" << i.rS() << "] & " << hex32(mask) << ");\n";
                    return true;
                }
                case 146u: // mtmsr
                    out << "    ctx.msr = ctx.r[" << i.rS() << "];\n";
                    return true;
                case 150u: // stwcx.
                    out << "    { const uint32_t ea = " << ea_idx(i.rA(), i.rB())
                        << "; const bool ok = ctx.reserve_valid && (ctx.reserve_addr == ea); "
                        << "if (ok) { mem.write32(ea, ctx.r[" << i.rS() << "]); } "
                        << "ctx.reserve_valid = false; ctx.set_cr_field(0u, (ok ? 2u : 0u) | ctx.xer_so_bit()); }\n";
                    return true;
                case 151u: // stwx
                    out << "    mem.write32(" << ea_idx(i.rA(), i.rB()) << ", ctx.r[" << i.rS() << "]);\n";
                    return true;
                case 183u: // stwux
                    out << "    { const uint32_t ea = ctx.r[" << i.rA() << "] + ctx.r[" << i.rB()
                        << "]; mem.write32(ea, ctx.r[" << i.rS() << "]); ctx.r[" << i.rA() << "] = ea; }\n";
                    return true;
                case 210u: // mtsr
                    out << "    ctx.sr[" << (i.rA() & 15u) << "] = ctx.r[" << i.rS() << "];\n";
                    return true;
                case 215u: // stbx
                    out << "    mem.write8(" << ea_idx(i.rA(), i.rB()) << ", static_cast<uint8_t>(ctx.r[" << i.rS() << "]));\n";
                    return true;
                case 247u: // stbux
                    out << "    { const uint32_t ea = ctx.r[" << i.rA() << "] + ctx.r[" << i.rB()
                        << "]; mem.write8(ea, static_cast<uint8_t>(ctx.r[" << i.rS() << "])); ctx.r[" << i.rA() << "] = ea; }\n";
                    return true;
                case 279u: // lhzx
                    out << "    ctx.r[" << i.rD() << "] = mem.read16(" << ea_idx(i.rA(), i.rB()) << ");\n";
                    return true;
                case 284u: // eqv
                    out << "    ctx.r[" << i.rA() << "] = ~(ctx.r[" << i.rS() << "] ^ ctx.r[" << i.rB() << "]);\n";
                    emit_cr0_if(out, i.rA(), i.rc());
                    return true;
                case 311u: // lhzux
                    out << "    { const uint32_t ea = ctx.r[" << i.rA() << "] + ctx.r[" << i.rB()
                        << "]; ctx.r[" << i.rD() << "] = mem.read16(ea); ctx.r[" << i.rA() << "] = ea; }\n";
                    return true;
                case 316u: // xor
                    out << "    ctx.r[" << i.rA() << "] = ctx.r[" << i.rS() << "] ^ ctx.r[" << i.rB() << "];\n";
                    emit_cr0_if(out, i.rA(), i.rc());
                    return true;
                case 339u: // mfspr
                    out << "    ctx.r[" << i.rD() << "] = ctx.read_spr(" << i.spr() << "u);\n";
                    return true;
                case 343u: // lhax
                    out << "    ctx.r[" << i.rD() << "] = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(mem.read16("
                        << ea_idx(i.rA(), i.rB()) << "))));\n";
                    return true;
                case 371u: // mftb
                    out << "    ctx.r[" << i.rD() << "] = ctx.read_spr(" << i.spr() << "u);\n";
                    return true;
                case 375u: // lhaux
                    out << "    { const uint32_t ea = ctx.r[" << i.rA() << "] + ctx.r[" << i.rB()
                        << "]; ctx.r[" << i.rD()
                        << "] = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(mem.read16(ea)))); ctx.r["
                        << i.rA() << "] = ea; }\n";
                    return true;
                case 407u: // sthx
                    out << "    mem.write16(" << ea_idx(i.rA(), i.rB()) << ", static_cast<uint16_t>(ctx.r[" << i.rS() << "]));\n";
                    return true;
                case 412u: // orc
                    out << "    ctx.r[" << i.rA() << "] = ctx.r[" << i.rS() << "] | ~ctx.r[" << i.rB() << "];\n";
                    emit_cr0_if(out, i.rA(), i.rc());
                    return true;
                case 439u: // sthux
                    out << "    { const uint32_t ea = ctx.r[" << i.rA() << "] + ctx.r[" << i.rB()
                        << "]; mem.write16(ea, static_cast<uint16_t>(ctx.r[" << i.rS() << "])); ctx.r[" << i.rA() << "] = ea; }\n";
                    return true;
                case 444u: // or / mr
                    if (i.rS() == i.rB()) {
                        out << "    ctx.r[" << i.rA() << "] = ctx.r[" << i.rS() << "];\n";
                    } else {
                        out << "    ctx.r[" << i.rA() << "] = ctx.r[" << i.rS() << "] | ctx.r[" << i.rB() << "];\n";
                    }
                    emit_cr0_if(out, i.rA(), i.rc());
                    return true;
                case 467u: // mtspr
                    out << "    ctx.write_spr(" << i.spr() << "u, ctx.r[" << i.rS() << "]);\n";
                    return true;
                case 476u: // nand
                    out << "    ctx.r[" << i.rA() << "] = ~(ctx.r[" << i.rS() << "] & ctx.r[" << i.rB() << "]);\n";
                    emit_cr0_if(out, i.rA(), i.rc());
                    return true;
                case 512u: // mcrxr
                    out << "    ctx.set_cr_field(" << i.crfD() << "u, ctx.xer >> 28u); ctx.xer &= 0x0FFFFFFFu;\n";
                    return true;
                case 534u: // lwbrx
                    out << "    ctx.r[" << i.rD() << "] = mem.read32_le(" << ea_idx(i.rA(), i.rB()) << ");\n";
                    return true;
                case 535u: // lfsx
                    out << "    ctx.set_f_single(" << i.rD() << "u, mem.read_f32(" << ea_idx(i.rA(), i.rB()) << "));\n";
                    return true;
                case 536u: // srw
                    out << "    { const uint32_t sh = ctx.r[" << i.rB() << "] & 63u; ctx.r[" << i.rA()
                        << "] = (sh < 32u) ? (ctx.r[" << i.rS() << "] >> sh) : 0u; }\n";
                    emit_cr0_if(out, i.rA(), i.rc());
                    return true;
                case 567u: // lfsux
                    out << "    { const uint32_t ea = ctx.r[" << i.rA() << "] + ctx.r[" << i.rB()
                        << "]; ctx.set_f_single(" << i.rD() << "u, mem.read_f32(ea)); ctx.r[" << i.rA() << "] = ea; }\n";
                    return true;
                case 595u: // mfsr
                    out << "    ctx.r[" << i.rD() << "] = ctx.sr[" << (i.rA() & 15u) << "];\n";
                    return true;
                case 599u: // lfdx
                    out << "    ctx.set_f_double(" << i.rD() << "u, mem.read_f64(" << ea_idx(i.rA(), i.rB()) << "));\n";
                    return true;
                case 631u: // lfdux
                    out << "    { const uint32_t ea = ctx.r[" << i.rA() << "] + ctx.r[" << i.rB()
                        << "]; ctx.set_f_double(" << i.rD() << "u, mem.read_f64(ea)); ctx.r[" << i.rA() << "] = ea; }\n";
                    return true;
                case 662u: // stwbrx
                    out << "    mem.write32_le(" << ea_idx(i.rA(), i.rB()) << ", ctx.r[" << i.rS() << "]);\n";
                    return true;
                case 663u: // stfsx
                    out << "    mem.write_f32(" << ea_idx(i.rA(), i.rB()) << ", static_cast<float>(ctx.f[" << i.rS() << "].ps0));\n";
                    return true;
                case 695u: // stfsux
                    out << "    { const uint32_t ea = ctx.r[" << i.rA() << "] + ctx.r[" << i.rB()
                        << "]; mem.write_f32(ea, static_cast<float>(ctx.f[" << i.rS() << "].ps0)); ctx.r[" << i.rA() << "] = ea; }\n";
                    return true;
                case 727u: // stfdx
                    out << "    mem.write_f64(" << ea_idx(i.rA(), i.rB()) << ", ctx.f[" << i.rS() << "].ps0);\n";
                    return true;
                case 759u: // stfdux
                    out << "    { const uint32_t ea = ctx.r[" << i.rA() << "] + ctx.r[" << i.rB()
                        << "]; mem.write_f64(ea, ctx.f[" << i.rS() << "].ps0); ctx.r[" << i.rA() << "] = ea; }\n";
                    return true;
                case 790u: // lhbrx
                    out << "    ctx.r[" << i.rD() << "] = mem.read16_le(" << ea_idx(i.rA(), i.rB()) << ");\n";
                    return true;
                case 792u: // sraw
                    out << "    { const int32_t s = static_cast<int32_t>(ctx.r[" << i.rS() << "]); const uint32_t sh = ctx.r["
                        << i.rB() << "] & 63u; if (sh == 0u) { ctx.r[" << i.rA() << "] = static_cast<uint32_t>(s); ctx.set_ca(false); } "
                        << "else if (sh >= 32u) { ctx.r[" << i.rA() << "] = (s < 0) ? 0xFFFFFFFFu : 0u; ctx.set_ca(s < 0); } "
                        << "else { ctx.r[" << i.rA() << "] = static_cast<uint32_t>(s >> sh); ctx.set_ca(s < 0 && ((static_cast<uint32_t>(s) & ((1u << sh) - 1u)) != 0u)); } }\n";
                    emit_cr0_if(out, i.rA(), i.rc());
                    return true;
                case 824u: // srawi
                    if (i.sh() == 0u) {
                        out << "    ctx.r[" << i.rA() << "] = ctx.r[" << i.rS() << "]; ctx.set_ca(false);\n";
                    } else {
                        const uint32_t low_mask = (1u << i.sh()) - 1u;
                        out << "    { const int32_t s = static_cast<int32_t>(ctx.r[" << i.rS() << "]); ctx.r[" << i.rA()
                            << "] = static_cast<uint32_t>(s >> " << i.sh() << "u); ctx.set_ca(s < 0 && ((static_cast<uint32_t>(s) & "
                            << hex32(low_mask) << ") != 0u)); }\n";
                    }
                    emit_cr0_if(out, i.rA(), i.rc());
                    return true;
                case 918u: // sthbrx
                    out << "    mem.write16_le(" << ea_idx(i.rA(), i.rB()) << ", static_cast<uint16_t>(ctx.r[" << i.rS() << "]));\n";
                    return true;
                case 922u: // extsh
                    out << "    ctx.r[" << i.rA() << "] = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(ctx.r["
                        << i.rS() << "])));\n";
                    emit_cr0_if(out, i.rA(), i.rc());
                    return true;
                case 954u: // extsb
                    out << "    ctx.r[" << i.rA() << "] = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(ctx.r["
                        << i.rS() << "])));\n";
                    emit_cr0_if(out, i.rA(), i.rc());
                    return true;
                case 983u: // stfiwx
                    out << "    mem.write32(" << ea_idx(i.rA(), i.rB()) << ", static_cast<uint32_t>(std::bit_cast<uint64_t>(ctx.f["
                        << i.rS() << "].ps0)));\n";
                    return true;
                case 1014u: // dcbz
                    out << "    mem.zero_bytes(" << ea_idx(i.rA(), i.rB()) << " & ~31u, 32u);\n";
                    return true;
                case 54u:  // dcbst
                case 86u:  // dcbf
                case 246u: // dcbtst
                case 278u: // dcbt
                case 470u: // dcbi
                case 598u: // sync
                case 854u: // eieio
                case 982u: // icbi
                    return true;
                default:
                    break;
            }

            // XO-form 9-bit arithmetic opcodes (handles OE and Rc bits)
            switch (xo9) {
                case 8u: // subfc
                    out << "    { const uint32_t a = ctx.r[" << i.rA() << "]; const uint32_t b = ctx.r[" << i.rB()
                        << "]; const uint64_t s = static_cast<uint64_t>(~a) + static_cast<uint64_t>(b) + 1ull; "
                        << "const uint32_t r = static_cast<uint32_t>(s); ctx.r[" << i.rD()
                        << "] = r; ctx.set_ca((s >> 32u) != 0ull);";
                    if (i.oe()) out << " ctx.set_ov(cr::PpcContext::subf_ov(a, b, r));";
                    out << " }\n";
                    emit_cr0_if(out, i.rD(), i.rc());
                    return true;
                case 10u: // addc
                    out << "    { const uint32_t a = ctx.r[" << i.rA() << "]; const uint32_t b = ctx.r[" << i.rB()
                        << "]; const uint64_t s = static_cast<uint64_t>(a) + static_cast<uint64_t>(b); "
                        << "const uint32_t r = static_cast<uint32_t>(s); ctx.r[" << i.rD()
                        << "] = r; ctx.set_ca((s >> 32u) != 0ull);";
                    if (i.oe()) out << " ctx.set_ov(cr::PpcContext::add_ov(a, b, r));";
                    out << " }\n";
                    emit_cr0_if(out, i.rD(), i.rc());
                    return true;
                case 40u: // subf
                    out << "    { const uint32_t a = ctx.r[" << i.rA() << "]; const uint32_t b = ctx.r[" << i.rB()
                        << "]; const uint32_t r = b - a; ctx.r[" << i.rD() << "] = r;";
                    if (i.oe()) out << " ctx.set_ov(cr::PpcContext::subf_ov(a, b, r));";
                    out << " }\n";
                    emit_cr0_if(out, i.rD(), i.rc());
                    return true;
                case 104u: // neg (unsigned wraparound avoids INT32_MIN signed overflow UB)
                    out << "    { const uint32_t a = ctx.r[" << i.rA() << "]; ctx.r[" << i.rD() << "] = 0u - a;";
                    if (i.oe()) out << " ctx.set_ov(a == 0x80000000u);";
                    out << " }\n";
                    emit_cr0_if(out, i.rD(), i.rc());
                    return true;
                case 136u: // subfe
                    out << "    { const uint32_t a = ctx.r[" << i.rA() << "]; const uint32_t b = ctx.r[" << i.rB()
                        << "]; const uint64_t s = static_cast<uint64_t>(~a) + static_cast<uint64_t>(b) + static_cast<uint64_t>(ctx.ca()); "
                        << "const uint32_t r = static_cast<uint32_t>(s); ctx.r[" << i.rD()
                        << "] = r; ctx.set_ca((s >> 32u) != 0ull);";
                    if (i.oe()) out << " ctx.set_ov(cr::PpcContext::add_ov(~a, b, r));";
                    out << " }\n";
                    emit_cr0_if(out, i.rD(), i.rc());
                    return true;
                case 138u: // adde
                    out << "    { const uint32_t a = ctx.r[" << i.rA() << "]; const uint32_t b = ctx.r[" << i.rB()
                        << "]; const uint64_t s = static_cast<uint64_t>(a) + static_cast<uint64_t>(b) + static_cast<uint64_t>(ctx.ca()); "
                        << "const uint32_t r = static_cast<uint32_t>(s); ctx.r[" << i.rD()
                        << "] = r; ctx.set_ca((s >> 32u) != 0ull);";
                    if (i.oe()) out << " ctx.set_ov(cr::PpcContext::add_ov(a, b, r));";
                    out << " }\n";
                    emit_cr0_if(out, i.rD(), i.rc());
                    return true;
                case 200u: // subfze
                    out << "    { const uint32_t a = ctx.r[" << i.rA()
                        << "]; const uint64_t s = static_cast<uint64_t>(~a) + static_cast<uint64_t>(ctx.ca()); "
                        << "const uint32_t r = static_cast<uint32_t>(s); ctx.r[" << i.rD()
                        << "] = r; ctx.set_ca((s >> 32u) != 0ull);";
                    if (i.oe()) out << " ctx.set_ov(cr::PpcContext::add_ov(~a, 0u, r));";
                    out << " }\n";
                    emit_cr0_if(out, i.rD(), i.rc());
                    return true;
                case 202u: // addze
                    out << "    { const uint32_t a = ctx.r[" << i.rA()
                        << "]; const uint64_t s = static_cast<uint64_t>(a) + static_cast<uint64_t>(ctx.ca()); "
                        << "const uint32_t r = static_cast<uint32_t>(s); ctx.r[" << i.rD()
                        << "] = r; ctx.set_ca((s >> 32u) != 0ull);";
                    if (i.oe()) out << " ctx.set_ov(cr::PpcContext::add_ov(a, 0u, r));";
                    out << " }\n";
                    emit_cr0_if(out, i.rD(), i.rc());
                    return true;
                case 232u: // subfme
                    out << "    { const uint32_t a = ctx.r[" << i.rA()
                        << "]; const uint64_t s = static_cast<uint64_t>(~a) + 0xFFFFFFFFull + static_cast<uint64_t>(ctx.ca()); "
                        << "const uint32_t r = static_cast<uint32_t>(s); ctx.r[" << i.rD()
                        << "] = r; ctx.set_ca((s >> 32u) != 0ull);";
                    if (i.oe()) out << " ctx.set_ov(cr::PpcContext::add_ov(~a, 0xFFFFFFFFu, r));";
                    out << " }\n";
                    emit_cr0_if(out, i.rD(), i.rc());
                    return true;
                case 234u: // addme
                    out << "    { const uint32_t a = ctx.r[" << i.rA()
                        << "]; const uint64_t s = static_cast<uint64_t>(a) + 0xFFFFFFFFull + static_cast<uint64_t>(ctx.ca()); "
                        << "const uint32_t r = static_cast<uint32_t>(s); ctx.r[" << i.rD()
                        << "] = r; ctx.set_ca((s >> 32u) != 0ull);";
                    if (i.oe()) out << " ctx.set_ov(cr::PpcContext::add_ov(a, 0xFFFFFFFFu, r));";
                    out << " }\n";
                    emit_cr0_if(out, i.rD(), i.rc());
                    return true;
                case 235u: // mullw (unsigned wraparound avoids signed overflow UB)
                    out << "    { const uint32_t a = ctx.r[" << i.rA() << "]; const uint32_t b = ctx.r[" << i.rB()
                        << "]; ctx.r[" << i.rD() << "] = a * b;";
                    if (i.oe()) out << " ctx.set_ov(cr::PpcContext::mullw_ov(a, b));";
                    out << " }\n";
                    emit_cr0_if(out, i.rD(), i.rc());
                    return true;
                case 266u: // add
                    out << "    { const uint32_t a = ctx.r[" << i.rA() << "]; const uint32_t b = ctx.r[" << i.rB()
                        << "]; const uint32_t r = a + b; ctx.r[" << i.rD() << "] = r;";
                    if (i.oe()) out << " ctx.set_ov(cr::PpcContext::add_ov(a, b, r));";
                    out << " }\n";
                    emit_cr0_if(out, i.rD(), i.rc());
                    return true;
                case 459u: // divwu
                    out << "    { const uint32_t b = ctx.r[" << i.rB() << "]; const bool ov = (b == 0u); ctx.r[" << i.rD()
                        << "] = (!ov) ? (ctx.r[" << i.rA() << "] / b) : 0u;";
                    if (i.oe()) out << " ctx.set_ov(ov);";
                    out << " }\n";
                    emit_cr0_if(out, i.rD(), i.rc());
                    return true;
                case 491u: // divw
                    out << "    { const int32_t a = static_cast<int32_t>(ctx.r[" << i.rA()
                        << "]); const int32_t b = static_cast<int32_t>(ctx.r[" << i.rB()
                        << "]); const bool ov = (b == 0 || (a == INT32_MIN && b == -1)); ctx.r[" << i.rD()
                        << "] = (!ov) ? static_cast<uint32_t>(a / b) : 0u;";
                    if (i.oe()) out << " ctx.set_ov(ov);";
                    out << " }\n";
                    emit_cr0_if(out, i.rD(), i.rc());
                    return true;
                default:
                    break;
            }
            break;
        }

        case 32u: // lwz
            out << "    ctx.r[" << i.rD() << "] = mem.read32(" << ea_disp(i.rA(), i.simm()) << ");\n";
            return true;
        case 33u: // lwzu
            out << "    { const uint32_t ea = " << ea_disp(i.rA(), i.simm()) << "; ctx.r[" << i.rD()
                << "] = mem.read32(ea); ctx.r[" << i.rA() << "] = ea; }\n";
            return true;
        case 34u: // lbz
            out << "    ctx.r[" << i.rD() << "] = mem.read8(" << ea_disp(i.rA(), i.simm()) << ");\n";
            return true;
        case 35u: // lbzu
            out << "    { const uint32_t ea = " << ea_disp(i.rA(), i.simm()) << "; ctx.r[" << i.rD()
                << "] = mem.read8(ea); ctx.r[" << i.rA() << "] = ea; }\n";
            return true;
        case 36u: // stw
            out << "    mem.write32(" << ea_disp(i.rA(), i.simm()) << ", ctx.r[" << i.rS() << "]);\n";
            return true;
        case 37u: // stwu
            out << "    { const uint32_t ea = " << ea_disp(i.rA(), i.simm()) << "; mem.write32(ea, ctx.r[" << i.rS()
                << "]); ctx.r[" << i.rA() << "] = ea; }\n";
            return true;
        case 38u: // stb
            out << "    mem.write8(" << ea_disp(i.rA(), i.simm()) << ", static_cast<uint8_t>(ctx.r[" << i.rS() << "]));\n";
            return true;
        case 39u: // stbu
            out << "    { const uint32_t ea = " << ea_disp(i.rA(), i.simm()) << "; mem.write8(ea, static_cast<uint8_t>(ctx.r["
                << i.rS() << "])); ctx.r[" << i.rA() << "] = ea; }\n";
            return true;
        case 40u: // lhz
            out << "    ctx.r[" << i.rD() << "] = mem.read16(" << ea_disp(i.rA(), i.simm()) << ");\n";
            return true;
        case 41u: // lhzu
            out << "    { const uint32_t ea = " << ea_disp(i.rA(), i.simm()) << "; ctx.r[" << i.rD()
                << "] = mem.read16(ea); ctx.r[" << i.rA() << "] = ea; }\n";
            return true;
        case 42u: // lha
            out << "    ctx.r[" << i.rD() << "] = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(mem.read16("
                << ea_disp(i.rA(), i.simm()) << "))));\n";
            return true;
        case 43u: // lhau
            out << "    { const uint32_t ea = " << ea_disp(i.rA(), i.simm()) << "; ctx.r[" << i.rD()
                << "] = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(mem.read16(ea)))); ctx.r["
                << i.rA() << "] = ea; }\n";
            return true;
        case 44u: // sth
            out << "    mem.write16(" << ea_disp(i.rA(), i.simm()) << ", static_cast<uint16_t>(ctx.r[" << i.rS() << "]));\n";
            return true;
        case 45u: // sthu
            out << "    { const uint32_t ea = " << ea_disp(i.rA(), i.simm()) << "; mem.write16(ea, static_cast<uint16_t>(ctx.r["
                << i.rS() << "])); ctx.r[" << i.rA() << "] = ea; }\n";
            return true;
        case 46u: // lmw
            out << "    { uint32_t ea = " << ea_disp(i.rA(), i.simm()) << "; for (uint32_t r = " << i.rD()
                << "u; r < 32u; ++r, ea += 4u) { ctx.r[r] = mem.read32(ea); } }\n";
            return true;
        case 47u: // stmw
            out << "    { uint32_t ea = " << ea_disp(i.rA(), i.simm()) << "; for (uint32_t r = " << i.rS()
                << "u; r < 32u; ++r, ea += 4u) { mem.write32(ea, ctx.r[r]); } }\n";
            return true;

        case 48u: // lfs
            out << "    ctx.set_f_single(" << i.rD() << "u, mem.read_f32(" << ea_disp(i.rA(), i.simm()) << "));\n";
            return true;
        case 49u: // lfsu
            out << "    { const uint32_t ea = " << ea_disp(i.rA(), i.simm()) << "; ctx.set_f_single(" << i.rD()
                << "u, mem.read_f32(ea)); ctx.r[" << i.rA() << "] = ea; }\n";
            return true;
        case 50u: // lfd
            out << "    ctx.set_f_double(" << i.rD() << "u, mem.read_f64(" << ea_disp(i.rA(), i.simm()) << "));\n";
            return true;
        case 51u: // lfdu
            out << "    { const uint32_t ea = " << ea_disp(i.rA(), i.simm()) << "; ctx.set_f_double(" << i.rD()
                << "u, mem.read_f64(ea)); ctx.r[" << i.rA() << "] = ea; }\n";
            return true;
        case 52u: // stfs
            out << "    mem.write_f32(" << ea_disp(i.rA(), i.simm()) << ", static_cast<float>(ctx.f[" << i.rS() << "].ps0));\n";
            return true;
        case 53u: // stfsu
            out << "    { const uint32_t ea = " << ea_disp(i.rA(), i.simm()) << "; mem.write_f32(ea, static_cast<float>(ctx.f["
                << i.rS() << "].ps0)); ctx.r[" << i.rA() << "] = ea; }\n";
            return true;
        case 54u: // stfd
            out << "    mem.write_f64(" << ea_disp(i.rA(), i.simm()) << ", ctx.f[" << i.rS() << "].ps0);\n";
            return true;
        case 55u: // stfdu
            out << "    { const uint32_t ea = " << ea_disp(i.rA(), i.simm()) << "; mem.write_f64(ea, ctx.f["
                << i.rS() << "].ps0); ctx.r[" << i.rA() << "] = ea; }\n";
            return true;

        case 56u: // psq_l
        case 57u: // psq_lu
            out << "    { const uint32_t ea = " << ea_disp(i.rA(), i.psq_d()) << "; mem.psq_load(ctx, " << i.rD()
                << "u, ea, " << i.psq_w() << "u, " << i.psq_i() << "u);";
            if (i.op() == 57u && i.rA() != 0u) {
                out << " ctx.r[" << i.rA() << "] = ea;";
            }
            out << " }\n";
            return true;

        case 60u: // psq_st
        case 61u: // psq_stu
            out << "    { const uint32_t ea = " << ea_disp(i.rA(), i.psq_d()) << "; mem.psq_store(ctx, " << i.rS()
                << "u, ea, " << i.psq_w() << "u, " << i.psq_i() << "u);";
            if (i.op() == 61u && i.rA() != 0u) {
                out << " ctx.r[" << i.rA() << "] = ea;";
            }
            out << " }\n";
            return true;

        case 59u: { // FP single precision
            switch (i.xo5()) {
                case 18u: // fdivs
                    out << "    ctx.set_f_single(" << i.rD() << "u, ctx.f[" << i.rA() << "].ps0 / ctx.f[" << i.rB() << "].ps0);\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 20u: // fsubs
                    out << "    ctx.set_f_single(" << i.rD() << "u, ctx.f[" << i.rA() << "].ps0 - ctx.f[" << i.rB() << "].ps0);\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 21u: // fadds
                    out << "    ctx.set_f_single(" << i.rD() << "u, ctx.f[" << i.rA() << "].ps0 + ctx.f[" << i.rB() << "].ps0);\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 22u: // fsqrts
                    out << "    ctx.set_f_single(" << i.rD() << "u, std::sqrt(ctx.f[" << i.rB() << "].ps0));\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 24u: // fres
                    out << "    ctx.set_f_single(" << i.rD() << "u, cr::ppc_fres(ctx.f[" << i.rB() << "].ps0));\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 25u: // fmuls
                    out << "    ctx.set_f_single(" << i.rD() << "u, ctx.f[" << i.rA()
                        << "].ps0 * static_cast<double>(static_cast<float>(ctx.f[" << i.rC() << "].ps0)));\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 28u: // fmsubs
                    out << "    ctx.set_f_single(" << i.rD() << "u, cr::ppc_fma(ctx.f[" << i.rA()
                        << "].ps0, static_cast<double>(static_cast<float>(ctx.f[" << i.rC() << "].ps0)), -ctx.f["
                        << i.rB() << "].ps0));\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 29u: // fmadds
                    out << "    ctx.set_f_single(" << i.rD() << "u, cr::ppc_fma(ctx.f[" << i.rA()
                        << "].ps0, static_cast<double>(static_cast<float>(ctx.f[" << i.rC() << "].ps0)), ctx.f["
                        << i.rB() << "].ps0));\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 30u: // fnmsubs
                    out << "    ctx.set_f_single(" << i.rD() << "u, -cr::ppc_fma(ctx.f[" << i.rA()
                        << "].ps0, static_cast<double>(static_cast<float>(ctx.f[" << i.rC() << "].ps0)), -ctx.f["
                        << i.rB() << "].ps0));\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 31u: // fnmadds
                    out << "    ctx.set_f_single(" << i.rD() << "u, -cr::ppc_fma(ctx.f[" << i.rA()
                        << "].ps0, static_cast<double>(static_cast<float>(ctx.f[" << i.rC() << "].ps0)), ctx.f["
                        << i.rB() << "].ps0));\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                default:
                    break;
            }
            break;
        }

        case 63u: { // FP double precision & FPSCR
            switch (i.xo5()) {
                case 18u: // fdiv
                    out << "    ctx.set_f_double(" << i.rD() << "u, ctx.f[" << i.rA() << "].ps0 / ctx.f[" << i.rB() << "].ps0);\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 20u: // fsub
                    out << "    ctx.set_f_double(" << i.rD() << "u, ctx.f[" << i.rA() << "].ps0 - ctx.f[" << i.rB() << "].ps0);\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 21u: // fadd
                    out << "    ctx.set_f_double(" << i.rD() << "u, ctx.f[" << i.rA() << "].ps0 + ctx.f[" << i.rB() << "].ps0);\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 22u: // fsqrt
                    out << "    ctx.set_f_double(" << i.rD() << "u, std::sqrt(ctx.f[" << i.rB() << "].ps0));\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 23u: // fsel
                    out << "    ctx.set_f_double(" << i.rD() << "u, (ctx.f[" << i.rA() << "].ps0 >= 0.0) ? ctx.f["
                        << i.rC() << "].ps0 : ctx.f[" << i.rB() << "].ps0);\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 25u: // fmul
                    out << "    ctx.set_f_double(" << i.rD() << "u, ctx.f[" << i.rA() << "].ps0 * ctx.f[" << i.rC() << "].ps0);\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 26u: // frsqrte
                    out << "    ctx.set_f_double(" << i.rD() << "u, cr::ppc_frsqrte(ctx.f[" << i.rB() << "].ps0));\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 28u: // fmsub
                    out << "    ctx.set_f_double(" << i.rD() << "u, cr::ppc_fma(ctx.f[" << i.rA() << "].ps0, ctx.f["
                        << i.rC() << "].ps0, -ctx.f[" << i.rB() << "].ps0));\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 29u: // fmadd
                    out << "    ctx.set_f_double(" << i.rD() << "u, cr::ppc_fma(ctx.f[" << i.rA() << "].ps0, ctx.f["
                        << i.rC() << "].ps0, ctx.f[" << i.rB() << "].ps0));\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 30u: // fnmsub
                    out << "    ctx.set_f_double(" << i.rD() << "u, -cr::ppc_fma(ctx.f[" << i.rA() << "].ps0, ctx.f["
                        << i.rC() << "].ps0, -ctx.f[" << i.rB() << "].ps0));\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 31u: // fnmadd
                    out << "    ctx.set_f_double(" << i.rD() << "u, -cr::ppc_fma(ctx.f[" << i.rA() << "].ps0, ctx.f["
                        << i.rC() << "].ps0, ctx.f[" << i.rB() << "].ps0));\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                default:
                    break;
            }

            switch (i.xo10()) {
                case 0u:  // fcmpu
                case 32u: // fcmpo
                    out << "    ctx.cmp_float(" << i.crfD() << "u, ctx.f[" << i.rA() << "].ps0, ctx.f[" << i.rB() << "].ps0);\n";
                    return true;
                case 12u: // frsp
                    out << "    ctx.set_f_single(" << i.rD() << "u, ctx.f[" << i.rB() << "].ps0);\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 14u: // fctiw
                    out << "    ctx.set_f_double(" << i.rD() << "u, cr::ppc_fctiw(ctx.f[" << i.rB() << "].ps0));\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 15u: // fctiwz
                    out << "    ctx.set_f_double(" << i.rD() << "u, cr::ppc_fctiwz(ctx.f[" << i.rB() << "].ps0));\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 38u: // mtfsb1
                    out << "    ctx.fpscr |= (1u << (31u - " << i.crbD() << "u));\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 40u: // fneg
                    out << "    ctx.set_f_double(" << i.rD() << "u, -ctx.f[" << i.rB() << "].ps0);\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 64u: // mcrfs
                    out << "    ctx.set_cr_field(" << i.crfD() << "u, (ctx.fpscr >> (28u - 4u * " << i.crfS() << "u)) & 0xFu);\n";
                    return true;
                case 70u: // mtfsb0
                    out << "    ctx.fpscr &= ~(1u << (31u - " << i.crbD() << "u));\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 72u: // fmr
                    out << "    ctx.set_f_double(" << i.rD() << "u, ctx.f[" << i.rB() << "].ps0);\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 134u: // mtfsfi
                    out << "    { const uint32_t sh = 28u - 4u * " << i.crfD() << "u; ctx.fpscr = (ctx.fpscr & ~(0xFu << sh)) | ("
                        << i.imm4() << "u << sh); }\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 136u: // fnabs
                    out << "    ctx.set_f_double(" << i.rD() << "u, -std::fabs(ctx.f[" << i.rB() << "].ps0));\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 264u: // fabs
                    out << "    ctx.set_f_double(" << i.rD() << "u, std::fabs(ctx.f[" << i.rB() << "].ps0));\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 583u: // mffs
                    out << "    ctx.set_f_double(" << i.rD() << "u, std::bit_cast<double>(0xFFF8000000000000ull | static_cast<uint64_t>(ctx.fpscr)));\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                case 711u: { // mtfsf
                    uint32_t mask = 0;
                    const uint32_t fm = i.fm();
                    for (uint32_t f = 0; f < 8u; ++f) {
                        if (fm & (0x80u >> f)) {
                            mask |= (0xFu << (28u - 4u * f));
                        }
                    }
                    out << "    { const uint32_t v = static_cast<uint32_t>(std::bit_cast<uint64_t>(ctx.f[" << i.rB()
                        << "].ps0)); ctx.fpscr = (ctx.fpscr & " << hex32(~mask) << ") | (v & " << hex32(mask) << "); }\n";
                    emit_cr1_if(out, i.rc());
                    return true;
                }
                default:
                    break;
            }
            break;
        }

        default:
            break;
    }

    ++stats.unknown_instructions;
    ++stats.unknown_opcodes[i.op()];
    out << "    /* UNHANDLED insn " << hex32(raw_insn) << " (op=" << i.op() << ") at " << hex32(pc) << " */\n";
    return false;
}

static bool emits_no_statement(uint32_t raw_insn) noexcept {
    if (raw_insn == 0x60000000u) return true; // canonical NOP
    const PpcInsn i{raw_insn};
    const uint32_t op = i.op();
    if (op == 17u) return true; // sc
    if (op == 19u && i.xo10() == 150u) return true; // isync
    if (op == 31u) {
        switch (i.xo10()) {
            case 54u: case 86u: case 246u: case 278u:
            case 470u: case 598u: case 854u: case 982u:
                return true; // dcbst/dcbf/dcbtst/dcbt/dcbi/sync/eieio/icbi
            default:
                break;
        }
    }
    return false;
}

void Lifter::emit_function(const DolImage& dol,
                           const FunctionInfo& fn,
                           const AnalysisResult& analysis,
                           std::ostream& out,
                           LiftStats& stats,
                           const EmitOptions& opts) const {
    ++stats.functions_lifted;
    out << "void " << fn.name << "(cr::PpcContext& ctx, cr::Memory& mem) {\n";
    out << "    (void)ctx; (void)mem;\n";
    out << "    if (cr::dispatch_prologue(" << hex32(fn.start) << ", ctx, mem)) [[unlikely]] return;\n";

    bool pending_label = false;
    for (uint32_t pc = fn.start; pc < fn.end; pc += 4u) {
        if (fn.local_labels.count(pc)) {
            out << label_name(pc) << ":\n";
            pending_label = true;
        }
        const auto w = dol.read32(pc);
        if (!w || *w == 0u) {
            continue;
        }
        if (opts.emit_pc_comments) {
            out << "    // " << hex32(pc) << ": " << hex32(*w) << "\n";
        }
        const bool lifted = lift_instruction(pc, *w, fn, analysis, out, stats);
        if (lifted && !emits_no_statement(*w)) {
            pending_label = false;
        }
    }

    // Handle fallthrough into the next adjacent function if the last instruction wasn't an unconditional branch/return
    if (fn.end >= fn.start + 4u) {
        const auto next_it = analysis.func_by_start.find(fn.end);
        if (next_it != analysis.func_by_start.end()) {
            const auto last_w = dol.read32(fn.end - 4u);
            bool ends_unconditionally = false;
            if (last_w) {
                const PpcInsn li{*last_w};
                if (*last_w == 0x4E800020u || *last_w == 0x4E800420u || (li.op() == 18u && !li.lk())) {
                    ends_unconditionally = true;
                }
            }
            if (!ends_unconditionally) {
                out << "    " << analysis.functions[next_it->second].name << "(ctx, mem);\n";
                pending_label = false;
            }
        }
    }

    if (pending_label) {
        out << "    ;\n";
    }
    out << "}\n\n";
}

bool Lifter::emit_project(const DolImage& dol,
                          const AnalysisResult& analysis,
                          const std::string& output_dir,
                          LiftStats& stats,
                          std::string& error_out,
                          const EmitOptions& opts) const {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(output_dir, ec);
    if (ec) {
        error_out = "Failed to create output directory: " + ec.message();
        return false;
    }

    auto write_if_changed = [&](const fs::path& p, const std::string& content) -> bool {
        if (fs::exists(p)) {
            std::ifstream existing(p, std::ios::binary);
            std::ostringstream cur;
            cur << existing.rdbuf();
            if (cur.str() == content) {
                return true;
            }
        }
        std::ofstream ofs(p, std::ios::binary);
        if (!ofs) {
            error_out = "Failed to open " + p.string() + " for writing";
            return false;
        }
        ofs << content;
        return static_cast<bool>(ofs);
    };

    // 1. Emit recomp_decls.hpp
    {
        std::ostringstream hdr;
        hdr << "#pragma once\n"
            << "#include <climits>\n"
            << "#include <cmath>\n"
            << "#include <cstdint>\n"
            << "#include <bit>\n"
            << "#include \"cr/ppc_context.hpp\"\n"
            << "#include \"cr/memory.hpp\"\n"
            << "#include \"cr/dispatch.hpp\"\n\n"
            << "namespace cr::recompiled {\n\n"
            << "void register_all_functions(cr::DispatchTable& table);\n\n";
        for (const auto& fn : analysis.functions) {
            hdr << "void " << fn.name << "(cr::PpcContext& ctx, cr::Memory& mem);\n";
        }
        hdr << "\n} // namespace cr::recompiled\n";
        if (!write_if_changed(fs::path(output_dir) / "recomp_decls.hpp", hdr.str())) {
            return false;
        }
    }

    // 2. Emit sharded translation units
    const size_t per_shard = std::max<size_t>(1u, opts.functions_per_shard);
    std::vector<std::string> shard_files;

    for (size_t start = 0; start < analysis.functions.size(); start += per_shard) {
        const size_t end = std::min(start + per_shard, analysis.functions.size());
        char fname[64];
        std::snprintf(fname, sizeof(fname), "recomp_unit_%03zu.cpp", shard_files.size());
        shard_files.emplace_back(fname);

        std::ostringstream ofs;
        ofs << "#include \"recomp_decls.hpp\"\n\n"
            << "namespace cr::recompiled {\n\n";
        for (size_t idx = start; idx < end; ++idx) {
            emit_function(dol, analysis.functions[idx], analysis, ofs, stats, opts);
        }
        ofs << "} // namespace cr::recompiled\n";
        if (!write_if_changed(fs::path(output_dir) / fname, ofs.str())) {
            return false;
        }
    }

    // 3. Emit recomp_register.cpp (compact static table avoids giant function prologue/epilogue)
    {
        std::ostringstream reg;
        reg << "#include \"recomp_decls.hpp\"\n\n"
            << "namespace cr::recompiled {\n\n"
            << "namespace {\n"
            << "struct FnEntry { uint32_t addr; cr::RecompFn fn; };\n"
            << "constexpr FnEntry kAllFunctions[] = {\n";
        for (const auto& fn : analysis.functions) {
            reg << "    {" << hex32(fn.start) << ", &" << fn.name << "},\n";
        }
        reg << "};\n"
            << "} // namespace\n\n"
            << "void register_all_functions(cr::DispatchTable& table) {\n"
            << "    table.configure_dense_range(" << hex32(dol.min_text_addr()) << ", " << hex32(dol.max_text_addr()) << ");\n"
            << "    for (const auto& e : kAllFunctions) {\n"
            << "        table.register_fn(e.addr, e.fn);\n"
            << "    }\n"
            << "}\n\n"
            << "} // namespace cr::recompiled\n";
        if (!write_if_changed(fs::path(output_dir) / "recomp_register.cpp", reg.str())) {
            return false;
        }
    }

    // 4. Emit generated CMakeLists.txt
    {
        std::ostringstream cm;
        cm << "add_library(cr-game-recompiled OBJECT\n"
           << "    recomp_register.cpp\n";
        for (const auto& f : shard_files) {
            cm << "    " << f << "\n";
        }
        cm << ")\n\n"
           << "target_include_directories(cr-game-recompiled PUBLIC \"${CMAKE_CURRENT_SOURCE_DIR}\")\n"
           << "target_link_libraries(cr-game-recompiled PUBLIC cr-runtime)\n"
           << "target_compile_features(cr-game-recompiled PUBLIC cxx_std_20)\n"
           << "if(CR_PLATFORM_PS3)\n"
           << "    # Size-conscious optimization avoiding GCC 13 PowerPC64 -Os save/restore stub ICE\n"
           << "    set(_cr_recomp_opt_gcc -O2 -fno-inline-functions -fno-unroll-loops -fno-align-functions -fno-align-loops -fno-align-jumps)\n"
           << "    set(_cr_recomp_opt_msvc /O1)\n"
           << "elseif(CR_COMPACT_CODEGEN)\n"
           << "    set(_cr_recomp_opt_gcc -Os)\n"
           << "    set(_cr_recomp_opt_msvc /O1)\n"
           << "else()\n"
           << "    set(_cr_recomp_opt_gcc -O2)\n"
           << "    set(_cr_recomp_opt_msvc /O2)\n"
           << "endif()\n"
           << "if(CMAKE_CXX_COMPILER_ID MATCHES \"Clang\")\n"
           << "    target_compile_options(cr-game-recompiled PRIVATE ${_cr_recomp_opt_gcc} -Wno-unused-label -Wno-unreachable-code)\n"
           << "elseif(CMAKE_CXX_COMPILER_ID STREQUAL \"GNU\")\n"
           << "    target_compile_options(cr-game-recompiled PRIVATE ${_cr_recomp_opt_gcc} -Wno-unused-label)\n"
           << "elseif(MSVC)\n"
           << "    target_compile_options(cr-game-recompiled PRIVATE ${_cr_recomp_opt_msvc} /bigobj /utf-8 /wd4102 /wd4702 /wd4146)\n"
           << "endif()\n";
        if (!write_if_changed(fs::path(output_dir) / "CMakeLists.txt", cm.str())) {
            return false;
        }
    }

    return true;
}

} // namespace cr::recomp
