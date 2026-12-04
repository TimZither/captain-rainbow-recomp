# Convert compiled PSL1GHT RSX Cg shader binaries (*.vpo / *.fpo) into a C++ header
# with 16-byte aligned byte arrays suitable for rsxVertexProgramGetUCode / rsxFragmentProgramGetUCode.
#
# Expected -D variables:
#   OUT_HPP       - destination C++ header path
#   VERT_VPO      - compiled vertex program (.vpo)
#   PASS_FPO      - compiled PassColor fragment program (.fpo)
#   MOD_TEX0_FPO  - compiled ModulateTex0 fragment program (.fpo)
#   NW4R_2S_FPO   - compiled Nw4r2Stage fragment program (.fpo)
#   MULTI_FPO     - compiled Multi-stage TEV fragment program (.fpo)

function(_cr_bin_to_c_array IN_FILE OUT_VAR)
    file(READ "${IN_FILE}" _hex HEX)
    string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," _bytes "${_hex}")
    set(${OUT_VAR} "${_bytes}" PARENT_SCOPE)
endfunction()

_cr_bin_to_c_array("${VERT_VPO}"     _vert_bytes)
_cr_bin_to_c_array("${PASS_FPO}"     _pass_bytes)
_cr_bin_to_c_array("${MOD_TEX0_FPO}" _mod_tex0_bytes)
_cr_bin_to_c_array("${NW4R_2S_FPO}"  _nw4r_2s_bytes)
_cr_bin_to_c_array("${MULTI_FPO}"    _multi_bytes)

file(WRITE "${OUT_HPP}"
"#pragma once\n"
"#include <cstddef>\n"
"#include <cstdint>\n\n"
"namespace cr::shaders::rsx {\n"
"alignas(16) inline constexpr uint8_t kGxRsxVert[] = {\n${_vert_bytes}\n};\n"
"alignas(16) inline constexpr uint8_t kGxRsxFragPassColor[] = {\n${_pass_bytes}\n};\n"
"alignas(16) inline constexpr uint8_t kGxRsxFragModTex0[] = {\n${_mod_tex0_bytes}\n};\n"
"alignas(16) inline constexpr uint8_t kGxRsxFragNw4r2Stage[] = {\n${_nw4r_2s_bytes}\n};\n"
"alignas(16) inline constexpr uint8_t kGxRsxFragTevMulti[] = {\n${_multi_bytes}\n};\n"
"} // namespace cr::shaders::rsx\n")
