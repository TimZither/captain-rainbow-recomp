# Convert compiled SPIR-V binaries into a C++ header with byte arrays
file(READ "${VERT_SPV}" VERT_HEX HEX)
file(READ "${FRAG_SPV}" FRAG_HEX HEX)

string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," VERT_BYTES "${VERT_HEX}")
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," FRAG_BYTES "${FRAG_HEX}")

file(WRITE "${OUT_HPP}"
"#pragma once\n"
"#include <cstddef>\n"
"#include <cstdint>\n"
"namespace cr::shaders {\n"
"inline constexpr uint8_t kGxSpirvVert[] = {\n${VERT_BYTES}\n};\n"
"inline constexpr uint8_t kGxSpirvFrag[] = {\n${FRAG_BYTES}\n};\n"
"} // namespace cr::shaders\n")
