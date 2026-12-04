#pragma once

#include <string>

#include "cr/dispatch.hpp"
#include "cr/memory.hpp"

namespace cr::hle {

// Register cross-platform host-filesystem NAND save HLE hooks (maps Wii NAND to save_root).
void install_nand_hooks(DispatchTable& table, const std::string& save_root);

// Flush and close any open NAND save files cleanly on shutdown.
void shutdown_nand();

} // namespace cr::hle
