#pragma once
#include "basalt/models/qwen4exp/decode/session.hpp"
#include <cstdint>
#include <string>

namespace basalt::core {
// Each QSA row represents four tokens. Keep the last 16K tokens plus
// the indexer's two spare rows private at all times.
inline constexpr int64_t frozen_cells(int64_t cells) { return cells - 16384; }
inline constexpr uint64_t frozen_end(int64_t cells) { return uint64_t(frozen_cells(cells) / 4) * 512; }

// For grouped TP2 prefill, an idle slot or one with a complete, verified
// prefix needs only one copy of the immutable host pages on both GPUs.
uint64_t ram_pair_bytes(int64_t cells, int slots, int64_t prompt_cache, int64_t chunk);
bool ram_index_join(SessionState& a, SessionState& b, int peer, int slot, bool idle, std::string& err);
int ram_stripes_for(int64_t end);
bool tp_index_resize(SessionState&, SessionState&, int slot, int64_t end, bool retire, std::string& err);
int ram_stripes(const SessionState&);
bool ram_resize(SessionState&, SessionState&, int dev, int slot, int desired, std::string& err);
bool ram_index_shared(const SessionState& state);
bool ram_index_split(SessionState& a, SessionState& b, int peer, int slot, bool retain, std::string& err);
}  // namespace basalt::core
