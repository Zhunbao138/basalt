// Optional local Qwen text continuation, using only the current slot's
// live state. Never apply this to a saved checkpoint, a fork or a BYIELD.
#pragma once
#include <algorithm>
#include <cstdint>
#include <span>

namespace basalt::program::serve {
inline bool disk_chat_tail(std::span<const int32_t> tail, std::span<const int64_t> eos,
                           int64_t opener, int64_t reply, int64_t limit) {
    // The caller compares all preceding token IDs exactly. Require a
    // closed assistant turn and a new turn followed by an assistant header.
    if (tail.size() < 6 || tail.size() > 64 || static_cast<int64_t>(tail.size()) > limit ||
        opener < 0 || reply < 0 || opener == reply || eos.empty()) return false;
    if (std::find(eos.begin(), eos.end(), tail[0]) == eos.end()) return false;
    const auto next = std::find(tail.begin()+1, tail.end(), opener);
    if (next == tail.end() || next+1 == tail.end() || next[1] == reply) return false;
    const auto closing = std::find_first_of(next+2, tail.end(), eos.begin(), eos.end());
    if (closing == tail.end()) return false;
    const auto last = std::find(closing+1, tail.end(), opener);
    return last != tail.end() && last+1 != tail.end() && last[1] == reply;
}
}  // namespace basalt::program::serve
