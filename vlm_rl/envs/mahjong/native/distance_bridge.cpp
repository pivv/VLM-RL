// Small C ABI for Mikiri v2613's MIT-licensed structural DP. No game state.
#include "mikiri/riichi/dp_distance.hpp"
#include <algorithm>
#include <exception>

extern "C" int hand_distances(const int32_t* hand, const uint16_t* melds,
                              int n, int seat, int round, int8_t* out) noexcept {
    try {
        const auto result = mikiri::riichi::compute_private_distances(
            hand, melds, n, seat, round);
        for (const auto& row : result.tile_struct)
            out = std::copy(row.begin(), row.end(), out);
        std::copy(result.seat_yaku.begin(), result.seat_yaku.end(), out);
        return 0;
    } catch (const std::exception&) {
        return -1;
    }
}

// For each available draw, return structural wait masks by next discard.
// Zero-initialized by the caller. A drawn tile discarded unchanged cannot
// improve a wait. Counts here are concealed tiles, never the actual wall.
extern "C" void switch_waits(const int32_t* hand, uint64_t draws, uint64_t* out) {
    int32_t cards[34];
    std::copy_n(hand, 34, cards);
    for (int x = 0; x < 34; ++x) {
        if (!(draws & (1ull << x)) || cards[x] >= 4) continue;
        ++cards[x];
        for (int y = 0; y < 34; ++y) {
            if (y == x || !cards[y]) continue;
            --cards[y];
            out[x * 34 + y] = mikiri::riichi::compute_wait_mask(cards);
            ++cards[y];
        }
        --cards[x];
    }
}
