// Zero-table (<4 KiB stack RAM) online structural-distance, yaku-distance, and wait-mask DP
// for 4P Riichi and 3P Sanma.
#pragma once

#include <array>
#include <cstdint>

namespace mikiri::riichi {

constexpr int32_t DIST_INF = 32;
// VLM-RL extension. Keep Mikiri's first 16 encoded columns in place.
// The last eight contain raw missing tile counts (0..14, 18 unreachable).
constexpr int32_t LEGACY_FAMILIES = 16;
constexpr int32_t NUM_DISTANCE_FAMILIES = LEGACY_FAMILIES + 8;
constexpr int8_t DISTANCE_UNREACHABLE = 18;

// Distance family index order:
//   0: standard         4: pinfu            8: outside           12: peikou
//   1: chiitoi          5: honitsu          9: ittsu             13: sanankou
//   2: tanyao           6: chinitsu        10: sanshoku_doujun   14: shousangen
//   3: yakuhai          7: toitoi          11: sanshoku_doukou   15: yakuman
//  16: chanta, 17: junchan, 18: honroutou or chinroutou, 19: iipeiko,
//  20: ryanpeikou, 21: daisangen, 22: shousuushi, 23: daisuushi.
//
// Bit-packed meld representation:
//   action = meld & 127
//   target = (meld >> 7) & 63
//   source = (meld >> 13) & 3 (0 = self/closed kan)
// Empty slot = 65535.
struct PrivateDistanceResult {
    // Size-kind-encoded categories in [0..17], 18 (DISTANCE_UNREACHABLE), or -1 (ABSENT_ID).
    // tile_struct[t][f] for t in 0..33, f in 0..23.
    std::array<std::array<int8_t, NUM_DISTANCE_FAMILIES>, 34> tile_struct{};
    // seat_yaku[0..23]: current-hand categories in [0..17] or 18 (DISTANCE_UNREACHABLE).
    std::array<int8_t, NUM_DISTANCE_FAMILIES> seat_yaku{};
    // Bitmask of waiting tile types (0..33), enforcing (hand + exposed) < 4 (and Sanma tile domain):
    //   waits_after_discard[t] for discarding tile t (0..33);
    //   waits_current for current hand (used for 3k+1 hands).
    std::array<uint64_t, 34> waits_after_discard{};
    uint64_t waits_current = 0;
};

// Compute exact structural distances, yaku/yakuman distances, and capacity-filtered wait masks
// for one seat's closed hand.
//   hand34: closed hand tile counts per tile type 0..33 (each in 0..4; ranks 1..7 must be 0 when is_3p=true)
//   melds: up to 4 active packed melds (only melds[0..meld_count-1] read)
//   seat_wind: 0..3 (East..North)
//   round_wind: 0..3 (East..North)
//   is_3p: false for 4P Riichi (34 tile types), true for 3P Sanma (terminal-only manzu, no 2m..8m)
PrivateDistanceResult compute_private_distances(
    const int32_t hand34[34],
    const uint16_t melds[4],
    int32_t meld_count,
    int32_t seat_wind,
    int32_t round_wind,
    bool is_3p = false,
    int32_t kita_count = 0
);

// Fast zero-table wait bitmask (bits 0..33) for any 3k+1 closed hand before accounting for exposed tiles.
uint64_t compute_wait_mask(const int32_t hand34[34], bool is_3p = false);

}  // namespace mikiri::riichi
