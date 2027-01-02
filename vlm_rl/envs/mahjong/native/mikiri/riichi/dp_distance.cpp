#include "mikiri/riichi/dp_distance.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>

namespace mikiri::riichi {
namespace {

constexpr int INF = DIST_INF;

struct Rows {
    std::array<std::array<int, 2>, 5> cost{};
};

inline Rows inf_rows() {
    Rows r;
    for (auto& c : r.cost) c = {INF, INF};
    return r;
}

inline Rows combine(const Rows& a, const Rows& b) {
    Rows res = inf_rows();
    for (int k = 0; k <= 4; ++k) {
        for (int i = 0; i <= k; ++i) {
            res.cost[k][0] = std::min(res.cost[k][0], a.cost[i][0] + b.cost[k - i][0]);
            res.cost[k][1] = std::min({
                res.cost[k][1],
                a.cost[i][0] + b.cost[k - i][1],
                a.cost[i][1] + b.cost[k - i][0],
            });
        }
    }
    return res;
}

inline int complete(const Rows& a, const Rows& b, int k) {
    int res = INF;
    for (int i = 0; i <= k; ++i) {
        res = std::min({res, a.cost[i][0] + b.cost[k - i][1], a.cost[i][1] + b.cost[k - i][0]});
    }
    return std::min(res, INF);
}

inline std::array<Rows, 4> complements(const std::array<Rows, 4>& rows) {
    const Rows left = combine(rows[0], rows[1]);
    const Rows right = combine(rows[2], rows[3]);
    return {
        combine(rows[1], right),
        combine(rows[0], right),
        combine(left, rows[3]),
        combine(left, rows[2]),
    };
}

inline bool is_orphan(int tile) {
    return tile >= 27 || tile % 9 == 0 || tile % 9 == 8;
}

inline bool is_terminal(int tile) {
    return tile < 27 && (tile % 9 == 0 || tile % 9 == 8);
}

inline bool is_green(int tile) {
    return tile == 19 || tile == 20 || tile == 21 || tile == 23 || tile == 25 || tile == 32;
}

inline int group_of(int tile) {
    return tile < 27 ? tile / 9 : 3;
}

// Count ranks with room for a pung and at least k copies in hand (k = 1..3).
// Ranks with capacity 2 can still supply the pair.
struct PungCounts {
    int n3 = 0, c1 = 0, c2 = 0, c3 = 0, best_cap2 = -1;

    PungCounts(const int* hand, const int* cap, int len, const bool* mask = nullptr) {
        for (int r = 0; r < len; ++r) {
            if (mask && !mask[r]) continue;
            if (cap[r] >= 3) {
                ++n3;
                c1 += (hand[r] >= 1);
                c2 += (hand[r] >= 2);
                c3 += (hand[r] >= 3);
            } else if (cap[r] == 2) {
                best_cap2 = std::max(best_cap2, std::min(hand[r], 2));
            }
        }
    }

    int pungs(int k) const {
        if (n3 < k) return INF;
        return 3 * k - std::min(c1, k) - std::min(c2, k) - std::min(c3, k);
    }

    // Exact missing-tile cost for `k` pungs and one pair over the eligible ranks.
    int with_pair(int k) const {
        const int pair3 = n3 > k ? int(c1 > k) + int(c2 > k) : -1;
        const int best_pair = std::max(pair3, best_cap2);
        if (n3 < k || best_pair < 0) return INF;
        return pungs(k) + 2 - best_pair;
    }
};

// Capacity-aware pung/pair DP over `len` ranks (up to 9).
Rows pung_dp(const int* hand, const int* cap, int len) {
    const PungCounts counts(hand, cap, len);
    Rows res;
    for (int k = 0; k <= 4; ++k) {
        res.cost[k] = {counts.pungs(k), counts.with_pair(k)};
    }
    return res;
}

// A draw can save at most one tile and a discard can cost at most one.
// A more expensive decomposition can at best tie after a single edit.
// Keep draws that save a tile and discards that preserve the cost on any cheapest path.
template <typename Mask>
struct EditCost {
    uint8_t cost = INF;
    Mask favorable = 0;

    void relax(int candidate, Mask ranks) {
        if (candidate < cost) {
            cost = static_cast<uint8_t>(candidate);
            favorable = ranks;
        } else if (candidate == cost) {
            favorable |= ranks;
        }
    }

    int edited(int tile, int delta) const {
        if (cost == INF || delta == 0) return cost;
        const bool good = (favorable >> tile) & 1;
        if (delta > 0) return good ? cost - 1 : cost;
        return good ? cost : cost + 1;
    }
};

using SuitCost = EditCost<uint16_t>;

// Once a route and any free meld are fixed, all that remains is a pair.
// Group the eligible pair ranks by their additional cost (0, 1 or 2).
struct PairTail {
    int missing = 0;
    uint64_t favorable = 0;
    uint64_t surplus = 0;
    uint64_t pairs[3]{};

    // Count only the additional missing copies.
    // For a free meld, `hand` and `cap` already exclude the forced groups.
    void reserve(int t, int hand, int cap, int count, bool discard) {
        const uint64_t bit = uint64_t(1) << t;
        const int spare = hand - count;
        missing += std::max(-spare, 0);
        if (discard ? spare > 0 : spare < 0) favorable |= bit;
        else favorable &= ~bit;
        if (spare > 2) surplus |= bit;
        else surplus &= ~bit;
        for (auto& mask : pairs) mask &= ~bit;
        if (cap - count >= 2) pairs[std::clamp(2 - spare, 0, 2)] |= bit;
    }

    void finish(EditCost<uint64_t>& best, bool discard) const {
        for (int cost = 0; cost <= 2; ++cost) {
            const uint64_t choices = pairs[cost];
            if (!choices) continue;
            uint64_t edits = favorable;
            if (discard) {
                // A unique best pair can spare only copies beyond the first two.
                // If several pairs tie, one avoids the discarded rank.
                if ((choices & (choices - 1)) == 0) edits &= (~choices | surplus);
            } else if (cost > 0) {
                edits |= choices;
            }
            best.relax(missing + cost, edits);
            return;
        }
    }
};

struct SuitRows {
    std::array<std::array<SuitCost, 2>, 5> entries{};

    Rows rows(int rank = 0, int delta = 0) const {
        Rows result;
        for (int sets = 0; sets <= 4; ++sets) {
            for (int pair = 0; pair <= 1; ++pair) {
                result.cost[sets][pair] = entries[sets][pair].edited(rank, delta);
            }
        }
        return result;
    }
};

// The two carries sum to at most `sets`.
// This gives 1, 3, 6, 10 and 15 carry combinations for 0..4 melds.
constexpr int ST_SIZE = 35;
inline int st_idx(int c1, int c2, int sets) {
    constexpr int offset[] = {0, 1, 4, 10, 20};
    const int carry = c1 + c2;
    return offset[sets] + carry * (carry + 1) / 2 + c1;
}

enum class SuitMode { Standard, WithPeikou, WithPeikouAndPinfu };

struct SuitResult {
    SuitRows normal, pairs[3], pinfu;
};

// Exact physical 9-rank suit DP enforcing target[r] <= cap[r] for all r in 0..8, sets <= max_sets.
template <SuitMode mode>
SuitResult suit_dp(const int hand[9], const int cap[9], int max_sets, bool discard) {
    struct State {
        SuitCost any, pairs[3], seq;
    };
    using PairStates = std::array<State, 2>;
    std::array<PairStates, ST_SIZE> layer[2]{};
    State& start = layer[0][st_idx(0, 0, 0)][0];
    start.any.cost = start.seq.cost = start.pairs[0].cost = 0;

    for (int r = 0; r < 9; ++r) {
        const auto& cur = layer[r % 2];
        auto& nxt = layer[(r + 1) % 2];
        nxt.fill({});
        const int hr = hand[r];
        const int cr = cap[r];
        const int max_s = r <= 6 ? std::min(cap[r + 1], cap[r + 2]) : 0;
        auto advance = [&](const State& from, State& to, int need, int runs, int pungs) {
            const int add = std::max(need - hr, 0);
            const bool favorable = discard ? need < hr : need > hr;
            const uint16_t bit = favorable ? (1u << r) : 0;
            to.any.relax(from.any.cost + add, from.any.favorable | bit);
            if constexpr (mode != SuitMode::Standard) {
                // A triple run has one duplicate pair, a quadruple has two.
                const int add_pairs = runs / 2;
                for (int n = 0; n + add_pairs <= max_sets / 2; ++n) {
                    const auto prev = from.pairs[n];
                    to.pairs[n+add_pairs].relax(prev.cost + add, prev.favorable | bit);
                }
            }
            if (mode == SuitMode::WithPeikouAndPinfu && pungs == 0) {
                to.seq.relax(from.seq.cost + add, from.seq.favorable | bit);
            }
        };
        for (int sets = 0; sets <= max_sets; ++sets) {
            const int rem_sets = max_sets - sets;
            for (int carry = 0; carry <= std::min(sets, cr); ++carry) {
                const int max_pung = std::min(rem_sets, (cr - carry) / 3);
                for (int c1 = 0; c1 <= carry; ++c1) {
                    const int c2 = carry - c1;
                    const auto& base = cur[st_idx(c1, c2, sets)];
                    // A state with a pair can always drop it and stay within capacity.
                    if (base[0].any.cost == INF) continue;
                    for (int pg = 0; pg <= max_pung; ++pg) {
                        const int base_need = carry + 3 * pg;
                        const int s_lim = std::min({max_s, rem_sets - pg, cr - base_need});
                        for (int s = 0; s <= s_lim; ++s) {
                            const int need = base_need + s;
                            auto& next = nxt[st_idx(s, c1, sets + pg + s)];
                            advance(base[0], next[0], need, s, pg);
                            advance(base[1], next[1], need, s, pg);
                            if (need + 2 <= cr) advance(base[0], next[1], need + 2, s, pg);
                        }
                    }
                }
            }
        }
    }

    SuitResult result;
    for (int sets = 0; sets <= max_sets; ++sets) {
        for (int pair = 0; pair <= 1; ++pair) {
            const State& end = layer[1][st_idx(0, 0, sets)][pair];
            result.normal.entries[sets][pair] = end.any;
            if constexpr (mode != SuitMode::Standard) {
                for (int n = 0; n <= 2; ++n) result.pairs[n].entries[sets][pair] = end.pairs[n];
            }
            if constexpr (mode == SuitMode::WithPeikouAndPinfu) result.pinfu.entries[sets][pair] = end.seq;
        }
    }
    return result;
}

// VLM-RL. Retain the cheapest targets *and* all favorable single edits
// when joining disjoint sets of ranks. One pass serves all 34 possible draws.
using HandCost = EditCost<uint64_t>;
struct Paths {
    HandCost costs[5][2]{};
};

inline void join(Paths& dst, const Paths& left, const Paths& right, int sets) {
    for (int i = 0; i <= sets; ++i) for (int p = 0; p <= 1; ++p) {
        const auto a = left.costs[i][p];
        if (a.cost == INF) continue;
        for (int j = 0; j <= sets - i; ++j) for (int q = 0; q <= 1 - p; ++q) {
            const auto b = right.costs[j][q];
            dst.costs[i+j][p+q].relax(a.cost + b.cost, a.favorable | b.favorable);
        }
    }
}

// Each edge uses zero or more copies of 123/789 and optional terminal
// triplet or pair. A terminal in a fixed meld also consumes capacity.
struct Outside {
    Paths plain, runs;
};
Outside outside_paths(const int* hand, const int* cap, bool discard, int sets) {
    Outside paths{};
    paths.plain.costs[0][0].cost = 0;
    for (int wing = 0; wing < 6; ++wing) {
        const int dir = wing % 2 ? -1 : 1;
        const int f = 9 * (wing / 2) + (dir < 0 ? 8 : 0);
        Outside local{}, next{};
        for (int seq = 0; seq <= sets; ++seq) {
            if (seq > cap[f+dir] || seq > cap[f+2*dir]) break;
            for (int kind = 0; kind < 3; ++kind) {
                const int pung = kind == 1, pair = kind == 2;
                const int terminal = seq + 3 * pung + 2 * pair;
                if (terminal > cap[f] || seq + pung > sets) continue;
                int cost = 0;
                uint64_t mask = 0;
                for (int i = 0; i < 3; ++i) {
                    const int t = f + i * dir;
                    const int missing = (i ? seq : terminal) - hand[t];
                    cost += std::max(0, missing);
                    if (discard ? missing < 0 : missing > 0) mask |= uint64_t(1) << t;
                }
                (seq ? local.runs : local.plain).costs[seq+pung][pair].relax(cost, mask);
            }
        }
        join(next.plain, paths.plain, local.plain, sets);
        join(next.runs, paths.plain, local.runs, sets);
        join(next.runs, paths.runs, local.plain, sets);
        join(next.runs, paths.runs, local.runs, sets);
        paths = next;
    }
    return paths;
}

struct Peikou {
    Paths counts[3]{};
};
Peikou peikou_paths(const SuitResult* suits, int sets, bool sanma) {
    Peikou paths{};
    paths.counts[0].costs[0][0].cost = 0;
    for (int s = sanma ? 1 : 0; s < 3; ++s) {
        Peikou next{};
        for (int n = 0; n <= sets / 2; ++n) {
            Paths local{};
            for (int k = 2*n; k <= sets; ++k) for (int p = 0; p <= 1; ++p) {
                const auto a = suits[s].pairs[n].entries[k][p];
                local.costs[k][p].relax(a.cost, uint64_t(a.favorable) << (s*9));
            }
            for (int b = 0; b+n <= sets / 2; ++b)
                join(next.counts[b+n], paths.counts[b], local, sets);
        }
        paths = next;
    }
    return paths;
}

int gates_cost_suit(const int hand[9]) {
    constexpr int base[9] = {3, 1, 1, 1, 1, 1, 1, 1, 3};
    // The extra copy can use any rank with a surplus over the core.
    int missing = 0;
    bool extra = false;
    for (int r = 0; r < 9; ++r) {
        missing += std::max(base[r] - hand[r], 0);
        extra |= hand[r] > base[r];
    }
    return missing + !extra;
}

bool is_complete_sets(int c[9]) {
    for (int r = 0; r < 9; ++r) {
        int rem = c[r] % 3;
        if (rem == 0) continue;
        if (r > 6 || c[r + 1] < rem || c[r + 2] < rem) return false;
        c[r + 1] -= rem;
        c[r + 2] -= rem;
    }
    return true;
}

bool is_complete_suit(const int hand[9]) {
    int sum = 0;
    for (int r = 0; r < 9; ++r) sum += hand[r];
    const int rem = sum % 3;
    if (rem == 1) return false;
    int tmp[9];
    if (rem == 0) {
        std::memcpy(tmp, hand, sizeof(tmp));
        return is_complete_sets(tmp);
    }
    for (int p = 0; p < 9; ++p) {
        if (hand[p] < 2) continue;
        std::memcpy(tmp, hand, sizeof(tmp));
        tmp[p] -= 2;
        if (is_complete_sets(tmp)) return true;
    }
    return false;
}

uint64_t compute_wait_mask_capped(const int32_t hand34[34], const int32_t exposed34[34], bool is_3p) {
    uint64_t raw = compute_wait_mask(hand34, is_3p);
    if (!raw || !exposed34) return raw;
    uint64_t filtered = 0;
    for (int t = 0; t < 34; ++t) {
        if (((raw >> t) & 1ull) && (hand34[t] + exposed34[t] < 4)) {
            filtered |= (uint64_t(1) << t);
        }
    }
    return filtered;
}

}  // namespace

uint64_t compute_wait_mask(const int32_t hand34[34], bool is_3p) {
    int sizes[3] = {0, 0, 0};
    bool valid[3] = {false, false, false};
    for (int s = 0; s < 3; ++s) {
        for (int r = 0; r < 9; ++r) sizes[s] += hand34[9 * s + r];
        valid[s] = is_complete_suit(hand34 + 9 * s);
    }
    int honor_bad = 0, honor_pairs = 0, suit_heads = 0, pairs = 0, missing = 0, orphan_tiles = 0;
    for (int s = 0; s < 3; ++s) suit_heads += (sizes[s] % 3 == 2);
    for (int t = 0; t < 34; ++t) {
        pairs += (hand34[t] == 2);
        if (t >= 27) {
            honor_bad += (hand34[t] == 1 || hand34[t] == 4);
            honor_pairs += (hand34[t] == 2);
        }
        if (is_orphan(t)) {
            missing += (hand34[t] == 0);
            orphan_tiles += hand34[t];
        }
    }
    // One draw can repair at most one incomplete suit or honor.
    // Chiitoi and kokushi musou can still win with several incomplete suits.
    const int broken = honor_bad + !valid[0] + !valid[1] + !valid[2];
    const bool can_seven = pairs >= 6;
    const bool can_orphan = orphan_tiles == 13 && missing <= 1;
    if (broken > 1 && !can_seven && !can_orphan) return 0;

    uint64_t result = 0;
    for (int t = 0; t < 34; ++t) {
        if (is_3p && t >= 1 && t <= 7) continue;
        if (hand34[t] >= 4) continue;
        bool normal = false;
        if (t < 27) {
            const int s = t / 9;
            if (honor_bad == 0 && valid[(s + 1) % 3] && valid[(s + 2) % 3] && sizes[s] % 3 != 0 &&
                suit_heads - (sizes[s] % 3 == 2) + ((sizes[s] + 1) % 3 == 2) + honor_pairs == 1) {
                int tmp[9];
                std::memcpy(tmp, hand34 + 9 * s, sizeof(tmp));
                ++tmp[t % 9];
                normal = is_complete_suit(tmp);
            }
        } else {
            const int next = hand34[t] + 1;
            normal = valid[0] && valid[1] && valid[2] && next != 1 && next != 4 &&
                     honor_bad - (hand34[t] == 1 || hand34[t] == 4) == 0 &&
                     suit_heads + honor_pairs - (hand34[t] == 2) + (next == 2) == 1;
        }
        const bool seven = (pairs - (hand34[t] == 2) + (hand34[t] == 1) == 7);
        const bool orphan = is_orphan(t) && orphan_tiles + 1 == 14 && (missing - (hand34[t] == 0) == 0);
        if (normal || seven || orphan) result |= (uint64_t(1) << t);
    }
    return result;
}

PrivateDistanceResult compute_private_distances(
    const int32_t hand34[34],
    const uint16_t melds[4],
    int32_t meld_count,
    int32_t seat_wind,
    int32_t round_wind,
    bool is_3p,
    int32_t kita_count
) {
    if (meld_count < 0 || meld_count > 4) {
        throw std::invalid_argument("mikiri::riichi: meld_count out of range [0, 4]");
    }
    if (seat_wind < 0 || seat_wind > 3 || round_wind < 0 || round_wind > 3) {
        throw std::invalid_argument("mikiri::riichi: seat_wind or round_wind out of range [0, 3]");
    }
    int size = 0;
    for (int t = 0; t < 34; ++t) {
        if (hand34[t] < 0 || hand34[t] > 4) {
            throw std::invalid_argument("mikiri::riichi: hand34 count out of range [0, 4]");
        }
        size += hand34[t];
    }

    const int num_sets = 4 - meld_count;
    const int kind = (size % 3 == 2) ? 1 : 0;
    const std::array<int, 5> yakuhai_targets = {31, 32, 33, 27 + seat_wind, 27 + round_wind};

    // Parse declared melds.
    std::array<int, 4> low = {-1, -1, -1, -1};
    std::array<int, 4> pung_target = {-1, -1, -1, -1};
    std::array<bool, 4> pon_mask = {false, false, false, false};
    std::array<int, 4> pon_target = {-1, -1, -1, -1};
    std::array<int32_t, 34> exposed{};
    std::array<bool, 34> pung_tiles{};
    bool outside_allowed = true, tanyao_allowed = true, toitoi_allowed = true;
    bool yakuhai_held = false;
    std::array<bool, 3> flush_allowed = {true, true, true};
    std::array<bool, 3> pure_flush_allowed = {true, true, true};
    bool closed = true;
    bool chi_any = false;
    int kan_count = 0;
    int closed_kan_count = 0;

    for (int m = 0; m < meld_count; ++m) {
        if (melds[m] == 65535) continue;
        const int action = melds[m] & 127;
        const int target = (melds[m] >> 7) & 63;
        const int source = (melds[m] >> 13) & 3;
        if (target < 0 || target >= 34) {
            throw std::invalid_argument("mikiri::riichi: packed meld target out of range [0, 33]");
        }
        const int chi_pos = (action == 78 || action == 79) ? 0
                          : (action == 80 || action == 81) ? 1
                          : (action == 82 || action == 83) ? 2 : -1;
        const bool is_chi = chi_pos >= 0;
        const bool is_pon = (action == 75 || action == 76);
        const bool is_kan = (action >= 37 && action < 71) || action == 77;
        if (!is_chi && !is_pon && !is_kan) {
            throw std::invalid_argument("mikiri::riichi: unknown packed meld action");
        }
        const bool is_closed_kan = (action >= 37 && action < 71 && source == 0);
        const int base = is_chi ? (target - chi_pos) : target;
        if (is_chi) {
            if (base < 0 || base + 2 >= 27 || (base / 9) != ((base + 2) / 9)) {
                throw std::invalid_argument("mikiri::riichi: packed chi meld sequence out of suit bounds");
            }
            low[m] = base;
            chi_any = true;
            for (int r = 0; r < 3; ++r) ++exposed[base + r];
        } else {
            pung_target[m] = target;
            pung_tiles[target] = true;
            exposed[target] += 3 + (is_kan ? 1 : 0);
            if (is_pon) {
                pon_mask[m] = true;
                pon_target[m] = target;
            }
        }
        closed &= is_closed_kan;
        kan_count += is_kan ? 1 : 0;
        closed_kan_count += is_closed_kan ? 1 : 0;

        const bool edge = is_chi ? (base % 9 == 0 || base % 9 == 6) : is_orphan(base);
        outside_allowed &= edge;
        tanyao_allowed &= !edge;
        toitoi_allowed &= !is_chi;
        for (int s = 0; s < 3; ++s) {
            flush_allowed[s] = flush_allowed[s] && (base >= 27 || base / 9 == s);
            pure_flush_allowed[s] = pure_flush_allowed[s] && (base < 27 && base / 9 == s);
        }
        for (int tv : yakuhai_targets) yakuhai_held |= (!is_chi && target == tv);
    }
    std::array<int32_t, 34> owned = exposed;
    if (is_3p) {
        pure_flush_allowed[0] = false;
        owned[30] += std::max(kita_count, 0);
    }

    std::array<int, 34> capacity{};
    for (int t = 0; t < 34; ++t) {
        capacity[t] = (is_3p && t >= 1 && t <= 7) ? 0 : std::max(4 - owned[t], 0);
    }

    const bool discard = kind != 0;
    const bool peikou = closed && num_sets >= 2;
    std::array<SuitResult, 3> suits{};
    std::array<SuitRows, 3> tanyao{};

    // Base rows across all 4 groups (3 suits + honors).
    std::array<Rows, 4> base_norm{}, base_pinfu{};
    std::array<Rows, 3> base_tan{};
    std::array<int, 3> base_gates = {INF, INF, INF};

    auto manzu_pinfu = [](const int sh[9]) {
        Rows r = inf_rows();
        r.cost[0][0] = 0;
        r.cost[0][1] = std::min(std::max(2 - sh[0], 0), std::max(2 - sh[8], 0));
        return r;
    };

    for (int s = 0; s < 3; ++s) {
        const int* sh = hand34 + 9 * s;
        const int* cap = capacity.data() + 9 * s;
        if (is_3p && s == 0) {
            base_norm[s] = pung_dp(sh, cap, 9);
            base_tan[s] = inf_rows();
            base_tan[s].cost[0][0] = 0;
            base_pinfu[s] = meld_count == 0 ? manzu_pinfu(sh) : inf_rows();
            continue;
        }
        // Only closed kans can reduce suit capacity without opening the hand.
        // Standard and peikou share the same per-rank limits.
        if (meld_count == 0) {
            suits[s] = suit_dp<SuitMode::WithPeikouAndPinfu>(sh, cap, num_sets, discard);
        } else if (peikou) {
            suits[s] = suit_dp<SuitMode::WithPeikou>(sh, cap, num_sets, discard);
        } else {
            suits[s] = suit_dp<SuitMode::Standard>(sh, cap, num_sets, discard);
        }
        if (tanyao_allowed) {
            const bool blocked = std::any_of(cap, cap + 9, [](int c) { return c < 4; });
            int tcap[9]{};
            // Unrestricted tanyao DP permits all four pungs and the pair at one rank.
            for (int r = 1; r <= 7; ++r) tcap[r] = blocked ? cap[r] : 14;
            tanyao[s] = suit_dp<SuitMode::Standard>(sh, tcap, num_sets, discard).normal;
        }
        if (meld_count == 0) base_gates[s] = gates_cost_suit(sh);
        base_norm[s] = suits[s].normal.rows();
        base_tan[s] = tanyao[s].rows();
        base_pinfu[s] = suits[s].pinfu.rows();
    }
    base_norm[3] = pung_dp(hand34 + 27, capacity.data() + 27, 7);
    const Rows base_winds = pung_dp(hand34 + 27, capacity.data() + 27, 4);
    const Rows base_dragons = pung_dp(hand34 + 31, capacity.data() + 31, 3);

    auto make_pinfu_honors = [&](const int h7[7]) -> Rows {
        Rows r = inf_rows();
        r.cost[0][0] = 0;
        for (int w = 0; w < 4; ++w) {
            if (w != seat_wind && w != round_wind) {
                r.cost[0][1] = std::min(r.cost[0][1], std::max(2 - h7[w], 0));
            }
        }
        return r;
    };
    base_pinfu[3] = make_pinfu_honors(hand34 + 27);

    const auto norm_comps = complements(base_norm);
    const auto pinfu_comps = complements(base_pinfu);
    const std::array<Rows, 3> suited_comp = {
        combine(base_norm[1], base_norm[2]),
        combine(base_norm[0], base_norm[2]),
        combine(base_norm[0], base_norm[1]),
    };
    const Rows suited_all_base = combine(base_norm[0], suited_comp[0]);
    const std::array<Rows, 3> tan_comp = {
        combine(base_tan[1], base_tan[2]),
        combine(base_tan[0], base_tan[2]),
        combine(base_tan[0], base_tan[1]),
    };
    const Rows pinfu_suited_all = combine(combine(base_pinfu[0], base_pinfu[1]), base_pinfu[2]);
    const std::array<Rows, 3> suited_wind_comp = {
        combine(suited_comp[0], base_winds),
        combine(suited_comp[1], base_winds),
        combine(suited_comp[2], base_winds),
    };

    const Outside edges = outside_allowed
        ? outside_paths(hand34, capacity.data(), discard, num_sets) : Outside{};
    const Peikou duplicates = peikou ? peikou_paths(suits.data(), num_sets, is_3p) : Peikou{};
    bool fixed_honor = false, fixed_suit = false;
    for (int t = 0; t < 34; ++t) {
        if (t >= 27) fixed_honor |= exposed[t] != 0;
        else fixed_suit |= exposed[t] != 0;
    }

    // Precompute base yakuhai honor rows (for suited edits).
    auto compute_yakuhai_honors = [&](const int h7[7], int& out_missing) -> Rows {
        if (yakuhai_held) {
            out_missing = 0;
            return pung_dp(h7, capacity.data() + 27, 7);
        }
        int best_t = yakuhai_targets[0];
        for (int tv : yakuhai_targets) {
            if (h7[tv - 27] > h7[best_t - 27]) best_t = tv;
        }
        const int idx = best_t - 27;
        out_missing = std::max(3 - h7[idx], 0);
        int rh[7], rc[7];
        for (int r = 0; r < 7; ++r) {
            rh[r] = h7[r];
            rc[r] = capacity[27 + r];
        }
        rh[idx] = std::max(rh[idx] - 3, 0);
        rc[idx] = std::max(rc[idx] - 3, 0);
        return pung_dp(rh, rc, 7);
    };
    int base_yaku_missing = 0;
    const Rows base_yaku_honors = compute_yakuhai_honors(hand34 + 27, base_yaku_missing);
    const std::array<Rows, 3> yaku_comp = {
        combine(suited_comp[0], base_yaku_honors),
        combine(suited_comp[1], base_yaku_honors),
        combine(suited_comp[2], base_yaku_honors),
    };
    const int free_y = yakuhai_held ? num_sets : std::max(num_sets - 1, 0);

    // Precompute the 19 capacity-exact forced routes (0..6 sanshoku_doujun, 7..15 sanshoku_doukou, 16..18 ittsu).
    std::array<EditCost<uint64_t>, 3> routes{};
    // All routes start with the same pair choices.
    // Each route updates only the tiles in its three disjoint groups.
    PairTail initial;
    for (int t = 0; t < 34; ++t) initial.reserve(t, hand34[t], capacity[t], 0, discard);
    for (int r = 0; r < 19; ++r) {
        const bool triple = r >= 7 && r < 16;
        const auto& declared = triple ? pung_target : low;
        int pending[3], n_pending = 0;
        for (int block = 0; block < 3; ++block) {
            const int start = (r < 7) ? (9 * block + r)
                            : triple ? (9 * block + r - 7)
                                     : (9 * (r - 16) + 3 * block);
            if (std::find(declared.begin(), declared.end(), start) == declared.end()) {
                pending[n_pending++] = start;
            }
        }
        const int free_sets = num_sets - n_pending;
        if (free_sets < 0 || free_sets > 1) continue;

        PairTail base = initial;
        int rem_hand[34], rem_cap[34];
        std::memcpy(rem_hand, hand34, sizeof(rem_hand));
        std::memcpy(rem_cap, capacity.data(), sizeof(rem_cap));
        bool valid = true;
        const int count = triple ? 3 : 1;
        const int len = triple ? 1 : 3;
        for (int i = 0; i < n_pending && valid; ++i) {
            for (int t = pending[i]; t < pending[i] + len; ++t) {
                if (count > capacity[t]) {
                    valid = false;
                    break;
                }
                base.reserve(t, hand34[t], capacity[t], count, discard);
                rem_hand[t] = std::max(hand34[t] - count, 0);
                rem_cap[t] -= count;
            }
        }
        if (!valid) continue;
        const int family = (r < 7) ? 10 : (r < 16) ? 11 : 9;
        auto& best = routes[family - 9];
        if (free_sets == 0) {
            base.finish(best, discard);
            continue;
        }
        // Reserving a meld cannot reduce the minimum pair cost.
        // Keep ties since their favorable tiles can differ.
        const int pair_floor = base.pairs[0] ? 0 : base.pairs[1] ? 1 : 2;
        const int lower_bound = base.missing + pair_floor;
        if (lower_bound > best.cost) continue;
        for (int t = 0; t < 34; ++t) {
            if (rem_cap[t] >= 3 && lower_bound + std::max(3 - rem_hand[t], 0) <= best.cost) {
                PairTail pung = base;
                pung.reserve(t, rem_hand[t], rem_cap[t], 3, discard);
                pung.finish(best, discard);
            }
            if (t < 27 && t % 9 < 7 && rem_cap[t] && rem_cap[t + 1] && rem_cap[t + 2]) {
                const int miss = (rem_hand[t] == 0) + (rem_hand[t + 1] == 0) + (rem_hand[t + 2] == 0);
                if (lower_bound + miss > best.cost) continue;
                PairTail run = base;
                for (int u = t; u < t + 3; ++u) run.reserve(u, rem_hand[u], rem_cap[u], 1, discard);
                run.finish(best, discard);
            }
        }
    }

    // Whole-hand masks and meld eligibility flags for yakuman & shousangen.
    bool mask_term[34], mask_non_drg[34], mask_non_wind[34];
    for (int t = 0; t < 34; ++t) {
        mask_term[t] = is_terminal(t);
        mask_non_drg[t] = (t < 31);
        mask_non_wind[t] = (t < 27 || t >= 31);
    }
    int dragon_pungs = 0, wind_pungs = 0;
    for (int t = 27; t < 34; ++t) {
        if (t < 31) wind_pungs += pung_tiles[t] ? 1 : 0;
        else dragon_pungs += pung_tiles[t] ? 1 : 0;
    }
    bool honors_only_melds = true, term_melds_ok = !chi_any, green_melds_ok = true;
    for (int t = 0; t < 34; ++t) {
        if (exposed[t] > 0) {
            if (t < 27) honors_only_melds = false;
            if (!is_terminal(t)) term_melds_ok = false;
            if (!is_green(t)) green_melds_ok = false;
        }
    }
    auto green_cost = [&](const int h[34]) {
        constexpr int GREEN_TILES[6] = {19, 20, 21, 23, 25, 32};
        int best = INF;
        int gh[6], gc[6];
        for (int i = 0; i < 6; ++i) {
            gh[i] = h[GREEN_TILES[i]];
            gc[i] = capacity[GREEN_TILES[i]];
        }
        for (int r = 0; r <= num_sets; ++r) {
            if (r > gc[0] || r > gc[1] || r > gc[2]) break;
            const int miss = std::max(r - gh[0], 0) + std::max(r - gh[1], 0) + std::max(r - gh[2], 0);
            int rgh[6], rgc[6];
            for (int i = 0; i < 6; ++i) {
                const int use = (i < 3) ? r : 0;
                rgh[i] = std::max(gh[i] - use, 0);
                rgc[i] = gc[i] - use;
            }
            const int rem = PungCounts(rgh, rgc, 6).with_pair(num_sets - r);
            best = std::min(best, miss + rem);
        }
        return best;
    };
    const int base_green = green_melds_ok ? green_cost(hand34) : INF;
    const int base_terminal = term_melds_ok
        ? PungCounts(hand34, capacity.data(), 34, mask_term).with_pair(num_sets) : INF;

    auto pair_cost_over = [&](const int h[34], const bool mask[34]) -> int {
        int best = -1;
        for (int t = 0; t < 34; ++t) {
            if (mask[t] && capacity[t] >= 2) {
                best = std::max(best, std::min(h[t], 2));
            }
        }
        return best >= 0 ? (2 - best) : INF;
    };

    // An edit changes at most one threshold count per eligible group.
    int distinct = 0, pairs = 0, orphan_types = 0, orphan_pairs = 0;
    bool all_orphans_available = true, orphan_pair_possible = false;
    // Count ranks with room for a kan and at least k copies in hand (k = 0..4).
    std::array<int, 5> quad_counts{};
    for (int t = 0; t < 34; ++t) {
        if (meld_count == 0) {
            distinct += hand34[t] >= 1;
            pairs += hand34[t] >= 2;
            if (is_orphan(t)) {
                all_orphans_available &= capacity[t] >= 1;
                orphan_pair_possible |= capacity[t] >= 2;
                orphan_types += hand34[t] >= 1;
                orphan_pairs += hand34[t] >= 2;
            }
        }
        if (capacity[t] == 4) {
            for (int k = 0; k <= hand34[t]; ++k) ++quad_counts[k];
        }
    }

    // Evaluate all families for one hand (delta == 0 -> seat, or single-tile edit at `tile`).
    auto eval_lane = [&](int tile, int delta) -> std::array<int, NUM_DISTANCE_FAMILIES> {
        std::array<int, NUM_DISTANCE_FAMILIES> out{};
        out.fill(INF);

        int h[34];
        std::memcpy(h, hand34, sizeof(h));
        if (delta != 0) h[tile] += delta;
        const int g = (delta == 0) ? 3 : group_of(tile);

        const int threshold = std::max(h[tile], hand34[tile]);
        const int distinct_delta = threshold == 1 ? delta : 0;
        const int pair_delta = threshold == 2 ? delta : 0;
        const int rank = tile % 9;
        const bool manzu = is_3p && g == 0;
        const Rows local_norm = g < 3
            ? (manzu ? pung_dp(h, capacity.data(), 9) : suits[g].normal.rows(rank, delta))
            : (delta == 0 ? base_norm[3] : pung_dp(h + 27, capacity.data() + 27, 7));
        const Rows local_winds = (delta == 0 || g < 3 || tile >= 31)
            ? base_winds
            : pung_dp(h + 27, capacity.data() + 27, 4);
        const Rows local_dragons = (delta == 0 || tile < 31)
            ? base_dragons
            : pung_dp(h + 31, capacity.data() + 31, 3);

        // 0. Standard
        out[0] = complete(local_norm, norm_comps[g], num_sets);

        // 1. Chiitoi
        if (meld_count == 0) {
            out[1] = 7 - (pairs + pair_delta) + std::max(7 - (distinct + distinct_delta), 0);
        }

        // 2. Tanyao
        if (tanyao_allowed) {
            if (g < 3) {
                const Rows local_tan = manzu ? base_tan[0] : tanyao[g].rows(rank, delta);
                out[2] = complete(local_tan, tan_comp[g], num_sets);
            } else {
                out[2] = complete(base_tan[0], tan_comp[0], num_sets);
            }
        }

        // 3. Yakuhai
        if (yakuhai_held || num_sets > 0) {
            if (g < 3) {
                out[3] = std::min(base_yaku_missing + complete(local_norm, yaku_comp[g], free_y), INF);
            } else {
                int y_miss = 0;
                const Rows y_hon = (delta == 0) ? base_yaku_honors : compute_yakuhai_honors(h + 27, y_miss);
                if (delta == 0) y_miss = base_yaku_missing;
                out[3] = std::min(y_miss + complete(suited_all_base, y_hon, free_y), INF);
            }
        }

        // 4. Pinfu
        if (meld_count == 0) {
            if (g < 3) {
                const Rows local_pf = manzu ? manzu_pinfu(h) : suits[g].pinfu.rows(rank, delta);
                out[4] = complete(local_pf, pinfu_comps[g], 4);
            } else {
                const Rows pf_h = (delta == 0) ? base_pinfu[3] : make_pinfu_honors(h + 27);
                out[4] = std::min(pinfu_suited_all.cost[4][1], pinfu_suited_all.cost[4][0] + pf_h.cost[0][1]);
            }
        }

        // 5. Honitsu & 6. Chinitsu
        {
            const Rows& hon_r = (g == 3) ? local_norm : base_norm[3];
            for (int s = 0; s < 3; ++s) {
                const Rows& sr = (g == s) ? local_norm : base_norm[s];
                if (flush_allowed[s]) out[5] = std::min(out[5], complete(sr, hon_r, num_sets));
                if (pure_flush_allowed[s]) out[6] = std::min(out[6], sr.cost[num_sets][1]);
            }
        }

        // Shared capacity-exact all-pung + pair cost (used by toitoi, sanankou, suuankou).
        const PungCounts pungs(h, capacity.data(), 34);
        const int pure_cost = pungs.with_pair(num_sets);

        // 7. Toitoi
        if (toitoi_allowed) out[7] = pure_cost;

        // All suited edits come from the masks on tied optimal targets.
        // Honors can supply only triplets and the pair.
        const Rows& honor_rows = g == 3 ? local_norm : base_norm[3];
        for (int k = 0; k <= num_sets; ++k) for (int p = 0; p <= 1; ++p) {
            const int honors = honor_rows.cost[num_sets-k][1-p];
            if (honors >= INF) continue;
            auto finish = [&](const Paths& paths) {
                return std::min(INF, honors + paths.costs[k][p].edited(tile, g < 3 ? delta : 0));
            };
            if (outside_allowed) {
                // Suited middle tiles (4..6) cannot belong to either wing.
                const int change = g < 3 && (rank < 3 || rank > 5) ? delta : 0;
                const int plain = honors + edges.plain.costs[k][p].edited(tile, change);
                const int runs = honors + edges.runs.costs[k][p].edited(tile, change);
                // Historical parent also permits all honors.
                out[8] = std::min(out[8], std::min(plain, runs));
                const int detail = (fixed_honor || num_sets > k || !p) ? 16 : 17;
                out[detail] = std::min(out[detail], chi_any ? std::min(plain, runs) : runs);
                if (!chi_any && (fixed_suit || k || p)) out[18] = std::min(out[18], plain);
            }
            if (peikou && k >= 2) {
                out[19] = std::min(out[19], finish(duplicates.counts[1]));
                if (k == 4) out[20] = std::min(out[20], finish(duplicates.counts[2]));
            }
        }
        out[12] = std::min(out[19], out[20]);

        // 9. Ittsu, 10. Sanshoku doujun, 11. Sanshoku doukou
        for (int i = 0; i < 3; ++i) out[9 + i] = routes[i].edited(tile, delta);

        // 13. Sanankou
        {
            int best_sa = INF;
            if (num_sets + closed_kan_count >= 3) best_sa = std::min(best_sa, pure_cost);
            if (closed && num_sets >= 1 && (num_sets - 1 + closed_kan_count) >= 3) {
                const int k_rem = num_sets - 1;
                for (int s = (is_3p ? 1 : 0); s < 3; ++s) {
                    for (int start = 0; start < 7; ++start) {
                        const int t0 = 9 * s + start;
                        if (capacity[t0] < 1 || capacity[t0 + 1] < 1 || capacity[t0 + 2] < 1) continue;
                        const int miss = (h[t0] == 0 ? 1 : 0) + (h[t0 + 1] == 0 ? 1 : 0) + (h[t0 + 2] == 0 ? 1 : 0);
                        // In a closed hand, each available suited rank has capacity 4.
                        // Reserving one copy still leaves room for a pung.
                        PungCounts rem = pungs;
                        for (int off = 0; off < 3; ++off) {
                            const int copies = h[t0 + off];
                            rem.c1 -= (copies == 1);
                            rem.c2 -= (copies == 2);
                            rem.c3 -= (copies == 3);
                        }
                        const int rem_cost = rem.with_pair(k_rem);
                        best_sa = std::min(best_sa, std::min(miss + rem_cost, INF));
                    }
                }
            }
            out[13] = best_sa;
        }

        // 14. Shousangen
        {
            const int free_s = num_sets - (2 - dragon_pungs);
            if (dragon_pungs <= 2 && free_s >= 0) {
                int pn[3], prn[3], sum_pn = 0;
                for (int d = 0; d < 3; ++d) {
                    const int dt = 31 + d;
                    pn[d] = pung_tiles[dt] ? 0 : std::max(3 - h[dt], 0);
                    prn[d] = pung_tiles[dt] ? INF : std::max(2 - h[dt], 0);
                    sum_pn += pn[d];
                }
                int d_cost = INF;
                for (int d = 0; d < 3; ++d) d_cost = std::min(d_cost, sum_pn - pn[d] + prn[d]);
                int r_cost = INF;
                for (int take = 0; take <= free_s; ++take) {
                    const int c = (g < 3)
                        ? (local_norm.cost[take][0] + suited_wind_comp[g].cost[free_s - take][0])
                        : (suited_all_base.cost[take][0] + local_winds.cost[free_s - take][0]);
                    r_cost = std::min(r_cost, c);
                }
                out[14] = std::min(d_cost + r_cost, INF);
            }
        }

        // 15. Unified Yakuman (minimum over all 9 structural yakuman).
        {
            int yk = INF;

            // 15.1 Kokushi musou (respecting owned-copy capacity such as Sanma kita)
            if (meld_count == 0 && all_orphans_available && orphan_pair_possible) {
                const int types = orphan_types + (is_orphan(tile) ? distinct_delta : 0);
                const int heads = orphan_pairs + (is_orphan(tile) ? pair_delta : 0);
                yk = std::min(yk, 14 - types - (heads > 0));
            }

            // 15.2 Suuankou
            if (closed) yk = std::min(yk, pure_cost);

            // 15.3 Daisangen
            {
                const int free_d = num_sets - (3 - dragon_pungs);
                if (free_d == 0 || free_d == 1) {
                    int drg_miss = 0;
                    for (int d = 0; d < 3; ++d) {
                        if (!pung_tiles[31 + d]) drg_miss += std::max(3 - h[31 + d], 0);
                    }
                    if (free_d == 0) {
                        out[21] = drg_miss + pair_cost_over(h, mask_non_drg);
                    } else {
                        const int rest1 = (g < 3)
                            ? complete(local_norm, suited_wind_comp[g], 1)
                            : complete(suited_all_base, local_winds, 1);
                        out[21] = drg_miss + rest1;
                    }
                }
            }

            // 15.4 Suushiihou (daisuushii & shousuushii)
            {
                int wpn[4], wprn[4], sum_wpn = 0;
                for (int w = 0; w < 4; ++w) {
                    const int wt = 27 + w;
                    wpn[w] = pung_tiles[wt] ? 0 : std::max(3 - h[wt], 0);
                    wprn[w] = pung_tiles[wt] ? INF : std::max(2 - h[wt], 0);
                    sum_wpn += wpn[w];
                }
                if (num_sets - (4 - wind_pungs) == 0) {
                    out[23] = sum_wpn + pair_cost_over(h, mask_non_wind);
                }
                const int free_sw = num_sets - (3 - wind_pungs);
                if (wind_pungs <= 3 && (free_sw == 0 || free_sw == 1)) {
                    int small_w = INF;
                    for (int w = 0; w < 4; ++w) small_w = std::min(small_w, sum_wpn - wpn[w] + wprn[w]);
                    if (free_sw == 0) {
                        out[22] = small_w;
                    } else {
                        int non_w_1 = local_dragons.cost[1][0];
                        for (int s = 0; s < 3; ++s) {
                            non_w_1 = std::min(non_w_1, (g == s ? local_norm : base_norm[s]).cost[1][0]);
                        }
                        out[22] = small_w + non_w_1;
                    }
                }
            }

            yk = std::min({yk, out[21], out[22], out[23]});

            // 15.5 Tsuuiisou (standard + 7 honor pairs)
            if (honors_only_melds) {
                const Rows& honors = g == 3 ? local_norm : base_norm[3];
                yk = std::min(yk, honors.cost[num_sets][1]);
                if (meld_count == 0) {
                    int h7p = 0;
                    for (int t = 27; t < 34; ++t) h7p += std::max(2 - h[t], 0);
                    yk = std::min(yk, h7p);
                }
            }

            // 15.6 Chinroutou
            if (term_melds_ok) {
                const int terminals = delta != 0 && is_terminal(tile)
                    ? PungCounts(h, capacity.data(), 34, mask_term).with_pair(num_sets) : base_terminal;
                yk = std::min(yk, terminals);
            }

            // 15.7 Ryuuiisou
            if (green_melds_ok) {
                const int green = delta != 0 && is_green(tile) ? green_cost(h) : base_green;
                yk = std::min(yk, green);
            }

            // 15.8 Chuuren poutou
            if (meld_count == 0) {
                for (int s = (is_3p ? 1 : 0); s < 3; ++s) {
                    const int gc = (delta != 0 && g == s) ? gates_cost_suit(h + 9 * s) : base_gates[s];
                    yk = std::min(yk, gc);
                }
            }

            // 15.9 Suukantsu (no chi)
            if (!chi_any && quad_counts[0] > num_sets) {
                int kakan_miss = 0;
                for (int m = 0; m < meld_count; ++m) {
                    if (pon_mask[m]) kakan_miss += std::max(1 - h[pon_target[m]], 0);
                }
                auto counts = quad_counts;
                if (delta != 0 && capacity[tile] == 4) counts[threshold] += delta;
                int saved = (counts[1] > num_sets) + (counts[2] > num_sets);
                for (int k = 1; k <= 4; ++k) saved += std::min(counts[k], num_sets);
                yk = std::min(yk, kakan_miss + 4 * num_sets + 2 - saved);
            }

            out[15] = std::min(yk, INF);
        }

        for (int& v : out) v = std::min(v, INF);
        return out;
    };

    auto encode_cat = [&](int f, int v) -> int8_t {
        if (v >= INF) return DISTANCE_UNREACHABLE;
        if (f >= LEGACY_FAMILIES) return static_cast<int8_t>(v);
        return static_cast<int8_t>(kind * 9 + std::min(v, 8));
    };

    PrivateDistanceResult out{};
    const auto seat_raw = eval_lane(0, 0);
    for (int f = 0; f < NUM_DISTANCE_FAMILIES; ++f) {
        out.seat_yaku[f] = encode_cat(f, seat_raw[f]);
    }

    const int delta = kind ? -1 : 1;
    for (int t = 0; t < 34; ++t) {
        if (is_3p && t >= 1 && t <= 7) {
            out.tile_struct[t].fill(-1);
            continue;
        }
        const bool possible = kind ? (hand34[t] > 0) : (hand34[t] + owned[t] < 4);
        if (!possible) {
            out.tile_struct[t].fill(-1);
            continue;
        }
        const auto tile_raw = eval_lane(t, delta);
        for (int f = 0; f < NUM_DISTANCE_FAMILIES; ++f) {
            out.tile_struct[t][f] = encode_cat(f, tile_raw[f]);
        }
    }

    out.waits_current = compute_wait_mask_capped(hand34, owned.data(), is_3p);
    for (int t = 0; t < 34; ++t) {
        if (hand34[t] > 0 && !(is_3p && t >= 1 && t <= 7)) {
            int cand[34];
            std::memcpy(cand, hand34, sizeof(cand));
            --cand[t];
            out.waits_after_discard[t] = compute_wait_mask_capped(cand, owned.data(), is_3p);
        } else {
            out.waits_after_discard[t] = out.waits_current;
        }
    }
    return out;
}

}  // namespace mikiri::riichi
