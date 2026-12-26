// WT visible-hand kernels. The test backend runs the same integer arithmetic
// on the host. No scores, opponents' hands or wall samples are inputs.
#ifndef __CUDACC_RTC__
#include "mikiri/riichi/dp_distance.hpp"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#endif

namespace wt {
using Bits = unsigned long long;
constexpr int INF = 99;
constexpr Bits one = 1;
constexpr Bits all = (one << 34) - 1;
constexpr Bits orphans = (one << 0) | (one << 8) | (one << 9) | (one << 17)
                       | (one << 18) | (one << 26) | (127ull << 27);
struct Hand {
    int h[34], fixed[34], seat, round, simple, chi, size, nm, meld[4], double_yakuman;
};
static_assert(sizeof(Hand) == 79 * sizeof(int));

// High bits = missing tiles. Low bits = union of improvements among tied paths.
inline int cost(Bits x) { return int(x >> 34); }
inline Bits route(int n, Bits m = 0) { return (Bits(n) << 34) | m; }
constexpr Bits empty = Bits(INF) << 34;
inline Bits best(Bits a, Bits b) {
    return cost(a) == cost(b) ? a | b : (a < b ? a : b);
}
inline Bits combine(Bits a, Bits b) {
    return route(cost(a) + cost(b), (a | b) & all);
}
enum Family {Shape, Simple, Value, Pungs, Free, Families};
using Blocks = Bits[4][10][Families];
constexpr int cols = 22;
inline bool valuable(const Hand& h, int f) {
    return f >= 31 || f == 27 + h.seat || f == 27 + h.round;
}

// Each tile gets four bits, one for each required physical copy. A
// subtraction with saturation becomes one AND-NOT followed by popcount.
// During reduction only, the cost is above 36 local bits (9 x 4).
inline Bits tied(Bits a, Bits b) {
    return (a >> 36) == (b >> 36) ? a | b : (a < b ? a : b);
}
inline int copies(Bits x) {
#ifdef __CUDACC_RTC__
    return __popcll(x);
#else
    return __builtin_popcountll(x);
#endif
}
inline void local(const Hand& h, int g, int i, const int* offsets, const Bits* goals,
                  Bits* out, int lane, int stride) {
    if (i > 2 * (h.size / 3) + 1) return;
    const int index = (g == 3 ? 10 : 0) + i;
    constexpr Bits absent = Bits(INF) << 36;
    Bits x[Families] = {absent, absent, absent, absent, absent};
    Bits have = 0, banned = 0, dragons = 0;
    bool has_value = g != 3;
    for (int j = 0; j < (g == 3 ? 7 : 9); ++j) {
        int f = 9 * g + j, shift = 4 * j;
        have |= ((one << h.h[f]) - 1) << shift;
        banned |= (16 - (one << (4 - h.fixed[f]))) << shift;
        if (valuable(h, f)) {
            has_value |= h.fixed[f] >= 3;
            dragons |= one << (shift + 2);
        }
    }
    for (int k = offsets[index] + lane; k < offsets[index + 1]; k += stride) {
        Bits code = goals[k], missing = code & ((one << 36) - 1) & ~have;
        Bits v = (Bits(copies(missing)) << 36) | missing;
        x[Shape] = tied(x[Shape], v);
        if (code & banned) continue;
        x[Free] = tied(x[Free], v);
        if (has_value || (code & dragons)) x[Value] = tied(x[Value], v);
        if (code & (one << 36)) x[Simple] = tied(x[Simple], v);
        if (code & (one << 37)) x[Pungs] = tied(x[Pungs], v);
    }
    for (int j = 0; j < Families; ++j) {
#ifdef __CUDACC_RTC__
        for (int step = 16; step; step /= 2)
            x[j] = tied(x[j], __shfl_down_sync(0xffffffff, x[j], step));
#endif
        if (!lane) {
            Bits mask = 0;
            for (int t = 0; t < 9; ++t)
                if ((x[j] >> (4 * t)) & 15) mask |= one << (g*9+t);
            out[j] = route(int(x[j] >> 36), mask);
        }
    }
}

inline Bits merge(const Blocks& b, int n, int f) {
    Bits left[10], right[10];
    for (int i = 0; i <= n; ++i) {
        left[i] = right[i] = empty;
        for (int j = 0; j <= i; j += i % 2 ? 1 : 2) {
            left[i] = best(left[i], combine(b[0][j][f], b[1][i-j][f]));
            right[i] = best(right[i], combine(b[2][j][f], b[3][i-j][f]));
        }
    }
    Bits r = empty;
    for (int i = 0; i <= n; ++i) r = best(r, combine(left[i], right[n-i]));
    return r;
}
inline Bits pairs(const int* h, Bits candidates, int k) {
    int singles = 0;
    Bits a = 0, b = 0;
    for (int t = 0; t < 34; ++t) if ((candidates >> t) & 1) {
        if (h[t] >= 2) --k;
        else if (h[t]) { ++singles; a |= one << t; }
        else b |= one << t;
    }
    if (k <= 0) return 0;
    return k <= singles ? route(k, a) : route(2 * k - singles, a | b);
}

inline void finish(const Hand& h, const Blocks& b, Bits* out) {
    const int n = 2 * (h.size / 3) + 1;
    Bits fixed = 0, missing = 0;
    bool duplicate = false;
    int distinct = 0;
    for (int i = 0; i < 34; ++i) {
        if (h.fixed[i]) fixed |= one << i;
        if ((orphans >> i) & 1) {
            if (!h.h[i]) missing |= one << i;
            else ++distinct;
            duplicate |= h.h[i] >= 2;
        }
    }
    out[0] = merge(b, n, Shape);
    out[2] = merge(b, n, Simple);
    out[3] = merge(b, n, Value);
    out[4] = h.chi ? empty : merge(b, n, Pungs);
    out[5] = out[6] = empty;
    if (h.size == 13) {
        out[2] = best(out[2], pairs(h.h, all ^ orphans, 7));
        out[5] = pairs(h.h, all, 7);
        out[6] = route(14 - distinct - duplicate, duplicate ? missing : orphans);
    }
    if (!h.simple || (fixed & orphans)) out[2] = empty;
    out[1] = best(out[0], best(out[5], out[6]));
    const Bits honors = 127ull << 27;
    for (int g = 0; g < 3; ++g) {
        const Bits suit = 511ull << (9 * g);
        Bits mixed = empty, pure = empty, mp = empty, pp = empty, mv = empty;
        if (!(fixed & ~(honors | suit))) {
            if (!(fixed & honors)) pure = b[g][n][Free];
            for (int i = 0; i <= n; ++i) {
                if ((!i && !(fixed & suit)) || (i == n && !(fixed & honors))) continue;
                mixed = best(mixed, combine(b[g][i][Free], b[3][n-i][Free]));
                mv = best(mv, combine(b[g][i][Free], b[3][n-i][Value]));
            }
            if (h.size == 13) {
                pp = pairs(h.h, suit, 7);
                for (int i = 1; i < 7; ++i)
                    mp = best(mp, combine(pairs(h.h, suit, i), pairs(h.h, honors, 7-i)));
            }
        }
        out[7 + 2*g] = best(mixed, mp);
        out[8 + 2*g] = best(pure, pp);
        out[13 + 3*g] = mp;
        out[14 + 3*g] = pp;
        out[15 + 3*g] = mv;
    }
}

inline void extra(const Hand& h, int8_t* out) {
    uint16_t m[4];
    for (int i = 0; i < 4; ++i) m[i] = h.meld[i];
    auto r = mikiri::riichi::compute_private_distances(h.h, m, h.nm, h.seat, h.round);
    for (int t = 0; t < 35; ++t)
        for (int j = 0; j < 16; ++j)
            out[16*t+j] = t == 34 ? r.seat_yaku[j] : r.tile_struct[t][j];
}

inline bool can_call(const Hand& h, int face, int pos) {
    int a[34];
    for (int i = 0; i < 34; ++i) a[i] = h.h[i];
    int other = face;
    if (pos == -1) {
        if ((a[face] -= 2) < 0) return false;
    } else {
        int start = face - pos;
        if (face >= 27 || start < 0 || start / 9 != (start + 2) / 9) return false;
        for (int i = start; i < start + 3; ++i)
            if (i != face && --a[i] < 0) return false;
        if (!pos && face % 9 <= 5) other += 3;
        if (pos == 2 && face % 9 >= 3) other -= 3;
    }
    for (int i = 0; i < 34; ++i) if (a[i] && i != face && i != other) {
        --a[i];
        if (mikiri::riichi::compute_wait_mask(a)) return true;
        ++a[i];
    }
    return false;
}
#include "wt_preview.hpp"

// One row per possible draw. For each cut store structural, ron and tsumo
// masks independently. The visible river and unread wall counts belong to
// the decision, so they are applied separately after the structural kernel.
constexpr int future_cols = 105;
inline void future(const Hand& h, Bits status, int draw, Bits* row) {
    if (cost(status) > 2 || (cost(status) == 2 && !(status & (one << draw)))) return;
    if (cost(status) == 1 && (status & (one << draw)))
        preview(h, h.h, draw, row + 103);
    if (cost(status) == 2) {
        if (can_call(h, draw, -1)) row[34] = 1;
        else if (can_call(h, draw, 0) || can_call(h, draw, 1) || can_call(h, draw, 2)) row[34] = 2;
    }
    if (h.h[draw] == 4) return;
    int a[34];
    for (int i = 0; i < 34; ++i) a[i] = h.h[i];
    ++a[draw];
    for (int i = 0; i < 34; ++i) if (a[i] && i != draw) {
        --a[i];
        row[i] = mikiri::riichi::compute_wait_mask(a);
        // Closed hands and an exposed yakuhai already have a path to yaku.
        if (row[i] && h.nm) {
            for (int w = 0; w < 34; ++w) if ((row[i] >> w) & 1) {
                if (a[w] + h.fixed[w] >= 4) continue;
                Bits scores[2] = {};
                preview(h, a, w, scores);
                if (scores[0] >> 58) row[i+35] |= one << w;
                if (scores[1] >> 58) row[i+69] |= one << w;
            }
        }
        ++a[i];
    }
}
} // namespace wt

using namespace wt;
#ifdef __CUDACC_RTC__
extern "C" __global__ void wt_local(const Hand* h, const int* offsets, const Bits* goals, Blocks* b) {
    int i = blockIdx.x / 40, g = blockIdx.x / 10 % 4, j = blockIdx.x % 10;
    local(h[i], g, j, offsets, goals, b[i][g][j], threadIdx.x, blockDim.x);
}
extern "C" __global__ void wt_finish(const Hand* h, const Blocks* b, Bits* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) finish(h[i], b[i], out + i * cols);
}
extern "C" __global__ void wt_extra(const Hand* h, int8_t* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) extra(h[i], out + i * 560);
}
extern "C" __global__ void wt_future(const Hand* h, const Bits* results, Bits* out) {
    int i = blockIdx.x;
    for (int j = threadIdx.x; j < 34; j += blockDim.x)
        future(h[i], results[i * cols + 1], j, out + (i * 34 + j) * future_cols);
}
#else
extern "C" int wt_batch(const Hand* h, const int* offsets, const Bits* goals, Bits* out,
                         Bits* draws, int8_t* more, int n, int total) {
    try {
        // A discard only changes one suit. The serial validation path reuses
        // the other blocks within the batch, with no cross-run global state.
        std::unordered_map<Bits, std::array<Bits, 10*Families>> memo;
        for (int i = 0; i < total; ++i) {
            extra(h[i], more + i * 560);
            if (i >= n) continue;
            Blocks b;
            for (int g = 0; g < 4; ++g) {
                Bits key = (g << 3) | (h[i].size / 3);
                if (g == 3) key = (key << 4) | (h[i].seat << 2) | h[i].round;
                for (int j = 0; j < (g == 3 ? 7 : 9); ++j) {
                    int f = g * 9 + j;
                    key = (key << 6) | (h[i].h[f] << 3) | h[i].fixed[f];
                }
                // Include group in the top bits. Honors have a shorter key.
                key |= Bits(g) << 62;
                auto it = memo.try_emplace(key);
                auto& cached = it.first->second;
                if (it.second)
                    for (int j = 0; j < 10; ++j)
                        local(h[i], g, j, offsets, goals, cached.data() + j * Families, 0, 1);
                std::memcpy(b[g], cached.data(), sizeof(b[g]));
            }
            finish(h[i], b, out + i * cols);
            for (int j = 0; j < 34; ++j)
                future(h[i], out[i * cols + 1], j, draws + (i * 34 + j) * future_cols);
        }
        return 0;
    } catch (...) { return -1; }
}
#endif
