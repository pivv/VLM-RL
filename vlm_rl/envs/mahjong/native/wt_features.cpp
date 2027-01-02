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
#ifndef __CUDACC_RTC__
using std::min;
#endif
using Bits = unsigned long long;
constexpr int INF = 99;
constexpr Bits one = 1;
constexpr Bits all = (one << 34) - 1;
constexpr Bits orphans = (one << 0) | (one << 8) | (one << 9) | (one << 17)
                       | (one << 18) | (one << 26) | (127ull << 27);
struct Hand {
    int h[34], fixed[34], seat, round, simple, chi, size, nm, meld[4], double_yakuman;
    int seen[34], lane, cut;
};
static_assert(sizeof(Hand) == 115 * sizeof(int));

// One public timeline per observation, shared by every candidate. The first
// four words contain complete rivers by relative seat, including claimed
// tiles. Then come the riichi mask and events (seat, face+1, declaration).
struct Safety {
    uint8_t immediate[4][34], durable[34];
};
static_assert(sizeof(Safety) == 5 * 34);
inline void safety(const Bits* history, int stride, Safety& out) {
    Bits cycle[4] = {}, after[4] = {};
    int declared = 0;
    for (int i = 5; i < stride && history[i]; ++i) {
        int code = int(history[i]);
        int seat = code & 3, tile = (code >> 2) & 63;
        cycle[seat] = 0;
        if (tile) {
            for (int other = 0; other < 4; ++other) if (other != seat) {
                cycle[other] |= one << (tile - 1);
                if ((declared >> other) & 1) after[other] |= one << (tile - 1);
            }
        }
        if (code & 256) declared |= 1 << seat;
    }
    int active = int(history[4]);
    for (int f = 0; f < 34; ++f) {
        Bits bit = one << f;
        int mask = 0;
        for (int seat = 0; seat < 4; ++seat) {
            int flag = (history[seat] & bit) ? 1 : (after[seat] & bit) ? 2
                     : (cycle[seat] & bit) ? 3 : 0;
            out.immediate[seat][f] = flag;
            if (seat && (flag == 1 || flag == 2)) mask |= 1 << (seat-1);
        }
        if (active && (active & mask) == active) mask |= 8;
        if (history[0] & bit) mask |= 16;
        out.durable[f] = mask;
    }
}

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

// See extra_routes.decode. A pair of each honor alone is a yakuman,
// hence at most six honor faces can count towards this regular route.
inline int outside_pairs(const Hand& h, int face, int delta) {
    int singles = 0, doubles = 0, honors = 0, pairs = 0;
    for (int f = 0; f < 34; ++f) if ((orphans >> f) & 1) {
        int count = h.h[f] + (face == f ? delta : 0);
        if (f >= 27) { honors += count > 0; pairs += count > 1; }
        else { singles += count > 0; doubles += count > 1; }
    }
    return 13 - min(7, singles + min(6, honors)) - min(7, doubles + min(6, pairs));
}

constexpr int edit_width = 17, edits = 35 * edit_width;
static_assert(edit_width == mikiri::riichi::NUM_DISTANCE_FAMILIES - 7);

// WU keeps bit 0 of each of the 34 immediate-wait shorts for the wait.
// Bits 1..8 are subtype draws, 9..11 suited flush-family draws. The high
// nibble of the first eight shorts stores distance + 1 (0 = incompatible).
inline void clear_route_draws(int16_t* row) {
    for (int f = 0; f < 34; ++f) row[117+f] &= 0xf001;
}
inline void extra(const Hand& h, int8_t* out) {
    uint16_t m[4];
    for (int i = 0; i < 4; ++i) m[i] = h.meld[i];
    auto r = mikiri::riichi::compute_private_distances(h.h, m, h.nm, h.seat, h.round);
    for (int t = 0; t < 35; ++t) {
        for (int j = 0; j < edit_width; ++j) {
            int c = j ? j + 7 : 4;
            int v = t == 34 ? r.seat_yaku[c] : r.tile_struct[t][c];
            out[t*edit_width+j] = v < 0 || v == 18 ? -1 : (j < 9 ? v % 9 : v) - 1;
        }
    }
    if (h.nm) return;
    // The no-sequence subtype also accepts seven distinct outside pairs.
    for (int t = 0; t < 35; ++t) {
        if (t != 34 && (h.size == 13 ? h.h[t] == 4 : !h.h[t])) continue;
        auto& value = out[t*edit_width + 11];
        value = min(int(value), outside_pairs(h, t, h.size == 13 ? 1 : -1));
    }
    if (h.size == 13) {
        int current = min(int(out[34*edit_width+1]), outside_pairs(h, -1, 0));
        out[34*edit_width+1] = current;
        if (current <= 0) return;
    }
    for (int f = 0; f < 34; ++f) {
        if (h.size == 13 ? ((orphans >> f) & 1) && h.h[f] < 4 : h.h[f] > 0)
            out[f*edit_width+1] = min(int(out[f*edit_width+1]), outside_pairs(h, f, h.size == 13 ? 1 : -1));
    }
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
// One row per structural continuation, shared across red/plain copies.
// Layout checked against yaku_distance, prospects and draw_recovery in Python.
// Quotes and legal action IDs remain specific to the physical tile.
struct Tokens {
    int16_t outcome[232], widths[11][4], faces[34][4];
    // For near-ready hands, reduce 34x34 continuations on device. The
    // reference hand and the planned discard differ in furiten evidence.
    int16_t changes[3][6+34*2];
    // Scratch only. Physical red choices share a structural job but can
    // discard a red five (bit 0) and/or fix one in a new meld (bit 1).
    int16_t draw_price[4][34][2], red_meld;
};
static_assert(sizeof(Tokens) == (634+4*34*2+1) * sizeof(int16_t));

inline void width(const Hand& h, Bits mask, int16_t* dest) {
    for (int f = 0; f < 34; ++f) if ((mask >> f) & 1) {
        dest[0] += h.seen[f] < 4;
        dest[1] += 4 - h.seen[f];
    }
}

// Mode 0 needs only structural waits. Modes 1 and 2 check for an
// actual open-hand yaku, with and without the proposed discard.
inline void change_tokens(const Hand& h, const Safety& info, const Bits* future, int s, Bits useful, Tokens& t) {
    if (s > 1) return;
    Bits river = 0;
    for (int f = 0; f < 34; ++f)
        if (info.durable[f] & 16) river |= one << f;
    Bits after = river | (h.cut < 0 ? 0 : one << h.cut);
    int base = s ? 0 : t.outcome[112];
    for (int d = 0; d < 34; ++d) {
        bool improving = (useful >> d) & 1;
        int left = 4 - h.seen[d];
        const Bits* next = future + d * future_cols;
        int widest = 0, switches = 0;
        bool ron = false, standing = false, tsumo = false;
        if (left && (!s || improving)) {
            for (int c = 0; c < 34; ++c) if (next[c]) {
                int n = 0;
                Bits live = 0;
                for (int w = 0; w < 34; ++w) if ((next[c] >> w) & 1) {
                    int copies = 4 - h.seen[w] - (d == w);
                    n += copies;
                    if (copies > 0) live |= one << w;
                }
                if (n > widest) widest = n;
                if (!s && n && next[c] != useful) {
                    switches |= 128;
                    if (!(next[c] & (after | (one << c)))) switches |= 256;
                }
                if ((next[35+c] & live) && !(next[c] & (one << c))) {
                    standing |= !(next[c] & river);
                    ron |= !(next[c] & after);
                }
                tsumo |= (next[69+c] & live) != 0;
            }
        }
        for (int mode = 0; mode < 3; ++mode) {
            auto* v = t.changes[mode];
            v[0] = 1;
            v[3] = mode != 0;
            const bool paid = mode == 1 ? ron : mode == 2 && standing;
            const bool drawn = mode && tsumo;
            if ((mode || s || !improving) && widest > base) {
                v[1] += left;
                v[2] += left * (widest-base);
                v[6+2*d] = widest-base;
            }
            if (paid) v[4] += left;
            if (drawn) v[5] += left;
            v[7+2*d] = 3 | (mode ? 4 : 0) | (paid ? 8 : 0) | (drawn ? 16 : 0) | ((mode || !improving) ? switches : 0);
        }
    }
}

inline void tokens(const Hand& h, const Safety& info, const Bits* result, const int8_t* edit,
                   const Bits* future, Tokens& t) {
    auto* row = t.outcome;
    const int s = cost(result[1]) - 1;
    const Bits useful = result[1] & all;
    bool opened = false;
    for (int i = 0; i < h.nm; ++i) opened |= (h.meld[i] >> 13) != 0;
    row[14] = 1; row[15] = s; row[16] = !opened;
    row[18] = (h.fixed[27+h.seat] >= 3) + (h.fixed[27+h.round] >= 3)
             + (h.fixed[31] >= 3) + (h.fixed[32] >= 3) + (h.fixed[33] >= 3);
    row[158] = cost(result[0]) - 1;
    for (int g = 0; g < 3; ++g) {
        const int ids[] = {7+2*g, 8+2*g, 13+3*g, 14+3*g, 15+3*g};
        const int han[] = {3-opened, 6-opened, 5, 8, 4-opened};
        for (int j = 0; j < 5; ++j) {
            int d = cost(result[ids[j]]);
            if (d < INF) {
                row[81+10*g+2*j] = d-1;
                row[82+10*g+2*j] = han[j];
            }
        }
    }
    width(h, useful, row+111);
    Bits nearest = empty;
    for (int g = 0; g < 11; ++g) {
        Bits route = result[2+g];
        int d = cost(route);
        t.widths[g][0] = d >= INF ? -1 : d-1;
        if (d >= INF) continue;
        if (g < 5 && d > 0) { row[4+g] = d-1; row[9+g] = 1; }
        if (d > 0) nearest = best(nearest, route);
        for (int f = 0; f < 34; ++f) if ((route >> f) & 1) {
            int n = 4 - h.seen[f];
            t.widths[g][1] += n > 0;
            t.widths[g][2] += n;
            if ((useful >> f) & 1) t.widths[g][3] += n;
            if (d > 1 && n > 0) t.faces[f][0] |= 1 << g;
        }
    }
    if (s > 0 && opened) {
        row[151] = 1;
        if (cost(nearest) < INF) {
            row[152] = 1;
            row[153] = cost(nearest) - 1 - s;
            if (!row[153]) width(h, nearest & useful, row+154);
            width(h, nearest, row+156);
        }
    }
    Bits masks[] = {useful, 0, 0};

    for (int f = 0; f < 34; ++f) {
        int left = 4 - h.seen[f];
        const auto* current = edit + 34*edit_width;
        int packed = f < 8 ? (current[9+f] + 1) << 12 : 0;
        if (left > 0) {
            for (int g = 0; g < 8; ++g) {
                int d = current[9+g], next = edit[f*edit_width+9+g];
                if (d > 0 && next >= 0 && next < d) packed |= 2 << g;
            }
            for (int g = 0; g < 3; ++g) {
                const Bits flush = best(result[7+2*g], result[8+2*g]);
                if (cost(flush) > 1 && ((flush >> f) & 1)) packed |= 512 << g;
            }
        }
        row[117+f] = int16_t(packed);
        bool improves = (useful >> f) & 1;
        for (int j = 0; j < 4; ++j) if ((info.durable[f] >> j) & 1) {
            row[224+2*j] += h.h[f] > 0;
            row[225+2*j] += h.h[f];
        }
        for (int g = 0; g < 9; ++g) {
            int before = edit[34*edit_width+g], after = edit[f*edit_width+g];
            if (left && before > 0 && after >= 0 && after < before) {
                t.faces[f][1] |= 1 << g;
                row[200 + 9*improves + g] += left;
            }
        }
        t.faces[f][3] = 1 | (improves ? 32 : 0);
        if (s == 1 && improves) {
            int kind = int(future[f*future_cols + 34]);
            if (kind == 1 || kind == 2) masks[kind] |= one << f;
        }
    }
    change_tokens(h, info, future, s, useful, t);
    if (s == 1) {
        const auto* change = t.changes[opened && !row[18] ? 1 : 0];
        for (int j = 0; j < 6; ++j) row[218+j] = change[j];
        for (int f = 0; f < 34; ++f) {
            t.faces[f][2] = change[6+2*f];
            t.faces[f][3] |= change[7+2*f];
        }
    }
    for (int j = 0; j < 3; ++j)
        for (int k = 0; k < 3; ++k)
            row[169 + 3*j+k] = (masks[j] >> (12*k)) & 4095;
}

} // namespace wt

using namespace wt;
#ifdef __CUDACC_RTC__
extern "C" __global__ void wt_local(const Hand* h, const int* offsets, const Bits* goals, Blocks* b, const int* live) {
    int i = blockIdx.x / 40, g = blockIdx.x / 10 % 4, j = blockIdx.x % 10;
    if (live && i >= live[1]) return;
    local(h[i], g, j, offsets, goals, b[i][g][j], threadIdx.x, blockDim.x);
}
extern "C" __global__ void wt_finish(const Hand* h, const Blocks* b, Bits* out, int n, const int* live) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (live && i >= live[1]) return;
    if (i < n) finish(h[i], b[i], out + i * cols);
}
extern "C" __global__ void wt_extra(const Hand* h, int8_t* out, int n, const int* live) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (live && i >= live[2]) return;
    if (i < n) extra(h[i], out + i * edits);
}
extern "C" __global__ void wt_safety(const Bits* history, Safety* out, int stride, int lanes) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < lanes) safety(history + i*stride, stride, out[i]);
}
extern "C" __global__ void wt_tokens(const Hand* h, const Safety* info, const Bits* result, const int8_t* edit,
                                    const Bits* future, Tokens* out, int n, const int* live) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (live && i >= live[1]) return;
    if (i < n) tokens(h[i], info[h[i].lane], result + i*cols, edit + i*edits,
                      future + i*34*future_cols, out[i]);
}
extern "C" __global__ void wt_future(const Hand* h, const Bits* results, Bits* out, const int* live) {
    int i = blockIdx.x;
    if (live && i >= live[1]) return;
    for (int j = threadIdx.x; j < 34; j += blockDim.x)
        future(h[i], results[i * cols + 1], j, out + (i * 34 + j) * future_cols);
}
#else
extern "C" int wt_batch(const Hand* h, const int* offsets, const Bits* goals, Bits* out,
                         Bits* draws, int8_t* more, Tokens* features,
                         const Bits* history, Safety* info, int n, int total, int stride, int lanes) {
    try {
        for (int i = 0; i < lanes; ++i) safety(history + i*stride, stride, info[i]);
        // A discard only changes one suit. The serial validation path reuses
        // the other blocks within the batch, with no cross-run global state.
        std::unordered_map<Bits, std::array<Bits, 10*Families>> memo;
        for (int i = 0; i < total; ++i) {
            extra(h[i], more + i * edits);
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
            tokens(h[i], info[h[i].lane], out + i*cols, more + i*edits, draws + i*34*future_cols, features[i]);
        }
        return 0;
    } catch (...) { return -1; }
}
#endif

#include "wu_discard.hpp"
#include "wu_turn.hpp"
#include "wu_quotes.hpp"
#include "wu_draw_prices.hpp"
#include "wu_wall.hpp"
#include "wu_table.hpp"

#include "wu_resident.hpp"
#include "wu_link.hpp"
#include "wu_select.hpp"
#include "wu_special.hpp"
#include "wu_jobs.hpp"
#include "wu_inputs.hpp"
