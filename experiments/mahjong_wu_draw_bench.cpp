// Standalone A/B probe. No change to the training kernel ABI or replay rows.
// NVRTC appends this file to the same source that the CPU includes here.
#ifndef __CUDACC_RTC__
#include "wt_features.cpp"
#endif

namespace draw_bench {
struct Bonus {
    int dora[34], held, free_red, only_red;
};
struct Price {
    int16_t amount[2]; // Gross ron / total tsumo, in hundreds of points
};
struct Plan {
    Price draw[34], now, improved; // Last pair counts unseen draw copies.
};
static_assert(sizeof(Plan) == 72 * sizeof(int16_t));
static_assert(sizeof(Bonus) == 37 * sizeof(int));

inline bool red(int mask, int face) {
    return face < 27 && face % 9 == 4 && (mask & (1 << (face / 9)));
}

inline void quote(const Hand& h, const Bonus& bonus, const int* hand, Bits waits,
                  Bits river, int draw, int held, const Bits* current, Price& out,
                  bool drew_red = false) {
    for (int w = 0; w < 34; ++w) {
        if (!(waits & (one << w)) || h.seen[w] + (draw == w) >= 4) continue;
        Bits scores[2] = {};
        if (current) {
            const Bits* pair = current + w * future_cols + 103;
            scores[0] = pair[0];
            scores[1] = pair[1];
        } else {
            preview(h, hand, w, scores);
        }
        // A possible red draw cannot also be the red winning tile.
        int extra = held + bonus.dora[w] + ((!drew_red || w != draw) && red(bonus.free_red, w));
        for (int mode = 0; mode < 2; ++mode) {
            if (!mode && (river & waits)) continue;
            Bits x = scores[mode];
            int han = x >> 58, fu = int((x >> 52) & 63) * 5;
            if (!han) continue; // Dora alone is not a yaku.
            int value = wu::gross(han >= 32 ? (han - 32) * 13 : min(han + extra, 13),
                                  fu, h.seat == 0, mode);
            if (value > out.amount[mode]) out.amount[mode] = value;
        }
    }
}

inline Price change(const Hand& h, const Bonus& bonus, Bits status, Bits river,
                    const Bits* future, int draw, Price now, bool aka) {
    const int s = cost(status) - 1;
    const bool useful = (status >> draw) & 1;
    if (s > 1 || h.seen[draw] >= 4 || (s && !useful)) return {};
    const Bits* next = future + draw * future_cols;
    // A direct win already has its own detailed quote. Do not pass a tsumo.
    if (!s && useful && (next[104] >> 58)) return {};
    int hand[34];
    for (int f = 0; f < 34; ++f) hand[f] = h.h[f];
    ++hand[draw];
    Price best = now; // Tsumogiri preserves the prior hand on a non-winning draw.
    if (useful && !s) {
        best = {};
        quote(h, bonus, h.h, status & wt::all, river | (one << draw), draw,
              bonus.held + (aka && h.h[draw]), future, best, aka);
    } else if (!s && aka && h.h[draw]) {
        // Same face, swap a held plain five for the newly drawn red five.
        quote(h, bonus, h.h, status & wt::all, river | (one << draw), draw,
              bonus.held + 1, future, best, aka);
    }
    for (int c = 0; c < 34; ++c) {
        if (!next[c]) continue;
        int held = bonus.held + bonus.dora[draw] + aka
                   - bonus.dora[c] - red(bonus.only_red, c);
        --hand[c];
        quote(h, bonus, hand, next[c], river | (one << c), draw, held, nullptr, best, aka);
        ++hand[c];
    }
    return best;
}

inline void evaluate(const Hand& h, const Bonus& bonus, Bits status, Bits river,
                     const Bits* future, Plan& plan, int lane, int stride) {
    if (h.cut >= 0) river |= one << h.cut;
    Price now = {};
    if (!lane && cost(status) == 1)
        quote(h, bonus, h.h, status & wt::all, river, -1, bonus.held, future, now);
    if (!lane) plan.now = now;
    int count[2] = {};
    if (cost(status) <= 2) {
#ifdef __CUDACC_RTC__
        for (int j = 0; j < 2; ++j)
            now.amount[j] = __shfl_sync(0xffffffff, int(now.amount[j]), 0);
#endif
        for (int d = lane; d < 34; d += stride) {
            // Keep a single ceiling per face but count improvements per physical
            // copy. One unobserved red five must not make all four draws better.
            int left = 4 - h.seen[d];
            int aka = left && red(bonus.free_red, d);
            Price best = {};
            for (int r = 0; r <= aka; ++r) {
                int copies = r ? 1 : left - aka;
                if (!copies) continue;
                Price p = change(h, bonus, status, river, future, d, now, r);
                for (int j = 0; j < 2; ++j) {
                    if (p.amount[j] > now.amount[j]) count[j] += copies;
                    if (p.amount[j] > best.amount[j]) best.amount[j] = p.amount[j];
                }
            }
            plan.draw[d] = best;
        }
#ifdef __CUDACC_RTC__
        for (int delta = 16; delta; delta >>= 1)
            for (int j = 0; j < 2; ++j)
                count[j] += __shfl_down_sync(0xffffffff, count[j], delta);
#endif
    } else {
        for (int d = lane; d < 34; d += stride) plan.draw[d] = {};
    }
    if (!lane)
        for (int j = 0; j < 2; ++j) plan.improved.amount[j] = count[j];
}

#ifdef __CUDACC_RTC__
extern "C" __global__ void wu_draw_prices(const Hand* hands, const Bonus* bonuses,
        const Bits* results, const Bits* history, int width, const Bits* draws, Plan* out, int n) {
    int lane = threadIdx.x, stride = blockDim.x;
    int i = blockIdx.x;
    if (i < n) {
#else
extern "C" void wu_draw_prices(const Hand* hands, const Bonus* bonuses,
        const Bits* results, const Bits* history, int width, const Bits* draws, Plan* out, int n) {
    int lane = 0, stride = 1;
    for (int i = 0; i < n; ++i) {
#endif
        evaluate(hands[i], bonuses[i], results[i * cols + 1], history[hands[i].lane * width],
                 draws + i * 34 * future_cols, out[i], lane, stride);
    }
}
} // namespace draw_bench
