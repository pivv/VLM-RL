// Standalone A/B probe. No change to the training kernel ABI or replay rows.
// NVRTC appends this file to the same source that the CPU includes here.
#ifndef __CUDACC_RTC__
#include "wt_features.cpp"
#endif

namespace draw_bench {
using namespace draw_prices;
struct Plan {
    Price draw[34], now, improved; // Last pair counts unseen draw copies.
};
static_assert(sizeof(Plan) == 72 * sizeof(int16_t));
static_assert(sizeof(Bonus) == 37 * sizeof(int));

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
            // Diagnostics compare each physical possibility with the rank
            // threshold, even if only the red five would cross it.
            Estimate e=estimate(h,bonus,status,river,future,d,now);
            for(int j=0;j<2;++j) count[j]+=e.gain.amount[j];
            plan.draw[d]=e.peak;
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
