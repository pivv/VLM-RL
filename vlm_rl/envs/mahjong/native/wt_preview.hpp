// Shared winning decompositions. Public features use ordinary hypothetical
// waits. wu_table adds actual round events and physical bonuses before
// settlement. Ordinary estimates alone are insufficient for settlement.
struct Parts {
    int eye = -1, runs[4], sets[4], nr = 0, ns = 0;
    bool seven = false, kokushi = false;
};

struct Score {
    Bits flags = 0;
    int han = 0;
    void add(int k, int n = 1) { flags |= one << k; han += n; }
    // Yaku bits 0..51, fu in units of five, then han. Red fives and
    // indicator bonuses are added when the physical tile is known.
    Bits pack(int fu) const {
        // More than four stacked yakuman would overflow six raw han bits.
        int tier = flags >> 37 ? 32 + han / 13 : han;
        return flags | (Bits(fu / 5) << 52) | (Bits(tier) << 58);
    }
};

inline bool outside(int f) { return (orphans >> f) & 1; }
inline int pung_fu(int f) { return outside(f) ? 4 : 2; }
inline bool three(Bits x, int step) { return x & (x >> step) & (x >> (2*step)); }

inline Bits score_parts(const Hand& h, const int* tiles, const Parts& p,
                        int win, bool tsumo, int wait) {
    int kans = 0, concealed = 0, suits = 0, fu = 20;
    bool closed = true, green = true, simple = true, ends = true, honors = false;
    bool chanta = p.seven || p.kokushi || outside(p.eye);
    Bits seq = 0, sets = 0;
    int duplicate = 0;
    for (int i = 0; i < h.nm; ++i) {
        int code = h.meld[i] & 127, f = (h.meld[i] >> 7) & 63;
        bool ankan = (h.meld[i] >> 13) == 0;
        closed &= ankan;
        concealed += ankan;
        if (code == 78) {
            seq |= one << f;
            chanta &= f % 9 == 0 || f % 9 == 6;
        } else {
            sets |= one << f;
            chanta &= outside(f);
            kans += code != 75;
            fu += pung_fu(f) * (code == 75 ? 1 : ankan ? 8 : 4);
        }
    }
    for (int i = 0; i < p.nr; ++i) {
        int f = p.runs[i];
        seq |= one << f;
        if (i && f == p.runs[i-1]) ++duplicate;
        chanta &= f % 9 == 0 || f % 9 == 6;
    }
    for (int i = 0; i < p.ns; ++i) {
        int f = p.sets[i];
        bool hidden = tsumo || wait != 1 || f != win;
        fu += pung_fu(f) * (1 + hidden);
        concealed += hidden;
        sets |= one << f;
        chanta &= outside(f);
    }
    const int east = 27 + h.seat, round = 27 + h.round;
    if (p.kokushi) fu = 0;
    else if (p.seven) fu = 25;
    else {
        fu += 2 * ((wait >= 2) + (p.eye >= 31) + (p.eye == east) + (p.eye == round));
        if (tsumo && fu > 20) fu += 2;
        if (!tsumo && closed) fu += 10;
        fu = (fu + 9) / 10 * 10;
        if (!closed && fu == 20) fu = 30;
    }
    for (int i = 0; i < 34; ++i) if (tiles[i]) {
        if (i < 27) suits |= 1 << (i / 9);
        else honors = true;
        simple &= !outside(i);
        ends &= outside(i);
        green &= i == 19 || i == 20 || i == 21 || i == 23 || i == 25 || i == 32;
    }
    Score s;
    int twice = h.double_yakuman ? 26 : 13;
    if (tiles[31] >= 3 && tiles[32] >= 3 && tiles[33] >= 3) s.add(39, 13);
    if (concealed == 4) {
        if (tiles[win] == 2) s.add(41, twice);
        else s.add(40, 13);
    }
    if (!suits) s.add(42, 13);
    if (green) s.add(43, 13);
    if (ends && !honors) s.add(44, 13);
    if (!h.nm && win < 27) {
        int base = win / 9 * 9;
        bool gates = tiles[base] >= 3 && tiles[base+8] >= 3;
        for (int j = 1; j < 8; ++j) gates &= tiles[base+j] > 0;
        if (gates) {
            if (tiles[win] == (outside(win) ? 4 : 2)) s.add(46, twice);
            else s.add(45, 13);
        }
    }
    if (p.kokushi) {
        if (tiles[win] == 2) s.add(48, twice);
        else s.add(47, 13);
    }
    if ((sets >> 27 & 15) == 15) s.add(49, twice);
    else if (!p.seven && tiles[27]>=2 && tiles[28]>=2 && tiles[29]>=2 && tiles[30]>=2) s.add(50, 13);
    if (kans == 4) s.add(51, 13);
    if (s.han) return s.pack(fu);

    if (closed && tsumo) s.add(0);
    if (closed && wait == 0 && p.nr == 4 && !valuable(h, p.eye)) s.add(7);
    if (simple && h.simple) s.add(8);
    if ((sets >> east) & 1) s.add(10 + h.seat);
    if ((sets >> round) & 1) s.add(14 + h.round);
    for (int i = 31; i < 34; ++i) if ((sets >> i) & 1) s.add(18+i-31);
    if (p.seven) s.add(22, 2);
    for (int i = 0; i < 27; i += 9) if (((seq >> i) & 73) == 73) s.add(24, 1+closed);
    if (three(seq, 9)) s.add(25, 1+closed);
    if (three(sets & ((one << 27)-1), 9)) s.add(26, 2);
    if (kans == 3) s.add(27, 2);
    if (!seq && !p.seven) s.add(28, 2);
    if (concealed == 3) s.add(29, 2);
    if (!p.seven && tiles[31] >= 2 && tiles[32] >= 2 && tiles[33] >= 2) s.add(30, 2);
    if (ends) s.add(31, 2);
    if (closed && p.nr == 4 && p.runs[0] == p.runs[1] && p.runs[2] == p.runs[3]) s.add(32, 3);
    else if (closed && duplicate) s.add(9);
    if (chanta && !p.seven && !ends) {
        if (!honors) s.add(33, 2+closed);
        else s.add(23, 1+closed);
    }
    if (!(suits & (suits - 1))) {
        if (honors) s.add(34, 2+closed);
        else s.add(35, 5+closed);
    }
    return s.pack(fu);
}

// Tile order and tie breaking follow scoring.Scoring.compute_best_agari.
inline void consider(const Hand& h, const int* tiles, const Parts& p, int win, int wait, Bits* scores, bool heavenly) {
    if (!scores) return; // A private training label needs shapes only.
    for (int t = 0; t < 2; ++t) {
        Bits candidate = score_parts(h, tiles, p, win, t, wait);
        // For a first-draw yakuman ordinary yaku no longer distinguish
        // decompositions. Compare additional yakuman, then fu.
        if (heavenly && t && (candidate >> 58) < 32)
            candidate &= Bits(63) << 52;
        if ((candidate >> 52) >= (scores[t] >> 52)) scores[t] = candidate;
    }
}
// Return the union of wait shapes over all decompositions. The best
// scoring decomposition can differ between ron and tsumo.
inline int preview(const Hand& h, const int* prior, int win, Bits* scores, bool heavenly=false) {
    int shapes=0;
    int a[34], tiles[34], pairs = 0, terminals = 0;
    for (int i = 0; i < 34; ++i) {
        a[i] = prior[i] + (i == win);
        tiles[i] = a[i] + h.fixed[i];
        pairs += a[i] == 2;
        terminals += outside(i) && a[i] > 0;
    }
    if (terminals == 13 || pairs == 7) {
        Parts p;
        p.kokushi = terminals == 13;
        p.seven = pairs == 7;
        consider(h, tiles, p, win, 4, scores, heavenly);
        if (p.kokushi) return 64;
        shapes |= 16 | 32;
    }
    for (int eye = 0; eye < 34; ++eye) if (a[eye] >= 2) {
        a[eye] -= 2;
        int possible[4], n = 0;
        for (int i = 0; i < 34; ++i) if (a[i] >= 3) possible[n++] = i;
        for (int mask = 0; mask < (1 << n); ++mask) {
            Parts p;
            p.eye = eye;
            int rest[34];
            for (int i = 0; i < 34; ++i) rest[i] = a[i];
            for (int k = 0; k < n; ++k) if (!(mask & (1 << k))) {
                p.sets[p.ns++] = possible[k];
                rest[possible[k]] -= 3;
            }
            bool valid = true;
            for (int i = 0; i < 34 && valid; ++i) {
                while (rest[i] > 0) {
                    if (i >= 27 || i % 9 >= 7 || !rest[i+1] || !rest[i+2]) {
                        valid = false;
                        break;
                    }
                    --rest[i]; --rest[i+1]; --rest[i+2];
                    p.runs[p.nr++] = i;
                }
            }
            if (!valid) continue;
            if (eye == win) { shapes |= 16; consider(h, tiles, p, win, 4, scores, heavenly); }
            for (int i = 0; i < p.ns; ++i)
                if (p.sets[i] == win) { shapes |= 2; consider(h, tiles, p, win, 1, scores, heavenly); }
            for (int i = 0; i < p.nr; ++i) {
                int f = p.runs[i];
                if (win < f || win > f + 2) continue;
                int wait = win == f + 1 ? 3 : ((win == f && f % 9 == 6) ||
                           (win == f + 2 && f % 9 == 0) ? 2 : 0);
                shapes |= 1 << wait;
                consider(h, tiles, p, win, wait, scores, heavenly);
            }
        }
        a[eye] += 2;
    }
    return shapes;
}
