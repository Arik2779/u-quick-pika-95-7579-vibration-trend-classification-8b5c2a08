"""Vibration trend classification and onset estimation.

Reads an irregularly sampled vibration series ({timestamps, values}) and
writes {label, onset_time} with label in sustained_rise / step_stable /
spike_recovery / no_change / insufficient_data.

Method (standard library only, deterministic, O(n log n)):
  1. Split off low inactive floor readings (largest multiplicative gap in
     the sorted values, with guards against mistaking a clean large step
     for floor).
  2. Rules A/B: fewer than 15 active readings, or active span < 14 days,
     -> insufficient_data.
  3. Robust window medians (by count) are fit with step / rise (constant
     then linear, plus a quadratic kink refiner) / spike models; a change
     must exceed max(15% of baseline, 2.5x the window-median noise).
     A direct run-based spike detector catches short spikes that occupy a
     single window median.
  4. A change is confirmed only with >=6 pre-onset readings spanning
     >=10 days and >=7 post-onset readings spanning >=14 days, and the
     post-onset group must itself show the departure; otherwise the
     series is insufficient_data (rule C / ambiguity band), unless the
     tail is a decaying restart transient (no_change).
  5. Onset is the midpoint of the gap around the first sustained
     departure of the baseline, refined by the fitted kink for
     slow-starting rises.
"""

import json
import math
import os
from statistics import median

LABELS = ("sustained_rise", "step_stable", "spike_recovery", "no_change",
          "insufficient_data")


def med(xs):
    return median(xs)


def mad(xs, c=None):
    if not xs:
        return 0.0
    m = c if c is not None else med(xs)
    return med([abs(x - m) for x in xs])


def solve3(a, b):
    """Gaussian elimination for a 3x3 system; None when singular."""
    m = [row[:] + [bb] for row, bb in zip(a, b)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-12:
            return None
        m[col], m[piv] = m[piv], m[col]
        for r in range(col + 1, 3):
            f = m[r][col] / m[col][col]
            for c in range(col, 4):
                m[r][c] -= f * m[col][c]
    out = [0.0] * 3
    for r in (2, 1, 0):
        s = m[r][3] - sum(m[r][c] * out[c] for c in range(r + 1, 3))
        out[r] = s / m[r][r]
    return out


def floor_split(ts, vs):
    """Indices of low inactive floor readings (empty set when none)."""
    n = len(vs)
    s = sorted(vs)
    best_i, best_r = -1, 1.0
    for i in range(n - 1):
        a, b = s[i], s[i + 1]
        if a <= 0:
            continue
        r = b / a
        if r > best_r:
            best_r, best_i = r, i
    if best_i < 1 or best_r < 1.5 or best_i + 1 > n - 2:
        return set()
    low, high = s[:best_i + 1], s[best_i + 1:]
    if med(low) > 0.35 * med(high):
        return set()
    low_set = set(sorted(range(n), key=lambda i: vs[i])[:best_i + 1])
    switches = 0
    prev = None
    for i in range(n):
        cur = i in low_set
        if prev is not None and cur != prev:
            switches += 1
        prev = cur
    is_prefix = [i for i in range(n) if i in low_set] == list(range(best_i + 1))
    # a clean single-switch prefix whose level is not extremely low is a
    # step's pre-level, not floor (a real floor prefix is far lower)
    if switches <= 1 and is_prefix and med(low) >= 0.08 * med(high):
        return set()
    return low_set


def glitch_flags(av):
    """Isolated single-reading high spikes among active values."""
    n = len(av)
    out = set()
    for i in range(n):
        lo = max(0, i - 2)
        hi = min(n, i + 3)
        nb = [av[j] for j in range(lo, hi) if j != i]
        if not nb:
            continue
        m = med(nb)
        if m > 0 and av[i] > 2.5 * m and av[i] > m + 6 * mad(nb, m):
            out.add(i)
    return out


def find_spike_run(cat, cav, baseline, thr_t):
    """Direct spike detector on de-glitched active readings.

    A run of >=3 readings above baseline+T spanning >=1.5 days, with the
    elevation sustained (readings above half height span >=1.5 days) and a
    recovery afterwards (median of the next readings back near baseline).
    Returns (onset, baseline) or None.
    """
    thr = baseline + thr_t
    n = len(cat)
    best = None
    i = 0
    while i < n:
        if cav[i] > thr:
            j = i
            while j < n and cav[j] > thr:
                j += 1
            run = list(range(i, j))
            if len(run) >= 3 and cat[j - 1] - cat[i] >= 1.5:
                peak = max(cav[k] for k in run)
                half = baseline + 0.5 * (peak - baseline)
                hi = [k for k in run if cav[k] > half]
                if len(hi) >= 3 and cat[hi[-1]] - cat[hi[0]] >= 1.5:
                    after = cav[j:j + 7]
                    if after and med(after) < baseline + 0.5 * (peak - baseline):
                        score = (peak - baseline) * (cat[j - 1] - cat[i])
                        if best is None or score > best[0]:
                            onset = (cat[i - 1] + cat[i]) / 2.0 if i > 0 else cat[i]
                            best = (score, onset, baseline)
            i = j
        else:
            i += 1
    if best is None:
        return None
    return best[1], best[2]


def refine_onset(cat, cav, baseline, kink_t, half_width=20.0):
    """First sustained departure of the level from baseline.

    Scans for runs of >=3 consecutive readings above baseline + margin.
    The onset is the earliest run (within half_width of the fitted kink,
    else the closest run overall) whose following 14 days stay elevated;
    that guards both against noise runs and against picking a late run
    merely because the coarse kink sits after the true crossing. Returns
    the midpoint of the gap before that run, or None when no run qualifies.
    """
    pre = [v for t, v in zip(cat, cav) if t < kink_t]
    margin = max(0.08 * baseline, 1.5 * mad(pre)) if pre else 0.08 * baseline
    thr = baseline + margin
    n = len(cat)
    cands = []
    i = 0
    while i < n:
        if cav[i] > thr:
            j = i
            while j < n and cav[j] > thr:
                j += 1
            if j - i >= 3:
                cands.append(cat[i])
            i = j
        else:
            i += 1
    if not cands:
        return None
    near = [c for c in cands if abs(c - kink_t) <= half_width]
    pool = near if near else cands

    def gap_mid(c):
        idx = cat.index(c)
        if idx > 0:
            return (cat[idx - 1] + cat[idx]) / 2.0
        return c

    for c in sorted(pool):
        idx = cat.index(c)
        after = [v for t, v in zip(cat[idx:], cav[idx:]) if t <= c + 14.0]
        if after:
            if med(after) > thr and sum(1 for v in after if v > thr) >= 0.6 * len(after):
                return gap_mid(c)
    best = min(pool, key=lambda c: abs(c - kink_t))
    return gap_mid(best)


def is_transient_tail(cat, cav, baseline, onset):
    """True when the post-onset readings decay back toward baseline."""
    post = [(t, v) for t, v in zip(cat, cav) if t >= onset]
    if len(post) < 2:
        return True
    peak = max(v for _, v in post)
    last = post[-1][1]
    first = post[0][1]
    return (last < first - 0.25 * (peak - baseline)
            and last < baseline + 0.75 * (peak - baseline))


def tail_check(cat, cav, base, thr_t):
    """Rule C: a clear upward departure only at the very end, with 2-5
    elevated readings, is insufficient_data (unless it is a decaying
    transient, a lone glitch, or a return to an earlier regime)."""
    n = len(cat)
    for k in (5, 4, 3, 2):
        tail = cav[n - k:]
        if len(tail) < k:
            continue
        if med(tail) > base + thr_t and sum(1 for v in tail if v > base + thr_t / 2) >= k - 1:
            pre_tail = cav[max(0, n - k - 5):n - k]
            if pre_tail and med(pre_tail) > base + thr_t / 2:
                continue
            peak = max(tail)
            if tail[-1] < base + 0.5 * (peak - base) and tail[-1] < tail[0]:
                return "no_change"
            return "insufficient_data"
    return "no_change"


def classify(ts, vs):
    n = len(ts)
    fset = floor_split(ts, vs)
    act = [(ts[i], vs[i]) for i in range(n) if i not in fset]
    na = len(act)
    if na < 15:
        return "insufficient_data", None
    t0, t1 = act[0][0], act[-1][0]
    if t1 - t0 < 14.0:
        return "insufficient_data", None
    at = [a[0] for a in act]
    av = [a[1] for a in act]
    gl = glitch_flags(av)
    cat = [at[i] for i in range(na) if i not in gl]
    cav = [av[i] for i in range(na) if i not in gl]
    ng = len(cat)

    # robust window medians (by count)
    w = max(4, min(24, ng // 3))
    wins = []
    for k in range(w):
        s = ng * k // w
        e = ng * (k + 1) // w
        if e <= s:
            continue
        wins.append((med(cat[s:e]), med(cav[s:e])))
    y = [v for _, v in wins]
    x = [t for t, _ in wins]
    m = len(y)
    l0 = med(y[:max(1, m // 4)])
    diffs = [abs(y[i + 1] - y[i]) for i in range(m - 1)]
    noise = 1.4826 * mad(diffs) / math.sqrt(2.0) if diffs else 0.0
    thr_t = max(0.15 * l0, 2.5 * noise)

    def loss_of(model):
        return sum(abs(yi - mi) for yi, mi in zip(y, model))

    loss_none = loss_of([med(y)] * m)
    best_step = None
    for k in range(1, m):
        a = med(y[:k])
        b = med(y[k:])
        if b <= a:
            continue
        l = loss_of([a] * k + [b] * (m - k))
        if best_step is None or l < best_step[0]:
            best_step = (l, k, a, b)
    best_rise = None
    for k in range(1, m - 1):
        a = med(y[:k])
        xs = x[k:]
        ys = y[k:]
        nn = len(xs)
        mx = sum(xs) / nn
        my = sum(ys) / nn
        den = sum((xi - mx) ** 2 for xi in xs)
        slope = sum((xi - mx) * (yi - my) for xi, yi in zip(xs, ys)) / den if den > 0 else 0.0
        if slope <= 0:
            continue
        inter = my - slope * mx
        mod = [a if i < k else inter + slope * x[i] for i in range(m)]
        l = loss_of(mod)
        if best_rise is None or l < best_rise[0]:
            best_rise = (l, k, a, slope, inter)
    # quadratic post fit: only a kink refiner for an accepted linear rise
    # (on its own it overfits slow drift)
    best_quad = None
    for k in range(1, m - 2):
        a = med(y[:k])
        xs = x[k:]
        ys = y[k:]
        nn = len(xs)
        if nn < 4:
            continue
        sx = sum(xs)
        sx2 = sum(v * v for v in xs)
        sx3 = sum(v ** 3 for v in xs)
        sx4 = sum(v ** 4 for v in xs)
        sy = sum(ys)
        sxy = sum(v * w for v, w in zip(xs, ys))
        sx2y = sum(v * v * w for v, w in zip(xs, ys))
        coef = solve3([[nn, sx, sx2], [sx, sx2, sx3], [sx2, sx3, sx4]],
                      [sy, sxy, sx2y])
        if coef is None:
            continue
        c0, c1, c2 = coef
        if c1 + 2 * c2 * xs[-1] <= 0:
            continue
        mod = [a if i < k else c0 + c1 * x[i] + c2 * x[i] * x[i] for i in range(m)]
        l = loss_of(mod)
        if best_quad is None or l < best_quad[0]:
            best_quad = (l, k, a, c0, c1, c2)
    best_spike = None
    for k1 in range(1, m - 2):
        for k2 in range(k1 + 2, m):
            a = med(y[:k1])
            b = med(y[k1:k2])
            a2 = med(y[k2:])
            if b <= a:
                continue
            l = loss_of([a] * k1 + [b] * (k2 - k1) + [a2] * (m - k2))
            if best_spike is None or l < best_spike[0]:
                best_spike = (l, k1, k2, a, b, a2)

    # candidate selection: spike (direct run, then windowed fit), rise, step
    cand = None
    spike_run = find_spike_run(cat, cav, l0, thr_t)
    if spike_run is not None:
        cand = ("spike_recovery", spike_run[0], spike_run[1], spike_run[1])
    if cand is None and best_spike:
        _, k1, k2, a, b, a2 = best_spike
        dep = b - a
        rec = (b - a2) / (b - a) if dep > thr_t else 0.0
        if dep > thr_t and rec >= 0.5:
            cand = ("spike_recovery", x[k1], a, b)
    if cand is None and best_rise:
        l, k, a, slope, inter = best_rise
        end_dep = (inter + slope * x[-1]) - a
        post = y[k:]
        np_ = len(post)
        early = med(post[:np_ // 3]) if np_ >= 3 else med(post)
        mid = med(post[np_ // 3:2 * np_ // 3]) if np_ >= 3 else med(post)
        late = med(post[2 * np_ // 3:]) if np_ >= 3 else med(post)
        step_loss = best_step[0] if best_step else loss_none
        rise_gain = (step_loss - l) / step_loss if step_loss > 0 else 0.0
        thr_rise = max(0.10 * a, 0.5 * thr_t)
        progressive = (late - mid) > thr_rise and (mid - early) > 0.25 * thr_rise
        if end_dep > thr_t and progressive and rise_gain > 0.05:
            cand = ("sustained_rise", x[k], a, inter + slope * x[-1])
    if cand is None and best_step:
        _, k, a, b = best_step
        if b - a > thr_t:
            # return to an earlier high regime is not a new change
            if abs(b - l0) < thr_t and a < l0 - thr_t:
                return "no_change", None
            cand = ("step_stable", x[k], a, b)
    if cand is None:
        return tail_check(cat, cav, l0, thr_t), None

    label, kink_t, pre_level, _ = cand
    # the scan window scales with the window-median spacing, so dense
    # series (wide windows) still find the crossing near the kink
    gaps = [x[i + 1] - x[i] for i in range(m - 1) if x[i + 1] > x[i]]
    half_width = max(20.0, 3.0 * med(gaps)) if gaps else 20.0
    onset = refine_onset(cat, cav, pre_level, kink_t, half_width)
    if onset is None:
        onset = kink_t
    if label == "sustained_rise" and best_quad is not None:
        qk = best_quad[1]
        if qk < len(x):
            qkt = x[qk]
            if qkt < onset and onset - qkt <= 12.0:
                onset = qkt

    # confirmation: >=6 pre-onset readings spanning >=10 days, >=7
    # post-onset readings spanning >=14 days (spans measured from onset)
    pre = [i for i in range(na) if at[i] < onset]
    post = [i for i in range(na) if at[i] >= onset]
    pre_span = (onset - at[pre[0]]) if pre else 0.0
    post_span = (at[post[-1]] - onset) if post else 0.0
    if len(pre) < 6 or pre_span < 10.0:
        return "insufficient_data", None
    if len(post) < 7 or post_span < 14.0:
        if is_transient_tail(cat, cav, pre_level, onset):
            return "no_change", None
        return "insufficient_data", None
    # the post-onset group itself must show the departure
    post_c = [(t, v) for t, v in zip(cat, cav) if t >= onset]
    tail = post_c[-7:]
    tail_med = med([v for _, v in tail]) if tail else 0.0
    if label in ("step_stable", "sustained_rise"):
        if tail_med <= pre_level + thr_t:
            return "insufficient_data", None
    if label == "spike_recovery":
        elev = [v for _, v in post_c if v > pre_level + thr_t]
        peak = max([v for _, v in post_c]) if post_c else pre_level
        if len(elev) < 3 or tail_med > pre_level + 0.5 * (peak - pre_level):
            return "insufficient_data", None
    return label, onset


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
                data = json.load(f)
            label, onset = classify(data["timestamps"], data["values"])
        except Exception:
            label, onset = "insufficient_data", None
        if onset is not None:
            onset = round(float(onset), 6)
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(out, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
