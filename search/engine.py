# 전략 1개 평가: 진입 조건(특징 조합 + 장세) → 다음 1시간봉 시가 매수 → 손절/익절/트레일링/보유시간 청산 (1시간봉, 손절 우선, 보수적)
import json, numpy as np, numba as nb
FEE, SLP, STOP_SLIP = 0.1, 0.2, 0.16
@nb.njit(cache=True)
def simulate(mask, O, H, L, C, sl, tp, tr, hold, cd, cap):
    T, N = mask.shape; ci = np.empty(cap, np.int32); ji = np.empty(cap, np.int32); ki = np.empty(cap, np.int32); rr = np.empty(cap, np.float32); n = 0
    for c in range(N):
        free = 0
        for j in range(T - 1):
            if j < free or not mask[j, c]: continue
            j0 = j + 1; ep = O[j0, c]
            if not ep > 0: continue
            stop = ep * (1 - sl / 100); tpl = ep * (1 + tp / 100) if tp > 0 else 1e30; peak = ep; r = np.nan; k_ = j0; last = ep
            for k in range(j0, min(j0 + hold, T)):
                h = H[k, c]; l = L[k, c]; o = O[k, c]
                if not h > 0: continue
                k_ = k; last = C[k, c]
                if l <= stop:
                    px = o if (o < stop and k > j0) else stop
                    r = (px / ep - 1) * 100 - STOP_SLIP; break
                if h >= tpl:
                    px = o if (o > tpl and k > j0) else tpl
                    r = (px / ep - 1) * 100; break
                if tr > 0:
                    if h > peak: peak = h
                    s2 = peak * (1 - tr / 100)
                    if s2 > stop: stop = s2
            if r != r: r = (last / ep - 1) * 100
            if n < cap:
                ci[n] = c; ji[n] = j0; ki[n] = k_; rr[n] = (100 + r) * (1 - SLP / 100) / (1 + SLP / 100) - 100 - FEE; n += 1
            free = k_ + 1 + cd
    return ci[:n], ji[:n], ki[:n], rr[:n], n
MON = np.array([49.0, 38.0, 22.0])                     # 시대별 개월 수: 17-10~21-10 / 21-10~24-12 / 25-01~26-10
def era_stats(ji, rr, era, day):
    out = []
    for e in range(3):
        m = era[ji] == e; x = rr[m]; n = len(x)
        if n < 5: out.append(dict(n=n, avg=np.nan, win=np.nan, t=np.nan, eff=np.nan, pm=n / MON[e])); continue
        d = day[ji[m]]; u, inv = np.unique(d, return_inverse=True); dm = np.bincount(inv, weights=x) / np.bincount(inv)   # 같은 날 매수는 묶어서 (몰림 보정)
        t = dm.mean() / (dm.std(ddof=1) / np.sqrt(len(dm))) if len(dm) > 2 and dm.std() > 0 else np.nan
        cs = np.cumsum(x); dd = (cs - np.maximum.accumulate(np.maximum(cs, 0))).min()
        out.append(dict(n=n, avg=float(x.mean()), win=float((x > 0).mean() * 100), t=float(t), eff=float(cs[-1] / -dd) if dd < 0 else float(cs[-1]), pm=n / MON[e]))
    return out
def mask_of(f, spec, rng=None):
    m = f.get("liq").copy()
    for reg in (spec["reg"], spec.get("reg2")):
        if reg: a = f.get(reg[0]); m &= (a > reg[2]) if reg[1] == ">" else (a <= reg[2])
    if spec.get("null"):
        r = np.random.default_rng(spec["seed"]); m &= r.random(m.shape, dtype=np.float32) < spec["p"]
    for k, op, th, *_ in spec["c"]:
        a = f.get(k); m &= (a >= th) if op == ">=" else (a <= th)
    return m
def evaluate(f, spec, cap=400000):
    m = mask_of(f, spec); ex = spec["x"]
    ci, ji, ki, rr, n = simulate(m, f.O, f.H, f.L, f.C, float(ex["sl"]), float(ex["tp"]), float(ex["tr"]), int(ex["hold"]), int(ex.get("cd", 24)), cap)
    st = era_stats(ji, rr, f.era, f.day)
    hold = float(np.median(ki - ji + 1)) if n else np.nan
    return st, hold, n
