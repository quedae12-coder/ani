# 전략 1개 평가: 진입 조건(특징 조합 + 장세) → 다음 1시간봉 시가 매수 → 손절/익절/트레일링/보유시간 청산 (1시간봉, 손절 우선, 보수적)
import json, numpy as np, numba as nb
FEE, SLP, STOP_SLIP = 0.1, 0.2, 0.16
@nb.njit(cache=True)
def simulate(mask, O, H, L, C, sl, tp, tr, hold, cd, cap, lad=0, t1=5.0, t2=10.0, t3=0.0, fl=1.0):
    T, N = mask.shape; ci = np.empty(cap, np.int32); ji = np.empty(cap, np.int32); ki = np.empty(cap, np.int32); rr = np.empty(cap, np.float32); n = 0
    for c in range(N):
        free = 0
        for j in range(T - 1):
            if j < free or not mask[j, c]: continue
            j0 = j + 1; ep = O[j0, c]
            if not ep > 0: continue
            stop = ep * (1 - sl / 100); tpl = ep * (1 + tp / 100) if tp > 0 else 1e30; peak = ep; r = np.nan; k_ = j0; last = ep
            real = 0.0; rem = 1.0; h1 = False; h2 = False; line = ep * (1 + fl / 100); p3 = ep * (1 + t3 / 100) if t3 > 0 else 1e30
            for k in range(j0, min(j0 + hold, T)):
                h = H[k, c]; l = L[k, c]; o = O[k, c]
                if not h > 0: continue
                k_ = k; last = C[k, c]
                if lad == 1:                                   # v4 분할 익절: t1%에 40%, t2%에 40%, 남은 20%는 t3%(0이면 보유기간 끝) / 1차 후 보호선 +fl% (손절·보호선 먼저 = 보수적)
                    if not h1 and l <= stop:
                        px = o if (o < stop and k > j0) else stop
                        r = (px / ep - 1) * 100 - STOP_SLIP; break
                    if h1 and l <= line:
                        px = o if (o < line and k > j0) else line
                        r = real + rem * ((px / ep - 1) * 100); break
                    if h2 and h >= p3:
                        r = real + rem * t3; break
                    hit = False
                    if not h1 and h >= ep * (1 + t1 / 100): real += 0.4 * t1; rem = 0.6; h1 = True; hit = True
                    if not h2 and h >= ep * (1 + t2 / 100): real += 0.4 * t2; rem = 0.2; h2 = True; hit = True
                    if h2 and h >= p3:
                        r = real + rem * t3; break
                    if hit and last <= line:
                        r = real + rem * ((last / ep - 1) * 100); break
                    continue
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
            if r != r: r = (real + rem * ((last / ep - 1) * 100)) if lad == 1 else (last / ep - 1) * 100
            if n < cap:
                ci[n] = c; ji[n] = j0; ki[n] = k_; rr[n] = (100 + r) * (1 - SLP / 100) / (1 + SLP / 100) - 100 - FEE; n += 1
            free = k_ + 1 + cd
    return ci[:n], ji[:n], ki[:n], rr[:n], n
@nb.njit(cache=True)
def port(ji, ki, rr, lo, hi, w):
    """건당 시드 w 복리, 현금 부족하면 건너뜀. [lo, hi) 시대 안에서 산 것만. (수익%, 최대낙폭%)"""
    idx = np.where((ji >= lo) & (ji < hi))[0]; n = len(idx)
    if n == 0: return 0.0, 0.0
    t = np.empty(2 * n, np.int64); kind = np.empty(2 * n, np.int8); who = np.empty(2 * n, np.int64)
    for a in range(n):
        i = idx[a]; t[2 * a] = ji[i] * 2 + 1; kind[2 * a] = 1; who[2 * a] = i      # 같은 시각이면 청산(짝수) 먼저
        t[2 * a + 1] = (ki[i] + 1) * 2; kind[2 * a + 1] = 0; who[2 * a + 1] = i
    o = np.argsort(t, kind="mergesort"); cash = 1.0; inv = 0.0; size = np.zeros(len(ji)); peak = 1.0; mdd = 0.0
    for q in o:
        i = who[q]
        if kind[q] == 1:
            sz = (cash + inv) * w
            if cash >= sz: cash -= sz; inv += sz; size[i] = sz
        elif size[i] > 0:
            inv -= size[i]; cash += size[i] * (1 + rr[i] / 100); size[i] = 0.0
            eq = cash + inv
            if eq > peak: peak = eq
            d = eq / peak - 1
            if d < mdd: mdd = d
    return (cash + inv - 1) * 100, mdd * 100
MON = np.array([49.0, 38.0, 22.0])                     # 시대별 개월 수: 17-10~21-10 / 21-10~24-12 / 25-01~26-10
def era_stats(ji, rr, era, day, ki=None, bounds=None):
    out = []
    for e in range(3):
        m = era[ji] == e; x = rr[m]; n = len(x)
        if n < 5: out.append(dict(n=n, avg=np.nan, win=np.nan, t=np.nan, eff=np.nan, pm=n / MON[e])); continue
        d = day[ji[m]]; u, inv = np.unique(d, return_inverse=True); dm = np.bincount(inv, weights=x) / np.bincount(inv)   # 같은 날 매수는 묶어서 (몰림 보정)
        t = dm.mean() / (dm.std(ddof=1) / np.sqrt(len(dm))) if len(dm) > 2 and dm.std() > 0 else np.nan
        cs = np.cumsum(x); dd = (cs - np.maximum.accumulate(np.maximum(cs, 0))).min()
        g, md = port(ji, ki, rr, bounds[e], bounds[e + 1], 0.05)                  # 실제 자금 흐름(건당 5%)으로 수익÷낙폭
        out.append(dict(n=n, avg=float(x.mean()), win=float((x > 0).mean() * 100), t=float(t), eff=float(g / -md) if md < 0 else float(g), pm=n / MON[e], g=float(g), md=float(md)))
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
    ci, ji, ki, rr, n = simulate(m, f.O, f.H, f.L, f.C, float(ex["sl"]), float(ex["tp"]), float(ex["tr"]), int(ex["hold"]), int(ex.get("cd", 24)), cap,
                                 int(ex.get("lad", 0)), float(ex.get("t1", 5)), float(ex.get("t2", 10)), float(ex.get("t3", 0)), float(ex.get("fl", 1)))
    if not hasattr(f, "bounds"): f.bounds = np.array([0, int(np.argmax(f.era == 1)), int(np.argmax(f.era == 2)), f.T], np.int64)
    st = era_stats(ji, rr, f.era, f.day, ki, f.bounds)
    hold = float(np.median(ki - ji + 1)) if n else np.nan
    return st, hold, n
