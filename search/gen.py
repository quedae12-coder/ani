# 전략 무작위 생성 / 돌연변이. 기준값은 특징의 분위수로 정해서 어떤 지표든 공평하게
import json, numpy as np
from feats import FEATS
# v2: 상승/하락을 '비트 EMA50일(일봉급) 위/아래'로 확실히 나누고, 추가 장세 조건은 선택
BASE = {"up": ("bema:1200", ">", 0.0, "비트 EMA50일 위(상승추세)"), "down": ("bema:1200", "<=", 0.0, "비트 EMA50일 아래(하락추세)")}
REG = {"up": [None, ("bema:200", ">", 0.0, "비트 EMA200(1h) 위"), ("mbrd:200", ">", 50.0, "알트 절반 이상 EMA200 위"), ("mret:168", ">", 0.0, "알트 7일 중앙값 플러스")],
       "down": [None, ("bema:200", "<=", 0.0, "비트 EMA200(1h) 아래"), ("mbrd:200", "<=", 50.0, "알트 절반 미만 EMA200 위"), ("mret:168", "<=", 0.0, "알트 7일 중앙값 마이너스")]}
QS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
EX = dict(sl=[3, 5, 8, 12, 20], tp=[0, 5, 10, 20, 40], tr=[0, 5, 10, 20], hold=[12, 48, 168, 480])
KEYS = list(FEATS)
def q_table(f, n=3_000_000, seed=0):
    liq = f.get("liq"); jj, cc = np.nonzero(liq); r = np.random.default_rng(seed); s = r.choice(len(jj), min(n, len(jj)), replace=False); jj, cc = jj[s], cc[s]
    out = {}
    for k in KEYS:
        v = f.get(k)[jj, cc]; v = v[~np.isnan(v)]; out[k] = {q: float(np.quantile(v, q)) for q in QS}
    return out
def rand_cond(r, Q):
    k = KEYS[r.integers(len(KEYS))]; op = ">=" if r.random() < 0.5 else "<="
    q = float(r.choice([q for q in QS if (q >= 0.5 if op == ">=" else q <= 0.5)]))
    return [k, op, Q[k][q], q]
LAD = dict(t1=[3, 5, 8], t2=[10, 15, 20], t3=[0, 30, 40, 60], fl=[0, 1, 2])   # v4 분할 익절(40%/40%/20%) + 보호선
def rand_exit(r):
    x = {k: int(r.choice(v)) for k, v in EX.items()}
    if r.random() < 0.4: x.update(tp=0, tr=0, lad=1, **{k: int(r.choice(v)) for k, v in LAD.items()})
    return x
def new_spec(r, Q, group, null=False):
    g = REG[group][r.integers(4)]; s = dict(v=4, group=group, reg=list(BASE[group][:3]), reg2=list(g[:3]) if g else None, x=rand_exit(r))
    if null: s.update(null=1, seed=int(r.integers(1 << 30)), p=float(r.choice([0.0003, 0.001, 0.003, 0.01])), c=[])
    else: s["c"] = [rand_cond(r, Q) for _ in range(int(r.choice([1, 2, 2, 3, 3])))]
    return s
def mutate(r, Q, s):
    s = json.loads(json.dumps(s)); s["v"] = 4; w = r.integers(5)
    if w == 0 and s["c"]:                                         # 조건 하나 기준값 이동
        i = r.integers(len(s["c"])); k, op, _, q = s["c"][i]; qs = [x for x in QS if (x >= 0.5 if op == ">=" else x <= 0.5)]
        j = min(max(qs.index(q) + int(r.choice([-1, 1])), 0), len(qs) - 1); s["c"][i] = [k, op, Q[k][qs[j]], qs[j]]
    elif w == 1 and len(s["c"]) < 4: s["c"].append(rand_cond(r, Q))
    elif w == 2 and len(s["c"]) > 1: s["c"].pop(r.integers(len(s["c"])))
    elif w == 3:
        x = s["x"]
        if r.random() < 0.15:                                     # 매도 방식 전환 (단순 ↔ 분할)
            if x.get("lad"): x.update(lad=0, tp=int(r.choice(EX["tp"])), tr=int(r.choice(EX["tr"]))); [x.pop(k, None) for k in LAD]
            else: x.update(tp=0, tr=0, lad=1, **{k: int(r.choice(v)) for k, v in LAD.items()})
        else:
            ks = ["sl", "hold"] + (list(LAD) if x.get("lad") else ["tp", "tr"]); k = ks[r.integers(len(ks))]
            x[k] = int(r.choice(LAD[k] if k in LAD else EX[k]))
    else:
        g = REG[s["group"]][r.integers(4)]; s["reg2"] = list(g[:3]) if g else None
    return s
def describe(s):
    from feats import FEATS as FT
    nm = {x[0] + x[1]: x[3] for g in list(REG.values()) + [list(BASE.values())] for x in g if x}
    nm.update({"bema:200>": "비트 EMA200(1h) 위", "bema:200<=": "비트 EMA200(1h) 아래", "mbrd:200>": "알트 절반 이상 EMA200 위", "mbrd:200<=": "알트 절반 미만 EMA200 위", "mret:168>": "알트 7일 중앙값 플러스", "mret:168<=": "알트 7일 중앙값 마이너스"})
    reg = nm[s["reg"][0] + s["reg"][1]] + (" + " + nm[s["reg2"][0] + s["reg2"][1]] if s.get("reg2") else "")
    c = " & ".join(f"{FT[k]} {'≥' if op == '>=' else '≤'} {th:.3g}" for k, op, th, q in s.get("c", [])) if not s.get("null") else f"무작위(확률 {s['p']})"
    x = s["x"]; ex = f"손절{x['sl']} 익절{x['tp'] or '없음'} 트레일{x['tr'] or '없음'} 최대{x['hold']}h"
    if x.get("lad"): ex = f"손절{x['sl']} 분할익절 +{x['t1']}%·+{x['t2']}% 각40%, 나머지20% {('+' + str(x['t3']) + '%') if x['t3'] else '보유끝'} / 1차후 보호선 +{x['fl']}% 최대{x['hold']}h"
    return f"[{reg}] {c} | {ex}"
