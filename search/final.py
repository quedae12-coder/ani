# 최종 후보 점검: 학습 점수 상위 K개(상승/하락 각각)를 다시 돌려 매매 목록 → 건당 시드 5% 복리(현금 부족 건너뜀, 동시 보유 제한 없음) 시대별 수익·낙폭
#  선택은 학습 점수(17~21, 21~24)만 사용. 25~26은 여기서 처음 '채점'용으로만 봄
import os, sys, json, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feats import F, FEATS
import engine, gen
K = int(sys.argv[1]) if len(sys.argv) > 1 else 10
HERE = os.path.dirname(os.path.abspath(__file__))
D = pd.concat([pd.read_csv(p) for p in glob.glob(f"{HERE}/results/*.csv.gz")], ignore_index=True); D = D[D.spec.str.contains("\"v\":2")] if "v2" in sys.argv else D
f = F(); f.day = np.asarray(f.idx.values, dtype="datetime64[D]").astype(np.int64).astype(np.int32)
def trades(s):
    m = engine.mask_of(f, s); x = s["x"]
    ci, ji, ki, rr, n = engine.simulate(m, f.O, f.H, f.L, f.C, float(x["sl"]), float(x["tp"]), float(x["tr"]), int(x["hold"]), int(x.get("cd", 24)), 400000, int(x.get("lad", 0)), float(x.get("t1", 5)), float(x.get("t2", 10)), float(x.get("t3", 0)), float(x.get("fl", 1)))
    return ji, ki, rr
def seed(ji, ki, rr, lo, hi, w=0.05):
    sel = (ji >= lo) & (ji < hi); ji, ki, rr = ji[sel], ki[sel], rr[sel]
    ev = sorted([(j, 1, i) for i, j in enumerate(ji)] + [(k + 1, 0, i) for i, k in enumerate(ki)], key=lambda e: (e[0], -e[1]))
    cash, inv, op, e, sk = 1.0, 0.0, {}, [1.0], 0
    for t, k, i in ev:
        if k:
            sz = (cash + inv) * w
            if cash < sz: sk += 1; continue
            cash -= sz; inv += sz; op[i] = sz
        elif i in op: sz = op.pop(i); inv -= sz; cash += sz * (1 + rr[i] / 100); e.append(cash + inv)
    e = np.array(e); return (e[-1] - 1) * 100, (e / np.maximum.accumulate(e) - 1).min() * 100, len(ji) - sk, sk
B = [0, int(np.searchsorted(f.idx.values, np.datetime64("2021-10-26"))), int(np.searchsorted(f.idx.values, np.datetime64("2025-01-01"))), f.T]
for g, nm in (("up", "상승장용"), ("down", "하락장용")):
    X = D[(D.group == g) & (D.null == 0) & (D.score > 0)].sort_values("score", ascending=False).drop_duplicates("desc").head(K)
    print(f"\n===== {nm} 학습 점수 상위 {len(X)}개: 건당 시드 5% 복리 (시대마다 새로 시작) 수익 / 최대낙폭 / 실제 매수 건수")
    for r in X.itertuples():
        s = json.loads(r.spec); ji, ki, rr = trades(s)
        out = [seed(ji, ki, rr, B[e], B[e + 1]) for e in range(3)]
        print(f"  점수 {r.score:.2f} | {r.desc}")
        print("     " + " | ".join(f"{lab} {g_:+6.1f}% / {md:5.1f}% / {n}건(못삼 {sk})" for lab, (g_, md, n, sk) in zip(("17~21", "21~24", "25~26 봉인"), out)))
