# 무한 탐색 실행: python run.py --minutes 330 [--workers 4]
#  상승장용/하락장용 전략을 번갈아 생성 → 평가 → results/run_시각.csv.gz 에 계속 기록. 진행 상황 실시간 출력
#  선택 점수 = 17~21, 21~24 두 시대 '하루 단위 t값'의 작은 쪽 (25~26은 봉인: 기록만 하고 선택·돌연변이에 안 씀)
import os, sys, json, time, glob, argparse, multiprocessing as mp, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feats import F, FEATS
import engine, gen
ap = argparse.ArgumentParser(); ap.add_argument("--minutes", type=float, default=60); ap.add_argument("--workers", type=int, default=os.cpu_count()); ap.add_argument("--seed", type=int, default=None)
A = ap.parse_args(); HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "results"); os.makedirs(RES, exist_ok=True)
t0 = time.time(); f = F(); f.day = np.asarray(f.idx.values, dtype="datetime64[D]").astype(np.int64).astype(np.int32)
for k in FEATS: f.get(k)
Q = gen.q_table(f); print(f"[{time.time()-t0:5.0f}초] 데이터·특징 준비 끝 ({f.T}시간 x {f.N}종목, 특징 {len(FEATS)}개)", flush=True)
def work(s):
    try:
        st, hold, n = engine.evaluate(f, s)
    except Exception as e:
        return s, None, str(e)
    return s, (st, hold, n), None
def score(st):
    # v3: 선택 점수 = 17~21, 21~24 각 시대의 '실제 자금 흐름(건당 5% 복리, 현금 부족 건너뜀) 수익 ÷ 최대낙폭' 중 작은 값
    #     조건: 두 시대 각 30건 이상, 건당 평균 플러스, 하루 단위 t값 1 이상 (우연 걸러내기)
    a, b = st[0], st[1]
    if a["n"] < 30 or b["n"] < 30 or not (a["avg"] > 0 and b["avg"] > 0) or not (a["t"] >= 1 and b["t"] >= 1): return -9.0
    return float(min(a["eff"], b["eff"]))
def family(s): return s["group"] + "|" + ",".join(sorted(set(c[0] for c in s.get("c", []))))
ELITE = {"up": [], "down": []}                                    # (점수, spec) 상위 100
for p in glob.glob(f"{RES}/*.csv.gz"):                            # 이전 실행 결과로 엘리트 시작 (봉인 기간은 안 씀)
    try:
        d = pd.read_csv(p, usecols=["group", "null", "score", "spec"]); d = d[(d.null == 0) & (d.score > 0)].nlargest(300, "score")
        for r in d.itertuples():
            s_ = json.loads(r.spec)
            if s_.get("v") in (3, 4): ELITE[r.group].append((r.score, s_))      # 점수 방식이 같은 v3·v4 결과를 부모로 이어받음
    except Exception: pass
def prune(E):                                                       # 다양성: 같은 특징 조합(가족)은 엘리트에 최대 3개
    E.sort(key=lambda x: -x[0]); out, cnt = [], {}
    for sc_, s_ in E:
        fm = family(s_)
        if cnt.get(fm, 0) < 3: out.append((sc_, s_)); cnt[fm] = cnt.get(fm, 0) + 1
        if len(out) >= 100: break
    return out
for g in ELITE: ELITE[g] = prune(ELITE[g])
print(f"  이전 결과에서 엘리트 불러옴: 상승 {len(ELITE['up'])} / 하락 {len(ELITE['down'])}", flush=True)
rng = np.random.default_rng(A.seed if A.seed is not None else int(time.time()))
def make(g):
    u = rng.random()
    if u < 0.15: return gen.new_spec(rng, Q, g, null=True)
    if u < 0.55 or len(ELITE[g]) < 20: return gen.new_spec(rng, Q, g)
    top = ELITE[g][:50]; s = top[int(rng.integers(len(top)))][1]
    for _ in range(int(rng.integers(1, 3))): s = gen.mutate(rng, Q, s)
    return s
NTOT = {'up0': 0, 'up1': 0, 'down0': 0, 'down1': 0, 'v': 4}
out = os.path.join(RES, f"run_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}.csv.gz"); rows = []; seen = set(); done = 0; t1 = time.time()
COLS = ["group", "null", "score", "desc", "hold", "n"] + [f"{m}{e}" for e in ("A", "B", "C") for m in ("n", "avg", "win", "t", "eff", "pm", "g", "md")] + ["spec"]
def flush():
    if rows: pd.DataFrame(rows, columns=COLS).to_csv(out, index=False, compression="gzip")
ctx = mp.get_context("fork")
with ctx.Pool(A.workers) as pool:
    while time.time() - t0 < A.minutes * 60:
        batch = []
        while len(batch) < A.workers * 8:
            s = make("up" if rng.random() < 0.5 else "down"); key = json.dumps(s, sort_keys=True)
            if key in seen: continue
            seen.add(key); batch.append(s)
        for s, res, err in pool.imap_unordered(work, batch):
            done += 1
            if res is None: continue
            st, hold, n = res; sc = score(st) if not s.get("null") else score(st)
            if sc > 0 or (s.get("null") and rng.random() < 0.2):     # 저장: 선택 기준 통과한 전략 + 무작위 기준선 20% 표본 (파일 크기 줄이기, 나머지는 개수만 셈)
                rows.append([s["group"], int(bool(s.get("null"))), round(sc, 3), gen.describe(s), hold, n] + [round(st[e].get(m, np.nan), 4) if st[e].get(m, np.nan) == st[e].get(m, np.nan) else None for e in range(3) for m in ("n", "avg", "win", "t", "eff", "pm", "g", "md")] + [json.dumps(s, separators=(",", ":"))])
            NTOT[s["group"] + ("0" if not s.get("null") else "1")] += 1
            if not s.get("null") and sc > 0:
                E = ELITE[s["group"]]; E.append((sc, s)); ELITE[s["group"]] = prune(E)
        if done % (A.workers * 40) < A.workers * 8:
            flush(); el = time.time() - t1
            bu = ELITE["up"][0][0] if ELITE["up"] else 0; bd = ELITE["down"][0][0] if ELITE["down"] else 0
            print(f"[{(time.time()-t0)/60:6.1f}분] 평가 {done:,}개 ({done/el*3600:,.0f}개/시간) | 최고 점수 상승 {bu:.2f} / 하락 {bd:.2f} | 통과(점수>0) {sum(r[2] > 0 for r in rows if not r[1]):,} / 시도 {NTOT['up0'] + NTOT['down0']:,}", flush=True)
flush(); json.dump(NTOT, open(out.replace(".csv.gz", "_count.json"), "w")); print(f"끝: {done:,}개 평가 {NTOT}, 저장 {out}", flush=True)
