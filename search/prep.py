# 무한 탐색용 데이터 준비: 저장소의 1시간봉(old60: 2017-09~2021-10, minute60: 2021-10~) → float32 패널 (cache/panel.npz)
import os, glob, time, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.join(ROOT, "search", "cache"); os.makedirs(OUT, exist_ok=True)
EXCL = {"KRW-USDT", "KRW-USDC", "KRW-USDE", "KRW-USD1", "KRW-USDS", "KRW-USDG", "KRW-RLUSD", "KRW-PYUSD", "KRW-EURC", "KRW-DAI", "KRW-TUSD"}
t0 = time.time(); D = {}
for f in sorted(glob.glob(f"{ROOT}/minute60/KRW-*.csv.gz")):
    tk = os.path.basename(f)[:-7]
    if tk in EXCL: continue
    a = pd.read_csv(f, index_col=0, parse_dates=True)
    o = f"{ROOT}/old60/{tk}.csv.gz"
    if os.path.exists(o):
        b = pd.read_csv(o, parse_dates=["t"]).set_index("t")
        if len(b): a = pd.concat([b[b.index < a.index[0]], a])
    D[tk] = a[~a.index.duplicated()].sort_index().astype("float64")
idx = pd.date_range("2017-09-25 12:00", max(d.index[-1] for d in D.values()), freq="h")
TK = sorted(D); arr = {k: np.full((len(idx), len(TK)), np.nan, np.float32) for k in ("open", "high", "low", "close", "volume")}
for j, tk in enumerate(TK):
    d = D[tk].reindex(idx)
    # v4: 거래가 없던 1시간봉(업비트는 봉을 안 만듦) = 가격 그대로·거래량 0 으로 채움 (최대 24시간, 그 이상은 거래정지로 보고 빈칸 유지)
    c = d.close; fv, lv = c.first_valid_index(), c.last_valid_index()
    cf = c.ffill(limit=24).where((d.index >= fv) & (d.index <= lv))
    for k in ("open", "high", "low"): d[k] = d[k].fillna(cf)
    d["volume"] = d.volume.fillna(0).where(cf.notna()); d["close"] = cf
    for k in arr: arr[k][:, j] = d[k].values
np.savez(f"{OUT}/panel.npz", idx=idx.values.astype("datetime64[h]").astype(np.int64), tk=np.array(TK), **arr)
print(f"패널 {len(idx)}시간 x {len(TK)}종목, {idx[0]} ~ {idx[-1]}, {time.time()-t0:.0f}초", flush=True)
