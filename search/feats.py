# 특징(지표) 계산: 모두 '그 1시간봉 마감 시점에 알 수 있는 값' (float32, 시간 x 종목). 필요할 때 계산해 캐시
import os, numpy as np, pandas as pd
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
class F:
    def __init__(self):
        z = np.load(f"{CACHE}/panel.npz")
        self.idx = pd.to_datetime(z["idx"].astype("datetime64[h]")); self.tk = list(z["tk"])
        self.O, self.H, self.L, self.C, self.V = (z[k] for k in ("open", "high", "low", "close", "volume"))
        self.T, self.N = self.C.shape; self._c = {}
        self.bi = self.tk.index("KRW-BTC")
        self.era = np.select([self.idx < "2021-10-26", self.idx < "2025-01-01"], [0, 1], 2).astype(np.int8)
    def df(self, a): return pd.DataFrame(a, index=self.idx)
    def get(self, key):
        if key not in self._c: self._c[key] = self._make(key)
        return self._c[key]
    def _make(self, key):
        k, *p = key.split(":"); p = [int(x) if x.lstrip("-").isdigit() else x for x in p]
        C, H, L, V = self.C, self.H, self.L, self.V; f32 = lambda x: np.asarray(x, dtype=np.float32)
        if k == "val24": return f32(self.df(np.nan_to_num(C) * np.nan_to_num(V)).rolling(24, min_periods=24).sum().values)
        if k == "liq": return self.get("val24") >= 10e8
        if k == "ret":                                   # n시간 수익률 %
            n = p[0]; return f32((C / self.df(C).shift(n).values - 1) * 100)
        if k == "ema_d":                                 # EMA 대비 거리 %
            e = self.df(C).ewm(span=p[0], adjust=False, min_periods=p[0]).mean().values; return f32((C / e - 1) * 100)
        if k == "ema_x":                                 # 짧은 EMA / 긴 EMA - 1 %
            a = self.df(C).ewm(span=p[0], adjust=False, min_periods=p[1]).mean().values; b = self.df(C).ewm(span=p[1], adjust=False, min_periods=p[1]).mean().values
            return f32((a / b - 1) * 100)
        if k == "hh":                                    # 직전 n시간 최고가 대비 종가 % (양수 = 돌파)
            m = self.df(H).rolling(p[0], min_periods=p[0]).max().shift(1).values; return f32((C / m - 1) * 100)
        if k == "ll":                                    # 직전 n시간 최저가 대비 종가 %
            m = self.df(L).rolling(p[0], min_periods=p[0]).min().shift(1).values; return f32((C / m - 1) * 100)
        if k == "rsi":                                   # RSI (tf시간 봉, 14)
            tf = p[0]; c = self.df(C) if tf == 1 else self.df(C).iloc[tf - 1::tf]
            d = c.diff(); up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean(); dn = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
            r = 100 - 100 / (1 + up / dn); return f32(r.reindex(self.idx).ffill(limit=tf).values)
        if k == "bbp":                                   # 볼린저 %b (n시간 창)
            c = self.df(C); m = c.rolling(p[0], min_periods=p[0]).mean(); s = c.rolling(p[0], min_periods=p[0]).std(); return f32(((c - m) / (2 * s)).values)
        if k == "bbw":                                   # 볼린저 폭 % 의 자기 과거 대비 순위(0~1, 낮을수록 수축)
            c = self.df(C); w = (c.rolling(p[0], min_periods=p[0]).std() / c.rolling(p[0], min_periods=p[0]).mean())
            return f32(w.rolling(p[0] * 10, min_periods=p[0] * 3).rank(pct=True).values)
        if k == "volr":                                  # 최근 k시간 거래량 / 직전 n시간 평균의 k시간분
            v = self.df(np.nan_to_num(V)); a = v.rolling(p[0], min_periods=p[0]).sum(); b = v.rolling(p[1], min_periods=p[1] // 2).mean().shift(p[0]) * p[0]
            return f32((a / b.replace(0, np.nan)).values)
        if k == "dd":                                    # n시간 최고가 대비 낙폭 %
            m = self.df(H).rolling(p[0], min_periods=p[0] // 3).max().values; return f32((C / m - 1) * 100)
        if k == "xr":                                    # n시간 수익률의 유동성 코인 내 순위 (0~1, 1=가장 강함)
            r = self.df(np.where(self.get("liq"), self.get(f"ret:{p[0]}"), np.nan)); return f32(r.rank(axis=1, pct=True).values)
        if k == "wick":                                  # 그 봉 아래꼬리 / 전체 길이
            rng = H - L
            with np.errstate(all="ignore"): return f32(np.where(rng > 0, (np.minimum(self.O, C) - L) / rng, np.nan))
        if k == "body":                                  # 그 봉 몸통 % (양봉 +)
            return f32((C / self.O - 1) * 100)
        if k == "mret":                                  # 시장: 유동성 알트 n시간 수익률 중앙값 (모든 종목에 같은 값)
            r = np.where(self.get("liq"), self.get(f"ret:{p[0]}"), np.nan); m = np.nanmedian(r, axis=1); return f32(np.repeat(m[:, None], self.N, 1))
        if k == "mbrd":                                  # 시장: 유동성 코인 중 EMA n 위 비율 %
            e = self.get(f"ema_d:{p[0]}"); liq = self.get("liq"); a = ((e > 0) & liq).sum(1) / np.maximum(liq.sum(1), 1) * 100
            a = np.where(liq.sum(1) >= 15, a, np.nan); return f32(np.repeat(a[:, None], self.N, 1))
        if k == "bret":                                  # 시장: 비트 n시간 수익률
            r = self.get(f"ret:{p[0]}")[:, self.bi]; return f32(np.repeat(r[:, None], self.N, 1))
        if k == "bema":                                  # 시장: 비트 EMA n 대비 거리 %
            r = self.get(f"ema_d:{p[0]}")[:, self.bi]; return f32(np.repeat(r[:, None], self.N, 1))
        raise KeyError(key)
# 탐색에 쓰는 특징 목록 (이름: 설명)
FEATS = {
 "ret:1": "1시간 등락", "ret:4": "4시간 등락", "ret:24": "24시간 등락", "ret:72": "3일 등락", "ret:168": "7일 등락", "ret:720": "30일 등락",
 "ema_d:20": "EMA20(1h) 대비", "ema_d:50": "EMA50(1h) 대비", "ema_d:200": "EMA200(1h) 대비", "ema_d:480": "EMA20일 대비", "ema_d:1200": "EMA50일 대비",
 "ema_x:20:50": "EMA20/50(1h)", "ema_x:50:200": "EMA50/200(1h)", "ema_x:240:1200": "EMA10일/50일",
 "hh:24": "24h 고점 돌파도", "hh:72": "3일 고점 돌파도", "hh:168": "7일 고점 돌파도", "hh:480": "20일 고점 돌파도", "hh:1440": "60일 고점 돌파도",
 "ll:24": "24h 저점 대비", "ll:168": "7일 저점 대비", "ll:720": "30일 저점 대비",
 "rsi:1": "RSI 1h", "rsi:4": "RSI 4h", "rsi:24": "RSI 일봉",
 "bbp:20": "볼린저%b 1h", "bbp:80": "볼린저%b 4h급", "bbp:480": "볼린저%b 일봉급",
 "bbw:80": "볼린저폭 수축 4h급", "bbw:480": "볼린저폭 수축 일봉급",
 "volr:1:168": "1h 거래량 배수", "volr:4:168": "4h 거래량 배수", "volr:24:720": "24h 거래량 배수",
 "dd:720": "30일 고점 대비 낙폭", "dd:2160": "90일 고점 대비 낙폭",
 "xr:24": "24h 상대강도 순위", "xr:168": "7일 상대강도 순위", "xr:720": "30일 상대강도 순위",
 "wick": "아래꼬리 비율", "body": "1h 몸통",
 "mret:4": "알트 4h 중앙값", "mret:24": "알트 24h 중앙값", "mret:168": "알트 7일 중앙값",
 "mbrd:200": "알트 EMA200 위 비율", "bret:24": "비트 24h", "bret:168": "비트 7일", "bema:200": "비트 EMA200(1h) 대비", "bema:1200": "비트 EMA50일 대비",
}
