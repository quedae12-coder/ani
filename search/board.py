# 결과 정리: python board.py → 상승/하락 각각 학습점수 상위 전략 + 봉인 기간(25~26) 성적, 무작위 기준선과 비교. board.md 로도 저장
import os, glob, json, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); fs = sorted(glob.glob(f"{HERE}/results/*.csv.gz"))
D = pd.concat([pd.read_csv(p) for p in fs], ignore_index=True) if fs else pd.DataFrame()
if len(D): D = D[D.spec.str.contains('"v":4')]              # v4(데이터 빈칸 채움 + 분할 익절 추가)만 정리. 이전 버전 결과는 파일에 남아 있음
cnt = {}
for p in glob.glob(f"{HERE}/results/*_count.json"):
    z = json.load(open(p))
    if z.get("v") != 4: continue
    for k, v in z.items():
        if k != "v": cnt[k] = cnt.get(k, 0) + v
L = [f"# 무한 탐색 결과 ({pd.Timestamp.now(tz='Asia/Seoul'):%Y-%m-%d %H:%M} 기준)", "",
     f"- 평가한 전략: 상승장용 {cnt.get('up0', 0):,}개 / 하락장용 {cnt.get('down0', 0):,}개, 무작위 기준선 {cnt.get('up1', 0) + cnt.get('down1', 0):,}개 (결과 파일 {len(fs)}개)",
     "- 장세: 상승장용 = 비트 EMA50일(일봉급) 위에서만 매수, 하락장용 = 아래에서만 매수 (+ 추가 장세 조건은 탐색이 고름). 매도: 단순(손절·익절·트레일) 또는 분할 익절(40/40/20 + 보호선) 중 탐색이 고름. 무작위 기준선은 20% 표본만 저장",
     "- 선택 점수 = 17~21년·21~24년 두 시대 각각 '건당 시드 5% 복리(현금 부족 건너뜀) 수익 ÷ 최대낙폭' 중 작은 값 (두 시대 모두 건당 플러스·하루 단위 t값 1 이상·각 30건 이상). 25~26년은 봉인 — 선택에 안 쓰고 마지막 채점만",
     "- 비용 포함(수수료 왕복 0.1% + 슬리피지 매수·매도 각 0.2% + 손절 밀림 0.16%), 1시간봉, 다음 봉 시가 매수, 같은 봉 손절 우선", ""]
def tbl(x):
    h = "| 점수 | 전략 | 17~21 건/평균/승률/5%복리·낙폭 | 21~24 건/평균/승률/5%복리·낙폭 | **25~26(봉인)** 건/평균/승률/5%복리·낙폭 | 월건수(25~26) |\n|---|---|---|---|---|---|"
    r = [f"| {s.score:.2f} | {s.desc} | {s.nA:.0f} / {s.avgA:+.2f}% / {s.winA:.0f}% / {s.gA:+.0f}%·{s.mdA:.0f}% | {s.nB:.0f} / {s.avgB:+.2f}% / {s.winB:.0f}% / {s.gB:+.0f}%·{s.mdB:.0f}% | **{s.nC:.0f} / {s.avgC:+.2f}% / {s.winC:.0f}% / {s.gC:+.0f}%·{s.mdC:.0f}%** | {s.pmC:.1f} |" if s.nC == s.nC and s.nC >= 5
         else f"| {s.score:.2f} | {s.desc} | {s.nA:.0f} / {s.avgA:+.2f}% | {s.nB:.0f} / {s.avgB:+.2f}% | (25~26 거래 없음) | 0 |" for s in x.itertuples()]
    return "\n".join([h] + r)
if len(D):
    for g, nm in (("up", "상승장용"), ("down", "하락장용")):
        X = D[(D.group == g) & (D.null == 0) & (D.score > 0)].sort_values("score", ascending=False).drop_duplicates("desc")
        X = X.assign(fam=X.spec.map(lambda z: ",".join(sorted(set(c[0] for c in json.loads(z).get("c", [])))))).groupby("fam", sort=False).head(2)   # 같은 가족은 2개까지만 표시
        N0 = D[(D.group == g) & (D.null == 1)]
        L += [f"## {nm}: 학습 점수 상위 30", "", tbl(X.head(30)), ""]
        for lab, s in (("상위 30", X.head(30)), ("상위 100", X.head(100)), ("전체 통과", X)):
            if len(s): L.append(f"- {lab} ({len(s)}개): 봉인 기간 5% 복리 수익 중앙값 {s.gC.median():+.1f}% (낙폭 중앙값 {s.mdC.median():.1f}%), 건당 평균 중앙값 {s.avgC.median():+.2f}%, 봉인 기간 플러스 비율 {(s.gC > 0).mean()*100:.0f}%")
        Np = N0[N0.score > 0]
        L += [f"- 무작위 기준선 {len(N0):,}개 중 선택 기준 통과 {len(Np)}개 ({len(Np)/max(len(N0),1)*100:.1f}%), 통과한 것들의 봉인 기간 5% 복리 수익 중앙값 {Np.gC.median() if len(Np) else float('nan'):+.1f}%, 건당 평균 중앙값 {Np.avgC.median() if len(Np) else float('nan'):+.2f}%", ""]
open(f"{HERE}/board.md", "w").write("\n".join(L)); print("\n".join(L[:60]))
