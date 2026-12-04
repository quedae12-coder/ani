# 무한 탐색 (업비트 원화 알트, 1시간봉 2017-09 ~ 2026-10)
- 상승장용 / 하락장용 전략을 특징 48개 + 매도 조건 조합으로 무작위 생성·돌연변이하며 계속 평가
- 선택 점수: 17~21년, 21~24년 두 시대 하루 단위 t값의 작은 쪽. 25~26년은 봉인(선택·돌연변이에 사용 안 함)
- 결과: board.md (상위 전략 + 봉인 기간 성적 + 무작위 기준선 비교), results/*.csv.gz
- 로컬 실행: python search/prep.py && python search/run.py --minutes 60 && python search/board.py
