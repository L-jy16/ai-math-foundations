# 평가 체크리스트

| ID | PDF 쪽 | 항목 | 구현 | 기준 및 제출 증거 |
|---|---|---|---|---|
| L01 | 3 | 회전·스케일링·전단 | linear_algebra | 변환 단위 테스트, transforms.png |
| L02 | 3 | 행렬식·면적비 | linear_algebra | 좌표 면적비 상대 오차 ≤1%, 실험 JSON |
| L03 | 3 | Power Iteration | linear_algebra | eig 대비 ≤5%, 벡터 방향 및 잔차 검증 |
| L04 | 3,5 | SVD 비교 | linear_algebra | 유효 k, shape, 오차, 두 PNG |
| C01 | 3 | 중앙차분 | calculus | 절대 오차 ≤1e-4 |
| C02 | 3 | 등고선·그래디언트 | calculus | 해석값 일치, gradient.png |
| B01 | 3 | 2층 순전파 및 손계산 | backprop 및 노트북 | 모든 중간값과 shape |
| B02 | 3–4 | 연쇄 법칙 및 검증 | backprop 및 노트북 | 소수점 네 자리, 중심차분 |
| O01 | 4 | Vanilla GD | optimizer | 100회 후 반경 ≤0.1, PNG |
| O02 | 4 | 학습률과 발산 | optimizer | 축별 계수, 6개 실험, PNG |
| O03 | 4 | Momentum 비교 | optimizer | 두 함수의 경로·손실·거리 |
| P01 | 4 | 정규 PDF / 베르누이 PMF | probability 및 노트북 | 각각 두 분포와 PNG |
| P02 | 4 | Softmax | probability | 안정성, 합 오차 ≤1e-6 |
| P03 | 4 | MSE / CE와 MLE | 확률 노트북 | 가정과 단계별 유도 |
| R01 | 1–2,5–6 | 제출 파일·재현성·코드 품질 | 전체 | 저장된 노트북, PNG, 테스트 및 README |
| S01 | 1 | GitHub URL 제출 | 원격과 제출 채널 | 게시된 파일과 최종 제출 확인 |

보너스는 X01 Adam, X02 Newton, X03 정보 이론으로 분리한다. ID별 실제 결과와 판정은 [평가 보고서](../reports/evaluation_report.md)에 있다.
