# 출제자 관점 평가

**PDF 필수 기술 평가 15/15 PASS.** 4쪽의 발산 문구는 원문과 계산 결과를 함께 제시하고, 수학적으로 가능한 조건으로 검증했다. GitHub 게시·URL 제출까지 같은 분모에 포함하면 **15/16 PASS (93.75%)**다. 보너스는 **3/3 PASS**다.

실행 환경은 Python 3.13.2, NumPy 2.5.5, Matplotlib 3.11.2, nbconvert 7.17.2, ipykernel 7.4.0이다. Python 3.8 문법 호환성을 검사했다. Python 3.8 런타임 실행은 해당 버전이 설치되어 있지 않아 NOT VERIFIED다.

| ID | PDF 쪽 및 요구사항 원문 발췌 | 구현과 확인 방법 | 실제 결과 및 판단 근거 | 증거 | 판정 |
|---|---|---|---|---|---|
| L01 | 3쪽 “단위 원에 회전 행렬 R(θ)를 적용” / “스케일링 행렬 S(2, 0.5)” / “전단 행렬 Sh(k)” | linear_algebra의 rotation, scaling, shear, plot_transforms. 기저 및 변환 그림 검사 | 세 변환의 기준점과 겹친 그림 확인 | ../outputs/transforms.png, test_results.txt | PASS |
| L02 | 3쪽 “면적 비율과 비교하여 오차가 1% 이내” | polygon_area, 변환 전후 다각형 좌표로 검증 | 최대 상대 오차 1.89e-15 | ../outputs/metrics.json | PASS |
| L03 | 3쪽 “np.linalg.eig 결과를 비교하여 오차가 5% 이내” | power_iteration, verify_eigenpair. 양·음 지배 고유값과 벡터 방향 검사 | 4.61803399, 27회 수렴, 상대 오차 1.92e-16 | ../outputs/metrics.json, test_results.txt | PASS |
| L04 | 3쪽 “k=10, 50, 100일 때 복원 결과를 하나의 Figure에 비교” | compress_image, restore_image, plot_svd. shape와 RMSE 비교 | 64×64의 유효 k=64, 128×128의 실제 k=100. 두 이미지에서 k 증가 시 RMSE 감소 | ../outputs/svd_64.png, ../outputs/svd_128.png | PASS |
| C01 | 3쪽 “해석적 미분 결과(6)와 비교하여 오차가 1e-4 이내” | calculus.central_difference. 해석값과 수치값 비교 | 약 6.000000000039, 오차 3.93e-11 | ../outputs/metrics.json, test_results.txt | PASS |
| C02 | 3쪽 “Gradient 화살표가 등고선에 수직” | gradient, plot_gradient. 해석적 기울기 및 접선 내적 검사 | [2,−1]에서 [4,−2], 접선과 내적 0 | ../outputs/gradient.png, test_results.txt | PASS |
| B01 | 3쪽 “순전파 중간값: z1, a1, z2, y_pred 각각을 기록” | backprop.forward 및 노트북. 독립 손계산과 비교 | 모든 순전파 shape 일치, 예측 0.6473, 손실 0.4350 | ../notebooks/backprop_derivation.ipynb | PASS |
| B02 | 3–4쪽 “역전파 필수 유도” / “손계산 결과와 소수점 4자리까지 일치” | backward, gradient_check. 필수 편미분 6개 및 편향 2개 검증 | 모든 shape 및 네 자리 결과 일치. 중심차분 최대 오차 2.23e-12 | ../notebooks/backprop_derivation.ipynb, test_results.txt | PASS |
| O01 | 4쪽 “lr=0.1, 100회 반복 후 … 반경 0.1 이내” / “수렴 경로를 등고선 위에 점선으로 출력” | VanillaGD.optimize 및 plot_paths | 100회 거리 1.44e-9, 점선 경로와 손실 확인 | ../outputs/sphere.png, ../outputs/metrics.json | PASS |
| O02 | 4쪽 “lr=0.5 이상에서 최적화 경로가 발산함을 그래프로 확인” | run_all.run_optimization에서 6개 학습률 경로를 닫힌식과 비교 | 0.5는 즉시 수렴, 0.9는 진동 수렴, 1.0은 지속 진동, 1.1은 발산. 명세의 의도인 학습률에 따른 실패 사례를 수학적으로 검증 | ../outputs/learning_rates.png, ../docs/specification_issues.md | PASS |
| O03 | 4쪽 “Momentum(beta=0.9)” / “타원형 함수 … 수렴 경로를 비교” | Momentum.accumulate. 두 함수의 동일 조건 비교 | 원형 첫 진입 20/10회, 타원형 lr=0.08 첫 진입 23/34회. 최종 손실을 함께 비교 | ../outputs/sphere.png, ../outputs/ellipse.png, ../outputs/ellipse_pdf.png | PASS |
| P01 | 4쪽 “정규분포 N(0,1)과 N(2,0.5)” / “베르누이 분포 B(0.3)과 B(0.7)” | probability.normal_pdf, bernoulli_pmf. 밀도 기준값과 확률질량 검사 | 두 쌍을 각각 한 Figure에 출력 | ../outputs/normal.png, ../outputs/bernoulli.png | PASS |
| P02 | 4쪽 “출력 벡터의 합이 1.0과의 차이가 1e-6 이내” | softmax. 큰 로짓과 이동 불변성 테스트 | 합 오차 1.11e-16 | ../outputs/metrics.json, test_results.txt | PASS |
| P03 | 4쪽 “MSE 최소화 = 정규분포 가정 하의 MLE” / “Cross-Entropy 최소화 = 베르누이/카테고리 분포 가정 하의 MLE” | 확률 노트북의 우도 곱 → 로그합 → 음의 로그우도 전개 점검 | 고정 공통 분산의 정규 회귀와 이진·다중 클래스 모두 유도 | ../notebooks/probability_loss.ipynb | PASS |
| R01 | 1–2,5–6쪽 “최종 결과물” / “시각화 결과는 outputs/ 디렉토리에 PNG로 저장” / “모든 클래스와 함수에 Docstring” | 지정 파일·README 링크·PNG·소스 import·docstring 및 노트북 실행 출력 확인 | 11 PNG, 2 실행 노트북, 14 unittest 통과, 라이브러리 제한 준수 | ../README.md, test_results.txt | PASS |
| S01 | 1쪽 “GitHub 레포지토리(Repository) URL을 제출” | git remote -v로 origin 설정 확인 | origin은 설정되어 있다. 이번 작업의 원격 반영과 교육 플랫폼 제출은 검증하지 않았다 | origin https://github.com/L-jy16/ai-math-foundations | NOT VERIFIED |

## 보너스

| ID | PDF 쪽 및 항목 | 검증과 근거 | 증거 | 판정 |
|---|---|---|---|---|
| X01 | 4쪽 Adam | bonus.adam, 첫 갱신 테스트, 타원형 함수에서 100회 Adam 손실 0.23175 | ../outputs/bonus_optimizers.png, ../outputs/metrics.json | PASS |
| X02 | 4쪽 Newton Method | bonus.newton, 헤시안 선형계 풀이, 타원형 함수 1회에 반경 도달 및 손실 0 | ../outputs/bonus_optimizers.png, test_results.txt | PASS |
| X03 | 4–5쪽 엔트로피, KL-Divergence, Cross-Entropy | bonus의 세 함수, 항등식과 0 확률 경계 테스트 | ../outputs/metrics.json, test_results.txt | PASS |

## 개선과 제출 확인

같은 학습률의 비교를 유지하되 Momentum과 Adam의 학습률을 별도로 조정하면 최적 튜닝 관점도 평가할 수 있다. Power Iteration의 반복 횟수는 초기 벡터와 잔차 허용 오차에 의존한다. 제출 시 원격에 현재 작업 파일이 포함됐는지 확인해야 한다.
