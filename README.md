# ai-math-foundations

NumPy로 선형 변환, 미분, 역전파, 최적화와 확률적 손실의 연결을 실험한다. 과제의 목표는 **수식 → 독립 검증 → 실험 해석**을 스스로 설명하는 것이다. 선형대수는 데이터 변환을, 미분과 역전파는 손실의 변화량을, 최적화는 그 변화량을 사용한 파라미터 갱신을 다룬다.

## 환경과 구조

Python 3.8+, NumPy 1.21+, Matplotlib 3.4+를 대상으로 작성했다. 실제 실행 환경은 Python 3.13.2, NumPy 2.5.5, Matplotlib 3.11.2다. 전역 시드는 42다. 노트북 실행 도구는 requirements-notebooks.txt에 분리했다.

| 경로 | 내용 |
|---|---|
| src/ | 선형대수, 미적분, 역전파, 최적화, 확률 수치 함수 |
| notebooks/ | 역전파 손계산, 분포와 손실 함수 유도 및 실행 결과 |
| tests/ | 표준 라이브러리 unittest 검증 |
| scripts/run_all.py | 전체 실험 및 PNG·JSON 생성 |
| data/ | 실험 이미지 생성 방법과 출처 |
| outputs/ | PNG 및 실측 지표 |
| docs/, reports/ | 과제 해석, 평가 기준, 발표 및 검증 기록 |

## 설치와 실행

저장소 루트에서 실행한다. Windows에서는 활성화 명령으로 `.venv\Scripts\activate`를 사용한다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/run_all.py
python -m unittest discover -s tests -v
python -m pip install -r requirements-notebooks.txt
python -m nbconvert --to notebook --execute --inplace notebooks/backprop_derivation.ipynb notebooks/probability_loss.ipynb
```

## 선형대수

회전, 스케일링, 전단의 좌표 면적비와 행렬식 절댓값이 1e-14 이내에서 일치한다. 스케일링으로 가로는 두 배, 세로는 절반이 되어 면적비가 1이다. Power Iteration은 27회에 고유값 4.61803399로 수렴했다. eig 대비 상대 오차는 1.92e-16이다. 고유벡터는 정규화한 내적의 절댓값으로 방향을 비교했다.

![단위 원의 회전, 스케일링과 전단](outputs/transforms.png)

| 이미지 | 요청 k | 유효 k | 복원 RMSE | 저장 수치 수 |
|---|---:|---:|---:|---:|
| 64×64 (원본 4,096) | 10 | 10 | 0.06030 | 1,290 |
| | 50 | 50 | 0.00663 | 6,450 |
| | 100 | 64 | 5.45e-16 | 8,256 |
| 128×128 (원본 16,384) | 10 | 10 | 0.06720 | 2,570 |
| | 50 | 50 | 0.03329 | 12,850 |
| | 100 | 100 | 0.00710 | 25,700 |

$k$가 커질수록 손실되는 특이값 성분이 줄지만 저장하는 수의 개수 $k(m+n+1)$가 늘어난다. 위 표는 배열 원소 수를 비교한다. PNG 파일 크기는 인코딩과 자료형에도 영향을 받는다.

![64×64 SVD 복원](outputs/svd_64.png)
![128×128 SVD 복원](outputs/svd_128.png)

## 미적분

$x=3$에서 $x^2$를 중심차분한 결과는 약 6.00000000004다. 해석적 미분은 도함수 $2x$를 구한 후 값을 대입하며, 중심차분은 두 함수 평가의 차이로 기울기를 근사한다. 등고선을 따라 움직이는 접선 $v$에서는 함수값이 일정하므로 $\nabla f\cdot v=0$이다.

![등고선과 그래디언트](outputs/gradient.png)

## 역전파

[역전파 노트북](notebooks/backprop_derivation.ipynb)에서 $z_1=W_1x+b_1$, $a_1=\sigma(z_1)$, $z_2=W_2a_1+b_2$를 계산한다. 예측 양성 확률은 0.6473, BCE 손실은 0.4350이다. sigmoid와 BCE를 합치면 출력층 로짓의 기울기는 $\hat y-y$다. 독립 스칼라 손계산과 NumPy가 모든 체크포인트에서 소수점 네 자리까지 일치했고, 중심차분과의 최대 오차는 2.23e-12였다.

## 최적화

시작점 (5,5), 반복 100회, Momentum은 $\beta=0.9$로 설정했다.

| 함수, 학습률 | 방법 | 반경 0.1 첫 진입 | 최종 거리 | 최종 손실 |
|---|---|---:|---:|---:|
| 원형, 0.1 | Vanilla GD | 20회 | 1.44e-9 | 2.07e-18 |
| 원형, 0.1 | Momentum | 10회 | 0.02016 | 0.000407 |
| 타원형, 0.08 | Vanilla GD | 23회 | 1.34e-7 | 1.79e-14 |
| 타원형, 0.08 | Momentum | 34회 | 0.03822 | 0.00897 |
| 타원형, 0.05 | Vanilla GD | 38회 | 0.000133 | 1.76e-8 |
| 타원형, 0.05 | Momentum | 65회 | 0.01988 | 0.000805 |

Momentum은 원형 실험에서 반경 안으로 먼저 진입했지만 관성에 따른 진동으로 100회 최종 손실은 더 컸다. 타원형 결과에서는 같은 학습률의 Vanilla GD가 두 기준에서 모두 앞섰다. $f=x^2+10y^2$에서 Vanilla GD는 축별로 $1-2lr$, $1-20lr$를 곱하므로, 0.05에서 (y)는 첫 스텝에 0으로, 0.08에서 (y)는 부호를 번갈아 바꾸며 줄어든다.

| 원형 함수 학습률 | 수렴 유형 | 100회 후 거리 |
|---:|---|---:|
| 0.01 | 단조 수렴 | 0.93776 |
| 0.1 | 단조 수렴 | 1.44e-9 |
| 0.5 | 한 스텝에 수렴 | 0 |
| 0.9 | 진동 수렴 | 1.44e-9 |
| 1.0 | 지속 진동 | 7.07107 |
| 1.1 | 진동하며 발산 | 5.86e8 |

![학습률별 좌표와 손실](outputs/learning_rates.png)
![원형 함수의 옵티마이저 비교](outputs/sphere.png)
![타원형 함수에서 학습률 0.08의 비교](outputs/ellipse.png)
![타원형 함수에서 PDF 예시 학습률 0.05의 비교](outputs/ellipse_pdf.png)

## 확률과 손실

[확률·손실 노트북](notebooks/probability_loss.ipynb)에서 N(0,1), N(2,0.5)의 밀도와 B(0.3), B(0.7)의 질량을 비교한다. 정규분포 표기의 두 번째 인자는 분산이다. 독립 정규 오차의 공통 분산을 고정하면 최대우도추정은 MSE 최소화와 같고, 독립 베르누이 또는 범주형 관측에서는 각각 이진 또는 범주형 Cross-Entropy 최소화와 같다. 큰 로짓 [10000,10001,10002]에서 Softmax의 출력 합 오차는 1.11e-16이다.

![정규분포 밀도 비교](outputs/normal.png)
![베르누이 확률질량 비교](outputs/bernoulli.png)

## 검증과 명세 해석

- [테스트 로그](reports/test_results.txt), [실측 수치](outputs/metrics.json), [평가 보고서](reports/evaluation_report.md)
- [요구사항별 검증표](docs/evaluation_checklist.md), [명세의 오류 및 해석](docs/specification_issues.md), [발표 가이드](docs/presentation_guide.md)
- Power Iteration은 초기 벡터와 스펙트럼 간격에 영향을 받는다. SVD 실험은 합성 그레이스케일의 배열 저장량으로 평가한다. 최적화 비교는 두 이차 함수에 한정되며, 다른 함수에서는 학습률과 Momentum 계수를 다시 비교할 수 있다.

## 보너스 실험

타원형 함수에서 학습률 0.08로 100회 반복한 뒤 Adam의 손실은 0.23175였다. Adam의 좌표별 스케일 조정은 그래디언트 크기 차이를 완화하지만, 이 설정에서는 Vanilla GD와 Momentum의 최종 손실이 더 낮았다. Newton은 정확한 양의 정부호 헤시안을 풀어 한 번에 원점에 도달했다. 큰 모델에서는 헤시안 구성과 선형계 풀이에 비용이 들고, 특이한 헤시안에서는 추가 처리가 필요하다.

확률 벡터 \(p=(0.2,0.8)\), \(q=(0.6,0.4)\)에서 엔트로피 0.50040, 교차 엔트로피 0.83520, KL 발산 0.33480 nat을 얻었다. \(H(p,q)=H(p)+D_{\mathrm{KL}}(p\|q)\)에서 \(p\)가 고정되면 교차 엔트로피를 줄이는 것은 예측 분포 \(q\)를 \(p\)에 가깝게 만드는 것과 같다.

![Adam 및 Newton 추가 비교](outputs/bonus_optimizers.png)

필수 기술 평가 15개과 보너스 3개를 검증했으며, unittest 14개와 노트북 2개가 실행을 마쳤다. GitHub 등록 및 URL 제출은 평가 보고서의 제출 절차 항목에 별도로 기록했다.
