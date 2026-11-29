# 우리들의 신경망 모델 — Fashion-MNIST MLP

> 교재 『밑바닥부터 시작하는 딥러닝』 4~6장 기법만으로, **단계별 통제 실험을 거쳐** Fashion-MNIST 분류 모델과 학습 방법을 결정한 프로젝트입니다.
> 2026 신경망 수업 팀 프로젝트 (강남대학교 AI전공)

| 최종 test 정확도 | validation 정확도 | 실험 규모 |
|:---:|:---:|:---:|
| **90.49%** (10,000장, 1회 평가) | **90.80% ± 0.19** (seed 3개) | 7단계, 총 123회 학습 |

**최종 모델:** `MultiLayerNetExtend` [784 → 1024 → 512 → 256 → 10] · ReLU + He 초기값 · BatchNorm · Dropout 0.19 · AdaGrad (lr 0.028)

---

## 1. 문제와 제약

- **과제:** Fashion-MNIST(28×28 흑백, 10개 클래스) 분류에서 최선의 신경망 찾기
- **제약:** 교재 4~6장 기법만 사용(CNN 불가), **6층 이하**, NumPy로 구현된 교재 클래스 사용
- **평가:** 처음 보는 200장에 대한 정확도(Competition)와, 방법론의 합리성

## 2. 실험 설계: "실험 → 결정 → 다음 실험의 고정 조건"

각 단계는 앞 단계의 결정을 `results/decisions.json`에서 읽어 실험 조건으로 씁니다. 따라서 모든 결정에 근거가 되는 실험이 코드상으로 연결되어 있습니다.

- **데이터 분할:** train 60k → train 50k / val 10k (클래스별 1,000장 계층 추출, seed 42)
- **누수 방지:** 모든 결정은 validation으로만 합니다. 과제 규정에 따라 코드는 테스트 데이터(`t10k`)를 내려받지도, 불러오지도 않습니다.
- **재현성:** 실험마다 seed를 고정했고, 주요 단계는 seed 2~3개로 반복해 평균 ± 표준편차로 비교했습니다.

| 단계 | 질문 (교재) | 핵심 근거 (val acc) | 결정 |
|---|---|---|---|
| E1 | 활성화 × 초기값 (6.2) | ReLU+He 87.7 > ReLU+Xavier 86.4 ≫ std 0.01 (< 20, 학습 실패) | **ReLU + He** |
| E2 | 옵티마이저 × lr (6.1) | lr을 튜닝하면 4종 모두 ≈ 90%. AdaGrad 90.1로 1위, 수렴 최속 | AdaGrad (잠정) |
| E3 | Batch Norm (6.3) | 최적 lr에선 동급, lr ×10에서 **+1.6%p** (lr 강건성) | **BN 사용** |
| E4 | 깊이 × 너비 | 너비 ≥ 256, 은닉 2~4층은 평탄. [1024,512,256] 90.6 | 피라미드 구조 (잠정) |
| E5 | 정규화 (6.4) | WD는 하락. Dropout 0.3: val loss 0.46 → 0.29, 격차 8.9 → 6.4% | **Dropout 사용** |
| E6 | Randomized Search (6.5) | 30 trials, 상위 6개 모두 AdaGrad | **AdaGrad 확정**, 후보 4개 |
| E7 | 다중 seed 재검증 | B 90.80 ± 0.19 > D 90.66 > A 90.51 > C 90.45 | **최종 모델 B** |

### 주요 결과 그래프

| E3: BN은 lr 강건성을 준다 | E4: 깊이 × 너비 |
|---|---|
| ![](figures/E3_lr_sensitivity.png) | ![](figures/E4_heatmap.png) |

| E6: Randomized Search | E7: 최종 후보 재검증 |
|---|---|
| ![](figures/E6_random_search.png) | ![](figures/E7_bar.png) |

### 배운 점

1. **옵티마이저보다 학습률이 중요했습니다.** 옵티마이저마다 lr을 튜닝하자 4종의 차이가 0.4%p 이내로 줄었습니다.
2. **BatchNorm의 가치는 최고 성능이 아니라 안정성이었습니다.** 대신 과적합이 커져서 Dropout이 필요했습니다.
3. **짧은 탐색과 충분한 학습의 결과는 다를 수 있습니다.** 10 epoch 탐색에서는 [512,512]가 1위였지만, 30 epoch × seed 3개로 다시 보니 [1024,512,256]이 앞섰습니다.

## 3. 최종 결과

![](figures/final_confusion.png)

- test 정확도 90.49%는 validation 90.80%와 0.3%p밖에 차이 나지 않습니다. 즉 validation에 과적합된 선택이 아니었습니다.
- 가장 약한 클래스는 **Shirt(69.8%)**로, T-shirt, Pullover, Coat와 자주 혼동했습니다. 픽셀을 펼쳐서 보는 MLP 구조의 한계입니다.

## 4. 실행 방법

```bash
pip install -r requirements.txt
python download_data.py                  # data/fashion/ 에 학습 데이터 2개 다운로드 (test는 받지 않음)

python experiments.py E1                 # E1 ~ E7 순서대로 (2코어 기준 전체 약 4~5시간)
python analyze.py E1 E2 E3 E4 E5 E6 E7   # results/E*_summary.csv
python train_final.py --team 6           # 학습 데이터 60k로 재학습 → network_Team6.pkl
python check_submission.py network_Team6.pkl                 # 로드·예측 동작 확인
python check_submission.py network_Team6.pkl test_data.pkl   # 교수님 배포 예시 파일로 확인 (입력 범위도 출력)
```

- NumPy로만 계산하므로 CPU만 씁니다. `experiments.py`의 `N_WORKERS`를 코어 수에 맞추면 더 빨라집니다.
- `results/decisions.json`에 저장된 결정이 다음 단계의 입력이 됩니다. 이 파일은 실험 결과를 확인한 뒤 갱신합니다.

## 5. 프로젝트 구조

```
├── common/              # 교재 원본 코드 (수정 없음, MIT License)
├── utils/               # Fashion-MNIST 공식 로더 (MIT License)
├── fm_lib.py            # 데이터 분할, 실험 설정(Config), 학습 루프
├── experiments.py       # E1~E7 실험 정의와 병렬 실행
├── analyze.py           # 요약표와 그래프 생성
├── train_final.py       # 최종 재학습(학습 데이터 60k), pkl 저장
├── check_submission.py  # 제출용 pkl 로드 검증
├── download_data.py
├── network_Team6.pkl    # 학습된 최종 모델
├── results/             # 실험 로그(jsonl), 요약(csv), decisions.json
├── figures/             # 결과 그래프
└── docs/                # 발표 슬라이드, 결과 보고서 (PDF)
```

## 6. 한계

- E4와 E5는 연산량 때문에 seed 1개로만 실험했습니다. 그래서 두 단계의 결정은 잠정으로 두고, E6·E7에서 다시 검증하는 구조로 보완했습니다.
- 상위 후보 B와 D의 차이(0.14%p)는 B의 seed 간 표준편차(0.19%p)보다 작아서, 통계적으로 확실한 우위라고 하기는 어렵습니다.
- 200장으로 평가하면 정확도 표준편차가 약 2.1%p라서, Competition 순위는 운의 영향이 큽니다.
- `network_Team6.pkl`은 numpy 1.24 / 1.26 / 2.x에서 모두 로드되도록 저장했습니다.

## 7. 참고문헌

- 사이토 고키, 『밑바닥부터 시작하는 딥러닝』, 한빛미디어 — 코드: [oreilly-japan/deep-learning-from-scratch](https://github.com/oreilly-japan/deep-learning-from-scratch) (MIT)
- Xiao et al., *Fashion-MNIST*, arXiv:1708.07747 (2017) — [zalandoresearch/fashion-mnist](https://github.com/zalandoresearch/fashion-mnist) (MIT)
- He et al., *Delving Deep into Rectifiers*, ICCV 2015
- Ioffe & Szegedy, *Batch Normalization*, ICML 2015
- Srivastava et al., *Dropout*, JMLR 2014
- Bergstra & Bengio, *Random Search for Hyper-Parameter Optimization*, JMLR 2012
- Li et al., *Understanding the Disharmony between Dropout and Batch Normalization*, CVPR 2019

## 팀원

| 이름 | 역할 |
|---|---|
| ○○○ | |
| ○○○ | |
| ○○○ | |
| ○○○ | |
