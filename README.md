# 종목토론방 데이터로 주가 예측

네이버 종목토론방 글에서 키워드·버즈 변수를 만들고, 기술적 지표와 합쳐 주가 상승을 예측합니다.
(Choi et al., 2024, "Stock price momentum modeling using social media data" 방식)

## 설치

```bash
conda create -n stock python=3.13
conda activate stock
pip install -r requirements.txt
```

## 폴더 구조

```
data/
  raw/                 원본 데이터: 크롤링 결과(discussion_*_posts.csv, _comments.csv), marcap/ (지우면 안 됨)
  output/              코드가 만든 결과물 (지워도 다시 만들 수 있음)
main.py                실험 실행
src/
  data/
    crawl.py           종목토론방 크롤링 (2023-01-01 ~ 2025-12-31)
    preprocess/        전처리
  experiment/          실험
archive/               지금은 쓰지 않는 코드와 데이터
```

## 데이터 준비

- 종목토론방: `python src/data/crawl.py` 를 실행하면 `data/raw/discussion_{종목코드}_posts.csv`, `_comments.csv` 가 생깁니다.
- 시가총액: https://github.com/FinanceData/marcap 의 data 폴더에서 `marcap-2023~2025.parquet` 을 받아 `data/raw/marcap/` 에 넣습니다.

## 실행 순서

모든 명령은 이 폴더(stock_momentum)에서 실행합니다. 종목코드를 생략하면 모든 종목을 처리합니다.

```bash
# 1. 크롤링
python src/data/crawl.py

# 2. 전처리
python src/data/preprocess/makedic.py              # 명사 사전 + 토큰화      -> data/output/tagged_*.csv
python src/data/preprocess/time_order_social_k.py  # 소셜 키워드             -> data/output/social_k_*.csv
python src/data/preprocess/price_diff_ranker.py    # 주가 차이 키워드        -> data/output/price_diff_*.csv
python src/data/preprocess/technical_features.py   # 기술적 지표             -> data/output/technical_*.csv
python src/data/preprocess/buzz_features.py        # 버즈 변수               -> data/output/buzz_*.csv
python src/data/preprocess/merge_features.py       # 변수 합치기             -> data/output/model_data.csv

# 3. 본 실험: 모델 학습·평가 (논문 4.3~4.4절)
python main.py train                               # -> data/output/model_results.csv, model_predictions.csv

# 4. 투자 수익률 계산 + 벤치마크와 비교 (논문 4.4절, 5.2절)
python main.py returns                             # -> data/output/returns_summary.csv, returns_daily.csv, returns_chart.png
```

본 실험은 종목마다 분기 단위 expanding window로 학습·평가합니다.
(2023 Q1로 학습 → Q2 예측, Q1~Q2로 학습 → Q3 예측, ...)
6개 모델 × 하이퍼파라미터 119개 조합을 비교하고, 테스트 분기들의 예측을 모아 F-beta(β=0.2) 등으로 평가합니다.

## 추가 실험

본 실험과 별개로, 논문에 없는 방법을 비교하거나 설정을 확인하는 코드입니다. 본 실험 결과에는 영향을 주지 않습니다.

```bash
python main.py dictionary  # 사전 만들기 비교: 응집도·브랜칭 엔트로피·액세서 버라이어티 방식 (논문은 makedic.py 방식)
                           # -> data/output/experiment_*.csv
python main.py all         # 본 실험과 추가 실험을 기본 설정으로 모두 실행
```

## 주요 옵션

괄호 안은 기본값입니다. "논문 명시 없음"은 논문에 값이 없어 정한 값입니다.

| 파일 | 옵션 | 뜻 |
|---|---|---|
| makedic.py | `--min-frequency` (10) | 이 빈도 이상 나온 명사만 사전에 등록 (논문 명시 없음) |
| time_order_social_k.py | `--window` (14) | social %K 계산 창: 오늘을 뺀 직전 14거래일 (논문 4.3절) |
| | `--top-n` (10) | 거래일마다 남길 상위 키워드 수 (논문 명시 없음) |
| | `--end-date` (2025-12-31) | 이 날짜까지 쓰인 글만 사용 |
| price_diff_ranker.py | `--window` (5) | 가격 차이 랭커 창: 오늘 포함 직전 5거래일 (논문 4.3절) |
| | `--lag` (1) | 수익률 시차 (논문 4.3절) |
| | `--top-n` (10) | 거래일마다 남길 상위 키워드 수 (논문 명시 없음) |
| technical_features.py | `--horizon` (5) | 예측 기간 n: 며칠 뒤 주가를 볼지 (논문 3.2절) |
| | `--jump` (0.10) | 상승 기준 m: 이만큼 오르면 y = 1 (논문 3.2절) |
| experiment_train_models.py | `--horizon` (5) | 학습 데이터 끝에서 뺄 거래일 수 (미래 정보 섞임 방지, technical_features와 같은 값) |
| | `--jobs` (-1) | 동시에 돌릴 작업 수 (-1 = CPU 전부) |
| experiment_dictionary.py | `--a` (0.05), `--b` (1.0), `--c` (5) | 응집도, 브랜칭 엔트로피, 액세서 버라이어티 커트라인 (임시값) |

모든 파일에 공통으로 `--out-dir` (data/output)이 있고, 크롤링 데이터를 읽는 파일에는 `--data-dir` (data/raw)이 있습니다.
