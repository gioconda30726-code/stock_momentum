"""
종목별 6개 모델 x 하이퍼파라미터 비교 (분기별 expanding window)
(Choi et al., 2024, "Stock price momentum modeling using social media data" 4.3절, 4.4절, 표 A8)

  학습/평가 (4.3절)
    분기마다 그 전까지의 모든 데이터로 학습하고 그 분기를 예측 (2023 Q1 학습 -> Q2 예측, Q1~Q2 학습 -> Q3 예측, ...)
    평가 분기들의 예측을 모두 모아 한 번에 성능 계산 ("cumulative results of the test data")
  모델과 하이퍼파라미터 (표 A8, 119개 조합)
    GB       n_estimators x subsample
    RF       n_estimators x max_features
    AdaBoost n_estimators x learning_rate
    SVM      C x gamma
    LR       C x l1_ratio
    NN       hidden_layer_sizes x activation
  평가 (4.4절): F-beta (beta = 0.2, 정밀도 중시), 정확도, 정밀도, 재현율, F1, 신호 수

  논문에 명시되지 않아 정한 것
    - 종목마다 따로 학습 (논문은 15종목 전체)
    - 학습 데이터의 마지막 5거래일 제외: 그 날들의 y 는 평가 분기의 주가로 계산되어 미래 정보가 섞임
    - SVM, LR, NN 은 학습 데이터 기준으로 표준화 (StandardScaler)
    - 학습 데이터에 y 가 한 종류뿐이면 그 값으로 예측
    - random_state = 0 고정, NN max_iter = 500, LR solver = saga

입력: data/output/model_data.csv (merge_features.py 결과)

사용법 (stock_momentum 폴더에서 실행)
  python main.py train            # 모든 종목
  python main.py train 087010
  python main.py train --no-social   # 소셜 변수를 뺀 비교군 (논문 4.1절, 5.4절). 파일 이름에 _no_social 이 붙음

출력 (data/output/)
  model_results.csv     : 종목 x 모델 조합마다 성능 (종목별 F-beta 순)
  model_predictions.csv : 평가 분기의 예측 (투자 성과 계산용)
"""

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, fbeta_score, precision_score, recall_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

BETA = 0.2     # 정밀도 중시 (논문 4.4절)
HORIZON = 5    # y 의 예측 기간. 학습 데이터 끝에서 이만큼 제외
SEED = 0
NOT_FEATURES = ["code", "trading_date", "y", "future_log_return"]
TECHNICAL = ["volume", "market_cap", "disparity_1_5", "disparity_5_20", "bollinger_pct_b", "rsi", "rsi_change"]  # 표 3 의 기본·기술적 지표

N_ESTIMATORS = [10, 30, 50, 70, 100, 200]


def model_grid():
    """(모델 이름, 파라미터 표시, 모델) 119개. 표 A8"""
    for n in N_ESTIMATORS:
        for subsample in [0.3, 0.5, 0.7]:
            yield "GB", f"({n}, {subsample})", GradientBoostingClassifier(
                n_estimators=n, subsample=subsample, random_state=SEED)
    for n in N_ESTIMATORS:
        for max_features in [0.3, 0.5, 0.7]:
            yield "RF", f"({n}, {max_features})", RandomForestClassifier(
                n_estimators=n, max_features=max_features, random_state=SEED)
    for n in N_ESTIMATORS:
        for learning_rate in [0.05, 0.1, 1, 2, 5]:
            yield "AdaBoost", f"({n}, {learning_rate})", AdaBoostClassifier(
                n_estimators=n, learning_rate=learning_rate, random_state=SEED)
    for c in [0.001, 0.01, 0.1, 1, 10]:
        for gamma in [0.001, 0.01, 0.1, 1]:
            yield "SVM", f"({c}, {gamma})", make_pipeline(StandardScaler(), SVC(C=c, gamma=gamma))
    for c in [0.001, 0.01, 0.1, 1, 10]:
        for l1_ratio in [0, 0.5, 1]:
            yield "LR", f"({c}, {l1_ratio})", make_pipeline(StandardScaler(), LogisticRegression(
                C=c, penalty="elasticnet", l1_ratio=l1_ratio, solver="saga", max_iter=5000))
    for hidden in [(100,), (200,), (500,), (100, 200), (200, 500), (100, 200, 500)]:
        for activation in ["relu", "tanh", "logistic"]:
            label = "-".join(map(str, hidden))
            yield "NN", f"({label}, {activation})", make_pipeline(StandardScaler(), MLPClassifier(
                hidden_layer_sizes=hidden, activation=activation, max_iter=500, random_state=SEED))
# 모델 돌리는 함수

def quarterly_splits(dates, horizon):
    """분기마다 (평가 분기, 학습 행 번호, 평가 행 번호). 학습은 그 분기 이전 전체에서 마지막 horizon 일 제외"""
    quarters = dates.dt.to_period("Q")
    for quarter in sorted(quarters.unique())[1:]:
        train = np.flatnonzero(quarters < quarter)[:-horizon]
        test = np.flatnonzero(quarters == quarter)
        yield quarter, train, test
#테스트를 분기별로 하기 위해 만든 함수.

def predict_by_quarter(estimator, X, y, splits):
    """평가 분기마다 새로 학습해서 예측. 평가 분기가 아닌 행은 빈칸"""
    warnings.filterwarnings("ignore")  # 수렴 경고 등 (병렬 작업마다 따로 꺼야 함)
    prediction = np.full(len(y), np.nan)
    for _, train, test in splits:
        if len(np.unique(y[train])) < 2:
            prediction[test] = y[train][0]
            continue
        model = clone(estimator).fit(X[train], y[train])
        prediction[test] = model.predict(X[test])
    return prediction


def score(y, prediction):
    return {
        "f_beta": fbeta_score(y, prediction, beta=BETA, zero_division=0),
        "accuracy": accuracy_score(y, prediction),
        "precision": precision_score(y, prediction, zero_division=0),
        "recall": recall_score(y, prediction, zero_division=0),
        "f1": f1_score(y, prediction, zero_division=0),
        "n_signals": int(prediction.sum()),
    }


def run(code, data, args):
    print(f"\n=== {code} ===")
    data = data[data["code"] == code].sort_values("trading_date").reset_index(drop=True)
    X = data.drop(columns=NOT_FEATURES).to_numpy()
    y = data["y"].to_numpy().astype(int)
    splits = list(quarterly_splits(data["trading_date"], args.horizon))
    print(f"거래일 {len(data)}일, 변수 {X.shape[1]}개, 평가 분기 {len(splits)}개 "
          f"({splits[0][0]} ~ {splits[-1][0]})")

    grid = list(model_grid())
    predictions = Parallel(n_jobs=args.jobs, verbose=1)(
        delayed(predict_by_quarter)(estimator, X, y, splits) for _, _, estimator in grid
    )

    tested = ~np.isnan(predictions[0])
    results, prediction_rows = [], []
    for (model, params, _), prediction in zip(grid, predictions):
        results.append({"code": code, "model": model, "params": params, **score(y[tested], prediction[tested])})
        prediction_rows.append(pd.DataFrame({
            "code": code,
            "model": model,
            "params": params,
            "trading_date": data["trading_date"][tested],
            "y": y[tested],
            "prediction": prediction[tested].astype(int),
            "future_log_return": data["future_log_return"][tested],
        }))
    results = pd.DataFrame(results).sort_values("f_beta", ascending=False)
    print(f"평가 거래일 {tested.sum()}일, 실제 y = 1 비율 {y[tested].mean():.1%}")
    print(results.head(5).drop(columns="code").to_string(index=False, float_format="{:.3f}".format))
    return results, pd.concat(prediction_rows)


def main():
    parser = argparse.ArgumentParser(description="종목별 6개 모델 x 하이퍼파라미터 비교")
    parser.add_argument("codes", nargs="*", help="종목코드 (예: 087010). 생략하면 모든 종목")
    parser.add_argument("--out-dir", default="data/output")
    parser.add_argument("--horizon", type=int, default=HORIZON)
    parser.add_argument("--jobs", type=int, default=-1, help="동시에 돌릴 작업 수 (-1 = CPU 전부)")
    parser.add_argument("--no-social", action="store_true", help="기본·기술적 지표만 사용")
    args = parser.parse_args()

    data = pd.read_csv(Path(args.out_dir) / "model_data.csv", dtype={"code": str}, parse_dates=["trading_date"])
    suffix = ""
    if args.no_social:
        data = data[NOT_FEATURES + TECHNICAL]
        suffix = "_no_social"
    codes = args.codes or sorted(data["code"].unique())
    outputs = [run(code, data, args) for code in codes]

    out_dir = Path(args.out_dir)
    pd.concat(r for r, _ in outputs).to_csv(out_dir / f"model_results{suffix}.csv", index=False, encoding="utf-8-sig")
    pd.concat(p for _, p in outputs).to_csv(out_dir / f"model_predictions{suffix}.csv", index=False, encoding="utf-8-sig")
    print(f"\n저장: {out_dir / f'model_results{suffix}.csv'}, {out_dir / f'model_predictions{suffix}.csv'}")


if __name__ == "__main__":
    main()
