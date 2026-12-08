"""
주가 -> 기본·기술적 지표 + 예측 목표 y
(Choi et al., 2024, "Stock price momentum modeling using social media data")

  기본 지표 (4.1절, 표 3)
    volume        : 거래량
    market_cap    : 시가총액 (FinanceData/marcap 데이터)
  기술적 지표 (4.1절)
    disparity_1_5   = 1일 이동평균(=종가) / 5일 이동평균
    disparity_5_20  = 5일 이동평균 / 20일 이동평균
    bollinger_pct_b = (종가 - 하단) / (상단 - 하단),  상단·하단 = 20일 이동평균 ± 2 x 20일 표준편차
    rsi             = 14일 RSI
    rsi_change      = 오늘 RSI - n 거래일 전 RSI
  예측 목표 (3.2절)
    다음 거래일 시가에 사서 n 거래일째 종가에 판 수익률이 m% 이상이면 1 (기본: 5일, 10%)

  논문에 명시되지 않아 정한 것
    - 볼린저밴드: "ratio of the stock prices at the upper and lower bounds" 가 모호해 %B 하나로 사용
    - RSI 기간 14일, 평균은 Wilder 방식 (관례)
    - RSI 변화는 차이로 계산 (n = 예측 기간 5일)
    - 볼린저밴드 표준편차는 모표준편차 (관례)
    - 산업 변수는 제외 (3종목이라 종목 구분 변수와 같아짐)

입력: data/output/social_k_{code}_prices.csv (time_order_social_k.py 결과)
      data/raw/marcap/marcap-{연도}.parquet (https://github.com/FinanceData/marcap 의 data 폴더에서 내려받음)

사용법 (stock_momentum 폴더에서 실행)
  python src/data/preprocess/technical_features.py            # data/output 의 모든 social_k_*_prices.csv
  python src/data/preprocess/technical_features.py 087010

출력: data/output/technical_{code}.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RSI_PERIOD = 14      # 관례 (논문에는 명시되지 않음)
HORIZON = 5          # 예측 기간 n (논문 3.2절 기본 설정) = RSI 변화 기간
JUMP = 0.10          # 상승 기준 m (논문 3.2절 기본 설정)
START_DATE = "2023-01-01"
END_DATE = "2025-12-31"


def compute_rsi(close, period):
    """Wilder 방식 RSI: 상승폭·하락폭의 지수평균 비율"""
    change = close.diff()
    gain = change.clip(lower=0).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    loss = (-change.clip(upper=0)).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    return 100 - 100 / (1 + gain / loss)


def compute_features(prices, horizon):
    close = prices["close"]
    ma5 = close.rolling(5).mean()
    ma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std(ddof=0)
    upper, lower = ma20 + 2 * std20, ma20 - 2 * std20
    rsi = compute_rsi(close, RSI_PERIOD)

    return pd.DataFrame({
        "trading_date": prices["trading_date"],
        "volume": prices["volume"],
        "disparity_1_5": close / ma5,
        "disparity_5_20": ma5 / ma20,
        "bollinger_pct_b": (close - lower) / (upper - lower),
        "rsi": rsi,
        "rsi_change": rsi - rsi.shift(horizon),
    })


def compute_target(prices, horizon, jump):
    """다음 거래일 시가에 사서 horizon 거래일째 종가에 판 수익률과 상승 여부"""
    buy = prices["open"].shift(-1)
    sell = prices["close"].shift(-horizon)
    future_return = sell / buy - 1
    target = (future_return >= jump).astype(float).where(future_return.notna())  # 미래 주가가 없으면 빈칸
    return np.log(sell / buy), target


def load_market_cap(code, marcap_dir):
    """marcap 데이터의 일별 시가총액 (연도별 parquet 파일)"""
    paths = sorted(Path(marcap_dir).glob("marcap-*.parquet"))
    if not paths:
        raise FileNotFoundError(f"marcap 파일이 없습니다: {Path(marcap_dir).resolve()}")
    filters = [("Code", "==", code)]
    cap = pd.concat(pd.read_parquet(path, columns=["Date", "Marcap"], filters=filters) for path in paths)
    return cap.set_index("Date")["Marcap"].rename_axis("trading_date")


def run(code, args):
    print(f"\n=== {code} ===")
    prices = pd.read_csv(Path(args.out_dir) / f"social_k_{code}_prices.csv", parse_dates=["trading_date"])
    prices = prices.sort_values("trading_date").reset_index(drop=True)

    features = compute_features(prices, args.horizon)
    features["future_log_return"], features["y"] = compute_target(prices, args.horizon, args.jump)

    in_period = features["trading_date"].between(args.start_date, args.end_date)
    features = features[in_period].reset_index(drop=True)
    market_cap = load_market_cap(code, args.marcap_dir)
    features.insert(2, "market_cap", features["trading_date"].map(market_cap))

    features.to_csv(Path(args.out_dir) / f"technical_{code}.csv", index=False, encoding="utf-8-sig")

    print(f"거래일 {len(features):,}일 ({features['trading_date'].min():%Y-%m-%d} ~ {features['trading_date'].max():%Y-%m-%d})")
    print(f"y = 1 비율: {features['y'].mean():.1%} (빈칸 {features['y'].isna().sum()}일)")
    print("빈칸 수:", features.isna().sum()[lambda s: s > 0].to_dict())


def main():
    parser = argparse.ArgumentParser(description="기본·기술적 지표 + 예측 목표")
    parser.add_argument("codes", nargs="*", help="종목코드 (예: 087010). 생략하면 out-dir 의 모든 social_k_*_prices.csv")
    parser.add_argument("--out-dir", default="data/output")
    parser.add_argument("--marcap-dir", default="data/raw/marcap")
    parser.add_argument("--horizon", type=int, default=HORIZON)
    parser.add_argument("--jump", type=float, default=JUMP)
    parser.add_argument("--start-date", default=START_DATE)
    parser.add_argument("--end-date", default=END_DATE)
    args = parser.parse_args()
    codes = args.codes or sorted(
        path.stem.removeprefix("social_k_").removesuffix("_prices") for path in Path(args.out_dir).glob("social_k_*_prices.csv")
    )
    if not codes:
        parser.error(f"social_k_*_prices.csv 파일이 없습니다. time_order_social_k.py 를 먼저 실행하세요: {Path(args.out_dir).resolve()}")
    for code in codes:
        run(code, args)


if __name__ == "__main__":
    main()
