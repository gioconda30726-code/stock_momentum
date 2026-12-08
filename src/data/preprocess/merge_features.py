"""
종목별 변수 파일 -> 모델 학습용 표 하나 (종목 x 거래일)
(Choi et al., 2024, "Stock price momentum modeling using social media data" 4.1절, 표 3)

  소셜 키워드 (social_k_{code}_daily_features.csv, price_diff_{code}_daily_features.csv)
    social_k_sum, social_k_frequency_sum          : social %K 상위 단어의 점수 합, 빈도 합
    top_pos_diff_sum, top_pos_frequency_sum, ...  : 가격 차이 랭커 상위 단어의 점수 합, 빈도 합
  소셜 버즈 (buzz_{code}.csv)                   : 게시글·댓글 수, 초당 조회수, 좋아요·싫어요와 그 비율, 52주 최고·최저
  기본·기술적 지표 (technical_{code}.csv)        : 거래량, 시가총액, 이격도, 볼린저 %B, RSI, RSI 변화
  예측 목표 (technical_{code}.csv)               : y, future_log_return (변수로 쓰면 안 됨, 투자 성과 계산용)

  모든 변수가 계산되기 전의 앞부분 거래일은 제외
  (social %K 는 직전 14거래일, 이격도 5/20 은 20거래일이 필요해서 데이터 첫 몇 주는 빈칸)

입력: data/output/ 의 social_k_{code}_daily_features, price_diff_{code}_daily_features, buzz_{code}, technical_{code}.csv

사용법 (stock_momentum 폴더에서 실행)
  python src/data/preprocess/merge_features.py            # data/output 의 모든 technical_*.csv 종목

출력: data/output/model_data.csv
"""

import argparse
from pathlib import Path

import pandas as pd

TARGET_COLUMNS = ["y", "future_log_return"]  # 모델 입력에서 빼야 하는 열


def load_stock(code, out_dir):
    """한 종목의 네 파일을 거래일 기준으로 합침"""
    out_dir = Path(out_dir)
    social_k = pd.read_csv(out_dir / f"social_k_{code}_daily_features.csv", parse_dates=["trading_date"])
    social_k = social_k.drop(columns="n_keywords").rename(columns={
        "top_social_k_sum": "social_k_sum",
        "top_frequency_sum": "social_k_frequency_sum",
    })
    price_diff = pd.read_csv(out_dir / f"price_diff_{code}_daily_features.csv", parse_dates=["trading_date"])
    buzz = pd.read_csv(out_dir / f"buzz_{code}.csv", parse_dates=["trading_date"])
    technical = pd.read_csv(out_dir / f"technical_{code}.csv", parse_dates=["trading_date"])

    # 거래일 목록은 주가가 있는 technical 기준. 다른 파일에 없는 거래일은 빈칸
    data = technical
    for part in [social_k, price_diff, buzz]:
        data = data.merge(part, on="trading_date", how="left")
    data.insert(0, "code", code)
    return data


def main():
    parser = argparse.ArgumentParser(description="모델 학습용 표 만들기")
    parser.add_argument("codes", nargs="*", help="종목코드 (예: 087010). 생략하면 out-dir 의 모든 technical_*.csv")
    parser.add_argument("--out-dir", default="data/output")
    args = parser.parse_args()
    codes = args.codes or sorted(
        path.stem.removeprefix("technical_") for path in Path(args.out_dir).glob("technical_*.csv")
    )
    if not codes:
        parser.error(f"technical_*.csv 파일이 없습니다: {Path(args.out_dir).resolve()}")

    data = pd.concat([load_stock(code, args.out_dir) for code in codes], ignore_index=True)

    # 앞부분 빈칸 거래일 제외 (y 는 미래 주가가 없으면 빈칸이라 따로 확인)
    features = data.columns.drop(["code", "trading_date", *TARGET_COLUMNS])
    complete = data[features].notna().all(axis=1) & data["y"].notna()
    for code, group in data[~complete].groupby("code"):
        print(f"{code}: 빈칸이 있어 제외한 거래일 {len(group)}일 ({group['trading_date'].min():%Y-%m-%d} ~ {group['trading_date'].max():%Y-%m-%d})")
    data = data[complete].sort_values(["trading_date", "code"]).reset_index(drop=True)

    out_path = Path(args.out_dir) / "model_data.csv"
    data.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\n저장: {out_path}")
    print(f"행 {len(data):,}개 (종목 {data['code'].nunique()}개 x 거래일), 변수 {len(features)}개")
    print(f"기간: {data['trading_date'].min():%Y-%m-%d} ~ {data['trading_date'].max():%Y-%m-%d}")
    print("종목별 y = 1 비율:", data.groupby("code")["y"].mean().map("{:.1%}".format).to_dict())


if __name__ == "__main__":
    main()
