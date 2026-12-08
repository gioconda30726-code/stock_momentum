"""
종목토론방 원본 -> 거래일별 소셜 버즈 변수
(Choi et al., 2024, "Stock price momentum modeling using social media data" 4.1절)

  거래일별 기본값 (주말/공휴일 글은 직전 거래일로, time_order_social_k.py 와 같은 방식)
    posts            : 게시글 수
    views_per_sec    : 게시글별 조회수 / (수집 시각 - 작성 시각, 초) 의 합
                       (조회수는 수집 시점에 따라 달라서 논문처럼 초당 조회수로 보정)
    likes, dislikes  : 게시글 좋아요, 싫어요 합
    comments, comment_likes, comment_dislikes : 댓글(답글 포함) 수, 좋아요, 싫어요 합 (논문에 없는 추가 변수)
  기본값마다 만드는 변수 (논문 4.1절)
    {값}_vs_prev  : 오늘 / 전 거래일
    {값}_vs_5d    : 오늘 / 직전 5거래일 평균
    {값}_52w_high : 오늘이 직전 52주(250거래일) 최고치 이상이면 1
    {값}_52w_low  : 오늘이 직전 52주(250거래일) 최저치 이하이면 1

  논문에 명시되지 않아 정한 것
    - 분모가 0 인 비율: 0/0 은 1 (변화 없음), 양수/0 은 그 전날까지 나온 비율의 최댓값 (급증)
      (미래 정보를 쓰지 않도록 전체 기간이 아니라 전날까지의 최댓값)
    - 52주 최고·최저는 오늘을 제외한 직전 250거래일 기준. 데이터 첫 1년은 그때까지의 최고·최저

입력: data/raw/discussion_{code}_posts.csv, _comments.csv (크롤링 원본), output/social_k_{code}_prices.csv (거래일 목록)

사용법 (stock_momentum 폴더에서 실행)
  python src/data/preprocess/buzz_features.py            # 폴더의 모든 discussion_*_posts.csv
  python src/data/preprocess/buzz_features.py 087010

출력: data/output/buzz_{code}.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from time_order_social_k import END_DATE, align_to_trading_days

YEAR = 250  # 52주 ≈ 250거래일


def load_daily_counts(code, args, prices):
    """게시글·댓글을 거래일에 붙여 거래일별로 합산"""
    data_dir = Path(args.data_dir)
    posts = pd.read_csv(data_dir / f"discussion_{code}_posts.csv", usecols=["date", "views", "likes", "dislikes", "collected_at"])
    comments = pd.read_csv(data_dir / f"discussion_{code}_comments.csv", usecols=["date", "likes", "dislikes"])

    elapsed = (pd.to_datetime(posts["collected_at"]) - pd.to_datetime(posts["date"])).dt.total_seconds()
    posts["views_per_sec"] = posts["views"] / elapsed
    posts = align_to_trading_days(posts, prices, args.end_date).groupby("trading_date")
    comments = align_to_trading_days(comments, prices, args.end_date).groupby("trading_date")

    daily = pd.DataFrame({
        "posts": posts.size(),
        "views_per_sec": posts["views_per_sec"].sum(),
        "likes": posts["likes"].sum(),
        "dislikes": posts["dislikes"].sum(),
        "comments": comments.size(),
        "comment_likes": comments["likes"].sum(),
        "comment_dislikes": comments["dislikes"].sum(),
    })
    days = prices["trading_date"]
    days = days[(days >= daily.index.min()) & (days <= daily.index.max())]
    return daily.reindex(days).fillna(0)  # 글이 없던 거래일은 0


def safe_ratio(value, base):
    """value / base. 분모가 0 이면 0/0 -> 1 (변화 없음), 양수/0 -> 그 전날까지 나온 비율의 최댓값 (급증)"""
    ratio = (value / base).replace([np.inf, -np.inf], np.nan)
    past_max = ratio.cummax().ffill().shift(1).fillna(value)  # 전날까지의 최댓값. 아직 없으면 분모를 1 로 본 값
    ratio = ratio.mask((base == 0) & (value == 0), 1.0)
    return ratio.mask((base == 0) & (value > 0), past_max)


def compute_buzz_features(daily):
    columns = {}
    for name, value in daily.items():
        past = value.shift(1)  # 오늘 제외
        past_year = past.rolling(YEAR, min_periods=1)
        columns[name] = value
        columns[f"{name}_vs_prev"] = safe_ratio(value, past)
        columns[f"{name}_vs_5d"] = safe_ratio(value, past.rolling(5).mean())
        columns[f"{name}_52w_high"] = (value >= past_year.max()).astype(int)
        columns[f"{name}_52w_low"] = (value <= past_year.min()).astype(int)
    return pd.DataFrame(columns).rename_axis("trading_date").reset_index()


def run(code, args):
    print(f"\n=== {code} ===")
    prices = pd.read_csv(Path(args.out_dir) / f"social_k_{code}_prices.csv", parse_dates=["trading_date"])
    daily = load_daily_counts(code, args, prices)
    features = compute_buzz_features(daily)
    features = features[features["trading_date"] >= args.start_date].reset_index(drop=True)
    features.to_csv(Path(args.out_dir) / f"buzz_{code}.csv", index=False, encoding="utf-8-sig")

    print(f"거래일 {len(features):,}일 ({features['trading_date'].min():%Y-%m-%d} ~ {features['trading_date'].max():%Y-%m-%d})")
    blank = features.isna().mean()
    print("빈칸 비율:", {name: f"{ratio:.1%}" for name, ratio in blank[blank > 0].items()})


def main():
    parser = argparse.ArgumentParser(description="소셜 버즈 변수")
    parser.add_argument("codes", nargs="*", help="종목코드 (예: 087010). 생략하면 폴더의 모든 discussion_*_posts.csv")
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--out-dir", default="data/output")
    parser.add_argument("--start-date", default="2023-01-01")
    parser.add_argument("--end-date", default=END_DATE)
    args = parser.parse_args()
    codes = args.codes or sorted(
        path.stem.removeprefix("discussion_").removesuffix("_posts") for path in Path(args.data_dir).glob("discussion_*_posts.csv")
    )
    if not codes:
        parser.error(f"discussion_*_posts.csv 파일이 없습니다: {Path(args.data_dir).resolve()}")
    for code in codes:
        run(code, args)


if __name__ == "__main__":
    main()
