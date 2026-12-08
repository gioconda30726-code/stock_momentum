"""
태깅 결과 -> 거래일 정렬 + social %K 키워드 순위
(Choi et al., 2024, "Stock price momentum modeling using social media data")

  1단계 거래일 정렬 (4.2절 Text-Market Data Alignment)
    글을 작성한 날이 거래일이면 그 날, 주말/공휴일이면 직전 거래일에 붙임
  2단계 social %K (3.1절 식 (2), 4.3절 Parameters)
    K = (C - L) / (H - L) x 100
      C: 단어의 오늘 빈도
      L, H: 오늘을 제외한 직전 14거래일 빈도의 최솟값, 최댓값
    K 가 100 을 넘는 단어(= 직전 14거래일 최고치보다 많이 언급된 단어)만 남겨 점수 순으로 순위를 매김

입력: data/output/tagged_{code}_tokenized.csv (makedic.py 결과)
      거래일과 주가는 FinanceDataReader 로 내려받음 (인터넷 필요)

사용법 (stock_momentum 폴더에서 실행)
  python src/data/preprocess/time_order_social_k.py            # data/output 의 모든 tagged_*_tokenized.csv
  python src/data/preprocess/time_order_social_k.py 087010

출력 (data/output/)
  social_k_{code}_aligned.csv        : 글마다 붙인 거래일 (trading_date)
  social_k_{code}_top_keywords.csv   : 거래일별 social %K 상위 단어
  social_k_{code}_daily_features.csv : 거래일별 상위 단어의 점수 합, 빈도 합
  social_k_{code}_prices.csv         : 내려받은 일별 주가
"""

import argparse
import platform
from pathlib import Path


def _skip_wmi(*args, **kwargs):
    raise OSError("WMI 조회 생략")


# Windows + Python 3.13: numpy/scipy import 중 WMI 조회가 가끔 멈춰 실행이 시작되지 않는 문제 방지
# (OSError 가 나면 platform 모듈이 환경변수 등 다른 방법으로 대신 알아냄)
platform._wmi_query = _skip_wmi

import FinanceDataReader as fdr
import numpy as np
import pandas as pd

WINDOW = 14  # social %K 의 창: 오늘을 제외한 직전 14거래일 (논문 4.3절)
TOP_N = 10   # 거래일마다 남길 상위 단어 수 (논문에는 n 값이 명시되지 않음)
END_DATE = "2025-12-31"  # 수집 기간의 마지막 날


def load_prices(code, first_post_date):
    """일별 주가. 날짜 열이 곧 거래일 목록"""
    # 첫 글이 주말/공휴일이어도 직전 거래일을 찾을 수 있게 한 달 앞부터 받음
    start = (first_post_date - pd.Timedelta(days=31)).strftime("%Y-%m-%d")
    prices = fdr.DataReader(code, start).reset_index() # 네이버증권
    prices.columns = [column.lower() for column in prices.columns]
    return prices.rename(columns={"date": "trading_date"})
# 주가, 거래량 등을 다운받는 함수.


def align_to_trading_days(tokenized, prices, end_date):
    """1단계: 글마다 작성일 이전의 가장 가까운 거래일을 붙임 (거래일에 쓴 글은 그 날)"""
    docs = tokenized.copy()
    docs["date"] = pd.to_datetime(docs["date"])
    # 수집 기간 뒤에 달린 댓글 제외 (게시글은 기간 안이어도 댓글은 나중에 달릴 수 있음)
    docs = docs[docs["date"] < pd.Timestamp(end_date) + pd.Timedelta(days=1)]
    docs["post_date"] = docs["date"].dt.normalize()
    docs = docs.sort_values("post_date")
    aligned = pd.merge_asof(
        docs,
        prices[["trading_date"]],
        left_on="post_date",
        right_on="trading_date",
        direction="backward",
    )
    return aligned.sort_values("date").drop(columns="post_date").reset_index(drop=True)


def count_daily_frequency(aligned, prices):
    """거래일 x 단어 빈도표. 글이 없던 거래일과 언급되지 않은 단어는 0"""
    tokens = aligned[["trading_date", "tokens"]].dropna()
    tokens = tokens.assign(word=tokens["tokens"].str.split()).explode("word")
    counts = tokens.groupby(["trading_date", "word"]).size().unstack(fill_value=0)
    days = prices["trading_date"]
    days = days[(days >= counts.index.min()) & (days <= counts.index.max())]
    return counts.reindex(days, fill_value=0)


def compute_social_k(frequency, window):
    """2단계: 단어마다 오늘 빈도를 직전 window 거래일의 빈도 범위와 비교"""
    values = frequency.to_numpy()
    # past[t] = 거래일 t 부터 window 일간의 빈도 -> 거래일 t + window 의 '직전 window 거래일'
    past = np.lib.stride_tricks.sliding_window_view(values, window, axis=0)[:-1]
    low, high = past.min(axis=-1), past.max(axis=-1)
    today = values[window:]

    spread = high - low
    # 직전 window 거래일 동안 빈도가 일정하면(한 번도 안 나온 단어 포함) 분모가 0 이라 점수 없음
    score = np.where(spread > 0, (today - low) / np.where(spread > 0, spread, 1) * 100, np.nan)

    day_index, word_index = np.nonzero(score > 100)  # 과다 언급된 단어만
    keywords = pd.DataFrame({
        "trading_date": frequency.index[window:][day_index],
        "word": frequency.columns[word_index],
        "frequency": today[day_index, word_index],
        f"low_{window}": low[day_index, word_index],
        f"high_{window}": high[day_index, word_index],
        "social_k": score[day_index, word_index],
    })
    keywords = keywords.sort_values(
        ["trading_date", "social_k", "frequency"], ascending=[True, False, False]
    )
    keywords.insert(1, "rank", keywords.groupby("trading_date").cumcount() + 1)
    return keywords.reset_index(drop=True)


def summarize_daily(keywords, top_keywords, days):
    """거래일별 모델 입력값: 상위 단어의 점수 합과 빈도 합 (논문 4.1절)"""
    features = pd.DataFrame({
        "n_keywords": keywords.groupby("trading_date").size(),
        "top_social_k_sum": top_keywords.groupby("trading_date")["social_k"].sum(),
        "top_frequency_sum": top_keywords.groupby("trading_date")["frequency"].sum(),
    })
    return features.reindex(days, fill_value=0).rename_axis("trading_date").reset_index()


def run(code, args):
    print(f"\n=== {code} ===")
    out_dir = Path(args.out_dir)
    tokenized = pd.read_csv(out_dir / f"tagged_{code}_tokenized.csv")
    prices = load_prices(code, pd.to_datetime(tokenized["date"]).min())

    aligned = align_to_trading_days(tokenized, prices, args.end_date)
    frequency = count_daily_frequency(aligned, prices)
    keywords = compute_social_k(frequency, args.window)
    top_keywords = keywords[keywords["rank"] <= args.top_n]
    features = summarize_daily(keywords, top_keywords, frequency.index[args.window:])

    aligned.to_csv(out_dir / f"social_k_{code}_aligned.csv", index=False, encoding="utf-8-sig")
    top_keywords.to_csv(out_dir / f"social_k_{code}_top_keywords.csv", index=False, encoding="utf-8-sig")
    features.to_csv(out_dir / f"social_k_{code}_daily_features.csv", index=False, encoding="utf-8-sig")
    prices.to_csv(out_dir / f"social_k_{code}_prices.csv", index=False, encoding="utf-8-sig")

    moved = (pd.to_datetime(aligned["date"]).dt.normalize() != aligned["trading_date"]).mean()
    print(f"글 {len(aligned):,}건 / 직전 거래일로 옮긴 글 {moved:.1%}")
    print(f"거래일 {len(frequency):,}일 ({frequency.index.min():%Y-%m-%d} ~ {frequency.index.max():%Y-%m-%d})")
    print(f"social %K > 100 인 단어: 거래일당 평균 {len(keywords) / len(features):.1f}개")
    last_day = top_keywords["trading_date"].max()
    last_words = top_keywords.loc[top_keywords["trading_date"] == last_day, "word"]
    print(f"키워드가 나온 마지막 거래일({last_day:%Y-%m-%d}) 상위 단어:", ", ".join(last_words))


def main():
    parser = argparse.ArgumentParser(description="거래일 정렬 + social %K 키워드 순위")
    parser.add_argument("codes", nargs="*", help="종목코드 (예: 087010). 생략하면 out-dir 의 모든 tagged_*_tokenized.csv")
    parser.add_argument("--out-dir", default="data/output")
    parser.add_argument("--end-date", default=END_DATE, help="이 날짜까지 쓰인 글만 사용")
    parser.add_argument("--window", type=int, default=WINDOW)
    parser.add_argument("--top-n", type=int, default=TOP_N)
    args = parser.parse_args()
    codes = args.codes or sorted(
        path.stem.removeprefix("tagged_").removesuffix("_tokenized") for path in Path(args.out_dir).glob("tagged_*_tokenized.csv")
    )
    if not codes:
        parser.error(f"tagged_*_tokenized.csv 파일이 없습니다. makedic.py 를 먼저 실행하세요: {Path(args.out_dir).resolve()}")
    for code in codes:
        run(code, args)


if __name__ == "__main__":
    main()
