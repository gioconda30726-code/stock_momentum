"""
거래일 정렬된 글 -> 가격 차이 랭커 키워드 순위 + 거래일별 변수
(Choi et al., 2024, "Stock price momentum modeling using social media data")

  가격 차이 랭커 (3.1절 Social price difference score ranker, 식 (3)(4), 4.3절 Parameters)
    r(d) = (C(d) - C(d-l)) / C(d-l)        C: 종가, l = 1 (하루 시차)
    거래일 d 의 글에 나온 단어마다 r(d) 를 더함
      r(d) > 0  이면 PosDiff,  r(d) <= 0 이면 NegDiff
    오늘을 포함한 직전 w = 5 거래일 동안 합산
    거래일마다 PosDiff 는 큰 순, NegDiff 는 작은 순(하락이 큰 단어부터)으로 상위 n 개

  논문에 명시되지 않아 정한 것
    - 하루에 여러 번 나온 단어도 그 날 수익률은 한 번만 더함 (4단계 "for each word i appearing on postings in day d")
    - 후보는 그 거래일에 나온 단어 (social %K 와 같은 기준)
    - 상위 단어의 빈도는 그 거래일의 빈도 (social %K 와 같은 기준)
    - NegDiff 의 "ascending order of the magnitude" 는 값이 작은 순(가장 음수인 것부터)으로 해석

입력: data/output/social_k_{code}_aligned.csv, social_k_{code}_prices.csv (time_order_social_k.py 결과)
      이미 저장된 주가를 쓰므로 인터넷 필요 없음

사용법 (stock_momentum 폴더에서 실행)
  python src/data/preprocess/price_diff_ranker.py            # data/output 의 모든 social_k_*_prices.csv
  python src/data/preprocess/price_diff_ranker.py 087010

출력 (data/output/)
  price_diff_{code}_pos_keywords.csv   : 거래일별 PosDiff 상위 단어
  price_diff_{code}_neg_keywords.csv   : 거래일별 NegDiff 상위 단어
  price_diff_{code}_daily_features.csv : 거래일별 상위 단어의 점수 합, 빈도 합
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from time_order_social_k import count_daily_frequency

WINDOW = 5  # 가격 차이 랭커의 창: 오늘 포함 직전 5거래일 (논문 4.3절, Zhang 2013)
LAG = 1     # 수익률 시차: 하루 (논문 4.3절)
TOP_N = 10  # 거래일마다 남길 상위 단어 수 (social %K 와 같은 값, 논문에는 명시되지 않음)


def compute_returns(prices, days, lag):
    """거래일별 수익률 r(d) = (C(d) - C(d-l)) / C(d-l)"""
    close = prices.set_index("trading_date")["close"]
    return close.pct_change(lag).reindex(days)


def rolling_sum(values, window):
    """행(거래일) 방향 window 일 합. 결과의 첫 행 = 거래일 window-1"""
    total = np.cumsum(values, axis=0)
    total[window:] = total[window:] - total[:-window]
    return total[window - 1:]


def compute_price_diff(frequency, returns, window):
    """단어마다 직전 window 거래일 동안 나온 날의 수익률을 양수/음수로 나눠 합산"""
    appeared = frequency.to_numpy() > 0
    r = returns.to_numpy(dtype=np.float32)[:, None]
    pos = np.where(appeared & (r > 0), r, np.float32(0))
    neg = np.where(appeared & (r <= 0), r, np.float32(0))
    return rolling_sum(pos, window), rolling_sum(neg, window)


def rank_keywords(score, frequency, window, top_n, name, ascending):
    """그 거래일에 나온 단어 중 점수 순으로 상위 top_n 개"""
    today = frequency.to_numpy()[window - 1:]
    has_score = score < 0 if ascending else score > 0
    day_index, word_index = np.nonzero((today > 0) & has_score)
    keywords = pd.DataFrame({
        "trading_date": frequency.index[window - 1:][day_index],
        "word": frequency.columns[word_index],
        "frequency": today[day_index, word_index],
        name: score[day_index, word_index],
    })
    keywords = keywords.sort_values(
        ["trading_date", name, "frequency"], ascending=[True, ascending, False]
    )
    keywords.insert(1, "rank", keywords.groupby("trading_date").cumcount() + 1)
    return keywords[keywords["rank"] <= top_n].reset_index(drop=True)


def summarize_daily(pos_keywords, neg_keywords, days):
    """거래일별 모델 입력값: 상위 단어의 점수 합과 빈도 합 (논문 4.1절)"""
    features = pd.DataFrame({
        "top_pos_diff_sum": pos_keywords.groupby("trading_date")["pos_diff"].sum(),
        "top_pos_frequency_sum": pos_keywords.groupby("trading_date")["frequency"].sum(),
        "top_neg_diff_sum": neg_keywords.groupby("trading_date")["neg_diff"].sum(),
        "top_neg_frequency_sum": neg_keywords.groupby("trading_date")["frequency"].sum(),
    })
    # PosDiff 단어만 있고 NegDiff 단어는 없는 날(또는 반대)도 0 으로
    return features.reindex(days).fillna(0).rename_axis("trading_date").reset_index()


def run(code, args):
    print(f"\n=== {code} ===")
    out_dir = Path(args.out_dir)
    aligned = pd.read_csv(out_dir / f"social_k_{code}_aligned.csv", parse_dates=["trading_date"])
    prices = pd.read_csv(out_dir / f"social_k_{code}_prices.csv", parse_dates=["trading_date"])

    frequency = count_daily_frequency(aligned, prices)
    returns = compute_returns(prices, frequency.index, args.lag)
    pos_diff, neg_diff = compute_price_diff(frequency, returns, args.window)

    pos_keywords = rank_keywords(pos_diff, frequency, args.window, args.top_n, "pos_diff", ascending=False)
    neg_keywords = rank_keywords(neg_diff, frequency, args.window, args.top_n, "neg_diff", ascending=True)
    features = summarize_daily(pos_keywords, neg_keywords, frequency.index[args.window - 1:])

    pos_keywords.to_csv(out_dir / f"price_diff_{code}_pos_keywords.csv", index=False, encoding="utf-8-sig")
    neg_keywords.to_csv(out_dir / f"price_diff_{code}_neg_keywords.csv", index=False, encoding="utf-8-sig")
    features.to_csv(out_dir / f"price_diff_{code}_daily_features.csv", index=False, encoding="utf-8-sig")

    print(f"거래일 {len(features):,}일 ({features['trading_date'].min():%Y-%m-%d} ~ {features['trading_date'].max():%Y-%m-%d})")
    print(f"PosDiff 키워드가 없는 거래일: {(features['top_pos_diff_sum'] == 0).mean():.1%}")
    print(f"NegDiff 키워드가 없는 거래일: {(features['top_neg_diff_sum'] == 0).mean():.1%}")


def main():
    parser = argparse.ArgumentParser(description="가격 차이 랭커 키워드 순위")
    parser.add_argument("codes", nargs="*", help="종목코드 (예: 087010). 생략하면 out-dir 의 모든 social_k_*_prices.csv")
    parser.add_argument("--out-dir", default="data/output")
    parser.add_argument("--window", type=int, default=WINDOW)
    parser.add_argument("--lag", type=int, default=LAG)
    parser.add_argument("--top-n", type=int, default=TOP_N)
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
