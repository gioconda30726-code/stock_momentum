"""
윈도우 크기별 social %K 가 0 인 거래일 비교
(0 인 날 = social %K > 100 인 단어가 하나도 없는 거래일)

입력: data/output/social_k_{code}_aligned.csv, social_k_{code}_prices.csv (time_order_social_k.py 결과)
      이미 저장된 주가를 쓰므로 인터넷 필요 없음

사용법 (stock_momentum 폴더에서 실행)
  python main.py window

출력 (data/output/)
  window_zero_summary.csv : 종목 x 윈도우마다 전체 거래일 수, 0 인 거래일 수, 비율
  window_zero_ratio.csv   : 비율만 종목(행) x 윈도우(열) 표로 정리
"""

from pathlib import Path

import pandas as pd

from src.data.preprocess.time_order_social_k import compute_social_k, count_daily_frequency

WINDOWS = [3, 5, 7, 10, 14, 20, 30]
OUT_DIR = Path("data/output")


def count_zero_days(frequency, window):
    """윈도우 하나에 대해 전체 거래일 수와 키워드가 없는 거래일 수"""
    keywords = compute_social_k(frequency, window)
    days = frequency.index[window:]  # 앞의 window 일은 비교할 과거가 없어서 제외
    n_keywords = keywords.groupby("trading_date").size().reindex(days, fill_value=0)
    return len(days), int((n_keywords == 0).sum())


def main():
    rows = []
    for path in sorted(OUT_DIR.glob("social_k_*_prices.csv")):
        code = path.stem.removeprefix("social_k_").removesuffix("_prices")
        print(f"=== {code} ===")
        aligned = pd.read_csv(OUT_DIR / f"social_k_{code}_aligned.csv", parse_dates=["trading_date"])
        prices = pd.read_csv(path, parse_dates=["trading_date"])
        frequency = count_daily_frequency(aligned, prices)

        for window in WINDOWS:
            total_days, zero_days = count_zero_days(frequency, window)
            rows.append({
                "code": code,
                "window": window,
                "total_days": total_days,
                "zero_days": zero_days,
                "zero_ratio": zero_days / total_days,
            })
            print(f"  window {window:2d}: {zero_days}/{total_days} ({zero_days / total_days:.1%})")

    summary = pd.DataFrame(rows)
    zero_ratio = summary.pivot(index="code", columns="window", values="zero_ratio")

    summary.to_csv(OUT_DIR / "window_zero_summary.csv", index=False, encoding="utf-8-sig")
    zero_ratio.to_csv(OUT_DIR / "window_zero_ratio.csv", encoding="utf-8-sig")
    print(f"\n저장: {OUT_DIR / 'window_zero_summary.csv'}, {OUT_DIR / 'window_zero_ratio.csv'}")


if __name__ == "__main__":
    main()
