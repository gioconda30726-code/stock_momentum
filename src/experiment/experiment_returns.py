"""
모델 신호대로 투자한 누적 수익률 + 벤치마크와 비교
(Choi et al., 2024, "Stock price momentum modeling using social media data" 4.4절 Investing Scenarios, 5.2절, 그림 3, 표 6)

  투자 방식 (4.4절, 3.2절)
    처음 돈을 5등분. 신호가 나면 한 몫을 다음 거래일 시가에 사서 5거래일째 종가에 팖
    거래일마다 한 몫씩 돌아가며 결정하므로 5일 동안 5몫을 넘게 쓰는 일이 없음
    시나리오 1 : 신호가 없으면 그 몫은 현금으로 둠
    시나리오 2 : 신호가 없으면 그 몫을 벤치마크에 투자 (enhanced index)
    복리로 계산 (5.2절)
  비교 대상
    벤치마크 : 분석 종목들의 동일가중 수익률 (4.4절)
    보유     : 그 종목을 평가 기간 내내 들고 있었을 때 (논문에 없는 추가 비교)
  평가 (표 6): 누적 수익률, 일평균 수익률, 표준편차, 샤프 지수

  논문에 명시되지 않아 정한 것
    - 샤프 지수 = 일평균 / 일표준편차 x sqrt(252), 무위험 수익률 0
    - 벤치마크도 시나리오와 같은 5몫 방식으로 계산 (매일 한 몫을 시가에 동일가중으로 사서 5거래일째 종가에 팖)
    - 거래 비용과 세금은 넣지 않음
    - 시작 값은 첫 평가일 종가 기준 100. 2025-12-30 에 안 끝난 투자는 그날 종가로 평가
    - 그림에는 종목별로 신호가 min-signals 개 이상인 조합 중 F-beta 1위를 사용

입력: data/output/model_results.csv, model_predictions.csv (experiment_train_models.py 결과)
      data/output/social_k_{code}_prices.csv

사용법 (stock_momentum 폴더에서 실행)
  python main.py returns
  python main.py returns --min-signals 40
  python main.py returns --suffix _no_social   # train --no-social 결과로 계산. 출력 파일 이름에도 붙음

출력 (data/output/)
  returns_summary.csv : 종목 x 모델 조합마다 수익률과 비교 대상의 수익률
  returns_daily.csv   : 그림에 그린 선들의 거래일별 값
  returns_chart.png   : 종목별 누적 수익률 그림 (보유까지 포함, 로그 축)
  returns_fig3.png    : 논문 그림 3 형식의 누적 수익률 그림
  returns_fig5c.png   : 논문 그림 5(c) 형식의 소셜 변수 유무 비교 (train --no-social 결과가 있을 때)
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HOLD = 5          # 보유 기간 (논문 4.4절)
MIN_SIGNALS = 20  # 그림에 쓸 조합의 최소 신호 수 (논문에 없음. 논문 표 5 의 최소 신호 수는 23개)
YEAR = 252
START = 100

SERIES = {  # 이름: (그림 표시, 색)
    "scenario1": ("시나리오 1 (신호만)", "#2a78d6"),
    "scenario2": ("시나리오 2 (신호 + 벤치마크)", "#eb6834"),
    "hold": ("종목 보유", "#1baf7a"),
    "benchmark": ("벤치마크 (3종목 동일가중)", "#eda100"),
}
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e7e6e2", "#fcfcfb"


def first_and_rest_returns(prices):
    """first[d]: d 일 시가에 샀을 때 그날 수익률, rest[d]: 보유 중일 때 d 일 수익률"""
    return (prices["close"] / prices["open"] - 1).to_numpy(), prices["close"].pct_change().fillna(0).to_numpy()


def simulate(signals, stock, benchmark=None):
    """5몫을 돌려가며 투자한 거래일별 평가액. benchmark 가 None 이면 신호 없는 몫은 현금"""
    stock_first, stock_rest = stock
    n_days = len(signals)
    sleeves = np.full(HOLD, START / HOLD, dtype=float)
    position = [None] * HOLD   # 몫마다 None(현금), "stock", "benchmark"
    start_day = [0] * HOLD
    value = np.empty(n_days)
    value[0] = START
    for day in range(1, n_days):
        # 어제 결정한 몫이 오늘 시가에 새로 들어감 (5일 전에 산 몫은 어제 종가에 팔렸음)
        sleeve = (day - 1) % HOLD
        if signals[day - 1]:
            position[sleeve] = "stock"
        else:
            position[sleeve] = None if benchmark is None else "benchmark"
        start_day[sleeve] = day
        for i in range(HOLD):
            if position[i] is None:
                continue
            is_first = start_day[i] == day
            if position[i] == "stock":
                sleeves[i] *= 1 + (stock_first[day] if is_first else stock_rest[day])
            else:
                sleeves[i] *= 1 + (benchmark[0][day] if is_first else benchmark[1][day])
        value[day] = sleeves.sum()
    return value


def performance(value):
    """누적 수익률(%), 일평균(%), 일표준편차(%), 샤프 지수, 최대 낙폭(%)"""
    daily = value[1:] / value[:-1] - 1
    std = daily.std()
    return {
        "accum_return": (value[-1] / value[0] - 1) * 100,
        "mean_return": daily.mean() * 100,
        "std_return": std * 100,
        "sharpe": daily.mean() / std * np.sqrt(YEAR) if std > 0 else 0.0,
        "max_drawdown": (value / np.maximum.accumulate(value) - 1).min() * 100,
    }


def draw(curves, labels, out_path):
    """종목별 작은 그림 + 선 끝에 값 표시. 값 차이가 커서 세로축은 로그"""
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    figure, axes = plt.subplots(len(curves), 1, figsize=(10, 4.2 * len(curves)), sharex=True, facecolor=SURFACE)
    for ax, (code, frame) in zip(np.atleast_1d(axes), curves.items()):
        ax.set_facecolor(SURFACE)
        for name, (label, color) in SERIES.items():
            ax.plot(frame.index, frame[name], color=color, linewidth=2, label=label)
        ends = sorted(((frame[name].iloc[-1], name) for name in SERIES), key=lambda item: item[0])
        low, high = frame[list(SERIES)].min().min(), frame[list(SERIES)].max().max()
        min_gap = (high / low) ** 0.055  # 로그 축에서 글자가 겹치지 않을 간격
        position = 0
        for end, name in ends:
            position = max(end, position * min_gap)
            ax.annotate(f"{end:,.0f}", xy=(frame.index[-1], position), xytext=(6, 0),
                        textcoords="offset points", va="center", color=INK, fontsize=9)
        ax.set_yscale("log")
        ticks = [tick for tick in [50, 75, 100, 150, 200, 300, 500, 750, 1000, 1500, 2000, 3000, 5000] if low * 0.8 <= tick <= high * 1.25]
        ax.set_yticks(ticks, [f"{tick:,}" for tick in ticks])
        ax.minorticks_off()
        ax.axhline(START, color=MUTED, linewidth=1)
        ax.grid(axis="y", color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=MUTED, length=0)
        ax.set_title(labels[code], loc="left", color=INK, fontsize=12, pad=10)
        ax.set_ylabel("평가액 (시작 = 100, 로그 축)", color=MUTED, fontsize=9)
        ax.margins(x=0.01)
        ax.legend(loc="upper left", frameon=False, fontsize=9, ncol=3, labelcolor=INK)
    figure.tight_layout()
    figure.savefig(out_path, dpi=150, facecolor=SURFACE)
    plt.close(figure)


def draw_paper_style(curves, labels, out_path):
    """논문 그림 3 형식: 종목마다 rtn(시나리오 1), bm(벤치마크), bm+buzz(시나리오 2). 일반 눈금"""
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    lines = {"scenario1": ("rtn", "#2a78d6"), "benchmark": ("bm", "#eb6834"), "scenario2": ("bm+buzz", "#1baf7a")}
    figure, axes = plt.subplots(2, 2, figsize=(14, 8.5), facecolor=SURFACE)
    axes = axes.ravel()
    for ax, (code, frame), letter in zip(axes, curves.items(), "abc"):
        ax.set_facecolor(SURFACE)
        for name, (label, color) in lines.items():
            ax.plot(frame.index, frame[name], color=color, linewidth=1.5, label=label)
        ax.grid(axis="y", color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(GRID)
        ax.tick_params(colors=MUTED, length=0, labelsize=9)
        ax.tick_params(axis="x", rotation=30)
        ax.legend(loc="upper left", frameon=False, fontsize=10, labelcolor=INK)
        ax.set_title(f"Fig ({letter})  {labels[code]}", loc="left", color=INK, fontsize=11)
    for ax in axes[len(curves):]:
        ax.set_visible(False)
    figure.tight_layout()
    figure.savefig(out_path, dpi=150, facecolor=SURFACE)
    plt.close(figure)


def draw_social_comparison(results, no_social, out_path):
    """논문 그림 5(c) 형식: 종목마다 F-beta 상위 10개 조합의 소셜 변수 있을 때 / 없을 때 F-beta"""
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    merged = results.merge(no_social, on=["code", "model", "params"], suffixes=("", "_no_social"))
    codes = sorted(merged["code"].unique())
    figure, axes = plt.subplots(len(codes), 1, figsize=(11, 3.6 * len(codes)), facecolor=SURFACE)
    for ax, code in zip(np.atleast_1d(axes), codes):
        top = merged[merged["code"] == code].sort_values("f_beta", ascending=False).head(10)
        x = np.arange(len(top))
        ax.set_facecolor(SURFACE)
        ax.bar(x - 0.2, top["f_beta"], width=0.36, color="#2a78d6", label="소셜 변수 포함")
        ax.bar(x + 0.2, top["f_beta_no_social"], width=0.36, color="#eb6834", label="소셜 변수 제외")
        ax.set_xticks(x, [f"{row.model}\n{row.params}" for row in top.itertuples()], fontsize=8)
        ax.grid(axis="y", color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=MUTED, length=0)
        ax.set_title(code, loc="left", color=INK, fontsize=12)
        ax.set_ylabel("F-beta", color=MUTED, fontsize=9)
        ax.legend(loc="lower right", bbox_to_anchor=(1, 1), frameon=False, fontsize=9, ncol=2, labelcolor=INK)
    figure.tight_layout()
    figure.savefig(out_path, dpi=150, facecolor=SURFACE)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="모델 신호대로 투자한 누적 수익률과 벤치마크 비교")
    parser.add_argument("--out-dir", default="data/output")
    parser.add_argument("--min-signals", type=int, default=MIN_SIGNALS, help="그림에 쓸 조합의 최소 신호 수")
    parser.add_argument("--suffix", default="", help="읽고 쓸 파일 이름 뒤에 붙일 말 (예: _no_social)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    suffix = args.suffix
    results = pd.read_csv(out_dir / f"model_results{suffix}.csv", dtype={"code": str})
    predictions = pd.read_csv(out_dir / f"model_predictions{suffix}.csv", dtype={"code": str}, parse_dates=["trading_date"])
    codes = sorted(results["code"].unique())
    days = pd.DatetimeIndex(sorted(predictions["trading_date"].unique()))

    returns = {}
    for code in codes:
        prices = pd.read_csv(out_dir / f"social_k_{code}_prices.csv", parse_dates=["trading_date"]).set_index("trading_date")
        # 첫날의 전일 종가가 필요해서 수익률을 먼저 계산한 뒤 평가 기간만 자름
        first, rest = first_and_rest_returns(prices)
        keep = prices.index.get_indexer(days)
        returns[code] = (first[keep], rest[keep])
    benchmark = (np.mean([returns[code][0] for code in codes], axis=0), np.mean([returns[code][1] for code in codes], axis=0))

    def compound(daily):
        daily = daily.copy()
        daily[0] = 0  # 첫 평가일 종가에서 시작
        return START * np.cumprod(1 + daily)

    # 벤치마크도 5몫 방식: 신호가 하나도 없는 시나리오 2 와 같음 (stock 은 쓰이지 않음)
    baselines = {"benchmark": simulate(np.zeros(len(days), dtype=bool), returns[codes[0]], benchmark)}
    rows, curves, labels = [], {}, {}
    for code, group in predictions.groupby("code"):
        hold = compound(returns[code][1])
        scored = results[results["code"] == code].sort_values("f_beta", ascending=False)
        eligible = scored[scored["n_signals"] >= args.min_signals]
        best = eligible.iloc[0] if len(eligible) else scored.iloc[0]
        for (model, params), combo in group.groupby(["model", "params"]):
            signals = combo.set_index("trading_date")["prediction"].reindex(days).fillna(0).astype(bool).to_numpy()
            scenario1 = simulate(signals, returns[code])
            scenario2 = simulate(signals, returns[code], benchmark)
            score = scored[(scored["model"] == model) & (scored["params"] == params)].iloc[0]
            summary = performance(scenario1)
            rows.append({
                "code": code, "model": model, "params": params, "f_beta": score["f_beta"],
                "n_signals": int(signals.sum()), **summary,
                "accum_scenario2": performance(scenario2)["accum_return"],
                "accum_hold": performance(hold)["accum_return"],
                "accum_benchmark": performance(baselines["benchmark"])["accum_return"],
            })
            if model == best["model"] and params == best["params"]:
                curves[code] = pd.DataFrame(
                    {"scenario1": scenario1, "scenario2": scenario2, "hold": hold, **baselines}, index=days
                ).rename_axis("trading_date")
                labels[code] = f"{code} · {model} {params} · 신호 {int(signals.sum())}개"

    summary = pd.DataFrame(rows).sort_values(["code", "f_beta"], ascending=[True, False])
    summary.to_csv(out_dir / f"returns_summary{suffix}.csv", index=False, encoding="utf-8-sig")
    pd.concat(curves, names=["code"]).reset_index().to_csv(out_dir / f"returns_daily{suffix}.csv", index=False, encoding="utf-8-sig")
    draw(curves, labels, out_dir / f"returns_chart{suffix}.png")
    draw_paper_style(curves, labels, out_dir / f"returns_fig3{suffix}.png")
    no_social_path = out_dir / "model_results_no_social.csv"
    if not suffix and no_social_path.exists():
        draw_social_comparison(results, pd.read_csv(no_social_path, dtype={"code": str}), out_dir / "returns_fig5c.png")

    print(f"benchmark: {performance(baselines['benchmark'])}")
    for code, frame in curves.items():
        print(f"\n=== {labels[code]} ===")
        print(pd.DataFrame({name: performance(frame[name].to_numpy()) for name in SERIES}).round(3).to_string())
        all_combos = summary[summary["code"] == code]
        print(f"시나리오 1 이 벤치마크를 이긴 조합 {(all_combos['accum_return'] > all_combos['accum_benchmark']).sum()}/{len(all_combos)}, "
              f"종목 보유를 이긴 조합 {(all_combos['accum_return'] > all_combos['accum_hold']).sum()}/{len(all_combos)}, "
              f"중앙값 {all_combos['accum_return'].median():.1f}%")
    print(f"\n저장: {out_dir / f'returns_summary{suffix}.csv'}, {out_dir / f'returns_daily{suffix}.csv'}, {out_dir / f'returns_chart{suffix}.png'}")


if __name__ == "__main__":
    main()
