"""
사전 만들기 실험: 발표 슬라이드(2~3단계) 방식
(논문 방식은 makedic.py. 이 파일은 비교용 실험이며 논문에 없는 방법)

  1. 사전 작업   : 일정 빈도 이상 등장한 글자 조합만 1차 후보
  2. 세 척도     : soynlp WordExtractor 로 후보마다 계산
                   - 응집도 점수 (cohesion_forward)
                   - 브랜칭 엔트로피 (right_branching_entropy)
                   - 액세서 버라이어티 (right_accessor_variety)
  3. 필터링      : 응집도 a 이상, 브랜칭 엔트로피 b 이상, 액세서 버라이어티 c 이상 (3중 커트라인)
  4. 상대적 점수 : Score(w) = 응집도(w) x 브랜칭 엔트로피(w)
                   어절의 앞부분 w1, w2, ... 중 Score(w(n-1)) < Score(w(n)) > Score(w(n+1)) 인
                   가운데 후보 w(n) 을 단어로 선택 (예: 유진 < 유진로봇 > 유진로봇이)
  5. 사전 구축   : 한 번 이상 선택된 단어를 Score 내림차순으로 정렬

사용법 (stock_momentum 폴더에서 실행)
  python main.py dictionary                # 폴더의 모든 discussion_*_posts.csv
  python main.py dictionary 056080 --a 0.1 --b 1.5 --c 8

출력 (data/output/)
  experiment_{code}_dictionary.csv : 사전 (Score 내림차순)
  experiment_{code}_candidates.csv : 1차 후보 전체와 세 척도 값, 커트라인 통과 여부 (a, b, c 를 정할 때 보는 표)
"""

import argparse
from collections import Counter
from pathlib import Path

from src.data.preprocess.makedic import load_documents  # 글 불러오기와 정제는 논문 방식과 똑같이

import pandas as pd
from soynlp.word import WordExtractor

MIN_FREQUENCY = 10  # 사전 작업: 이 빈도 이상 등장한 글자 조합만 1차 후보
MIN_COHESION = 0.05  # a (슬라이드/논문에 값 없음, 임시값)
MIN_ENTROPY = 1.0    # b (임시값)
MIN_VARIETY = 5      # c (임시값)
MAX_WORD_LENGTH = 10


def compute_candidates(sents, min_frequency):
    """1~2. 빈도 이상 후보마다 세 척도와 상대적 점수 계산"""
    extractor = WordExtractor(max_left_length=MAX_WORD_LENGTH, min_frequency=min_frequency, verbose_points=0)
    extractor.train(sents)
    rows = []
    for word, s in extractor.word_scores().items():
        # 어절 왼쪽(L)에 나온 횟수 기준: 한국어 어절은 [단어 + 조사/어미] 구조
        if len(word) < 2 or s.leftside_frequency < min_frequency:
            continue
        rows.append({
            "word": word,
            "frequency": s.leftside_frequency,
            "cohesion": s.cohesion_forward,
            "branching_entropy": s.right_branching_entropy,
            "accessor_variety": s.right_accessor_variety,
        })
    candidates = pd.DataFrame(rows)
    candidates["score"] = candidates["cohesion"] * candidates["branching_entropy"]
    return candidates


def apply_cutoffs(candidates, a, b, c):
    """3. 3중 커트라인"""
    candidates["passed"] = (
        (candidates["cohesion"] >= a)
        & (candidates["branching_entropy"] >= b)
        & (candidates["accessor_variety"] >= c)
    )
    return candidates


def select_local_maxima(sents, candidates):
    """4. 어절마다 앞부분 후보들의 Score 를 비교해 앞뒤보다 큰 가운데 후보를 선택"""
    # 커트라인을 통과하지 못한 후보는 Score 0 으로 취급
    passed = candidates[candidates["passed"]]
    score = dict(zip(passed["word"], passed["score"]))

    eojeols = Counter(eojeol for sent in sents for eojeol in sent.split())
    selected = Counter()
    for eojeol, count in eojeols.items():
        n_max = min(len(eojeol), MAX_WORD_LENGTH)
        # prefix_scores[n] = Score(어절의 앞 n 글자), n = 1 ~ n_max (+ 앞뒤 경계는 0)
        prefix_scores = [0.0] + [score.get(eojeol[:n], 0.0) for n in range(1, n_max + 1)] + [0.0]
        for n in range(2, n_max + 1):
            if prefix_scores[n - 1] < prefix_scores[n] > prefix_scores[n + 1]:
                selected[eojeol[:n]] += count
    return selected


def build_dictionary(candidates, selected):
    """5. 선택된 단어를 Score 내림차순으로"""
    dictionary = candidates[candidates["word"].isin(selected)].copy()
    dictionary["selected_count"] = dictionary["word"].map(selected)
    columns = ["word", "score", "cohesion", "branching_entropy", "accessor_variety", "frequency", "selected_count"]
    return dictionary[columns].sort_values("score", ascending=False).reset_index(drop=True)


def run(code, args):
    print(f"\n=== {code} ===")
    docs = load_documents(code, args.data_dir)
    sents = [sent for doc in docs["sents"] for sent in doc]
    print(f"문서 {len(docs):,}건 / 문장 {len(sents):,}개")

    candidates = apply_cutoffs(compute_candidates(sents, args.min_frequency), args.a, args.b, args.c)
    selected = select_local_maxima(sents, candidates)
    dictionary = build_dictionary(candidates, selected)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True)
    dictionary.to_csv(out_dir / f"experiment_{code}_dictionary.csv", index=False, encoding="utf-8-sig")
    candidates.sort_values("score", ascending=False).to_csv(out_dir / f"experiment_{code}_candidates.csv", index=False, encoding="utf-8-sig")

    print(f"1차 후보 {len(candidates):,}개 -> 커트라인 통과 {candidates['passed'].sum():,}개 -> 사전 {len(dictionary):,}개")
    print("세 척도 분포 (a, b, c 정할 때 참고):")
    print(candidates[["cohesion", "branching_entropy", "accessor_variety"]].quantile([0.25, 0.5, 0.75, 0.9]).round(3).to_string())
    print("사전 상위 30개:", ", ".join(dictionary["word"].head(30)))


def main():
    parser = argparse.ArgumentParser(description="사전 만들기 실험 (슬라이드 방식)")
    parser.add_argument("codes", nargs="*", help="종목코드 (예: 087010). 생략하면 폴더의 모든 discussion_*_posts.csv")
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--out-dir", default="data/output")
    parser.add_argument("--min-frequency", type=int, default=MIN_FREQUENCY)
    parser.add_argument("--a", type=float, default=MIN_COHESION, help="응집도 커트라인")
    parser.add_argument("--b", type=float, default=MIN_ENTROPY, help="브랜칭 엔트로피 커트라인")
    parser.add_argument("--c", type=int, default=MIN_VARIETY, help="액세서 버라이어티 커트라인")
    args = parser.parse_args()
    codes = args.codes or sorted(
        path.stem.removeprefix("discussion_").removesuffix("_posts") for path in Path(args.data_dir).glob("discussion_*_posts.csv")
    )
    for code in codes:
        run(code, args)


if __name__ == "__main__":
    main()
