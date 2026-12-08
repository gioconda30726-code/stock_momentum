"""
종목토론방 크롤링 데이터 -> 종목별 명사 사전 + 명사 토큰화
(Choi et al., 2024, "Stock price momentum modeling using social media data" 4.2절 two-fold 방식)

  1단계: soynlp NounExtractor v2 를 종목 게시판의 모든 글(게시글+댓글)에 적용해 명사 추출 -> 사전
  2단계: 그 명사들을 'Noun' 항목에 등록한 맞춤형 품사 태거로 글마다 토큰에 태그를 붙이고 명사만 남김

사용법 (stock_momentum 폴더에서 실행)
  python src/data/preprocess/makedic.py                 # 폴더의 모든 discussion_*_posts.csv
  python src/data/preprocess/makedic.py 087010
  python src/data/preprocess/makedic.py 087010 056080 018290

출력 (data/output/)
  tagged_{code}_dictionary.csv : 명사 사전 (명사, 빈도, 명사 점수)
  tagged_{code}_tokenized.csv  : 사전으로 태깅해 명사만 남긴 게시글/댓글
"""

import argparse
import html
import platform
import re
from pathlib import Path


def _skip_wmi(*args, **kwargs):
    raise OSError("WMI 조회 생략")


# Windows + Python 3.13: numpy/scipy import 중 WMI 조회가 가끔 멈춰 실행이 시작되지 않는 문제 방지
# (OSError 가 나면 platform 모듈이 환경변수 등 다른 방법으로 대신 알아냄)
platform._wmi_query = _skip_wmi

import pandas as pd
from soynlp.noun import LRNounExtractor_v2
from soynlp.postagger import Dictionary, LREvaluator, LRTemplateMatcher, SimpleTagger, UnknowLRPostprocessor

MIN_FREQUENCY = 10  # 이 빈도 이상 등장한 명사만 사전에 등록 (논문에는 명시 없음)

HTML_TAG = re.compile(r"<[^>]+>") 
#<이걸로 시작해서 >이걸로 끝나는 글자. []대괄호가 한 글자라는 뜻이고 ^>이게 >가 아닌 글자. +는 바로 앞의 것의 규칙을 따르는 여러 글자임. 그래서 <[^>]+>는 <로 시작하고 >끝나는데 >를 포함하지 않는 글자
#re는 글자 규칙 찾는 도구모음
#complie은 규칙을 만드는 것
#r은 ""안의 글자를 그대로 쓰겠다는 뜻.
URL = re.compile(r"https?://\S+|www\.\S+")
#http로 시작하는데 s는0~1개 정도 있고 뒤에 :/가 있고 뒤에 공백이 없는 글자 여러개
#|는 또는 이란ㄴ 뜻
#\.는 .을 그대로 쓴다. 그냥 .은 모든 글자를 의미.
NOT_WORD_CHAR = re.compile(r"[^가-힣a-zA-Z0-9\s]")  # ㅋㅋ, ㅠㅠ 같은 낱자모와 기호 제거
#가-힣 한글, a-z,A-Z 영어 대소문자, 0-9 숫자,\s공백이 아닌 글자. 
SENT_SPLIT = re.compile(r"[\n\r.!?]+")
#\n\r줄바꿈, .!?, 중 아무거나 한개 이상. 
#문장 나누기
SPACES = re.compile(r"\s+")
#공백1개 이상
#글자로 나누기

def clean_text(text):
    """한 건의 글을 문장 리스트로 정제"""
    if not isinstance(text, str): # 한 게시글이 문자열로 안되어 있으면 빈리스트로 반환
        return []
    
    text = HTML_TAG.sub("\n", html.unescape(text))  # &quot; &middot; 등으로 되어 있는 것을 "", ?, ! 등 이런 것들로 다시 고쳐줌.
    text = URL.sub(" ", text) #url주소 없애기
    sents = []
    for sent in SENT_SPLIT.split(text): 
        sent = SPACES.sub(" ", NOT_WORD_CHAR.sub(" ", sent)).strip().lower()
    # 줄바꿈, . , !, ?을 기준으로 문장을 나눔 -> 기호 없애기 -> 공백 줄이기 -> 소문자로 바꾸기
        if sent:
            sents.append(sent)
    return sents
# clean_text()는 한 게시글 텍스트 파일을 문장별로 나눠주는 함수.
#정상적으로는 sents 리스트가 만들어졌을 때, 즉 문장 리스트가 만들어졌을 때 끝난다.
#만약 text 데이터가 문자열이 아니거나 비어있는 데이터라면 그냥 넘어간다. 

def load_documents(code, data_dir):
    """discussion_{code}_posts.csv, _comments.csv 의 게시글(제목+본문)과 댓글을 하나의 표로"""
    data_dir = Path(data_dir)
    #Path()는 경로를 만드는 함수. data_dir는 csv 파일이 있는 폴더 주소.
    posts = pd.read_csv(data_dir / f"discussion_{code}_posts.csv", low_memory=False)
    comments = pd.read_csv(data_dir / f"discussion_{code}_comments.csv", low_memory=False)# 댓글 파일 데이터 꺼내오기.

    posts_doc = pd.DataFrame({
        "source": "post",
        "post_id": posts["post_id"],
        "doc_id": posts["post_id"],
        "date": posts["date"],
        "text": posts["title"].fillna("").astype(str) + "\n" + posts["content"].fillna("").astype(str),
        # fillna("")는 엑셀에 비어있는 칸/값 없는 칸을 빈칸으로 만든다
        #astype(str)는 숫자나 날짜를 글자로 만든다. 문자열로 마든다.
    })
    comments_doc = pd.DataFrame({
        "source": "comment",
        "post_id": comments["post_id"],
        "doc_id": comments["comment_id"],
        "date": comments["date"],
        "text": comments["content"].fillna("").astype(str),
    })
    docs = pd.concat([posts_doc, comments_doc], ignore_index=True)
    #concat()은 여러 표를 합치는 함수, 위아래로 합치는거라 공통변수가 아닌 것은 그 변수 값이 없으면 NaN로 나옴.
    docs["sents"] = docs["text"].map(clean_text)
    #map()은 text 값들을 clean_text 전처리에 넣어서 sents라는 변수에 넣는 것.
    return docs
# load_documents는 게시글과 댓글을 합쳐서 하나의 표로 만드는 함수.



def build_dictionary(sents, min_frequency):
    """1단계: soynlp NounExtractor v2 로 추출한 명사 = 사전

    입력: 한 종목의 모든 문장 (게시글+댓글, 2023~2025 전체)
    출력: 표 [word, noun_frequency, noun_score], 많이 나온 순
    원리: 어절을 왼쪽(L)+오른쪽(R)으로 나눠, R에 '이/을/은' 같은 조사가 자주 붙는 L을 명사로 봄
          → 사전 없이 데이터만으로 신조어·종목 용어(예: 펩트론)도 찾을 수 있음
    한계: 전체 기간 문장으로 만들어서 test 기간 단어도 사전에 들어감 (정보 통제 확인 필요)
    """
    extractor = LRNounExtractor_v2(verbose=False, extract_compound=True)  # 복합명사도 추출 (예: 유상+증자 → 유상증자)
    nouns = extractor.train_extract(sents, min_noun_frequency=min_frequency)
    # 빈도 min_frequency(10) 미만은 버림 → 오타·한두 번 나온 단어 제거
    # 코드엔 안 보이지만 기본값 min_noun_score=0.3: 명사 점수 0.3 미만도 버림
    # nouns로 문장 별로 전처리된 자료를 단어별로 나누는 작업.
    dictionary = pd.DataFrame(
        [{"word": noun, "noun_frequency": s.frequency, "noun_score": s.score} for noun, s in nouns.items()],
        columns=["word", "noun_frequency", "noun_score"],
    )  # noun_frequency: 명사로 나온 횟수, noun_score: (명사 뒤 조사 빈도 - 명사 아닌 어미 빈도) / 전체, -1~1, 클수록 명사다움
    return dictionary.sort_values("noun_frequency", ascending=False).reset_index(drop=True)
#목적: build_dictionary()는 명사 사전을 만듦 (명사 횟수를 내림차순으로 정렬해서 정리)
#출력: 명사마다 (빈도, 점수) -> 표로 바꿔

def tokenize_documents(docs, dictionary):
    """2단계: 사전의 명사를 'Noun' 으로 등록한 품사 태거로 태깅하고 명사만 남김

    입력: docs (글마다 sents), dictionary (1단계 명사 사전)
    출력: 표 [source, post_id, doc_id, date, tokens], tokens = 명사를 띄어쓰기로 이은 문자열
    예시: ["펩트론이 오른다", "임상결과 좋다"] → "펩트론 임상 결과"
    한계: 사전에 없는 단어는 버려짐 (예: 빈도 10 미만 신조어 "떡상"), 조사·동사·형용사도 버려짐
    """
    pos_dict = Dictionary({"Noun": set(dictionary["word"])})  # 사전 단어를 전부 '명사'로 등록
    tagger = SimpleTagger(LRTemplateMatcher(pos_dict), LREvaluator(), UnknowLRPostprocessor())
    # 태거: 어절을 사전 단어 기준으로 나눠 품사를 붙임 (예: "펩트론이" → 펩트론/Noun + 이/None)
    #       붙여 쓴 말도 사전 단어로 나눔 (예: "임상결과" → 임상, 결과)

    def tokenize(sents):  # 글 1건의 문장들 → 명사만 이은 문자열
        tokens = []
        for sent in sents:
            tokens.extend(word for word, tag in tagger.tag(sent) if tag == "Noun")  # 명사만 남김
        return " ".join(tokens)  # sents가 []면 "" (빈칸) 리스트를 문자열로 만드는데 공백1개를 띄워서 만듦.

    out = docs[["source", "post_id", "doc_id", "date"]].copy()  # 원문(text, sents)은 빼고 구분용 칸만
    out["tokens"] = docs["sents"].map(tokenize)  # 글마다 적용
    return out
# 목적: 태깅하기 위함.
# 입력/출력: 문장별로 나눈 표, 사전을 넣으면 표를 사전으로 태깅되서 나옴


def run(code, args):
    print(f"\n=== {code} ===")
    docs = load_documents(code, args.data_dir)
    sents = [sent for doc in docs["sents"] for sent in doc]
    print(f"문서 {len(docs):,}건 / 문장 {len(sents):,}개")

    dictionary = build_dictionary(sents, args.min_frequency)
    tokenized = tokenize_documents(docs, dictionary)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True)
    dictionary.to_csv(out_dir / f"tagged_{code}_dictionary.csv", index=False, encoding="utf-8-sig")
    tokenized.to_csv(out_dir / f"tagged_{code}_tokenized.csv", index=False, encoding="utf-8-sig")

    print(f"사전 {len(dictionary):,}개")
    print(f"토큰이 없는 글: {(tokenized['tokens'] == '').mean():.1%}")
    print("사전 상위 30개:", ", ".join(dictionary["word"].head(30)))
# 목적: 사전, 태깅한 것들을 csv로 만드는 것.
#입출력: 종목코드, args(읽을 폴더, 저장 폴더, 빈도 기준)을 넣으면 태깅된 csv가 나옴.

def main():
    parser = argparse.ArgumentParser(description="종목토론방 데이터 명사 사전 구축 + 토큰화")
    parser.add_argument("codes", nargs="*", help="종목코드 (예: 087010). 생략하면 폴더의 모든 discussion_*_posts.csv")
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--out-dir", default="data/output")
    parser.add_argument("--min-frequency", type=int, default=MIN_FREQUENCY)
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
