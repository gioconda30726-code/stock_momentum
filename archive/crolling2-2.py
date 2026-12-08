# -*- coding: utf-8 -*-
"""
Naver Stock Discussion Crawler (통합본)
Target: Peptron (stock code: 087010)
Period: 2023-01-01 ~ 2025-12-31

전체 흐름:
1) 설정값 정리
2) 공용 API 요청 함수 (재시도 로직 포함, 아래 3개 API가 전부 이 함수를 씀)
   - by-item          : 게시글 목록 (제목/본문/작성자/날짜)
   - reactions        : 조회수/좋아요/싫어요
   - comment-counts   : 댓글 수
3) 1단계: by-item API로 게시글 목록을 페이지별로 끝까지 수집
4) 2단계: 모은 게시글들의 post_id를 묶어서(batch) reactions/comment-counts로
   실제 조회수/좋아요/싫어요/댓글수를 채워넣음
   (why: by-item 목록 API 응답에는 이 값들이 항상 0으로만 나오기 때문)
5) 최종 결과를 CSV로 저장
"""

import time
from datetime import datetime

import requests
import pandas as pd


# =========================================================
# 1) 설정
# =========================================================

STOCK_CODE = "087010"  # Peptron
START_DATE = datetime(2023, 1, 1)
END_DATE = datetime(2025, 12, 31, 23, 59, 59)

OUTPUT_FILE = "peptron_board_2023_2025_final.csv"

PAGE_SIZE = 30            # 목록 API 한 페이지당 글 개수
BATCH_SIZE = 50           # 보완 API(reactions/comment-counts) 한 번에 묶어 보낼 postId 개수
REQUEST_DELAY_SEC = 0.3   # 매 요청 사이 대기 시간 (서버 부담 줄이기용)

BY_ITEM_URL = "https://stock.naver.com/api/community/discussion/posts/by-item"
REACTIONS_URL = "https://stock.naver.com/api/community/discussion/posts/reactions"
COMMENT_COUNTS_URL = "https://stock.naver.com/api/community/discussion/posts/comment-counts"

REQUEST_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120.0 Safari/537.36",
    "Referer": f"https://stock.naver.com/domestic/stock/{STOCK_CODE}/discussion",
}

session = requests.Session()
session.headers.update(REQUEST_HEADERS)


# =========================================================
# 2) 공용 API 요청 함수 (재시도 포함)
# =========================================================

def fetch_json_with_retry(url, params, max_retries=5):
    """
    GET 요청을 보내고 JSON으로 변환해서 반환.
    실패하면(네트워크 오류, 타임아웃 등) 점점 대기시간을 늘려가며 재시도.
    3개 API(by-item, reactions, comment-counts) 모두 이 함수를 공용으로 사용.
    """
    for attempt in range(1, max_retries + 1):
        try:
            response = session.get(url, params=params, timeout=10)
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError) as e:
            wait_sec = 2 * attempt
            print(f"   ! Request failed ({e}), retrying in {wait_sec}s "
                  f"(attempt {attempt}/{max_retries})...")
            time.sleep(wait_sec)

    raise RuntimeError(f"Failed to fetch {url} after multiple retries.")


def chunked(items, size):
    """리스트를 size개씩 잘라서 순서대로 반환 (배치 요청용)."""
    for i in range(0, len(items), size):
        yield items[i:i + size]


# =========================================================
# 3) 1단계: 게시글 목록 수집 (by-item API)
# =========================================================

def fetch_posts_page(offset=None):
    params = {
        "discussionType": "domesticStock",
        "itemCode": STOCK_CODE,
        "isHolderOnly": "false",
        "excludesItemNews": "false",
        "isItemNewsOnly": "false",
        "isCleanbotPassedOnly": "false",
        "pageSize": PAGE_SIZE,
    }
    if offset is not None:
        params["offset"] = offset
    return fetch_json_with_retry(BY_ITEM_URL, params)
# fetch_posts_page 함수는 첫 페이지를 포함해서 다음 페이지의 주문서 데이터를 받기 위해 만들어진 함수
# offset은 순서번호의 마지막 번호이다. 그래서 첫 페이지에서는 offset이 None 혹은 가장 작은 수로 되어 있음 

# 엑셀에 넣지 않을 키 (너무 길거나 목록 API에서는 항상 0이라 의미 없는 값)
DROP_KEYS = [
    "contentJsonSwReplaced",   # 에디터 원본 JSON: 길어서 엑셀 칸 한도(32,767자)를 넘을 수 있음
    "commentCount", "recommendCount", "notRecommendCount", "viewCount",  # 2단계에서 진짜 값으로 채움
]

def parse_post(raw_post):
    post = dict(raw_post)                      # 원본을 복사해서 모든 키를 그대로 가져옴
    for key in DROP_KEYS:
        post.pop(key, None)
#parse_post 함수는 게시글 하나를 받아서 우리가 원하는 행태의 목록으로 만드는 함수이다.
#전체 데이터:data
#30개씩 끊은 데이터:raw_posts
#하나의 게시글:raw_post
    # writer는 딕셔너리 안의 딕셔너리라 엑셀 한 칸에 넣기 어려움 → writer_nickname처럼 펼치기
    writer = post.pop("writer", None) or {}
    for key, value in writer.items():
        post["writer_" + key] = value
    # pop은 딕셔너리에서 키를 제거하고 그 값들은 그대로 저장하는 함수.
    #이 과정은 writer 딕셔러리 안에 있는 3개의 키들을 없애고 새롭게 키 이름을 만들어주고 그 값을 안에 넣어주는 과정이다.
    
    # 아래 코드(collect_posts, enrich, DataFrame)에서 쓰는 이름은 그대로 유지
    post["post_id"] = str(raw_post.get("id", ""))
    post["date"] = datetime.strptime(raw_post["writtenAt"], "%Y-%m-%dT%H:%M:%S")
    post["author"] = post.pop("writer_nickname", "")
    post["content"] = post.pop("contentSwReplacedButImg", "")
    post["views"] = 0
    post["likes"] = 0
    post["dislikes"] = 0
    post["comment_count"] = 0
    post["collected_at"] = None                # enrich 단계에서 채움
    return post
    #get은 값을 꺼내는 함수이다. 그래서 원 데이터인 rqw_post에서 id 키의 값을 꺼내온것.
    #strptime 함수는 문자열을 날짜, 시간으로 만들어주는 함수이다.



def is_within_date_range(post_date):
    return START_DATE <= post_date <= END_DATE


def is_older_than_start_date(post_date):
    return post_date < START_DATE


def collect_posts():
    """목표 기간(START_DATE~END_DATE)에 해당하는 게시글을 전부 수집."""
    print("Step 1: Collecting post list (title/content/author/date)...")

    collected_posts = []
    offset = None
    page_number = 1

    while True:
        data = fetch_posts_page(offset)
        raw_posts = data.get("posts", [])

        if not raw_posts:
            print(" -> No more posts returned, stopping.")
            break

        found_older_post = False

        for raw_post in raw_posts:
            post = parse_post(raw_post)

            if is_within_date_range(post["date"]):
                collected_posts.append(post)

            if is_older_than_start_date(post["date"]):
                found_older_post = True

        print(f" - Page {page_number} done (total collected: {len(collected_posts)}, "
              f"last date on page: {parse_post(raw_posts[-1])['date']})")

        if found_older_post:
            print(" -> Reached posts older than start date, stopping.")
            break

        offset = raw_posts[-1]["orderNo"]
        page_number += 1
        time.sleep(REQUEST_DELAY_SEC)

    return collected_posts


# =========================================================
# 4) 2단계: 조회수/좋아요/싫어요/댓글수 보완
# =========================================================

def fetch_reactions_map(post_ids):
    """postId -> {views, likes, dislikes} 딕셔너리 생성."""
    result = {}
    batches = list(chunked(post_ids, BATCH_SIZE))

    for i, batch in enumerate(batches, start=1):
        ids_param = ",".join(batch)
        data = fetch_json_with_retry(REACTIONS_URL, {"postIds": ids_param})

        for item in data:
            result[str(item["postId"])] = {
                "views": item.get("viewCount", 0),
                "likes": item.get("recommendCount", 0),
                "dislikes": item.get("notRecommendCount", 0),
            }

        print(f" - reactions batch {i}/{len(batches)} done")
        time.sleep(REQUEST_DELAY_SEC)

    return result


def fetch_comment_counts_map(post_ids):
    """postId -> commentCount 딕셔너리 생성."""
    result = {}
    batches = list(chunked(post_ids, BATCH_SIZE))

    for i, batch in enumerate(batches, start=1):
        ids_param = ",".join(batch)
        data = fetch_json_with_retry(COMMENT_COUNTS_URL, {"postIds": ids_param})

        for item in data.get("commentCounts", []):
            result[str(item["postId"])] = item.get("commentCount", 0)

        print(f" - comment-counts batch {i}/{len(batches)} done")
        time.sleep(REQUEST_DELAY_SEC)

    return result


def enrich_posts(posts):
    """수집된 posts 리스트에 실제 조회수/좋아요/싫어요/댓글수를 채워넣음."""
    print("Step 2: Enriching with views/likes/dislikes/comment_count...")

    post_ids = [post["post_id"] for post in posts]

    reactions_map = fetch_reactions_map(post_ids)
    comment_counts_map = fetch_comment_counts_map(post_ids)

    for post in posts:
        reaction = reactions_map.get(post["post_id"], {})
        post["views"] = reaction.get("views", 0)
        post["likes"] = reaction.get("likes", 0)
        post["dislikes"] = reaction.get("dislikes", 0)
        post["comment_count"] = comment_counts_map.get(post["post_id"], 0)

    return posts


# =========================================================
# 5) 전체 실행
# =========================================================

def run_crawler():
    posts = collect_posts()
    posts = enrich_posts(posts)

    print("Step 3: Saving results to CSV...")
    result_df = pd.DataFrame(posts)

    if not result_df.empty:
        result_df = result_df.sort_values("date").reset_index(drop=True)

    result_df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
    print(f"Done! Total {len(result_df)} posts -> {OUTPUT_FILE}")

    return result_df


if __name__ == "__main__":
    run_crawler()