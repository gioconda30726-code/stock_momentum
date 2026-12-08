import os
import pickle
import time
from datetime import datetime

import requests
import pandas as pd

# ===== 설정 =====
STOCK_CODES = [
    "087010",  # 펩트론
    "056080",  # 유진로봇
    "018290",  # 브이티
]

START_DATE = datetime(2023, 1, 1)
END_DATE = datetime(2025, 12, 31, 23, 59, 59)

PAGE_SIZE = 30
BATCH_SIZE = 50
COMMENT_PAGE_SIZE = 100
REQUEST_DELAY_SEC = 0.3

# 중간 저장: 게시글 목록은 N페이지마다, 댓글은 글 N개마다 저장
CHECKPOINT_DIR = os.path.join("data", "raw", "checkpoints")
# 폴더 이름 만드는 것.
SAVE_EVERY_PAGES = 50
SAVE_EVERY_POSTS = 200

BY_ITEM_URL = "https://stock.naver.com/api/community/discussion/posts/by-item"
REACTIONS_URL = "https://stock.naver.com/api/community/discussion/posts/reactions"
COMMENT_COUNTS_URL = "https://stock.naver.com/api/community/discussion/posts/comment-counts"
COMMENTS_URL = "https://apis.naver.com/commentBox/cbox/web_naver_list_json.json"

session = requests.Session() 
session.headers.update({
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120.0 Safari/537.36",
})


def set_stock_referer(stock_code):
    # 댓글 서버는 Referer가 그 종목의 토론방 주소가 아니면 거절함
    session.headers["Referer"] = f"https://stock.naver.com/domestic/stock/{stock_code}/discussion"


# ===== 중간 저장 =====
# state: 한 종목의 진행 상황을 전부 담은 딕셔너리. 통째로 파일에 저장했다가 다시 실행하면 이어서 진행
def new_state():
    return {
        "stage": "posts",          # posts → enrich → comments → done
        "posts": [],
        "offset": None,            # 다음에 요청할 게시글 목록 offset
        "page_number": 1,
        "comments": [],
        "done_post_ids": set(),    # 댓글 수집을 끝낸 글
        "errors": [],
    }
#new_state 함수는 하나의 종목의 진행상황을 담은 딕셔너리를 만드는 함수이다.
#post, comments는 게시글 딕셔너리와 댓글 딕셔너리를 모아둔 리스트이다.
#set은 중복을 만들지 않기 위해 집합을 비우는 함수이다. 게시글의 댓글까지 다 모이면 그걸 다시 모으지 않기위해 만듦

def posts_path(stock_code):
    return os.path.join("data", "raw", f"discussion_{stock_code}_posts.csv")


def comments_path(stock_code):
    return os.path.join("data", "raw", f"discussion_{stock_code}_comments.csv")


def checkpoint_path(stock_code):
    return os.path.join(CHECKPOINT_DIR, f"checkpoint_{stock_code}.pkl")
#위에서 만들어준 폴더에 파일 경로를 만들어주는 함숭.
#굳이 파일 경로를 따로 만들어주는 이유는 나중에 파일을 꺼낼기 편하게 하기 위해서 이다.
# join함수는 경로를 만들어주는 함수이다.

def load_state(stock_code):
    path = checkpoint_path(stock_code)
    if not os.path.exists(path):
        return new_state()
    with open(path, "rb") as f:
        state = pickle.load(f)
    print(f" -> Resuming from checkpoint (stage: {state['stage']}, posts: {len(state['posts'])}, "
          f"comments: {len(state['comments'])})")
    return state
#load_state는 이 종목의 진행상황을 읽는 함수이다
#그래서 if문으로 현재 진행 상태의 딕셔너리가 없으면 만들어준 것이다.
#with는 블록이 끝나면 자동으로 닫는 것을 해주는 문법 키워드다.
# open함수는 파일을 열어주는 함수이다. rb에서 r은 읽기, b는 바이너리 파일이라는 뜻이다. 바이너리 파일은 글자로 읽으라고 만들어진 파일이 아닌 파일
#pickle.load 함수는 파일에 저장된 것들을 불러오는 함수이다. 딕셔너리, 리스트, set 등 저장한 것이면 뭐든 원 모양으로 불러옴.

def save_state(stock_code, state):
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    path = checkpoint_path(stock_code)
    temp_path = path + ".tmp"
    with open(temp_path, "wb") as f:      # 저장 도중 끊겨도 기존 파일이 깨지지 않게 임시 파일에 먼저 씀
        pickle.dump(state, f)
    os.replace(temp_path, path)
#save_state는 진행상황을 저장하는 함수이다.
#makedirs 함수는 디렉터리/폴더를 만드는 함수이다. -> 내 컴터에 만들어짐.
#exist_ok=True는 이미 폴더가 있다면 그냥 넘어가라는 의미.
#with은 이 문법 안에 있는 블록이 끝나면 자동으로 닫아주는 문법키이다.
#tmp는 임시 파일을 만드는 것이다. 임시 바이너리 파일 -> 원파일에 만들면 삭제되고 마모되는 정보들이 있기 때문에 그걸 방지하기 위해 만듦.
#pickle은 파이썬 객체를 파일에 저장하고 다시 꺼내쓰는 모듈이다.
#dump는 파일을 저장하는 함수이다. state를 f에 저장하는 것이다. 


def record_error(state, stock_code, stage, target, error):
    state["errors"].append({
        "stock_code": stock_code,
        "stage": stage,            # 어느 단계에서 났는지 (posts_page / parse_post / reactions / ...)
        "target": target,          # 무엇을 하다가 났는지 (offset, post_id, post_id 묶음 등)
        "error": str(error),
        "error_type": type(error).__name__,
        "occurred_at": datetime.now(),
    })
    print(f"   ! [{stage}] {target}: {error}")


# ===== 공통 =====
def fetch_json_with_retry(url, params, max_retries=5):
    for attempt in range(1, max_retries + 1):
        try:
            response = session.get(url, params=params, timeout=10)
            response.raise_for_status() #서버 응답이 에러가 나면 예외딱지를 붙이는 함수.
            return response.json() #json 형태를 이 문법 형식에 맞춰서 파이썬에서 쓰기 편하게 딕셔너리, 리스트로 만듦
        except (requests.RequestException, ValueError) as e:
            wait_sec = 2 * attempt
            print(f"   ! Request failed ({e}), retrying in {wait_sec}s "
                  f"(attempt {attempt}/{max_retries})...")
            time.sleep(wait_sec)

    raise RuntimeError(f"Failed to fetch {url} after multiple retries.")


def chunked(items, size):
    for i in range(0, len(items), size):
        yield items[i:i + size]


# ===== 1단계: 게시글 목록 =====
# 파일에 넣지 않을 키 (너무 길거나 목록 API에서는 항상 0이라 의미 없는 값)
DROP_KEYS = [
    "contentJsonSwReplaced",
    "commentCount", "recommendCount", "notRecommendCount", "viewCount",
]


def fetch_posts_page(stock_code, offset=None):
    params = {
        "discussionType": "domesticStock",
        "itemCode": stock_code,
        "isHolderOnly": "false",
        "excludesItemNews": "false",
        "isItemNewsOnly": "false",
        "isCleanbotPassedOnly": "false",
        "pageSize": PAGE_SIZE,
    }
    if offset is not None:
        params["offset"] = offset
    return fetch_json_with_retry(BY_ITEM_URL, params)
# fetch_posts_page는 주문서를 약간 손보고 fetch_json_with_retry를 통해 데이터를 요청하고 데이터를 받는 함수.

def parse_post(raw_post):
    post = dict(raw_post)
    for key in DROP_KEYS:
        post.pop(key, None)
    # 키를 없애는 과정
    
    writer = post.pop("writer", None) or {}
    for key, value in writer.items():
        post["writer_" + key] = value
        # pop은 딕셔너리의 키를 제거하고 값을 반환하는 함수이다. 
        #or {} 이것을 하는 이유는 writer가 비워져 있거나 None으로 되어 있으면 오류가 날 수 있고 진행 불가.
        
    post["post_id"] = str(raw_post.get("id", ""))
    post["date"] = datetime.strptime(raw_post["writtenAt"], "%Y-%m-%dT%H:%M:%S")
    post["author"] = post.pop("writer_nickname", "")
    post["content"] = post.pop("contentSwReplacedButImg", "")
    post["views"] = 0
    post["likes"] = 0
    post["dislikes"] = 0
    post["comment_count"] = 0
    post["collected_at"] = None
    return post
 # post = dict(raw_post) 복사본을 만드는 것.
 # get은 딕셔너리에 있는 그 키의 값을 가져오는 함수이다.  
 
def collect_posts(stock_code, state):
    while True:
        page_number = state["page_number"]
        try:
            data = fetch_posts_page(stock_code, state["offset"])
        except RuntimeError as e:
            # 다음 페이지 offset을 알 수 없어서 더 진행 불가 → 여기까지 모은 것만 사용
            record_error(state, stock_code, "posts_page", f"page {page_number}, offset {state['offset']}", e)
            break

        raw_posts = data.get("posts", [])#data에서 게시글만 가져옴.
        if not raw_posts:
            print(" -> No more posts returned, stopping.")
            break

        found_older_post = False #수집기간보다 오랜된 글을 찾았나?
        last_date = None #이 페이지에서 마지막으로 본 글의 날짜
        for raw_post in raw_posts:
            try:
                post = parse_post(raw_post)
            except (KeyError, ValueError, TypeError) as e:
                record_error(state, stock_code, "parse_post", raw_post.get("id", ""), e)
                continue
            last_date = post["date"]
            if START_DATE <= post["date"] <= END_DATE:
                state["posts"].append(post)
            if post["date"] < START_DATE:
                found_older_post = True

        if found_older_post:
            print(f" - Page {page_number} (collected: {len(state['posts'])}, last date: {last_date})")
            print(" -> Reached posts older than start date, stopping.")
            break

        state["offset"] = raw_posts[-1]["orderNo"] #게시글에 순서번호가 있는데 그걸offset에 저장을 해서 다음 30페이지 데이터를 가져오기 위함임.
        state["page_number"] = page_number + 1

        if page_number % SAVE_EVERY_PAGES == 0:
            save_state(stock_code, state)
            print(f" - Page {page_number} (collected: {len(state['posts'])}, last date: {last_date}) [saved]")
        time.sleep(REQUEST_DELAY_SEC)


# ===== 2단계: 조회수/좋아요/댓글수 =====
def fetch_reactions_map(stock_code, state, post_ids):
    result = {}
    for batch in chunked(post_ids, BATCH_SIZE):
        try:
            data = fetch_json_with_retry(REACTIONS_URL, {"postIds": ",".join(batch)})
            for item in data:
                result[str(item["postId"])] = {
                    "views": item.get("viewCount", 0),
                    "likes": item.get("recommendCount", 0),
                    "dislikes": item.get("notRecommendCount", 0),
                }
        except (RuntimeError, KeyError, TypeError) as e:
            record_error(state, stock_code, "reactions", ",".join(batch), e)
        time.sleep(REQUEST_DELAY_SEC)
    return result # 이건 딕셔너리 각 게시글 고유번호에 조회수, 좋아요, 싫어요 키가 들어감.


def fetch_comment_counts_map(stock_code, state, post_ids):
    result = {}
    for batch in chunked(post_ids, BATCH_SIZE):
        try:
            data = fetch_json_with_retry(COMMENT_COUNTS_URL, {"postIds": ",".join(batch)})
            for item in data.get("commentCounts", []): # commentCounts는 postId와 commentCount 키를 가진 딕셔너리를 모아둔 리스트다.
                result[str(item["postId"])] = item.get("commentCount", 0)
        except (RuntimeError, KeyError, TypeError, AttributeError) as e:
            record_error(state, stock_code, "comment_counts", ",".join(batch), e)
        time.sleep(REQUEST_DELAY_SEC)
    return result #여기도 딕셔너리 각 게시글 고유번호에 댓글 수가 저장됨.


def enrich_posts(stock_code, state):
    posts = state["posts"]
    post_ids = [p["post_id"] for p in posts] 
    reactions_map = fetch_reactions_map(stock_code, state, post_ids)
    comment_counts_map = fetch_comment_counts_map(stock_code, state, post_ids)
    collected_at = datetime.now()

    for post in posts:
        reaction = reactions_map.get(post["post_id"], {})
        post["views"] = reaction.get("views", 0)
        post["likes"] = reaction.get("likes", 0)
        post["dislikes"] = reaction.get("dislikes", 0)
        post["comment_count"] = comment_counts_map.get(post["post_id"], 0)
        post["collected_at"] = collected_at


# ===== 3단계: 댓글 + 답글 내용 =====
def fetch_comments_page(post_id, page=1, parent_comment_no=None):
    params = {
        "ticket": "finance",
        "templateId": "community",
        "pool": "cbox12",
        "lang": "ko",
        "objectId": post_id,
        "pageSize": COMMENT_PAGE_SIZE,
        "page": page,
        "listType": "OBJECT",
        "pageType": "more",
    }
    if parent_comment_no is not None:
        params["parentCommentNo"] = parent_comment_no   # 있으면 그 댓글의 답글을 요청
    data = fetch_json_with_retry(COMMENTS_URL, params)
    if not data.get("success"):
        # 댓글 서버는 거절해도 상태코드 200으로 응답함 (예: "잘못된 접근입니다") → 직접 실패로 처리
        raise RuntimeError(f"comment API refused: {data.get('message')}")
    return data


def parse_comment(raw_comment, post_id):
    return {
        "post_id": post_id,
        "comment_id": str(raw_comment.get("commentNo", "")),
        "parent_comment_id": str(raw_comment.get("parentCommentNo", "")),
        "reply_level": raw_comment.get("replyLevel", 1),     # 1 = 댓글, 2 = 답글
        "date": datetime.strptime(raw_comment["regTime"][:19], "%Y-%m-%dT%H:%M:%S"),
        "author": raw_comment.get("userName", ""),
        "content": raw_comment.get("contents", ""),
        "comment_type": raw_comment.get("commentType", ""),
        "likes": raw_comment.get("sympathyCount", 0),
        "dislikes": raw_comment.get("antipathyCount", 0),
        "reply_count": raw_comment.get("replyCount", 0),
        "deleted": raw_comment.get("deleted", False),
    }


def fetch_comments(post_id, parent_comment_no=None):
    comments = []
    page = 1
    while True:
        data = fetch_comments_page(post_id, page, parent_comment_no)
        result = data.get("result", {})
        for raw_comment in result.get("commentList", []):
            comment = parse_comment(raw_comment, post_id)
            comments.append(comment)

            if parent_comment_no is None and comment["reply_count"] > 0:
                time.sleep(REQUEST_DELAY_SEC)
                comments.extend(fetch_comments(post_id, parent_comment_no=comment["comment_id"]))

        last_page = result.get("pageModel", {}).get("lastPage", 1)
        if page >= last_page:
            break
        page += 1
        time.sleep(REQUEST_DELAY_SEC)
    return comments


def collect_comments(stock_code, state):
    posts_with_comments = [p for p in state["posts"] if p["comment_count"] > 0]
    remaining = [p for p in posts_with_comments if p["post_id"] not in state["done_post_ids"]]
    print(f" - posts with comments: {len(posts_with_comments)} (remaining: {len(remaining)})")

    for i, post in enumerate(remaining, start=1): # enumerate는 리스트를 for문으로 돌 때 번호와 같이 값을 꺼내는 함수
        try:
            comments = fetch_comments(post["post_id"])
            state["comments"].extend(comments)
        except (RuntimeError, KeyError, ValueError, TypeError) as e:
            # 이 글의 댓글만 건너뛰고 다음 글로 진행
            record_error(state, stock_code, "comments", post["post_id"], e)
        state["done_post_ids"].add(post["post_id"])   # 실패한 글도 errors에 남겼으니 다시 시도하지 않음

        if i % SAVE_EVERY_POSTS == 0:
            save_state(stock_code, state)
            print(f" - comments {i}/{len(remaining)} posts done (total: {len(state['comments'])}) [saved]")
        time.sleep(REQUEST_DELAY_SEC)


# ===== 저장 =====
def save_results(stock_code, state):
    # 중간에 멈춘 페이지를 이어서 다시 받으면 같은 글/댓글이 두 번 들어갈 수 있음 → 번호 기준으로 중복 제거
    posts_df = pd.DataFrame(state["posts"])
    if not posts_df.empty:
        posts_df = posts_df.drop_duplicates("post_id").sort_values("date").reset_index(drop=True)
    comments_df = pd.DataFrame(state["comments"])
    if not comments_df.empty:
        # 기간 안의 글에 수집 기간 뒤에 달린 댓글 제외
        comments_df = comments_df[comments_df["date"] <= END_DATE]
        comments_df = comments_df.drop_duplicates("comment_id").sort_values(["post_id", "date"]).reset_index(drop=True)

    posts_file, comments_file = posts_path(stock_code), comments_path(stock_code)
    posts_df.to_csv(posts_file, index=False, encoding="utf-8-sig")   # utf-8-sig: 엑셀에서 열어도 한글이 깨지지 않음
    comments_df.to_csv(comments_file, index=False, encoding="utf-8-sig")
    print(f"Saved {posts_file}, {comments_file}: posts {len(posts_df)}, comments {len(comments_df)}")


def save_errors(stock_code, state):
    if not state["errors"]:
        print("No errors.")
        return
    error_file = os.path.join("data", "raw", f"errors_{stock_code}.csv")   # 엑셀에서 열면 087010 → 87010으로 보이지만 파일 값은 그대로
    pd.DataFrame(state["errors"]).to_csv(error_file, index=False, encoding="utf-8-sig")
    print(f"Saved {error_file}: {len(state['errors'])} errors")


# ===== 실행 =====
def crawl_stock(stock_code, state):
    set_stock_referer(stock_code)

    if state["stage"] == "posts":
        print(f"[1/3] Collecting posts {START_DATE} ~ {END_DATE}")
        collect_posts(stock_code, state)
        print(f"Collected posts: {len(state['posts'])}")
        state["stage"] = "enrich"
        save_state(stock_code, state)

    if state["stage"] == "enrich":
        print("[2/3] Fetching views / likes / comment counts")
        enrich_posts(stock_code, state)
        state["stage"] = "comments"
        save_state(stock_code, state)

    if state["stage"] == "comments":
        print("[3/3] Fetching comments and replies")
        collect_comments(stock_code, state)
        print(f"Collected comments: {len(state['comments'])}")
        state["stage"] = "done"
        save_state(stock_code, state)

    save_results(stock_code, state)


def main():
    for stock_code in STOCK_CODES:
        print(f"\n========== {stock_code} ==========")
        if os.path.exists(posts_path(stock_code)) and not os.path.exists(checkpoint_path(stock_code)):
            print(" -> Already finished, skipping. (delete the csv files to collect again)")
            continue

        state = load_state(stock_code)
        try:
            crawl_stock(stock_code, state)
        except KeyboardInterrupt:
            # Ctrl+C로 멈추면 지금까지 진행한 걸 저장하고 종료 → 다시 실행하면 이어서 진행
            save_state(stock_code, state)
            print("\n -> Stopped. Progress saved. Run again to resume.")
            return
        except Exception as e:
            # 예상 못 한 오류가 나도 지금까지 진행한 건 저장하고 다음 종목으로
            record_error(state, stock_code, "crawl_stock", stock_code, e)
            save_state(stock_code, state)
            save_errors(stock_code, state)
            continue

        save_errors(stock_code, state)
        os.remove(checkpoint_path(stock_code))   # csv까지 저장 끝 → 중간 저장 파일은 필요 없음


if __name__ == "__main__":
    main()
