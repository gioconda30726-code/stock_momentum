# crolling2-3.py의 state 저장 방식을 가짜 데이터로 따라해 보는 토이 코드 (인터넷 접속 없음)
import os
import pickle
from datetime import datetime
from pprint import pprint

import pandas as pd

CHECKPOINT_FILE = "toy_checkpoint.pkl"


def new_state():
    return {
        "stage": "posts",
        "posts": [],
        "comments": [],
        "done_post_ids": set(),
        "errors": [],
    }


def load_state():
    if not os.path.exists(CHECKPOINT_FILE):
        print("체크포인트 없음 -> 새 state 만들기")
        return new_state()
    with open(CHECKPOINT_FILE, "rb") as f:
        state = pickle.load(f)
    print(f"체크포인트 불러옴 (stage: {state['stage']}, posts: {len(state['posts'])}, "
          f"comments: {len(state['comments'])})")
    return state


def save_state(state):
    with open(CHECKPOINT_FILE, "wb") as f:
        pickle.dump(state, f)


# ===== 1. 가짜 게시글 3개 모으기 =====
state = load_state()

fake_posts = [
    {"post_id": "101", "date": datetime(2024, 1, 1, 9, 0), "author": "개미1", "content": "오늘 오를까요?", "comment_count": 2},
    {"post_id": "102", "date": datetime(2024, 1, 1, 10, 30), "author": "개미2", "content": "손절했습니다", "comment_count": 0},
    {"post_id": "103", "date": datetime(2024, 1, 2, 14, 0), "author": "개미3", "content": "실적 발표 언제?", "comment_count": 1},
]
for post in fake_posts:
    state["posts"].append(post)      # 숫자가 아니라 딕셔너리 하나가 통째로 들어감

# ===== 2. 가짜 댓글 모으기 (댓글 있는 글만) =====
state["stage"] = "comments"
fake_comments = {
    "101": [
        {"post_id": "101", "comment_id": "1", "reply_level": 1, "author": "개미4", "content": "오릅니다"},
        {"post_id": "101", "comment_id": "2", "reply_level": 2, "author": "개미1", "content": "감사합니다 (답글)"},
    ],
    "103": [
        {"post_id": "103", "comment_id": "3", "reply_level": 1, "author": "개미5", "content": "다음 주요"},
    ],
}
for post in state["posts"]:
    if post["comment_count"] > 0:
        state["comments"].extend(fake_comments[post["post_id"]])
        state["done_post_ids"].add(post["post_id"])

state["stage"] = "done"
save_state(state)

# ===== 3. state 안이 어떻게 생겼는지 보기 =====
print("\n----- state 전체 -----")
pprint(state, sort_dicts=False)

print("\nlen(state['posts']) =", len(state["posts"]))
print("len(state['comments']) =", len(state["comments"]))
print("state['posts'][0] =", state["posts"][0])

# ===== 4. 파일에서 다시 불러와도 똑같은지 확인 =====
print("\n----- pkl 파일에서 다시 불러오기 -----")
loaded = load_state()
print("저장 전과 같은가?", loaded == state)

# ===== 5. 엑셀처럼 표로 바꾸기 (딕셔너리 하나 = 한 행) =====
print("\n----- posts 표 -----")
print(pd.DataFrame(state["posts"]))
print("\n----- comments 표 -----")
print(pd.DataFrame(state["comments"]))

if os.path.exists(CHECKPOINT_FILE):
    os.remove(CHECKPOINT_FILE)   # 다음에 돌릴 때 처음부터 다시 하도록 지움
