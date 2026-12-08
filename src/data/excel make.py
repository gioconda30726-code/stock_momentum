"""
기존 xlsx 결과물 -> csv 일회성 변환 (원본 xlsx 는 지우지 않음)

  시트가 하나인 파일  : {파일이름}.csv
  시트가 여러 개인 파일: {파일이름}_{시트이름}.csv
  이름이 바뀌는 파일  : 코드가 읽고 쓰는 이름에 맞춤 (RENAMED)
  크롤링 댓글은 수집 기간(2025-12-31) 뒤에 달린 것을 제외

사용법 (stock_momentum 폴더에서 실행)
  python "src/data/excel make.py"
"""

from pathlib import Path

import pandas as pd

FOLDERS = [Path("data/raw"), Path("data/output")]
END_DATE = pd.Timestamp("2025-12-31 23:59:59")
RENAMED = {
    "model_results_results": "model_results",
    "model_results_predictions": "model_predictions",
    "window_zero_compare_summary": "window_zero_summary",
    "window_zero_compare_zero_ratio": "window_zero_ratio",
}


def convert(path):
    # 글자로 읽어야 종목코드 앞의 0 이 유지됨 (087010 -> 87010 방지)
    sheets = pd.read_excel(path, sheet_name=None, dtype={"code": str, "stock_code": str})
    for sheet_name, table in sheets.items():
        stem = path.stem if len(sheets) == 1 else f"{path.stem}_{sheet_name}"
        if path.stem.startswith("discussion_") and sheet_name == "comments":
            before = len(table)
            table = table[pd.to_datetime(table["date"]) <= END_DATE]
            print(f"{path.name} comments: 기간 뒤 댓글 {before - len(table)}건 제외")
        out_path = path.with_name(f"{RENAMED.get(stem, stem)}.csv")
        table.to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"{path.name} [{sheet_name}] -> {out_path.name} ({len(table):,}행)")


def main():
    for folder in FOLDERS:
        for path in sorted(folder.glob("*.xlsx")):
            convert(path)


if __name__ == "__main__":
    main()
