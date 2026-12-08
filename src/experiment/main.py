"""
실험 실행 (전처리가 끝난 뒤 stock_momentum 폴더에서 실행)

  python main.py train [종목코드 ...] [--jobs N]   본 실험: 6개 모델 x 하이퍼파라미터 비교
  python main.py dictionary [종목코드 ...] [--a ...]   사전 만들기 비교 실험
  python main.py returns [--min-signals N]         train 결과로 누적 수익률 계산 + 벤치마크와 비교 그림
  python main.py all                               세 실험을 위 순서로 기본 설정으로 실행

  실험 이름 뒤의 옵션은 그 실험에 그대로 전달 (예: python main.py train -h)
"""

import argparse
import importlib
import sys

EXPERIMENTS = {
    "train": "src.experiment.experiment_train_models",
    "dictionary": "src.experiment.experiment_dictionary",
    "returns": "src.experiment.experiment_returns",
}


def run_experiment(name, options):
    # 각 실험의 main() 은 sys.argv 에서 옵션을 읽음. 실행할 실험만 import (무거운 패키지를 미리 불러오지 않게)
    sys.argv = [f"main.py {name}", *options]
    importlib.import_module(EXPERIMENTS[name]).main()


def main():
    parser = argparse.ArgumentParser(description="실험 실행")
    parser.add_argument("experiment", choices=[*EXPERIMENTS, "all"])
    parser.add_argument("options", nargs=argparse.REMAINDER, help="그 실험에 전달할 옵션")
    args = parser.parse_args()

    if args.experiment != "all":
        run_experiment(args.experiment, args.options)
        return
    if args.options:
        parser.error("all 에는 옵션을 줄 수 없습니다. 실험을 하나씩 실행하세요.")
    for name in EXPERIMENTS:
        print(f"\n########## {name} ##########")
        run_experiment(name, [])


if __name__ == "__main__":
    main()
