"""온라인 512토큰 밖의 초안을 무작위로 뽑아 자동 판정과 함께 출력한다. 사람이 읽고 판정을 확인하는 용도다.

사용법: python sample_drafts.py [건수=24] [난수 시드=5]
"""
import random
import sys

from common import options_left, unfinished


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    pool = [p for p in unfinished() if (p["src"], p["cut"]) != ("online", 512)]
    for i, p in enumerate(random.Random(seed).sample(pool, n), 1):
        print(f"\n{'=' * 100}\n[{i}/{n}] {p['item']}번 · {p['dir']} · {p['src']} {p['cut']}"
              f"\n자동 판정: 검토한 보기 {' '.join(sorted(p['seen'])) or '없음'} → {'보기가 남음' if options_left(p) else '다 검토함'}"
              f"\n\n--- 문제\n{p['now']['question']}\n\n--- 초안\n{p['now']['draft']}")


if __name__ == "__main__":
    main()
