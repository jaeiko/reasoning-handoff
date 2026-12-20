"""13장: LogiQA 100문항의 형식과 8B 풀이 길이."""
import json
import re
from collections import Counter
from statistics import mean, median

from common import QUESTIONS, S8, check, finish, questions, solo


def main():
    print("## 13장 · LogiQA 문항")
    qs = questions().values()
    check("LogiQA 문항 수", len(qs), 100)
    check("LogiQA 보기 수", Counter(len(re.findall(r"^\([A-Z]\) ", q["question"], re.M)) for q in qs), Counter({4: 100}))
    meta = json.loads(QUESTIONS.with_name(QUESTIONS.name + ".meta.json").read_text(encoding="utf-8"))
    check("LogiQA dev에 남은 문항", meta["original_count"] - meta["count"], 1469)

    tokens = [r["out_tokens"] for (_, model), r in solo("online_now", "online_solo_on").items() if model == S8]
    check("LogiQA 8B 단독 평균 토큰", round(mean(tokens)), 1528)
    check("LogiQA 8B 단독 중앙값 토큰", round(median(tokens)), 848)


if __name__ == "__main__":
    main()
    finish()
