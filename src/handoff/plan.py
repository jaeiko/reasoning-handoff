"""실행 전에 고정하는 문항·조건 목록. 결과가 없는 조건도 집계에 남긴다."""

from .core import digest

# Offline receivers that continue the transferred prefix inside an open thinking
# block (free generation), paired with the closed-trace (force-answer) condition
# that consumes the same saved donor cut.
FREE_GENERATION = {"handoff_fg": "handoff", "self_fg": "self"}
OFFLINE_TRANSFER = ("handoff", "self", *FREE_GENERATION)
# Online counterpart: the budget-cut donor prefix is generated live, then the
# receiver continues it inside an open thinking block (condition
# online_handoff_fg, paired with the force-answer online_handoff).
ONLINE_FREE_GENERATION = {"online_handoff_fg": "online_handoff"}
FREE_GENERATION_CONDITIONS = frozenset(FREE_GENERATION) | frozenset(ONLINE_FREE_GENERATION)
# Answer positions reserved inside a free-generation request after the receiver
# closes thinking (the finishable study's FG arm reserves the same 64).
FG_ANSWER_TOKENS = 64


def solo_conditions(config):
    if config.get("nothinking_baseline"):
        return ("solo_on", "solo_off", "solo_nothinking")
    return ("solo_on", "solo_off")


def planned_cases(config, items, provider=None, receiver=None, *, online_free_generation=False,
                  online_fg_only=False):
    cases = []
    for item in items:
        for seed in config["seeds"]:
            base = {"item_id": item["id"], "dataset": item["dataset"], "seed": seed}
            if provider is not None:
                if online_fg_only:
                    # The online_fg stage owns only its FG jobs: planning solo
                    # or force cases here would leave them forever incomplete
                    # in an FG-only run folder and silently disable the
                    # report's complete-group metrics for the FG condition.
                    jobs = (
                        [("handoff_fg", n) for n in config["online_provider_budgets"]]
                        if config.get("receiver_free_generation") else []
                    )
                else:
                    jobs = [(kind, None) for kind in solo_conditions(config)] + [
                        ("handoff", n) for n in config["online_provider_budgets"]
                    ]
                    if online_free_generation and config.get("receiver_free_generation"):
                        jobs += [("handoff_fg", n) for n in config["online_provider_budgets"]]
                for condition, budget in jobs:
                    cases.append(
                        {
                            **base,
                            "condition": "online_" + condition,
                            "provider": provider,
                            "receiver": receiver,
                            "budget": budget,
                            "key": [
                                "online",
                                condition,
                                item["id"],
                                provider,
                                receiver,
                                seed,
                                budget,
                            ],
                        }
                    )
                continue
            for target in config["models"]:
                for condition in solo_conditions(config):
                    cases.append(
                        {
                            **base,
                            "condition": condition,
                            "provider": None,
                            "receiver": target,
                            "key": [condition, item["id"], target, seed],
                        }
                    )
                for source in config["models"]:
                    condition = "self" if source == target else "handoff"
                    ratios = config["self_ratios"] if source == target else config["ratios"]
                    kinds = [condition] + (
                        [condition + "_fg"] if config.get("receiver_free_generation") else []
                    )
                    for kind in kinds:
                        for ratio in ratios:
                            cases.append(
                                {
                                    **base,
                                    "condition": kind,
                                    "provider": source,
                                    "receiver": target,
                                    "ratio": ratio,
                                    "key": [kind, item["id"], source, target, seed, ratio],
                                }
                            )
    return {digest(row["key"]): row for row in cases}
