"""Frozen references taken from the school seed-17 protocol."""

SELECTION_SEED = 20261022
ORIGINAL_REVISION = "8fbd2d07cf6d0893f61f9703ee49a4d46837db51"
COHORT = {
    "aime2025": {
        "repo": "math-ai/aime25",
        "revision": "563bb8404243c5f09de6ec262f2db674fe5bce9b",
        "split": "test",
        "n": 30,
        "sha256": "bfdf7b537a1e7d76a594737d0cd392467675f708e067a4dc79eb85acd3070450",
        "content_digest": "68978d233ccc8f915016a98bb22ffab744b4c80a9593e417a7d3380fc420743a",
    },
    "mmlupro": {
        "repo": "TIGER-Lab/MMLU-Pro",
        "revision": "b189ec765aa7ed75c8acfea42df31fdae71f97be",
        "split": "validation",
        "n": 70,
        "sha256": "f592917496ec58b67e31ed843eb516fed1308cd40f5183acaada33825184c8db",
        "content_digest": "fd1fda5e4b2981838d64bf57de655fa0930389103b0923bdca9555ee2001e22a",
    },
}
CONFIG = {
    "sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0},
    "seeds": [17],
    "models": ["qwen3_4b", "qwen3_8b"],
    "answer_tokens": 64,
    "full_thinking_tokens": 40960,
    "prefill_chunk_size": 1024,
    "dtype": "bfloat16",
    "devices": {"qwen3_4b": "cuda:0", "qwen3_8b": "cuda:1"},
}
MODELS_AT_SOURCE = {
    "qwen3_4b": {
        "repo": "Qwen/Qwen3-4B",
        "revision": "1cfa9a7208912126459214e8b04321603b3df60c",
        "model": "qwen3_4b",
        "dtype": "bfloat16",
    },
    "qwen3_8b": {
        "repo": "Qwen/Qwen3-8B",
        "revision": "b968826d9c46dd6066d109eabc6255188de91218",
        "model": "qwen3_8b",
        "dtype": "bfloat16",
    },
}
