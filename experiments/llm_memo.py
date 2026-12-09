"""A disk-memoised, rate-paced wrapper around the LLM client for experiments.

Every distinct prompt is sent to the model once. The reply, its measured
latency and its token counts are stored in experiments/results/llm_cache/
(one JSON line per call) and replayed when the same prompt occurs again,
for example when the same grounded prompt arises in baselines B2, B5 and B6.
This has two purposes:

  * fairness: conditions that build the same prompt receive the same answer,
    so they differ only in what the condition itself changes (routing,
    caching, gating), not in sampling noise;
  * the free-tier quota: a run can stop at a rate limit and resume later
    without paying for any call twice.

A replayed reply reports the latency measured when it was first produced,
so latency figures still describe real model calls.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path

from medrac_qa.llm import LLMClient, LLMError, LLMReply

CACHE_DIR = Path(__file__).resolve().parent / "results" / "llm_cache"


class MemoLLM:
    def __init__(self, client: LLMClient, name: str = "calls", min_interval_s: float = 4.5) -> None:
        self.client = client
        self.model = client.model
        self.path = CACHE_DIR / f"{name}.jsonl"
        self.min_interval_s = min_interval_s
        self._last = 0.0
        self._lock = threading.Lock()
        self.memo: dict[str, dict] = {}
        self.new_calls = 0
        self.replayed = 0
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.memo[row["key"]] = row

    def _key(self, messages: list[dict], temperature: float) -> str:
        blob = json.dumps([self.model, temperature, self.client.max_tokens, messages], sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def chat(self, messages: list[dict], temperature: float = 0.1, retries: int = 2) -> LLMReply:
        key = self._key(messages, temperature)
        row = self.memo.get(key)
        if row is None:
            row = self._call(key, messages, temperature)
        else:
            self.replayed += 1
        return LLMReply(row["text"], row["model"], row["latency_ms"], row["prompt_tokens"], row["completion_tokens"],
                        row.get("cached_tokens", 0))

    def _call(self, key: str, messages: list[dict], temperature: float) -> dict:
        waits = [20, 40, 60, 120, 240]
        for attempt in range(len(waits) + 1):
            with self._lock:
                gap = self.min_interval_s - (time.monotonic() - self._last)
                if gap > 0:
                    time.sleep(gap)
                self._last = time.monotonic()
            try:
                reply = self.client.chat(messages, temperature, retries=1)
                break
            except LLMError as e:
                msg = str(e)
                if attempt < len(waits) and ("429" in msg or "503" in msg or "500" in msg or "reach" in msg):
                    print(f"   (rate limit / server busy, waiting {waits[attempt]} s)", flush=True)
                    time.sleep(waits[attempt])
                    continue
                raise
        row = {"key": key, "text": reply.text, "model": reply.model, "latency_ms": round(reply.latency_ms, 1),
               "prompt_tokens": reply.prompt_tokens, "completion_tokens": reply.completion_tokens,
               "cached_tokens": reply.cached_tokens,
               "at": time.strftime("%Y-%m-%d %H:%M:%S")}
        self.memo[key] = row
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        self.new_calls += 1
        return row


def experiment_client(settings, timeout_s: float = 60, max_tokens: int | None = None) -> LLMClient:
    """LLM client for experiments. If EXPERIMENT_LLM_API_KEY is set (in .env or the
    environment) it is used instead of LLM_API_KEY, so experiments never spend the
    quota of the key that serves the live application."""
    import os

    key = os.environ.get("EXPERIMENT_LLM_API_KEY", "").strip() or settings.llm_api_key
    return LLMClient(settings.llm_base_url, key, settings.llm_model, timeout_s,
                     max_tokens or settings.llm_max_tokens, settings.llm_reasoning_effort)
