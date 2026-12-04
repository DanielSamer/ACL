"""LLM client: Groq (free tier, OpenAI-compatible HTTP API). No extra package needed.

API key: environment variable GROQ_API_KEY, or a line GROQ_API_KEY=... in the git-ignored
file .env in the project root (see .env.example). The key is never written in the code.

Compared models (PDF 3a: at least three, mixed families and sizes). Chosen from the chat
models Groq offered on 2026-12-04 (the earlier Llama 3.x models were no longer listed):
    allam-2-7b             SDAIA  ALLaM 2        7B   (small)
    qwen/qwen3.8-27b       Alibaba Qwen 3.8     27B   (medium)
    openai/gpt-oss-120b    OpenAI gpt-oss      120B   (large, mixture-of-experts)
    openai/gpt-oss-20b     OpenAI gpt-oss       20B   (optional 4th, same family, smaller)
"""
import json
import os
import re
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
API_URL = "https://api.groq.com/openai/v1/chat/completions"
MODELS_URL = "https://api.groq.com/openai/v1/models"

MODELS = {
    "allam-2-7b": "SDAIA ALLaM 2 (7B)",
    "qwen/qwen3.8-27b": "Alibaba Qwen 3.8 (27B)",
    "openai/gpt-oss-120b": "OpenAI gpt-oss (120B MoE)",
    "openai/gpt-oss-20b": "OpenAI gpt-oss (20B)",
}
COMPARED = ["allam-2-7b", "qwen/qwen3.8-27b", "openai/gpt-oss-120b"]
DEFAULT_CHAT = ["openai/gpt-oss-120b", "qwen/qwen3.8-27b"]   # best in the v1 comparison
# Reasoning models: hide / shorten their thinking so only the answer comes back.
EXTRA = {
    "qwen/qwen3.8-27b": {"reasoning_format": "hidden"},
    "openai/gpt-oss-120b": {"reasoning_effort": "low"},
    "openai/gpt-oss-20b": {"reasoning_effort": "low"},
}


class LLMError(Exception):
    """Any failure: no key, network, HTTP error, rate limit, bad response."""


def api_key() -> str | None:
    key = os.environ.get("GROQ_API_KEY")
    if key:
        return key.strip()
    path = os.path.join(ROOT, ".env")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip().startswith("GROQ_API_KEY="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'") or None
    return None


def _post(url, payload, key, timeout=60):
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), method="POST",
                                 headers={"Authorization": f"Bearer {key}",
                                          "Content-Type": "application/json",
                                          "User-Agent": "f1-graph-rag/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def available_models() -> list:
    key = api_key()
    if not key:
        raise LLMError("no API key")
    req = urllib.request.Request(MODELS_URL, headers={"Authorization": f"Bearer {key}",
                                                      "User-Agent": "f1-graph-rag/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return sorted(m["id"] for m in json.loads(r.read().decode("utf-8"))["data"])


def chat(model: str, messages: list, temperature: float = 0.0, max_tokens: int = 700,
         retries: int = 3) -> dict:
    """One chat completion. Returns {text, prompt_tokens, completion_tokens, latency_ms}.
    Raises LLMError on any failure (the caller shows 'API connection error')."""
    key = api_key()
    if not key:
        raise LLMError("GROQ_API_KEY is missing")
    payload = {"model": model, "messages": messages, "temperature": temperature,
               "max_tokens": max_tokens, **EXTRA.get(model, {})}
    last = None
    for attempt in range(retries):
        t0 = time.perf_counter()
        try:
            data = _post(API_URL, payload, key)
            text = data["choices"][0]["message"].get("content") or ""
            text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
            if not text:
                raise LLMError("empty answer")
            usage = data.get("usage", {})
            return {"text": text, "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "latency_ms": (time.perf_counter() - t0) * 1000}
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:300]
            last = LLMError(f"HTTP {e.code}: {body}")
            if e.code == 400 and EXTRA.get(model) and any(k in body for k in EXTRA[model]):
                payload = {k: v for k, v in payload.items() if k not in EXTRA[model]}  # param unsupported
                continue
            if e.code == 429 or e.code >= 500:                  # rate limit / server: wait, retry
                time.sleep(float(e.headers.get("retry-after", 2 * (attempt + 1))))
                continue
            raise last
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as e:
            last = LLMError(f"{type(e).__name__}: {e}")
            time.sleep(1 + attempt)
    raise last or LLMError("unknown error")
