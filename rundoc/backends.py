"""Where the doctor runs. Every backend speaks the OpenAI chat API, so the frontier model we use
today and the fine-tuned Run Doctor we serve later are a config switch apart.

  --backend openrouter   frontier model through OpenRouter (OPENROUTER_API_KEY)
  --backend mistral      Mistral API (MISTRAL_API_KEY)
  --backend nebius       Nebius Token Factory (NEBIUS_API_KEY)
  --backend meta         Meta Muse API (META_API_KEY or ~/.config/meta-api-key)
  --backend local        our model on vLLM, default http://localhost:8000/v1 (no key)
  --backend hosted       our model behind the hosted endpoint (RUNDOC_ENDPOINT + RUNDOC_API_KEY)

Keys come from the environment or from ~/.config/rundoc/env (KEY=value lines, mode 600).
"""
from __future__ import annotations

import json
import os
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ENV_FILE = Path.home() / ".config" / "rundoc" / "env"

# Reasoning models spend tokens thinking before the answer: give them room, keep the effort low.
EXTRA = {
    "meta": {"reasoning_effort": "low", "min_tokens": 2000},
}

PRESETS = {
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "anthropic/claude-sonnet-5.5"),
    "mistral": ("https://api.mistral.ai/v1", "MISTRAL_API_KEY", "mistral-large-latest"),
    "nebius": ("https://api.tokenfactory.nebius.com/v1", "NEBIUS_API_KEY", "zai-org/GLM-5.4"),
    "meta": ("https://api.meta.ai/v1", "META_API_KEY", "muse-spark-1.3"),
    "local": ("http://localhost:8000/v1", None, "rundoc"),
    "hosted": (None, "RUNDOC_API_KEY", "rundoc"),
}


def _env(name: str) -> str | None:
    if os.environ.get(name):
        return os.environ[name]
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text().splitlines():
            k, _, v = line.partition("=")
            if k.strip() == name and v.strip():
                return v.strip()
    # a bare key file such as ~/.config/meta-api-key for META_API_KEY
    bare = Path.home() / ".config" / name.lower().replace("_", "-")
    if bare.is_file():
        return bare.read_text().strip() or None
    return None


@dataclass
class Backend:
    name: str
    endpoint: str
    model: str
    key: str | None
    extra: dict | None = None
    usage_in: int = 0
    usage_out: int = 0

    def chat(self, content: str, max_tokens: int = 400, temperature: float = 0.0, timeout: int = 120) -> str:
        extra = dict(self.extra or {})
        max_tokens = max(max_tokens, extra.pop("min_tokens", 0))
        body = {"model": self.model, "messages": [{"role": "user", "content": content}],
                "max_tokens": max_tokens, "temperature": temperature, **extra}
        headers = {"Content-Type": "application/json", "User-Agent": "rundoc"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        req = urllib.request.Request(self.endpoint.rstrip("/") + "/chat/completions", json.dumps(body).encode(), headers)
        err = None
        for attempt in range(6):
            try:
                d = json.load(urllib.request.urlopen(req, timeout=timeout))
                u = d.get("usage") or {}
                self.usage_in += u.get("prompt_tokens", 0)
                self.usage_out += u.get("completion_tokens", 0)
                return d["choices"][0]["message"]["content"] or ""
            except Exception as e:  # noqa: BLE001
                err = e
                limited = "429" in str(e)  # rate limited: back off much longer than for a blip
                if attempt >= (5 if limited else 2):
                    break
                time.sleep((5 if limited else 1) * 2 ** attempt)
        raise RuntimeError(f"{self.name} call failed: {err}")


def make(name: str = "local", model: str | None = None, endpoint: str | None = None) -> Backend:
    if name not in PRESETS:
        raise SystemExit(f"unknown backend {name!r}; choose from {', '.join(PRESETS)}")
    url, key_var, default_model = PRESETS[name]
    url = endpoint or (_env("RUNDOC_ENDPOINT") if name == "hosted" else None) or url
    if not url:
        raise SystemExit("backend 'hosted' needs RUNDOC_ENDPOINT")
    key = _env(key_var) if key_var else None
    if key_var and not key:
        raise SystemExit(f"backend {name!r} needs {key_var} (environment or {ENV_FILE})")
    return Backend(name, url, model or default_model, key, EXTRA.get(name))
