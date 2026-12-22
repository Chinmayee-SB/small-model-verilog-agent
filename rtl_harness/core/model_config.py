"""Load model profiles from configs/models.toml.

A profile name is passed as ``--model``. Names that are not profiles fall back
to the toolkit's original routing (OpenRouter / OpenAI) in ``utils.py``.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

CONFIG_PATH = Path(
    os.environ.get(
        "RTL_MODEL_CONFIG",
        Path(__file__).resolve().parents[2] / "configs" / "models.toml",
    )
)


@dataclass(frozen=True)
class ModelProfile:
    name: str
    backend: str
    base_url: str
    model_id: str
    api_key_env: Optional[str]
    temperature: float
    top_p: float
    max_tokens: int
    seed: int
    request_timeout_s: float
    quant: str = ""
    context_length: Optional[int] = None
    paid: bool = False

    def api_key(self) -> str:
        if not self.api_key_env:
            return "local"
        value = os.environ.get(self.api_key_env)
        if not value:
            raise RuntimeError(
                f"Profile '{self.name}' needs the environment variable "
                f"{self.api_key_env}. Set it in your shell; never commit it."
            )
        return value


@lru_cache(maxsize=1)
def _load() -> dict:
    if not CONFIG_PATH.exists():
        return {}
    with CONFIG_PATH.open("rb") as f:
        return tomllib.load(f)


def get_profile(name: str) -> Optional[ModelProfile]:
    data = _load()
    raw = data.get("profiles", {}).get(name)
    if raw is None:
        return None
    merged = {**data.get("defaults", {}), **raw}
    return ModelProfile(
        name=name,
        backend=merged["backend"],
        # RTL_BASE_URL lets a job runner point one profile at different
        # servers (e.g. one vLLM server per GPU) without editing the config.
        base_url=os.environ.get("RTL_BASE_URL") or merged["base_url"],
        model_id=merged["model_id"],
        api_key_env=merged.get("api_key_env"),
        temperature=float(merged.get("temperature", 1.0)),
        top_p=float(merged.get("top_p", 1.0)),
        max_tokens=int(merged.get("max_tokens", 4096)),
        seed=int(merged.get("seed", 1)),
        request_timeout_s=float(merged.get("request_timeout_s", 600)),
        quant=str(merged.get("quant", "")),
        context_length=merged.get("context_length"),
        paid=bool(merged.get("paid", False)),
    )


def list_profiles() -> list[str]:
    return sorted(_load().get("profiles", {}).keys())
