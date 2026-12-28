"""Sidehop's live model list."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import openai

BASE_URL = "https://api.sidehop.com/v1"


@dataclass(frozen=True)
class SidehopModel:
    """One chat model on Sidehop. Prices are in US dollars per million tokens."""

    id: str
    uncensored: bool
    context_length: int | None
    input_price: float | None
    output_price: float | None
    tool_calls: bool
    zdr: bool
    """Whether the model can run with zero data retention."""
    eco: bool
    """Whether the model has the cheaper Eco tier."""


def _is_uncensored(row: dict[str, Any]) -> bool:
    named = re.search(r"uncensored|abliterat|heretic", row["id"], re.IGNORECASE)
    return bool(named) or row.get("owned_by") == "Abliteration AI"


def list_models(
    *, uncensored: bool | None = None, base_url: str = BASE_URL
) -> list[SidehopModel]:
    """Return the chat models Sidehop serves now. Needs no API key.

    Args:
        uncensored: `True` for only the uncensored models, `False` for only the
            others. Returns all of them by default.
        base_url: Address of the API.
    """
    # The list is public, but the client insists on having some key.
    with openai.OpenAI(api_key="none", base_url=base_url) as client:
        rows = [model.model_dump() for model in client.models.list()]
    models = [
        SidehopModel(
            id=row["id"],
            uncensored=_is_uncensored(row),
            context_length=row.get("context_length"),
            input_price=(row.get("pricing") or {}).get("input"),
            output_price=(row.get("pricing") or {}).get("output"),
            tool_calls=bool((row.get("capabilities") or {}).get("tool_calls")),
            zdr=bool(row.get("zdr")),
            eco="eco" in (row.get("service_tiers") or {}),
        )
        for row in rows
        if row.get("endpoint", "/v1/chat/completions") == "/v1/chat/completions"
    ]
    if uncensored is None:
        return models
    return [model for model in models if model.uncensored == uncensored]
