from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx


@dataclass(frozen=True, slots=True)
class OpenRouterModel:
    model_id: str
    name: str
    is_free: bool
    context_length: int | None
    uptime: float | None
    avg_latency_ms: float | None


def fetch_openrouter_models(*, base_url: str) -> list[OpenRouterModel]:
    """
    Fetch model catalog from OpenRouter.
    Does NOT require an API key.
    """
    url = base_url.rstrip("/") + "/models"
    with httpx.Client(timeout=20.0) as client:
        r = client.get(url, headers={"Accept": "application/json"})
        r.raise_for_status()
        data = r.json()

    raw_list = data.get("data") if isinstance(data, dict) else None
    if not isinstance(raw_list, list):
        return []

    out: list[OpenRouterModel] = []
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        mid = item.get("id")
        name = item.get("name") or mid
        if not isinstance(mid, str) or not mid:
            continue
        is_free = bool(item.get("is_free", False))
        ctx = item.get("context_length")
        uptime = item.get("uptime")
        lat = item.get("avg_latency")
        try:
            ctx_i = int(ctx) if ctx is not None else None
        except Exception:
            ctx_i = None
        try:
            uptime_f = float(uptime) if uptime is not None else None
        except Exception:
            uptime_f = None
        try:
            # OpenRouter returns seconds sometimes; we keep it as ms-ish display number.
            lat_f = float(lat) if lat is not None else None
        except Exception:
            lat_f = None
        out.append(
            OpenRouterModel(
                model_id=mid,
                name=str(name),
                is_free=is_free,
                context_length=ctx_i,
                uptime=uptime_f,
                avg_latency_ms=lat_f,
            )
        )
    return out


def recommend_free_models(models: list[OpenRouterModel], *, count: int) -> list[OpenRouterModel]:
    """
    Heuristic: prefer free models with higher uptime, then lower latency.
    """
    free = [m for m in models if m.is_free]
    free.sort(
        key=lambda m: (
            -(m.uptime if m.uptime is not None else 0.0),
            (m.avg_latency_ms if m.avg_latency_ms is not None else 10_000.0),
            m.model_id,
        )
    )
    return free[:count]

