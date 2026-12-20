"""Image generation via an OpenAI-compatible /images/generations endpoint; URL and API key are read from .env and never logged."""
from __future__ import annotations

import base64

import httpx


class ImageError(RuntimeError):
    pass


async def generate(base_url: str, key: str, model: str, prompt: str, size: str = "1024x1024",
                   timeout_s: float = 300) -> bytes:
    if not base_url or not key or not model:
        raise ImageError("no address, key or model set for the image service")
    body = {"model": model, "prompt": prompt, "size": size, "n": 1}
    async with httpx.AsyncClient(trust_env=False, timeout=timeout_s) as client:
        try:
            r = await client.post(f"{base_url.rstrip('/')}/images/generations",
                                  headers={"Authorization": f"Bearer {key}", "User-Agent": "Mozilla/5.0"},
                                  json=body)
        except httpx.HTTPError as e:
            raise ImageError(f"network error {type(e).__name__}") from e
        if r.status_code != 200:
            raise ImageError(f"HTTP {r.status_code}: {r.text[:160]}")
        try:
            item = r.json()["data"][0]
        except (ValueError, KeyError, IndexError) as e:
            raise ImageError("unexpected response format") from e
        if item.get("b64_json"):
            return base64.b64decode(item["b64_json"])
        if item.get("url"):
            img = await client.get(item["url"])
            if img.status_code == 200 and img.content:
                return img.content
        raise ImageError("no image in the response")
