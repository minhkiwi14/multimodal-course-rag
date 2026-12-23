"""Minimal async client for probing the local Ollama runtime."""

import httpx


class OllamaProbe:
    """Checks reachability and lists installed models via ``GET /api/tags``.

    ``transport`` is injectable so tests can use ``httpx.MockTransport`` instead of a live server.
    """

    def __init__(self, base_url: str, timeout: float = 2.0, transport: httpx.AsyncBaseTransport | None = None):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.transport = transport

    async def installed_models(self) -> list[str]:
        async with httpx.AsyncClient(base_url=self.base_url, timeout=self.timeout, transport=self.transport) as client:
            response = await client.get("/api/tags")
            response.raise_for_status()
            return sorted(model["name"] for model in response.json().get("models", []))
