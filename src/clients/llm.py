import logging

import httpx

from src.config import settings

logger = logging.getLogger(__name__)


class LLMTimeoutError(Exception):
    pass


class LLMClient:
    def __init__(self) -> None:
        self._client: httpx.AsyncClient | None = None

    async def connect(self) -> None:
        self._client = httpx.AsyncClient(
            base_url=settings.llm_base_url,
            timeout=httpx.Timeout(connect=10.0, read=300.0, write=30.0, pool=60.0),
        )
        logger.info("LLM client ready (base_url=%s)", settings.llm_base_url)

    async def disconnect(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None

    async def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        max_tokens: int = 1024,
        temperature: float = 0.2,
        disable_thinking: bool = True,
    ) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        try:
            response = await self._client.post(
                "/chat/completions",
                json={
                    "model": settings.llm_model_name,
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "chat_template_kwargs": {
                        "enable_thinking": not disable_thinking,
                    },
                },
            )
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"]
        except (httpx.ReadTimeout, httpx.ConnectTimeout) as exc:
            raise LLMTimeoutError("LLM request timeout") from exc


llm_client = LLMClient()
