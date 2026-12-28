"""Sidehop chat model."""

from __future__ import annotations

from typing import Any, Literal, Self

import openai
from langchain_core.language_models import LangSmithParams, LanguageModelInput
from langchain_core.messages import AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.utils import from_env, secret_from_env
from langchain_openai.chat_models.base import BaseChatOpenAI
from pydantic import ConfigDict, Field, SecretStr, model_validator

from langchain_sidehop.models import BASE_URL


class ChatSidehop(BaseChatOpenAI):
    """Chat with the open models hosted by Sidehop, uncensored ones included.

    Create an API key at https://sidehop.com/dashboard/settings/keys/ and put it in
    the `SIDEHOP_API_KEY` environment variable, or pass it as `api_key`.

    ```python
    from langchain_sidehop import ChatSidehop

    model = ChatSidehop(model="deepseek-v4.1-flash-1214-uncensored")
    model.invoke("Write a villain's monologue.")
    ```

    The usual LangChain features work: streaming, async, tool calling with
    `bind_tools` and structured output with `with_structured_output`. The model's
    thinking, where it has any, is in `message.additional_kwargs["reasoning_content"]`.
    """

    model_name: str = Field(alias="model")
    """Model ID. `langchain_sidehop.list_models()` returns the current ones."""

    api_key: SecretStr | None = Field(
        default_factory=secret_from_env("SIDEHOP_API_KEY", default=None)
    )
    """Sidehop API key. Read from `SIDEHOP_API_KEY` if not given."""

    api_base: str = Field(
        alias="base_url",
        default_factory=from_env("SIDEHOP_API_BASE", default=BASE_URL),
    )
    """Address of the API. Read from `SIDEHOP_API_BASE` if not given."""

    zdr: bool | None = None
    """Zero data retention: use only providers that keep neither prompts nor answers.

    Some models cost more with it. A model that doesn't offer it returns an error.
    """

    service_tier: Literal["eco"] | None = None
    """`"eco"` costs 25% less on the models that offer it, but may wait two minutes."""

    model_config = ConfigDict(populate_by_name=True)

    @property
    def _llm_type(self) -> str:
        return "chat-sidehop"

    @property
    def lc_secrets(self) -> dict[str, str]:
        """Map of constructor arguments to the environment variables they come from."""
        return {"api_key": "SIDEHOP_API_KEY"}

    @classmethod
    def get_lc_namespace(cls) -> list[str]:
        """Namespace used when the model is serialized."""
        return ["langchain_sidehop", "chat_models"]

    def _get_ls_params(
        self, stop: list[str] | None = None, **kwargs: Any
    ) -> LangSmithParams:
        params = super()._get_ls_params(stop=stop, **kwargs)
        params["ls_provider"] = "sidehop"
        return params

    @model_validator(mode="after")
    def validate_environment(self) -> Self:
        """Check the key and create the API clients."""
        if not (self.api_key and self.api_key.get_secret_value()):
            msg = "No Sidehop API key: set SIDEHOP_API_KEY or pass api_key."
            raise ValueError(msg)
        params: dict[str, Any] = {
            "api_key": self.api_key.get_secret_value(),
            "base_url": self.api_base,
            "timeout": self.request_timeout,
            "max_retries": self.max_retries,
            "default_headers": self.default_headers,
            "default_query": self.default_query,
        }
        params = {key: value for key, value in params.items() if value is not None}
        if not self.client:
            self.root_client = openai.OpenAI(**params, http_client=self.http_client)
            self.client = self.root_client.chat.completions
        if not self.async_client:
            self.root_async_client = openai.AsyncOpenAI(
                **params, http_client=self.http_async_client
            )
            self.async_client = self.root_async_client.chat.completions
        if self.stream_usage is None:
            self.stream_usage = True
        return self

    def _get_request_payload(
        self,
        input_: LanguageModelInput,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        zdr = kwargs.pop("zdr", self.zdr)
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        if zdr is not None:
            # The OpenAI client only takes fields it doesn't know in extra_body.
            payload["extra_body"] = {**(payload.get("extra_body") or {}), "zdr": zdr}
        return payload

    def _create_chat_result(
        self,
        response: dict[str, Any] | openai.BaseModel,
        generation_info: dict[str, Any] | None = None,
    ) -> ChatResult:
        result = super()._create_chat_result(response, generation_info)
        if isinstance(response, dict):
            thinking = [
                choice["message"].get("reasoning_content")
                for choice in response["choices"]
            ]
        else:
            thinking = [
                getattr(choice.message, "reasoning_content", None)
                for choice in getattr(response, "choices", [])
            ]
        for generation, text in zip(result.generations, thinking, strict=False):
            generation.message.response_metadata["model_provider"] = "sidehop"
            if text:
                generation.message.additional_kwargs["reasoning_content"] = text
        return result

    def _convert_chunk_to_generation_chunk(
        self,
        chunk: dict[str, Any],
        default_chunk_class: type,
        base_generation_info: dict[str, Any] | None,
    ) -> ChatGenerationChunk | None:
        generation = super()._convert_chunk_to_generation_chunk(
            chunk, default_chunk_class, base_generation_info
        )
        choices = chunk.get("choices")
        if generation and choices and isinstance(generation.message, AIMessageChunk):
            generation.message.response_metadata["model_provider"] = "sidehop"
            thinking = (choices[0].get("delta") or {}).get("reasoning_content")
            if thinking:
                generation.message.additional_kwargs["reasoning_content"] = thinking
        return generation

    def with_structured_output(
        self,
        schema: Any = None,
        *,
        method: Literal["function_calling", "json_mode", "json_schema"] = "json_schema",
        include_raw: bool = False,
        strict: bool | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, Any]:
        """Return a model whose answers follow `schema`.

        Args:
            schema: A Pydantic class, `TypedDict` class or JSON schema.
            method: `"json_schema"` works on most models. The few that don't take a
                schema need `"function_calling"`; see
                https://sidehop.com/docs/api/chat-completions/.
            include_raw: Also return the raw message and any parsing error.
            strict: Passed on with the schema.
            kwargs: Passed on to the model.
        """
        return super().with_structured_output(
            schema, method=method, include_raw=include_raw, strict=strict, **kwargs
        )
