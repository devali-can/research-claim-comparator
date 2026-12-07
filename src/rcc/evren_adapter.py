"""Call EVREN's chat and embedding endpoints using urllib."""

import json
import os
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.request import Request, urlopen

import torch
from torch import Tensor

from rcc.contracts.llm import LLMResponse


_CHAT_COMPLETIONS_URL = "https://evren-llmapi.ssyz.org.tr/v1/chat/completions"
_EMBEDDINGS_URL = "https://evren-llmapi.ssyz.org.tr/v1/embeddings"


class EvrenGenerateCall:
    """Implement GenerateCall without caching, retries, or schema assumptions.

    Settings are forwarded as chat completion parameters. The caller's model
    and messages take precedence, and streaming is always disabled. Missing
    credentials, HTTP errors, and invalid responses propagate to the caller.
    """

    def __init__(self, *, timeout: float = 600.0) -> None:
        self._timeout = timeout

    def __call__(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        model: str,
        settings: Mapping[str, Any],
    ) -> LLMResponse:
        api_key = os.environ.get("EVREN_API_KEY")
        if not api_key or not api_key.strip():
            raise ValueError("EVREN_API_KEY environment variable is required.")

        payload = {
            **settings,
            "model": model,
            "messages": [dict(message) for message in messages],
            "stream": False,
        }
        request = Request(
            _CHAT_COMPLETIONS_URL,
            data=json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8"),
            headers={"X-API-Key": api_key, "Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=self._timeout) as response:
            result = json.load(response)

        usage = result.get("usage") or {}
        return LLMResponse(
            text=result["choices"][0]["message"]["content"],
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
        )


def embed_texts(texts: Sequence[str]) -> Tensor:
    """Return an [N, D] float32 tensor in the same order as the input texts.

    Empty inputs are rejected because the embedding dimension is not known
    until the server returns a vector. HTTP and JSON errors propagate.
    """
    if isinstance(texts, (str, bytes)) or not texts:
        raise ValueError("texts must be a non-empty sequence of strings")
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("Each input text must be a non-empty string")

    api_key = os.environ.get("EVREN_API_KEY")
    if not api_key or not api_key.strip():
        raise ValueError("EVREN_API_KEY environment variable is required.")

    payload = {
        "model": "qwen3-embedding-8b",
        "input": list(texts),
    }
    request = Request(
        _EMBEDDINGS_URL,
        data=json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8"),
        headers={"X-API-Key": api_key, "Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=600.0) as response:
        result = json.load(response)

    if not isinstance(result, dict) or not isinstance(result.get("data"), list):
        raise ValueError("Embedding response must contain a data list")
    items = result["data"]
    if len(items) != len(texts):
        raise ValueError("Number of embeddings must match the number of input texts")
    if any(
        not isinstance(item, dict) or type(item.get("index")) is not int
        for item in items
    ):
        raise ValueError("Each embedding must have an integer index")

    # Sunucunun yanıt sırası yerine girişteki metin sırasını kullan.
    ordered_items = sorted(items, key=lambda item: item["index"])
    if [item["index"] for item in ordered_items] != list(range(len(texts))):
        raise ValueError("Embedding indices must cover each input position exactly once")

    vectors = [item.get("embedding") for item in ordered_items]
    if any(not isinstance(vector, list) or not vector for vector in vectors):
        raise ValueError("Each embedding must be a non-empty list")
    dimension = len(vectors[0])
    if any(len(vector) != dimension for vector in vectors):
        raise ValueError("All embeddings must have the same dimension")
    if any(type(value) not in (int, float) for vector in vectors for value in vector):
        raise ValueError("Embedding values must be numbers")

    embeddings = torch.tensor(vectors, dtype=torch.float32)
    if not torch.isfinite(embeddings).all().item():
        raise ValueError("Embedding values must be finite float32 numbers")
    return embeddings
