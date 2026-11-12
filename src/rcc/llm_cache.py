"""Persist successful LLM responses under deterministic request hashes."""

import json
import os
from collections.abc import Mapping, Sequence
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from pydantic import TypeAdapter

from rcc.contracts.llm import LLMResponse
from rcc.llm_client import LLMClient


_RESPONSE_ADAPTER = TypeAdapter(LLMResponse)


class CachedLLMClient:
    """Cache a client's responses using an explicit provider identity.

    Messages and settings must be JSON serializable. Object-key order is ignored;
    message order and string contents are preserved. Invalid cache records raise
    validation errors rather than silently making another external call.
    """

    def __init__(
        self,
        client: LLMClient,
        cache_dir: Path,
        *,
        provider_id: str,
    ) -> None:
        if not isinstance(provider_id, str) or not provider_id.strip():
            raise ValueError("provider_id must be a non-empty string.")
        self._client = client
        self._cache_dir = Path(cache_dir)
        self._provider_id = provider_id

    def generate(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        model: str,
        settings: Mapping[str, Any],
    ) -> LLMResponse:
        request = json.dumps(
            {
                "provider_id": self._provider_id,
                "model": model,
                "messages": [dict(message) for message in messages],
                "settings": dict(settings),
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        key = sha256(request).hexdigest()
        cache_path = self._cache_dir / f"{key}.json"
        try:
            cached = cache_path.read_bytes()
        except FileNotFoundError:
            pass
        else:
            return _RESPONSE_ADAPTER.validate_json(cached)

        response = self._client.generate(messages, model=model, settings=settings)
        if not isinstance(response, LLMResponse):
            raise TypeError("client.generate must return an LLMResponse.")
        payload = _RESPONSE_ADAPTER.dump_json(response)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            # Keep the temporary file on the same filesystem as its destination.
            with NamedTemporaryFile(
                dir=self._cache_dir, prefix=f".{key}.", suffix=".tmp", delete=False
            ) as temporary:
                temporary_path = Path(temporary.name)
                temporary.write(payload)
                temporary.flush()
                os.fsync(temporary.fileno())
            # Close before replacing so this also works on Windows.
            os.replace(temporary_path, cache_path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
        return response
