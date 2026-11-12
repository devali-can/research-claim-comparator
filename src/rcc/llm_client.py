"""Forward prepared messages to a caller-supplied model adapter."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol
from rcc.contracts.llm import LLMResponse




class GenerateCall(Protocol):
    """Adapter that makes the external call and returns an LLMResponse."""

    def __call__(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        model: str,
        settings: Mapping[str, Any],
    ) -> LLMResponse: ...


class LLMClient:
    """Use the supplied adapter without choosing a provider or changing inputs."""

    def __init__(self, call: GenerateCall) -> None:
        self._call = call

    def generate(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        model: str,
        settings: Mapping[str, Any],
    ) -> LLMResponse:
        """Forward inputs once; adapter exceptions propagate to the caller."""
        return self._call(messages, model=model, settings=settings)
