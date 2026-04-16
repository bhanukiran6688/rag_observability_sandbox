from dataclasses import dataclass

from app.config import Settings
from app.failures.toggles import FailureToggles


@dataclass(frozen=True)
class GenerationFailureConfig:
    temperature: float
    max_tokens: int


class GenerationFailureApplier:
    @staticmethod
    def build_config(settings: Settings, toggles: FailureToggles) -> GenerationFailureConfig:
        temperature = settings.LLM_TEMPERATURE
        if toggles.generation.raise_temperature_to is not None:
            temperature = toggles.generation.raise_temperature_to

        max_tokens = settings.LLM_MAX_TOKENS
        if toggles.generation.reduce_max_tokens_to is not None:
            max_tokens = min(max_tokens, toggles.generation.reduce_max_tokens_to)

        return GenerationFailureConfig(temperature=temperature, max_tokens=max_tokens)
    