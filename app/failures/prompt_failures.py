from dataclasses import dataclass

from app.failures.toggles import FailureToggles


@dataclass(frozen=True)
class PromptFailureConfig:
    remove_grounding_instruction: bool
    remove_abstain_instruction: bool
    weaken_prompt_quality: bool


class PromptFailureApplier:
    @staticmethod
    def build_config(toggles: FailureToggles) -> PromptFailureConfig:
        return PromptFailureConfig(
            remove_grounding_instruction=toggles.prompt.remove_grounding_instruction,
            remove_abstain_instruction=toggles.prompt.remove_abstain_instruction,
            weaken_prompt_quality=toggles.prompt.weaken_prompt_quality,
        )
    