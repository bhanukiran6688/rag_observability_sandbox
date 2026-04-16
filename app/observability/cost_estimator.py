

from app.config import Settings
from app.schemas.trace import CostEstimate, TokenUsage


class CostEstimator:
    @staticmethod
    def estimate(token_usage: TokenUsage, settings: Settings,) -> CostEstimate:
        input_cost = (
            token_usage.input_tokens / 1000
        ) * settings.INPUT_COST_PER_1K_TOKENS
        output_cost = (
            token_usage.output_tokens / 1000
        ) * settings.OUTPUT_COST_PER_1K_TOKENS
        total_cost = input_cost + output_cost

        return CostEstimate(
            input_cost=round(input_cost, 8),
            output_cost=round(output_cost, 8),
            total_cost=round(total_cost, 8),
            currency="USD"
        )
    