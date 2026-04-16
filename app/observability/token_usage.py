

import tiktoken

from app.schemas.trace import TokenUsage


class TokenUsageEstimator:
    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        self.encoding = tiktoken.get_encoding(encoding_name)

    def count_text_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(self.encoding.encode(text))

    def estimate(self, prompt: str, answer: str) -> TokenUsage:
        input_tokens = self.count_text_tokens(prompt)
        output_tokens = self.count_text_tokens(answer)
        total_tokens = input_tokens + output_tokens

        return TokenUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
        )
    