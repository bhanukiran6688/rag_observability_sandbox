


class PromptBuilder:
    @staticmethod
    def build(
        query: str,
        rendered_context: str,
        remove_grounding_instruction: bool = False,
        remove_abstain_instruction: bool = False,
        weaken_prompt_quality: bool = False,
    ) -> str:
        instructions: list[str] = []

        if weaken_prompt_quality:
            instructions.append("Answer the question using the context if possible.")
        else:
            if not remove_grounding_instruction:
                instructions.append(
                    "Answer the question using only the provided context. Do not use outside knowledge."
                )
            if not remove_abstain_instruction:
                instructions.append(
                    "If the answer is not fully supported by the context, say you do not have enough grounded "
                    "information."
                )
            instructions.append("Be concise, accurate, and cite the relevant facts from the context in plain language.")

        instruction_block = "\n".join(instructions).strip()

        parts = [
            "You are a careful assistant for a RAG observability sandbox.",
        ]

        if instruction_block:
            parts.append(instruction_block)

        parts.extend(
            [
                "",
                "Context:",
                rendered_context if rendered_context.strip() else "[No context retrieved]",
                "",
                "Question:",
                query.strip(),
                "",
                "Answer:",
            ]
        )

        return "\n".join(parts).strip()
    