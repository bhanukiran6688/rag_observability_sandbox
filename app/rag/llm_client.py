from google import genai
from openai.lib.azure import AzureOpenAI
from openai.types.chat import (
    ChatCompletionMessageParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionUserMessageParam,
)

from app.config import Settings


def _get_azure_openai_client() -> AzureOpenAI:
    return AzureOpenAI(
        api_key=Settings.azure_openai_api_key,
        azure_endpoint=Settings.azure_openai_endpoint,
        api_version=Settings.azure_openai_api_version,
    )


def generate_text(
    prompt: str,
    system_prompt: str | None = None,
    temperature: float = 0.2,
    max_output_tokens: int = 512
) -> str:
    provider = Settings.llm_provider.strip().lower()

    if provider == "azure_openai":
        client = _get_azure_openai_client()

        messages: list[ChatCompletionMessageParam] = []

        if system_prompt:
            system_message: ChatCompletionSystemMessageParam = {
                "role": "system",
                "content": system_prompt,
            }
            messages.append(system_message)

        user_message: ChatCompletionUserMessageParam = {
            "role": "user",
            "content": prompt,
        }
        messages.append(user_message)

        response = client.chat.completions.create(
            model=Settings.azure_openai_deployment,
            messages=messages,
            temperature=temperature,
            max_tokens=max_output_tokens,
        )

        return (response.choices[0].message.content or "").strip()

    if "gemini" in provider:
        client = genai.Client(api_key=Settings.gemini_api_key)
        final_prompt = prompt if not system_prompt else f"{system_prompt}\n\n{prompt}"

        response = client.models.generate_content(
            model=Settings.gemini_model_name,
            contents=final_prompt,
        )

        return (getattr(response, "text", None) or "").strip()

    raise ValueError(f"Unsupported LLM provider: {Settings.llm_provider}")
