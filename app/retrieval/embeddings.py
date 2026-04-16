from typing import Sequence
from openai import AzureOpenAI, OpenAI

from app.config import Settings


class EmbeddingClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model_name = settings.OPENAI_EMBEDDING_MODEL
        self._client = self._build_client()

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []

        response = self._client.embeddings.create(
            model=self._resolve_embedding_model(),
            input=list(texts),
        )
        return [item.embedding for item in response.data]

    def embed_query(self, query: str) -> list[float]:
        embeddings = self.embed_texts([query])
        return embeddings[0]

    def _build_client(self) -> OpenAI | AzureOpenAI:
        if self._use_azure_embeddings():
            return AzureOpenAI(
                api_key=self.settings.AZURE_OPENAI_API_KEY,
                azure_endpoint=self.settings.AZURE_OPENAI_ENDPOINT,
                api_version=self.settings.AZURE_OPENAI_API_VERSION,
            )

        return OpenAI(api_key=self.settings.OPENAI_API_KEY)

    def _use_azure_embeddings(self) -> bool:
        return bool(
            self.settings.AZURE_OPENAI_API_KEY
            and self.settings.AZURE_OPENAI_ENDPOINT
            and self.settings.AZURE_OPENAI_EMBEDDING_DEPLOYMENT
        )

    def _resolve_embedding_model(self) -> str:
        if self._use_azure_embeddings():
            return self.settings.AZURE_OPENAI_EMBEDDING_DEPLOYMENT
        return self.model_name
    