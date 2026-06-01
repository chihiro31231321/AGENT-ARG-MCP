"""DashScope/Bailian Embedding implementation.

Alibaba Cloud Model Studio (Bailian/DashScope) exposes an OpenAI-compatible
Embeddings API, so this provider uses the OpenAI Python SDK with DashScope's
compatible-mode base URL.
"""

from __future__ import annotations

import os
from typing import Any, List, Optional

from src.libs.embedding.base_embedding import BaseEmbedding


class DashScopeEmbeddingError(RuntimeError):
    """Raised when DashScope Embeddings API call fails."""


class DashScopeEmbedding(BaseEmbedding):
    """DashScope/Bailian embedding provider.

    Recommended model:
        text-embedding-v4

    Default Beijing endpoint:
        https://dashscope.aliyuncs.com/compatible-mode/v1
    """

    DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    DEFAULT_BATCH_SIZE = 10

    def __init__(
        self,
        settings: Any,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        self.model = settings.embedding.model
        self.dimensions = getattr(settings.embedding, "dimensions", None)
        self.api_key = (
            api_key
            or getattr(settings.embedding, "api_key", None)
            or os.environ.get("DASHSCOPE_API_KEY")
            or os.environ.get("BAILIAN_API_KEY")
        )
        if not self.api_key:
            raise ValueError(
                "DashScope API key not provided. Set embedding.api_key in "
                "settings.yaml or define DASHSCOPE_API_KEY."
            )

        self.base_url = (
            base_url
            or getattr(settings.embedding, "base_url", None)
            or self.DEFAULT_BASE_URL
        )
        self.batch_size = int(kwargs.get("batch_size", self.DEFAULT_BATCH_SIZE))
        if self.batch_size <= 0:
            self.batch_size = self.DEFAULT_BATCH_SIZE
        self.batch_size = min(self.batch_size, self.DEFAULT_BATCH_SIZE)

    def embed(
        self,
        texts: List[str],
        trace: Optional[Any] = None,
        **kwargs: Any,
    ) -> List[List[float]]:
        """Generate embeddings through DashScope's OpenAI-compatible API."""
        self.validate_texts(texts)

        try:
            from openai import OpenAI
        except ImportError as e:
            raise RuntimeError("OpenAI Python package not installed. Install with: pip install openai") from e

        client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        dimensions = kwargs.get("dimensions", self.dimensions)
        batch_size = min(int(kwargs.get("batch_size", self.batch_size)), self.DEFAULT_BATCH_SIZE)

        embeddings: List[List[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            api_params: dict[str, Any] = {
                "input": batch,
                "model": self.model,
                "encoding_format": "float",
            }
            if dimensions is not None:
                api_params["dimensions"] = dimensions

            try:
                response = client.embeddings.create(**api_params)
            except Exception as e:
                raise DashScopeEmbeddingError(
                    f"DashScope Embeddings API call failed: {e}"
                ) from e

            try:
                embeddings.extend(item.embedding for item in response.data)
            except (AttributeError, KeyError) as e:
                raise DashScopeEmbeddingError(
                    f"Failed to parse DashScope Embeddings API response: {e}"
                ) from e

        if len(embeddings) != len(texts):
            raise DashScopeEmbeddingError(
                f"Output length mismatch: expected {len(texts)}, got {len(embeddings)}"
            )

        return embeddings

    def get_dimension(self) -> Optional[int]:
        if self.dimensions is not None:
            return self.dimensions

        model_dimensions = {
            "text-embedding-v4": 1024,
            "text-embedding-v3": 1024,
            "text-embedding-v2": 1536,
            "text-embedding-v1": 1536,
        }
        return model_dimensions.get(self.model)
