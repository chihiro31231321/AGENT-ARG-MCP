"""MCP Tool: list_documents

This tool lists documents available in a collection by grouping chunk-level
records in the vector store back into document-level entries.

It is a good learning example because it connects:
- vector store reads
- metadata normalization
- document aggregation
- MCP tool exposure
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, TYPE_CHECKING

from mcp import types

if TYPE_CHECKING:
    from src.core.settings import Settings
    from src.mcp_server.protocol_handler import ProtocolHandler

logger = logging.getLogger(__name__)


TOOL_NAME = "list_documents"
TOOL_DESCRIPTION = """List documents stored in a collection.

The tool groups chunk-level records back into document-level summaries and
returns title, source path, chunk count, and tags for each document.
Use this before get_document_summary when you want to discover available docs.
"""

TOOL_INPUT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "collection": {
            "type": "string",
            "description": "Collection name to inspect. Defaults to the configured collection.",
        },
        "limit": {
            "type": "integer",
            "description": "Maximum number of documents to return.",
            "default": 20,
            "minimum": 1,
            "maximum": 100,
        },
    },
    "required": [],
}


@dataclass
class DocumentListItem:
    """A document-level view derived from chunk records."""

    doc_id: str
    title: str
    summary: str
    source_path: Optional[str] = None
    chunk_count: int = 0
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "summary": self.summary,
            "source_path": self.source_path,
            "chunk_count": self.chunk_count,
            "tags": self.tags,
            "metadata": self.metadata,
        }


@dataclass
class ListDocumentsConfig:
    """Configuration for list_documents tool."""

    persist_directory: str = "./data/db/chroma"
    default_collection: str = "knowledge_hub"
    default_limit: int = 20
    summary_max_length: int = 180


class ListDocumentsTool:
    """MCP tool for listing document-level summaries."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        config: Optional[ListDocumentsConfig] = None,
    ) -> None:
        self._settings = settings
        self._config = config
        self._chroma_client = None

    @property
    def settings(self) -> Settings:
        if self._settings is None:
            from src.core.settings import load_settings

            self._settings = load_settings()
        return self._settings

    @property
    def config(self) -> ListDocumentsConfig:
        if self._config is None:
            try:
                persist_dir = getattr(
                    self.settings.vector_store,
                    "persist_directory",
                    "./data/db/chroma",
                )
                default_collection = getattr(
                    self.settings.vector_store,
                    "collection_name",
                    "knowledge_hub",
                )
            except AttributeError:
                persist_dir = "./data/db/chroma"
                default_collection = "knowledge_hub"

            self._config = ListDocumentsConfig(
                persist_directory=persist_dir,
                default_collection=default_collection,
            )
        return self._config

    def _get_chroma_client(self) -> Any:
        if self._chroma_client is not None:
            return self._chroma_client

        try:
            import chromadb
            from chromadb.config import Settings as ChromaSettings
        except ImportError as exc:
            raise ImportError(
                "chromadb package is required for list_documents. "
                "Install it with: pip install chromadb"
            ) from exc

        persist_path = Path(self.config.persist_directory).resolve()
        persist_path.mkdir(parents=True, exist_ok=True)

        try:
            self._chroma_client = chromadb.PersistentClient(
                path=str(persist_path),
                settings=ChromaSettings(
                    anonymized_telemetry=False,
                    allow_reset=True,
                ),
            )
            return self._chroma_client
        except Exception as exc:
            raise RuntimeError(
                f"Failed to initialize ChromaDB client at '{persist_path}': {exc}"
            ) from exc

    def _get_collection(self, collection_name: Optional[str] = None) -> Any:
        client = self._get_chroma_client()
        name = collection_name or self.config.default_collection

        try:
            return client.get_collection(name=name)
        except Exception as exc:
            raise ValueError(f"Collection '{name}' does not exist: {exc}") from exc

    def _normalize_tags(self, metadata: Dict[str, Any]) -> List[str]:
        tags: List[str] = []
        raw_tags = metadata.get("tags")
        if isinstance(raw_tags, list):
            tags.extend(str(tag) for tag in raw_tags if str(tag).strip())
        elif isinstance(raw_tags, str):
            tags.extend(tag.strip() for tag in raw_tags.split(",") if tag.strip())

        doc_type = metadata.get("doc_type")
        if doc_type:
            doc_type_value = str(doc_type).upper()
            if doc_type_value not in tags:
                tags.append(doc_type_value)

        return tags

    def _infer_title(self, metadata: Dict[str, Any], document: str, doc_id: str) -> str:
        if metadata.get("title"):
            return str(metadata["title"])

        source_path = metadata.get("source_path")
        if source_path:
            return Path(str(source_path)).stem.replace("_", " ").replace("-", " ").title()

        first_line = ""
        for line in document.splitlines():
            stripped = line.strip().lstrip("#").strip()
            if stripped:
                first_line = stripped
                break

        if first_line:
            return first_line[:80]

        return doc_id

    def _infer_summary(self, metadata: Dict[str, Any], document: str) -> str:
        if metadata.get("summary"):
            return str(metadata["summary"])

        preview = " ".join(document.strip().split())
        if not preview:
            return "No content preview available."

        if len(preview) > self.config.summary_max_length:
            return preview[: self.config.summary_max_length - 3] + "..."
        return preview

    def list_documents(
        self,
        collection_name: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[DocumentListItem]:
        try:
            collection = self._get_collection(collection_name)
        except Exception as exc:
            logger.error("Failed to get collection: %s", exc)
            return []

        try:
            records = collection.get(include=["metadatas", "documents"])
        except Exception as exc:
            logger.error("Failed to read collection records: %s", exc)
            return []

        ids = records.get("ids", []) or []
        documents = records.get("documents", []) or []
        metadatas = records.get("metadatas", []) or []

        grouped: Dict[str, DocumentListItem] = {}

        for idx, record_id in enumerate(ids):
            metadata = metadatas[idx] if idx < len(metadatas) and metadatas[idx] else {}
            document = documents[idx] if idx < len(documents) and documents[idx] else ""
            doc_id = (
                metadata.get("source_ref")
                or metadata.get("doc_id")
                or metadata.get("source_path")
                or str(record_id).split("_")[0]
            )

            if doc_id not in grouped:
                grouped[doc_id] = DocumentListItem(
                    doc_id=str(doc_id),
                    title=self._infer_title(metadata, document, str(doc_id)),
                    summary=self._infer_summary(metadata, document),
                    source_path=metadata.get("source_path"),
                    chunk_count=0,
                    tags=self._normalize_tags(metadata),
                    metadata={
                        k: v
                        for k, v in metadata.items()
                        if k not in {"text", "summary", "title", "tags"}
                    },
                )

            item = grouped[doc_id]
            item.chunk_count += 1

            if not item.source_path and metadata.get("source_path"):
                item.source_path = str(metadata["source_path"])
            if not item.tags:
                item.tags = self._normalize_tags(metadata)
            if item.summary == "No content preview available." and document.strip():
                item.summary = self._infer_summary(metadata, document)

        documents_list = list(grouped.values())
        documents_list.sort(key=lambda item: (-item.chunk_count, item.title.lower()))

        if limit is not None:
            documents_list = documents_list[:limit]

        logger.info("Found %d documents in collection", len(documents_list))
        return documents_list

    def format_response(
        self,
        documents: List[DocumentListItem],
        collection_name: Optional[str] = None,
    ) -> str:
        if not documents:
            target = collection_name or self.config.default_collection
            return f"## No Documents Found\n\nNo documents were found in collection `{target}`."

        target = collection_name or self.config.default_collection
        lines = [
            f"## Documents in `{target}`",
            "",
            f"Found **{len(documents)}** document(s).",
            "",
        ]

        for idx, item in enumerate(documents, 1):
            lines.append(f"### {idx}. {item.title}")
            lines.append(f"**Document ID:** `{item.doc_id}`")
            if item.source_path:
                lines.append(f"**Source:** {item.source_path}")
            lines.append(f"**Chunks:** {item.chunk_count}")
            if item.tags:
                lines.append("**Tags:** " + ", ".join(f"`{tag}`" for tag in item.tags))
            lines.append("")
            lines.append(item.summary)
            lines.append("")

        return "\n".join(lines).strip()

    async def execute(
        self,
        collection: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> types.CallToolResult:
        logger.info("Executing list_documents (collection=%s, limit=%s)", collection, limit)

        effective_limit = limit if limit is not None else self.config.default_limit

        try:
            documents = await asyncio.to_thread(
                self.list_documents,
                collection,
                effective_limit,
            )
            response_text = self.format_response(documents, collection)
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=response_text)],
                isError=False,
            )
        except Exception as exc:
            logger.exception("Error executing list_documents")
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=f"Error: {exc}")],
                isError=True,
            )


def register_tool(protocol_handler: "ProtocolHandler") -> None:
    """Register the list_documents tool with the protocol handler."""

    tool = ListDocumentsTool()

    async def handler(
        collection: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> types.CallToolResult:
        return await tool.execute(collection=collection, limit=limit)

    protocol_handler.register_tool(
        name=TOOL_NAME,
        description=TOOL_DESCRIPTION,
        input_schema=TOOL_INPUT_SCHEMA,
        handler=handler,
    )

    logger.info("Registered MCP tool: %s", TOOL_NAME)
