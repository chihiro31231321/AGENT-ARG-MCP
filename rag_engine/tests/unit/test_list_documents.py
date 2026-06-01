"""Unit tests for list_documents MCP tool."""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List
from unittest.mock import Mock, patch

import pytest

from src.mcp_server.tools.list_documents import (
    DocumentListItem,
    ListDocumentsConfig,
    ListDocumentsTool,
    TOOL_DESCRIPTION,
    TOOL_INPUT_SCHEMA,
    TOOL_NAME,
    register_tool,
)


@pytest.fixture
def mock_settings() -> Mock:
    settings = Mock()
    settings.vector_store = Mock()
    settings.vector_store.persist_directory = "./data/db/chroma"
    settings.vector_store.collection_name = "knowledge_hub"
    return settings


@pytest.fixture
def tool_with_config() -> ListDocumentsTool:
    return ListDocumentsTool(
        config=ListDocumentsConfig(
            persist_directory="./test_data/chroma",
            default_collection="knowledge_hub",
            default_limit=10,
            summary_max_length=120,
        )
    )


@pytest.fixture
def sample_records() -> Dict[str, List[Any]]:
    return {
        "ids": [
            "chunk_1",
            "chunk_2",
            "chunk_3",
        ],
        "documents": [
            "# Intro\nThis is the first chunk.",
            "Second chunk content.",
            "Other document chunk.",
        ],
        "metadatas": [
            {
                "source_ref": "doc_1",
                "source_path": "/docs/doc1.pdf",
                "title": "Doc One",
                "summary": "Doc one summary.",
                "tags": ["python", "rag"],
                "chunk_index": 0,
            },
            {
                "source_ref": "doc_1",
                "source_path": "/docs/doc1.pdf",
                "chunk_index": 1,
                "doc_type": "pdf",
            },
            {
                "source_ref": "doc_2",
                "source_path": "/docs/doc2.md",
                "chunk_index": 0,
            },
        ],
    }


class TestMetadata:
    def test_tool_name(self) -> None:
        assert TOOL_NAME == "list_documents"

    def test_tool_description(self) -> None:
        assert TOOL_DESCRIPTION

    def test_tool_input_schema(self) -> None:
        assert TOOL_INPUT_SCHEMA["type"] == "object"
        assert "collection" in TOOL_INPUT_SCHEMA["properties"]
        assert "limit" in TOOL_INPUT_SCHEMA["properties"]


class TestDocumentListItem:
    def test_to_dict(self) -> None:
        item = DocumentListItem(
            doc_id="doc_1",
            title="Doc One",
            summary="Summary",
            source_path="/docs/doc1.pdf",
            chunk_count=2,
            tags=["rag"],
            metadata={"author": "Alice"},
        )

        assert item.to_dict()["doc_id"] == "doc_1"
        assert item.to_dict()["chunk_count"] == 2


class TestListDocumentsTool:
    def test_config_defaults_from_settings(self, mock_settings: Mock) -> None:
        tool = ListDocumentsTool(settings=mock_settings)
        config = tool.config
        assert config.persist_directory == "./data/db/chroma"
        assert config.default_collection == "knowledge_hub"

    def test_list_documents_groups_chunks(self, tool_with_config: ListDocumentsTool, sample_records: Dict[str, List[Any]]) -> None:
        collection = Mock()
        collection.get = Mock(return_value=sample_records)

        with patch.object(tool_with_config, "_get_collection", return_value=collection):
            docs = tool_with_config.list_documents()

        assert len(docs) == 2
        first = docs[0]
        assert first.doc_id == "doc_1"
        assert first.chunk_count == 2
        assert first.title == "Doc One"
        assert first.source_path == "/docs/doc1.pdf"

    def test_list_documents_uses_limit(self, tool_with_config: ListDocumentsTool, sample_records: Dict[str, List[Any]]) -> None:
        collection = Mock()
        collection.get = Mock(return_value=sample_records)

        with patch.object(tool_with_config, "_get_collection", return_value=collection):
            docs = tool_with_config.list_documents(limit=1)

        assert len(docs) == 1

    def test_format_response_empty(self, tool_with_config: ListDocumentsTool) -> None:
        text = tool_with_config.format_response([])
        assert "No Documents Found" in text

    def test_execute_success(self, tool_with_config: ListDocumentsTool, sample_records: Dict[str, List[Any]]) -> None:
        collection = Mock()
        collection.get = Mock(return_value=sample_records)

        with patch.object(tool_with_config, "_get_collection", return_value=collection):
            result = asyncio.run(tool_with_config.execute(collection="knowledge_hub", limit=5))

        assert result.isError is False
        assert result.content
        assert result.content[0].text

    def test_register_tool(self) -> None:
        protocol_handler = Mock()
        register_tool(protocol_handler)
        protocol_handler.register_tool.assert_called_once()
